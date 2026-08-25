"""KL-reference-policy subsystem for Phase B1 (3 modes: external persistent model, LoRA
disable_adapter(), or full-weight snapshot swap)."""

import json
import logging
import os
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

# Name given to the KL-reference LoRA adapter when it shares the policy's base model.
_REF_ADAPTER_NAME = "kl_reference"

from .config import TrainingConfig
from .model_utils import (
    _assert_no_offload, _get_text_model, _is_lora_adapter_dir, _resolve_pipeline_devices,
    resolve_base_model, set_requires_grad,
)


def save_full_model_snapshot(
    model: nn.Module, num_layers: int, freeze_embeddings: bool, freeze_lm_head: bool,
) -> Dict:
    """Save a frozen copy of the full network's parameter values (all transformer layers,
    plus embeddings/lm_head if they can ever be unfrozen), for the Phase B1 KL reference
    weight-swap. Generalizes save_layer_snapshots from "one layer" to "every layer that
    could change during training" — the KL reference must reproduce full pre-training
    behavior through the LM head, not just one layer's hidden state.

    This snapshot is a genuine second full-model-sized set of tensors, resident on GPU for
    the whole run (only reached when use_lora=False and no reference_model_path — LoRA mode
    uses model.disable_adapter() on the live model instead, at zero extra memory). That
    permanent cost is an accepted tradeoff: comparing against frozen initial weights
    requires keeping them somewhere, and CPU-staging them would mean transferring the full
    model over PCIe twice per Phase B1 batch. What IS avoided (see
    _forward_with_snapshot_weights) is cloning the *live* weights again on top of this on
    every single batch — that transient duplicate is pure waste, fixed via in-place
    Parameter.data swapping instead of clone-then-copy_.
    """
    tm = _get_text_model(model)
    snapshots: Dict = {
        i: {name: p.data.clone().detach() for name, p in tm.layers[i].named_parameters()}
        for i in range(num_layers)
    }
    if not freeze_embeddings:
        snapshots['embed_tokens'] = {name: p.data.clone().detach() for name, p in tm.embed_tokens.named_parameters()}
    if not freeze_lm_head:
        snapshots['lm_head'] = {name: p.data.clone().detach() for name, p in model.lm_head.named_parameters()}
    return snapshots


def _forward_with_snapshot_weights(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    snapshots: Dict,
) -> torch.Tensor:
    """Run a no_grad forward pass with weights temporarily swapped to `snapshots`
    (as built by save_full_model_snapshot), then restored. Returns full-vocab logits.

    Swaps the p.data <-> snapshots[key][name] tensor *references* directly (both already
    exist — the live parameter and the snapshot) instead of clone()-then-copy_(), which
    used to allocate a full second live-weight-sized clone on top of the permanent snapshot
    on every single batch. The swap is its own inverse: doing it twice (once to install the
    snapshot, once to restore) returns everything to its original state, with zero extra
    allocation either time.
    """
    tm = _get_text_model(model)
    modules = {i: tm.layers[i] for i in snapshots if isinstance(i, int)}
    if 'embed_tokens' in snapshots:
        modules['embed_tokens'] = tm.embed_tokens
    if 'lm_head' in snapshots:
        modules['lm_head'] = model.lm_head

    def _swap():
        for key, module in modules.items():
            for name, p in module.named_parameters():
                if name in snapshots[key]:
                    p.data, snapshots[key][name] = snapshots[key][name], p.data

    _swap()  # install snapshot weights
    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
    _swap()  # restore live weights

    return logits


def build_reference_state(
    model: nn.Module, config: "TrainingConfig", num_layers: int, device: str, logger: logging.Logger,
    use_external: bool = True,
) -> Dict:
    """One-time setup for the Phase B1 KL reference policy. Paths:
      0. config.reference_model_path is a LoRA-adapter dir (and use_lora) -> load it as a second
         PEFT adapter on the *same* base model and switch to it for reference forwards. No second
         base model in memory. Errors if the adapter's base is inconsistent with the policy's base.
         config.model_name being an adapter dir supplies the *default* reference: with no
         reference_model_path set, the adapter the policy was initialized from is used, so KL
         starts at 0 and only measures drift away from that starting point.
      1. config.reference_model_path is a full model -> load a persistent, frozen second model.
      2. config.use_lora=True, no reference_model_path -> get_reference_logits uses
         model.disable_adapter() directly (base weights are frozen), at zero extra memory.
      3. config.use_lora=False, no reference_model_path -> snapshot every layer's weights once.

    use_external=False ignores reference_model_path — used for the custom-eval logprob-delta
    baseline, which must stay measured against the model this run *started* from (the init adapter
    if model_name is one, else the untrained base) even when the KL reference points at a
    separately-trained adapter/model.
    """
    policy_base, init_adapter = resolve_base_model(config.model_name)
    ref_path = (config.reference_model_path if use_external else None) or init_adapter
    if ref_path and _is_lora_adapter_dir(ref_path):
        if not config.use_lora:
            raise ValueError(
                f"reference_model_path {ref_path!r} is a LoRA adapter, but use_lora=False. "
                f"A LoRA-adapter reference requires the policy to be a LoRA (PeftModel) so they can "
                f"share the base model."
            )
        with open(os.path.join(ref_path, "adapter_config.json")) as f:
            ref_base = json.load(f).get("base_model_name_or_path")
        if ref_base != policy_base:
            raise ValueError(
                f"KL reference adapter base model {ref_base!r} (from {ref_path}/adapter_config.json) "
                f"is inconsistent with the policy base model {policy_base!r}. A shared-base "
                f"adapter reference requires identical base models."
            )
        policy_adapter = model.active_adapter
        if _REF_ADAPTER_NAME not in model.peft_config:
            logger.info(f"Loading KL reference LoRA adapter from {ref_path} (shared base, "
                        f"adapter '{_REF_ADAPTER_NAME}')")
            model.load_adapter(ref_path, adapter_name=_REF_ADAPTER_NAME)
            for n, p in model.named_parameters():
                if _REF_ADAPTER_NAME in n:
                    p.requires_grad_(False)
            model.set_adapter(policy_adapter)  # keep the policy adapter active for training
        return {"mode": "reference_adapter", "ref_adapter": _REF_ADAPTER_NAME,
                "policy_adapter": policy_adapter}
    if use_external and config.reference_model_path:
        logger.info(f"Loading KL reference model from {config.reference_model_path}")
        n_gpus = torch.cuda.device_count()
        # Same dtype knob as the main model (config.use_bf16_base_model, default float32) —
        # this reference model is always frozen too, so the tradeoff is identical.
        ref_dtype = torch.bfloat16 if config.use_bf16_base_model else torch.float32
        if n_gpus > 1:
            logger.info(f"{n_gpus} GPUs visible — loading KL reference model with device_map='balanced'")
            ref_model = AutoModelForCausalLM.from_pretrained(
                config.reference_model_path, torch_dtype=ref_dtype, device_map="balanced",
            )
            _assert_no_offload(ref_model.hf_device_map, "reference model")
        else:
            # On a single GPU this puts a full second model alongside the policy model —
            # unlike use_lora's disable_adapter() path (zero extra memory), this genuinely
            # costs a second model's worth of weights. Not a bug, just worth surfacing since
            # it's easy to enable without realizing the memory cost, especially combined with
            # a large model or fp32.
            logger.warning(
                f"reference_model_path is set with only 1 GPU visible — this loads a full "
                f"second model ({ref_dtype}) alongside the policy model. If you don't need a "
                f"separately-checkpointed reference, leave reference_model_path unset: "
                f"use_lora=True reuses the policy model itself (disable_adapter()) at zero "
                f"extra memory."
            )
            ref_model = AutoModelForCausalLM.from_pretrained(
                config.reference_model_path, torch_dtype=ref_dtype
            ).to(device)
        ref_model.eval()
        set_requires_grad(ref_model, False)
        ref_input_device, _ = _resolve_pipeline_devices(ref_model)
        return {"mode": "external_model", "model": ref_model, "input_device": ref_input_device}
    if config.use_lora:
        return {"mode": "disable_adapter"}
    logger.info("Snapshotting full model weights for KL reference (use_lora=False, no reference_model_path)")
    snapshots = save_full_model_snapshot(model, num_layers, config.freeze_embeddings, config.freeze_lm_head)
    return {"mode": "weight_swap", "snapshots": snapshots}


def get_reference_logits(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    reference_state: Dict,
    compute_device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Returns full-vocab logits from the frozen/untrained reference policy, no_grad.

    compute_device: device to normalize the returned logits to (so callers can safely
    combine them with the policy model's own logits, which live on the policy model's
    compute_device). Defaults to input_ids' own device when not given (matches today's
    single-device behavior, and the disable_adapter/weight_swap paths always produce
    logits already on the policy model's own compute_device regardless).
    """
    if compute_device is None:
        compute_device = input_ids.device
    mode = reference_state["mode"]
    if mode == "external_model":
        ref_model = reference_state["model"]
        ref_input_device = reference_state.get("input_device", input_ids.device)
        with torch.no_grad():
            logits = ref_model(
                input_ids=input_ids.to(ref_input_device),
                attention_mask=attention_mask.to(ref_input_device),
                use_cache=False,
            ).logits
        return logits.to(compute_device)
    if mode == "reference_adapter":
        # Same base model, different LoRA adapter: switch to the reference adapter for the forward,
        # then always restore the policy adapter (finally) so training continues on it.
        policy_adapter = reference_state["policy_adapter"]
        with torch.no_grad():
            try:
                model.set_adapter(reference_state["ref_adapter"])
                logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
            finally:
                model.set_adapter(policy_adapter)
        return logits.to(compute_device)
    if mode == "disable_adapter":
        with torch.no_grad(), model.disable_adapter():
            logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        return logits.to(compute_device)
    logits = _forward_with_snapshot_weights(model, input_ids, attention_mask, reference_state["snapshots"])
    return logits.to(compute_device)


def compute_forward_kl_loss(
    policy_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    completion_mask: torch.Tensor,
) -> torch.Tensor:
    """KL(pi_theta || pi_ref), full vocabulary, masked-mean over completion positions only
    (shifted next-token convention: position t counts iff token t+1 is a completion
    token — same convention as compute_completion_logprob), then mean over the batch.

    Implemented as the explicit sum_v p*(log p - log q) rather than F.kl_div, whose
    input/target/log_target convention is a common footgun for getting the direction
    backwards.
    """
    shift_policy = policy_logits[:, :-1, :]
    shift_ref    = ref_logits[:, :-1, :].detach().to(shift_policy.device)
    mask         = completion_mask[:, 1:].float().to(shift_policy.device)

    # log_p/log_q/p (each a full [B,T,V] tensor — ~15-17GB fp32 at B=16,T=2048,V=128256)
    # used to all stay alive as named locals through mask application/mean below. Free
    # log_p/log_q as soon as per_token_kl is computed instead of holding all three (plus
    # policy_logits/ref_logits themselves) simultaneously — this call runs every Phase B1
    # batch whenever kl_enabled=True.
    log_p = F.log_softmax(shift_policy, dim=-1)
    log_q = F.log_softmax(shift_ref, dim=-1)
    per_token_kl = (log_p.exp() * (log_p - log_q)).sum(dim=-1)   # [B, T-1]
    del log_p, log_q
    per_seq_kl = (per_token_kl * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)
    return per_seq_kl.mean()
