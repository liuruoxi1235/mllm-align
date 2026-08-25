"""Small stateless helpers for manipulating the underlying HF model: device resolution,
freezing, layer selection, and prediction/metric utilities shared across the training loops."""

import json
import os
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .config import TrainingConfig


def _is_lora_adapter_dir(path: str) -> bool:
    """A PEFT LoRA adapter dir has adapter_config.json (a full HF model has config.json instead)."""
    return os.path.isfile(os.path.join(path, "adapter_config.json"))


def resolve_base_model(model_name: str) -> Tuple[str, Optional[str]]:
    """Split config.model_name into the base model to load and an optional adapter to start from.

    model_name may be an HF repo id, a local full-model dir, or a PEFT adapter dir. For an
    adapter dir the base model is read from its adapter_config.json; everything else passes
    through unchanged.

    Returns (base_model_id, adapter_path) — adapter_path is None unless model_name is an adapter.
    """
    if not _is_lora_adapter_dir(model_name):
        return model_name, None
    with open(os.path.join(model_name, "adapter_config.json")) as f:
        base = json.load(f).get("base_model_name_or_path")
    if not base:
        raise ValueError(
            f"model_name {model_name!r} is a LoRA adapter whose adapter_config.json has no "
            f"'base_model_name_or_path' — the base model it was trained on cannot be resolved."
        )
    return base, model_name


def tokenizer_source(base_model_id: str, adapter_path: Optional[str]) -> str:
    """Where to load the tokenizer from: the adapter dir when it saved one, else the base model."""
    if adapter_path and os.path.isfile(os.path.join(adapter_path, "tokenizer_config.json")):
        return adapter_path
    return base_model_id


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_requires_grad(model: nn.Module, requires_grad: bool):
    """Set requires_grad for all parameters in a model."""
    for param in model.parameters():
        param.requires_grad = requires_grad


def _get_text_model(model: nn.Module) -> nn.Module:
    """Return the text transformer sub-model.

    Gemma3ForConditionalGeneration wraps it as model.model.language_model;
    Llama and other causal-LM architectures expose it directly as model.model.

    When model is PEFT-wrapped (use_lora=True), model.model resolves through
    PeftModel's attribute-forwarding to the original CausalLM (one level too
    shallow — NOT the inner transformer with .layers), so unwrap via
    get_base_model() first to reach the same plain CausalLM this function
    already knows how to handle.
    """
    if hasattr(model, 'get_base_model'):
        model = model.get_base_model()
    if hasattr(model.model, 'language_model'):
        return model.model.language_model
    return model.model


def _assert_no_offload(device_map: Dict[str, Any], label: str) -> None:
    """device_map must be GPU-only: training needs to backprop through every param, and
    cpu/disk-offloaded params under accelerate's dispatch are not safely trainable."""
    bad = {k: v for k, v in device_map.items() if str(v) in ("cpu", "disk")}
    if bad:
        raise RuntimeError(
            f"{label}: device_map placed these modules on cpu/disk (unsupported for "
            f"training): {bad}"
        )


def _resolve_pipeline_devices(model: nn.Module) -> Tuple[torch.device, torch.device]:
    """Returns (input_device, compute_device) for a (possibly multi-GPU device_map'd) model.

    input_device: the embedding layer's device. Batches should be .to()'d here before
    calling model(...) — accelerate's per-layer AlignDevicesHooks relocate activations
    across the rest of the device_map automatically from there.

    compute_device: the lm_head's device. Per-layer hidden states / logits consumed by
    the reward-model heads and KL loss should be normalized here.

    On a single-device model both values are identical, matching today's behavior.
    """
    base = model.get_base_model() if hasattr(model, 'get_base_model') else model
    tm = _get_text_model(model)
    input_device = next(tm.embed_tokens.parameters()).device
    compute_device = next(base.lm_head.parameters()).device
    return input_device, compute_device


def freeze_layers_except(model: nn.Module, trainable_indices: List[int], use_lora: bool = False):
    """
    Freeze all transformer layers except specified indices.

    Args:
        model: Transformer model
        trainable_indices: List of layer indices to keep trainable
        use_lora: if True, "unfreeze layer idx" means unfreeze only that layer's
            LoRA adapter parameters (name contains "lora_"); base weights stay
            permanently frozen. If False, the full layer is unfrozen (today's behavior).
    """
    # Freeze all parameters first
    set_requires_grad(model, False)

    # Unfreeze specific layers
    tm = _get_text_model(model)
    for idx in trainable_indices:
        layer = tm.layers[idx]
        if use_lora:
            for name, p in layer.named_parameters():
                if "lora_" in name:
                    p.requires_grad = True
        else:
            set_requires_grad(layer, True)


def get_trainable_layer_indices(config: TrainingConfig, phase: str, num_layers: int) -> List[int]:
    """
    Get list of trainable layer indices for a given phase.

    Args:
        config: Training configuration
        phase: "even_layers" or "odd_layers"
        num_layers: Total number of layers

    Returns:
        List of layer indices
    """
    if phase == "even_layers":
        return [i for i in range(num_layers) if i % 2 == 0]
    elif phase == "odd_layers":
        return [i for i in range(num_layers) if i % 2 == 1]
    else:
        raise ValueError(f"Unknown phase: {phase}")


def _binary_preds(logits: torch.Tensor) -> torch.Tensor:
    """Convert raw reward logits to binary predictions (threshold 0.5 after sigmoid)."""
    return (torch.sigmoid(logits.squeeze()) > 0.5).long()


def _compute_regression_metrics(rewards: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
    """Real convergence metrics for RM regression modes (competence_gap / direct_logprob).

    Replaces the old hardcoded accuracy=0.0 placeholder. reward_target_corr directly tests
    whether the RM discriminates between examples — a shrinking loss alone doesn't rule out
    the RM collapsing to predicting a near-constant value regardless of input.
    """
    rewards = rewards.detach().float().reshape(-1)
    targets = targets.detach().float().reshape(-1)
    mae = (rewards - targets).abs().mean().item()
    reward_std = rewards.std().item() if rewards.numel() >= 2 else 0.0
    target_std = targets.std().item() if targets.numel() >= 2 else 0.0
    if rewards.numel() >= 2 and reward_std > 1e-8 and target_std > 1e-8:
        corr = torch.corrcoef(torch.stack([rewards, targets]))[0, 1].item()
    else:
        corr = 0.0
    return {
        'reward_target_corr': corr,
        'reward_target_mae': mae,
        'reward_mean': rewards.mean().item(),
        'reward_std': reward_std,
        'target_mean': targets.mean().item(),
        'target_std': target_std,
        'target_min': targets.min().item(),
        'target_max': targets.max().item(),
    }


