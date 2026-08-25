"""Loading the three supported SAEs through sae-lens, behind one interface.

sae-lens is REQUIRED and there is no fallback: if it is not installed, or a checkpoint fails to
load, that is a hard error rather than a silent switch to a hand-rolled loader. This is deliberate.
The three SAEs use different input-normalization conventions --

  Goodfire    normalize_activations="none"                 (raw residual stream)
  Llama Scope normalize_activations="expected_average_only_in"  (a runtime scale, NOT folded into W_enc)
  andyrdt     normalize_activations="none", apply_b_dec_to_input=True

-- and reproducing each correctly from raw weights is exactly the error-prone step sae-lens
already gets right. So for the probe we call sae-lens's own `encode`/`decode`, which apply the
right normalization by construction, whatever mode the checkpoint uses.

For fine-tuning we still need raw trainable tensors (a custom JumpReLU forward with our STE and the
four-term loss). There the runtime normalization is recovered empirically from the loaded SAE and
folded into a single `input_scale` (it is a fixed per-SAE scalar for every mode our three use); a
genuinely per-token normalization would be detected and refused rather than silently mishandled.
"""

import logging
from dataclasses import dataclass
from typing import Optional

import torch

from .jumprelu import TrainableJumpReLUSAE, init_threshold_from_activations
from .sae_config import SAE_REGISTRY, validate_layer

logger = logging.getLogger(__name__)


# =========================================================================================
# Weight container
# =========================================================================================
@dataclass
class SAEWeights:
    W_enc: torch.Tensor                # [d_model, d_sae]
    b_enc: torch.Tensor                # [d_sae]
    W_dec: torch.Tensor                # [d_sae, d_model]
    b_dec: torch.Tensor                # [d_model]
    threshold: Optional[torch.Tensor]  # [d_sae] or None (Goodfire ships none)
    input_scale: float                 # fold the runtime normalization into one scalar (finetune)
    sub_b_dec: bool                    # subtract b_dec before encoding
    activation: str                    # published activation type ("relu"|"jumprelu"|"batchtopk")
    sae_obj: object                    # the live sae-lens SAE; probe encode/decode delegate to it
    normalize_mode: str                # cfg.normalize_activations, for diagnostics


# =========================================================================================
# Loading -- sae-lens only, no fallback
# =========================================================================================
def _require_sae_lens():
    try:
        from sae_lens import SAE
    except ImportError as e:
        raise ImportError(
            "sae-lens is required (there is no raw fallback). Install it into this env with "
            "`pip install sae-lens`."
        ) from e
    return SAE


@torch.no_grad()
def _recover_input_scale(sae, d_in: int, device: str) -> float:
    """Fold sae-lens's runtime input normalization into one scalar, for the finetune path.

    process_sae_in(x) applies the runtime normalization and then subtracts b_dec*apply_b_dec.
    Undoing the bias term isolates the normalization; if it is a fixed scalar (true for every mode
    our three SAEs use -- "none" gives 1.0, "expected_average_only_in" gives sqrt(d)/E||x||), the
    per-row ratio is constant and we return it. A genuinely per-token normalization would make the
    ratio vary, and we refuse it rather than fold a wrong constant.
    """
    mode = getattr(getattr(sae, "cfg", None), "normalize_activations", "none")
    if mode == "none":
        return 1.0
    dtype = sae.W_enc.dtype
    probe = torch.randn(16, d_in, device=device, dtype=dtype)
    pin = sae.process_sae_in(probe).float()
    apply_b_dec = bool(getattr(sae.cfg, "apply_b_dec_to_input", False))
    normalized = pin + (sae.b_dec.float() if apply_b_dec else 0.0)
    ratio = normalized.norm(dim=-1) / probe.float().norm(dim=-1).clamp(min=1e-9)
    mean = float(ratio.mean())
    cv = float(ratio.std() / max(abs(mean), 1e-9))
    if cv > 1e-3:
        raise NotImplementedError(
            f"SAE uses a per-token normalization ({mode!r}); folding it into a single input_scale "
            f"for fine-tuning is not supported (coefficient of variation {cv:.3g}). The probe is "
            f"unaffected -- it delegates to sae-lens.encode.")
    return mean


def _load(sae_key: str, layer: int, device: str) -> SAEWeights:
    SAE = _require_sae_lens()
    entry = SAE_REGISTRY[sae_key]
    release, sae_id = entry["saelens_release"], entry["saelens_sae_id"](layer)
    out = SAE.from_pretrained(release, sae_id, device=device)   # sae-lens >=6 returns the SAE alone
    sae = out[0] if isinstance(out, tuple) else out

    W_enc = sae.W_enc.detach().to(torch.float32)                # sae-lens stores [d_in, d_sae]
    b_enc = sae.b_enc.detach().to(torch.float32)
    W_dec = sae.W_dec.detach().to(torch.float32)                # [d_sae, d_in]
    b_dec = sae.b_dec.detach().to(torch.float32)
    threshold = getattr(sae, "threshold", None)
    if threshold is not None:
        threshold = threshold.detach().to(torch.float32).reshape(-1)
    cfg = getattr(sae, "cfg", None)
    norm_mode = getattr(cfg, "normalize_activations", "none")
    apply_b_dec = bool(getattr(cfg, "apply_b_dec_to_input", False)) if cfg else False

    return SAEWeights(
        W_enc=W_enc, b_enc=b_enc, W_dec=W_dec, b_dec=b_dec, threshold=threshold,
        input_scale=_recover_input_scale(sae, W_enc.shape[0], device),
        sub_b_dec=apply_b_dec, activation=entry["pretrain_activation"],
        sae_obj=sae, normalize_mode=norm_mode,
    )


# =========================================================================================
# Adapter
# =========================================================================================
class SAEAdapter:
    """One loaded SAE. encode/decode/fvu delegate to sae-lens (correct normalization for every
    mode); to_trainable hands raw tensors to a custom JumpReLU module for fine-tuning."""

    def __init__(self, sae_key: str, layer: int, weights: SAEWeights, native_model: str):
        self.sae_key = sae_key
        self.layer = layer
        self.w = weights
        self.native_model = native_model
        self.d_model, self.d_sae = weights.W_enc.shape
        self._sae = weights.sae_obj

    # -- core: delegate to sae-lens ---------------------------------------------------------
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """The SAE's published feature activations. sae-lens applies the checkpoint's own
        normalization + activation, so the probe measures each SAE exactly as released."""
        return self._sae.encode(x.to(self._sae.W_enc.dtype)).float()

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return self._sae.decode(f.to(self._sae.W_dec.dtype)).float()

    # -- raw pre-activations, for finetune threshold calibration ----------------------------
    def pre_acts(self, x: torch.Tensor) -> torch.Tensor:
        """Dense pre-activations from the raw tensors, in the same folded/normalized space the
        trainable module will use. Only consumed by to_trainable's calibration path (Goodfire,
        whose normalize mode is 'none', so input_scale == 1.0)."""
        xn = x * self.w.input_scale if self.w.input_scale != 1.0 else x
        xn = xn.to(self.w.W_enc.dtype)
        if self.w.sub_b_dec:
            xn = xn - self.w.b_dec
        return xn @ self.w.W_enc + self.w.b_enc

    # -- fine-tuning handoff ----------------------------------------------------------------
    def to_trainable(
        self,
        bandwidth: float,
        pre_act_leak_eps: float = 0.0,
        threshold_init: float = 0.05,
        calibration_pre_acts: Optional[torch.Tensor] = None,
        target_l0: int = 64,
    ) -> TrainableJumpReLUSAE:
        """Build a TrainableJumpReLUSAE from the raw tensors, with the runtime normalization folded
        into input_scale. A JumpReLU SAE needs a per-feature threshold: Llama Scope ships a scalar
        (broadcast here), andyrdt a vector, and Goodfire none -- so Goodfire's is INITIALIZED from a
        target-L0 quantile of observed pre-activations. That is parameter initialization, not a
        change to what the SAE does."""
        if self.w.threshold is not None:
            thr = self.w.threshold.clone()
        elif calibration_pre_acts is not None:
            t0 = init_threshold_from_activations(calibration_pre_acts, target_l0, self.d_sae)
            if t0 == 0.0:
                logger.warning("%s: target_l0=%d unreachable; threshold initialized to 0 -- "
                               "consider a smaller target.", self.sae_key, target_l0)
            thr = torch.full((self.d_sae,), t0, device=self.w.W_enc.device)
            logger.info("%s: initialized threshold=%.5f from a target L0 of %d",
                        self.sae_key, t0, target_l0)
        else:
            thr = torch.full((self.d_sae,), float(threshold_init), device=self.w.W_enc.device)

        return TrainableJumpReLUSAE(
            W_enc=self.w.W_enc, b_enc=self.w.b_enc, W_dec=self.w.W_dec, b_dec=self.w.b_dec,
            threshold=thr, bandwidth=bandwidth,
            input_scale=self.w.input_scale, sub_b_dec=self.w.sub_b_dec,
            pre_act_leak_eps=pre_act_leak_eps,
        )


@torch.no_grad()
def load_finetuned_sae(path: str, device: str = "cpu") -> TrainableJumpReLUSAE:
    """Load a fine-tuned SAE (sae_finetune.py's sae_finetuned.pt) for evaluation.

    Returns a TrainableJumpReLUSAE, which exposes the same encode/decode/d_sae/d_model the probe
    uses -- so it drops in wherever load_sae's SAEAdapter would. The checkpoint carries the runtime
    convention (input_scale, sub_b_dec, bandwidth), so encode/decode reproduce exactly the mapping
    the fine-tune learned. The pre-activation leak is a no-op under no_grad (a - a.detach() == 0),
    so eval is bit-identical to plain JumpReLU regardless of how it was trained.
    """
    ckpt = torch.load(path, map_location=device)
    sd = ckpt["state_dict"]
    sae = TrainableJumpReLUSAE(
        W_enc=sd["W_enc"], b_enc=sd["b_enc"], W_dec=sd["W_dec"], b_dec=sd["b_dec"],
        threshold=sd["threshold"], bandwidth=float(ckpt.get("bandwidth", 0.05)),
        input_scale=float(ckpt.get("input_scale", 1.0)), sub_b_dec=bool(ckpt.get("sub_b_dec", False)),
        pre_act_leak_eps=0.0,
    ).to(device)
    sae.eval()
    for p in sae.parameters():
        p.requires_grad_(False)
    # The SAEFinetuneConfig this checkpoint was trained under, carried along so consumers can
    # recover layer/mask_mode/feature_mask_json/pooling from the artifact itself rather than
    # restating them (two fine-tune configs in this repo share an output_dir but disagree on
    # feature_mask_json, so the file is the only reliable witness to which mask it learned).
    sae.finetune_config = dict(ckpt.get("config", {}) or {})
    logger.info("loaded fine-tuned SAE from %s (d_sae=%d, input_scale=%.4f)",
                path, sae.d_sae, sae.input_scale)
    return sae


def load_sae(sae_key: str, layer: int, backend: str = "sae_lens", device: str = "cpu") -> SAEAdapter:
    """Load one SAE via sae-lens. `backend` must be 'sae_lens' -- there is no other loader."""
    validate_layer(sae_key, layer)
    if backend != "sae_lens":
        raise ValueError(f"sae_backend must be 'sae_lens' (forced, no fallback); got {backend!r}")
    entry = SAE_REGISTRY[sae_key]
    weights = _load(sae_key, layer, device)
    d_model, d_sae = weights.W_enc.shape
    if (d_model, d_sae) != (entry["d_model"], entry["d_sae"]):
        raise ValueError(
            f"{sae_key}: loaded shape ({d_model}, {d_sae}) != registry "
            f"({entry['d_model']}, {entry['d_sae']}) -- the checkpoint layout may have changed")
    logger.info("loaded %s L%d via sae-lens (normalize=%s, input_scale=%.4f, threshold=%s)",
                sae_key, layer, weights.normalize_mode, weights.input_scale,
                "yes" if weights.threshold is not None else "init")
    return SAEAdapter(sae_key, layer, weights, entry["native_model"])
