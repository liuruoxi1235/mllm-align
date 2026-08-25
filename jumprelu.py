"""JumpReLU straight-through estimators and the trainable SAE module used by sae_finetune.py.

Follows the reference implementation from the JumpReLU paper (arXiv 2407.14435) and DeepMind's
companion Colab, with three corrections that the Colab and several third-party ports get wrong:

  1. ReLU the pre-activations BEFORE JumpReLU/Step (paper Appendix J). The forward pass is
     unchanged, but it stops negative pre-activations from entering -- and biasing -- the
     backward estimate when a threshold drifts below half the bandwidth.
  2. Step receives the PRE-activations, not the post-JumpReLU magnitudes. They are identical in
     the forward pass but not the backward one: any x <= theta maps to a magnitude of 0, so
     rect((0 - theta)/eps) == 0 and the entire lower half of the kernel window is silently lost.
  3. The threshold gradient is summed over every leading (batch/token) dimension, since
     `threshold` is [d_sae] while grad_output is [..., d_sae].

The threshold is parameterized RAW (with a clamp to >= 0 after each optimizer step), not as
exp(log_threshold). Adam moves a parameter by at most ~lr per step, so a log parameterization
moves the threshold multiplicatively and barely shifts a small init within a fine-tune's step
budget -- which is exactly our regime. (Same reasoning as SAELens issue #494.)

Scale warning: `bandwidth` and `threshold` live in the SAE's *normalized* input space. DeepMind's
eps = 1e-3 assumes activations normalized to E[||x||^2] = 1; under the ||x||_2 = sqrt(d_model)
convention that Llama Scope uses, the equivalent is ~64x larger (~0.05). A bandwidth that is too
small for the space means the kernel window never covers any pre-activation, the threshold
gradient is identically zero, and L0 never moves.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn


def rectangle(x: torch.Tensor) -> torch.Tensor:
    """rect(x) = H(x + 1/2) - H(x - 1/2): the kernel used for the STE (paper Sec. 4)."""
    return ((x > -0.5) & (x < 0.5)).to(x.dtype)


def _sum_to_threshold_shape(grad: torch.Tensor) -> torch.Tensor:
    """Reduce a [..., d_sae] gradient down to the [d_sae] shape of `threshold`."""
    if grad.dim() == 1:
        return grad
    return grad.sum(dim=tuple(range(grad.dim() - 1)))


class Step(torch.autograd.Function):
    """Heaviside H(x - theta) with a KDE straight-through gradient for `theta`.

    Used for the L0 term. x carries no gradient (the count is piecewise constant in x); the whole
    point is to give `theta` a usable gradient.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, threshold: torch.Tensor, bandwidth: float) -> torch.Tensor:
        ctx.save_for_backward(x, threshold)
        ctx.bandwidth = bandwidth
        return (x > threshold).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, threshold = ctx.saved_tensors
        bw = ctx.bandwidth
        # d/dtheta H(x - theta) := -(1/eps) * K((x - theta)/eps)      (paper Eq. 12)
        threshold_grad = _sum_to_threshold_shape(
            -(1.0 / bw) * rectangle((x - threshold) / bw) * grad_output
        )
        return torch.zeros_like(x), threshold_grad, None


class JumpReLU(torch.autograd.Function):
    """JumpReLU_theta(x) = x * H(x - theta), with a KDE straight-through gradient for `theta`."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, threshold: torch.Tensor, bandwidth: float) -> torch.Tensor:
        ctx.save_for_backward(x, threshold)
        ctx.bandwidth = bandwidth
        return x * (x > threshold).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, threshold = ctx.saved_tensors
        bw = ctx.bandwidth
        # Gradient to x is the plain gate: exactly 0 below the threshold. That dead zone is what
        # `pre_act_leak_eps` in TrainableJumpReLUSAE optionally works around.
        x_grad = (x > threshold).to(x.dtype) * grad_output
        # d/dtheta JumpReLU_theta(x) := -(theta/eps) * K((x - theta)/eps)   (paper Eq. 11)
        threshold_grad = _sum_to_threshold_shape(
            -(threshold / bw) * rectangle((x - threshold) / bw) * grad_output
        )
        return x_grad, threshold_grad, None


class TrainableJumpReLUSAE(nn.Module):
    """A JumpReLU SAE that can be fine-tuned, initialized from any of the supported checkpoints.

    The weights come from whichever SAE was loaded; how that SAE was *pretrained* (ReLU+L1, TopK,
    BatchTopK) does not constrain how we fine-tune it. What does differ per checkpoint is the
    input convention, which is captured by two fields:

        input_scale  -- multiply the raw residual stream by this before encoding (Llama Scope's
                        sqrt(d_model)/avg_norm; 1.0 for the others)
        sub_b_dec    -- subtract b_dec before encoding (andyrdt / dictionary_learning convention)

    Reconstruction is compared in the same normalized space the encoder sees, matching Llama
    Scope Sec. 3.3.3 ("the reconstruction loss is computed with the same normalization").
    """

    def __init__(
        self,
        W_enc: torch.Tensor,          # [d_model, d_sae]
        b_enc: torch.Tensor,          # [d_sae]
        W_dec: torch.Tensor,          # [d_sae, d_model]
        b_dec: torch.Tensor,          # [d_model]
        threshold: torch.Tensor,      # [d_sae]
        bandwidth: float = 0.05,
        input_scale: float = 1.0,
        sub_b_dec: bool = False,
        pre_act_leak_eps: float = 0.0,
    ):
        super().__init__()
        self.W_enc = nn.Parameter(W_enc.clone().float())
        self.b_enc = nn.Parameter(b_enc.clone().float())
        self.W_dec = nn.Parameter(W_dec.clone().float())
        self.b_dec = nn.Parameter(b_dec.clone().float())
        self.threshold = nn.Parameter(threshold.clone().float())
        self.bandwidth = float(bandwidth)
        self.input_scale = float(input_scale)
        self.sub_b_dec = bool(sub_b_dec)
        self.pre_act_leak_eps = float(pre_act_leak_eps)
        self.d_model, self.d_sae = self.W_enc.shape

    # -- forward pieces -------------------------------------------------------------------
    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """Raw residual stream -> the space the encoder was trained in."""
        return x * self.input_scale if self.input_scale != 1.0 else x

    def pre_acts(self, x: torch.Tensor, already_normalized: bool = False) -> torch.Tensor:
        """Dense pre-activations [..., d_sae]. Linear in x, hence differentiable everywhere --
        this is the tensor the pre-activation leak and the dead-feature loss both key off."""
        xn = x if already_normalized else self.normalize(x)
        if self.sub_b_dec:
            xn = xn - self.b_dec
        return xn @ self.W_enc + self.b_enc

    def encode_from_pre_acts(self, a: torch.Tensor) -> torch.Tensor:
        """Pre-activations -> sparse feature magnitudes."""
        r = torch.relu(a)                                   # correction (1): ReLU first
        f = JumpReLU.apply(r, self.threshold, self.bandwidth)
        if self.pre_act_leak_eps > 0.0:
            # Straight-through leak. `a - a.detach()` is numerically zero, so the forward pass is
            # bit-identical to plain JumpReLU and the code stays exactly as sparse; the backward
            # pass gains a small gradient on EVERY coordinate. It must ride on the PRE-ReLU
            # activation `a`: a leak on relu(a) is still blind, because ReLU and the threshold are
            # two nested gates and a feature well below zero is dead behind the first one.
            f = f + self.pre_act_leak_eps * (a - a.detach())
        return f

    def encode(self, x: torch.Tensor, already_normalized: bool = False) -> torch.Tensor:
        return self.encode_from_pre_acts(self.pre_acts(x, already_normalized))

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return f @ self.W_dec + self.b_dec

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (x_hat, x_normalized, pre_acts, feature_acts).

        x_hat and x_normalized are both in normalized space so the caller can take their
        difference directly for the reconstruction loss.
        """
        xn = self.normalize(x)
        a = self.pre_acts(xn, already_normalized=True)
        f = self.encode_from_pre_acts(a)
        return self.decode(f), xn, a, f

    # -- losses ---------------------------------------------------------------------------
    def l0(self, pre_acts: torch.Tensor) -> torch.Tensor:
        """Differentiable L0 count per row. Fed the PRE-activations -- correction (2)."""
        return Step.apply(torch.relu(pre_acts), self.threshold, self.bandwidth).sum(dim=-1)

    def l1(self, feature_acts: torch.Tensor) -> torch.Tensor:
        """Decoder-norm-weighted L1 on activations: sum_i |f_i| * ||W_dec,i||, per row.

        Unlike the L0 Step (whose gradient reaches only the threshold -- the count is piecewise
        constant in the activations), this passes gradient to W_enc, directly discouraging feature
        activation. That is the density lever L0 structurally lacks. Weighting by the decoder column
        norm makes the penalty invariant to the encoder/decoder rescaling degeneracy (otherwise the
        model shrinks f and inflates W_dec to cheat it), which matters because the decoder here is
        not constrained to unit norm. This deliberately re-introduces the L1 activation-shrinkage
        that JumpReLU was designed to avoid -- the trade for a W_enc-reaching sparsity term.
        """
        return (feature_acts.abs() * self.W_dec.norm(dim=1)).sum(dim=-1)

    def dead_pre_act_loss(self, pre_acts: torch.Tensor, dead_mask: torch.Tensor) -> torch.Tensor:
        """Anthropic's pre-activation loss, restricted to dead features.

        Pushes a dead feature's pre-activation up toward its threshold so it can revive. This is
        the JumpReLU analogue of AuxK; AuxK itself reconstructs the residual from dead latents and
        is a TopK construct that does not transfer.
        """
        if dead_mask is None or not bool(dead_mask.any()):
            return pre_acts.new_tensor(0.0)
        W_dec_norm = self.W_dec.norm(dim=1)
        per_row = ((self.threshold - pre_acts).relu() * dead_mask * W_dec_norm).sum(dim=-1)
        return per_row.mean()

    # -- maintenance ----------------------------------------------------------------------
    @torch.no_grad()
    def clamp_threshold_(self) -> None:
        """Keep the raw threshold non-negative (the projection that replaces log-parameterization)."""
        self.threshold.data.clamp_(min=0.0)

    @torch.no_grad()
    def set_decoder_norm_to_unit_norm_(self) -> None:
        eps = torch.finfo(self.W_dec.dtype).eps
        self.W_dec.data /= self.W_dec.data.norm(dim=1, keepdim=True) + eps

    @torch.no_grad()
    def remove_gradient_parallel_to_decoder_(self) -> None:
        """Project the component of the decoder gradient parallel to each decoder column away.

        Only meaningful alongside unit-norm decoders: it accounts for the interaction between Adam
        and the renormalization that would otherwise undo part of each step.
        """
        if self.W_dec.grad is None:
            return
        parallel = (self.W_dec.grad * self.W_dec.data).sum(dim=-1, keepdim=True)
        self.W_dec.grad -= parallel * self.W_dec.data


@torch.no_grad()
def init_threshold_from_activations(
    pre_acts: torch.Tensor, target_l0: int, d_sae: Optional[int] = None
) -> float:
    """Pick a scalar threshold so the average row fires ~target_l0 features.

    Used only for checkpoints that ship no threshold at all (Goodfire's ReLU SAE). This is
    parameter *initialization*, not a change of objective: JumpReLU needs a threshold parameter
    the way a new classification head needs weights.

    A single scalar (broadcast across features) is deliberate. A per-feature quantile that forces
    every feature to fire at the same rate would flatten the SAE's natural, highly skewed firing
    distribution and destroy the thing we are trying to measure. Training differentiates the
    per-feature thresholds from here.
    """
    r = torch.relu(pre_acts).flatten()
    n_rows = pre_acts.shape[:-1].numel()
    d = d_sae if d_sae is not None else pre_acts.shape[-1]
    keep = max(1, int(target_l0 * n_rows))
    positive = r[r > 0]
    if positive.numel() <= keep:
        return 0.0
    # the (keep)-th largest positive activation is the cut that leaves ~target_l0 per row
    return float(torch.topk(positive, keep, largest=True).values.min())
