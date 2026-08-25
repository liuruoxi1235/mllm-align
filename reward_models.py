"""Reward-model network architectures (CrossAttentionRM, AttnVOnlyRM, RewardModel) and their
multi-layer container LayerwiseRewardModels, plus the attention-visualization sample builder."""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import RewardModelConfig


def build_mlp(input_dim: int, hidden_dims: List[int], output_dim: int, dropout: float) -> nn.Sequential:
    """Build MLP with configurable depth."""
    layers = []
    prev_dim = input_dim
    for hidden_dim in hidden_dims:
        layers.extend([
            nn.Linear(prev_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        ])
        prev_dim = hidden_dim
    layers.append(nn.Linear(prev_dim, output_dim))
    return nn.Sequential(*layers)


class _MaskedMeanPoolMixin:
    """Shared masked mean/max pooling over the sequence dimension (dim=1).

    Consolidates what were three independent, near-identical implementations
    (CrossAttentionRM._masked_mean, AttnVOnlyRM._masked_mean, RewardModel's hand-rolled
    mean/max branches in pool_hidden_states). `_masked_mean` is a strict superset of the
    first two (exclude_bos defaults False, matching CrossAttentionRM's original no-BOS-
    exclusion behavior; AttnVOnlyRM's call sites pass exclude_bos=True explicitly, unchanged).
    """

    @staticmethod
    def _masked_mean(x: torch.Tensor, mask: torch.Tensor = None, exclude_bos: bool = False) -> torch.Tensor:
        if mask is None:
            return x.mean(dim=1)
        mask = mask.to(x.device).clone().float()
        if exclude_bos:
            mask[:, 0] = 0
        mask = mask.unsqueeze(-1)  # [batch, seq, 1]
        masked_sum = (x * mask).sum(dim=1)  # [batch, dim]
        lengths = mask.sum(dim=1).clamp(min=1e-9)  # [batch, 1]
        return masked_sum / lengths

    @staticmethod
    def _masked_max(x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        if mask is None:
            return x.max(dim=1)[0]
        mask_exp = mask.to(x.device).unsqueeze(-1).float()
        masked_hidden = x.masked_fill(mask_exp == 0, float('-inf'))
        return masked_hidden.max(dim=1)[0]


class CrossAttentionRM(_MaskedMeanPoolMixin, nn.Module):
    """
    Reward model measuring German-English alignment at a transformer layer.

    Uses cross-attention to find token correspondences, compares each German
    token against its English-attended counterpart (both in shared value space),
    then aggregates into a single reward score.

    Key design: v_proj is shared for both languages, ensuring de_attended and v_de
    live in the same comparison space.

    Variants (controlled by `variant` parameter):
      "score_stats"   - Cross-attention + score_stats (mean+max+std × heads, 24-dim) (pooling_strategy="cross_attn_score_stats")
      "attn_only"     - Cross-attention only, no bypass features (pooling_strategy="cross_attn_only")
      "q_bypass"      - Cross-attention + direct Q projection bypass; no score_stats (pooling_strategy="cross_attn_q_bypass")
      "raw_residual"  - Cross-attention + raw hidden-state residual track; attn_dim forced = hidden_dim (pooling_strategy="cross_attn_raw_residual")
    """

    def __init__(self, hidden_dim: int, config: RewardModelConfig, variant: str = "score_stats"):
        super().__init__()
        assert variant in ("score_stats", "attn_only", "q_bypass", "raw_residual", "qk_direct", "qk_norm"), \
            f"Unknown variant: {variant!r}. Valid: 'score_stats', 'attn_only', 'q_bypass', 'raw_residual', 'qk_direct', 'qk_norm'"
        self.variant = variant
        self.hidden_dim = hidden_dim
        self.config = config
        self.attn_dim = config.attn_dim
        self.comparison_dim = config.comparison_dim

        # raw_residual forces attn_dim = hidden_dim so that raw EN hidden states can be directly
        # compared with raw DE hidden states using the same attention weights.
        # This override must happen before projections are created.
        if variant == "raw_residual":
            self.attn_dim = hidden_dim

        # Validate
        assert self.attn_dim % config.num_attention_heads == 0, \
            f"attn_dim ({self.attn_dim}) must be divisible by num_heads ({config.num_attention_heads})"

        # === Step 1: Projections ===
        self.q_proj = nn.Linear(hidden_dim, self.attn_dim)  # German → query
        self.k_proj = nn.Linear(hidden_dim, self.attn_dim)  # English → key
        self.v_proj = nn.Linear(hidden_dim, self.attn_dim)  # SHARED for both languages!

        # === Step 2: Manual cross-attention (no internal re-projection) ===
        self.num_heads = config.num_attention_heads
        self.head_dim = self.attn_dim // config.num_attention_heads
        self.attention_dropout = config.attention_dropout
        # Soft-clamped temperature via tanh reparameterization:
        #   log_temp = center + half_range * tanh(raw)
        #   Range: log_temp ∈ (-2, 4) → temperature/√d ∈ (0.012, 4.8)
        # Gradients flow smoothly at all values (no hard clamp).
        self._temp_raw = nn.Parameter(torch.zeros(1))
        # qk_norm: Q/K are unit vectors, so raw dot products are cosines in [-1, 1].
        # With center=2.5, initial temperature = exp(2.5)/√128 ≈ 1.08 — too flat.
        # Use 3.8 so initial effective logits ≈ 4, giving healthy softmax gradients.
        self._temp_center = 3.8 if variant == "qk_norm" else 2.5
        self._temp_half_range = 3.0   # half-width: center ± 3 → [-2, 4]

        # === Step 3: Token-level comparator ===
        # Bypass mechanisms for Q/K gradient flow (avoid O(1/N) suppression through normalization):
        #
        #   "score_stats":    score_stats (mean+max+std × num_heads = 24-dim). Q gets O(1) gradient
        #                     via d(score_mean)/dq = mean_K. K gets O(1/N) via d(score_mean)/dk = q/N.
        #
        #   "attn_only":      No bypass. Both Q and K are O(1/N) through de_attended.
        #
        #   "q_bypass":       Direct Q projection to comparator (fully linear, O(1) gradient to q_proj).
        #                     No score_stats — q_bypass is the full bypass mechanism.
        #
        #   "raw_residual":   Adds a parallel comparison track using raw hidden states (before v_proj).
        #                     de_attended_raw (same attention weights applied to raw EN hidden states)
        #                     vs de_raw (raw DE hidden states). Bypasses v_proj cold-start problem.
        #                     Requires attn_dim == hidden_dim; forced here regardless of config.
        #
        #   "qk_direct":      Same architecture as "attn_only". Additionally stores pre-softmax
        #                     attn_scores and computes a per-sequence QK alignment score used by
        #                     an auxiliary pre-softmax contrastive loss in train_reward_models().
        #                     Gives O(1) gradients to both Q and K without going through softmax.
        #                     Controlled by config.score_contrastive_coeff (0 = disabled).
        self.use_score_stats  = (variant == "score_stats")
        self.use_q_bypass     = (variant == "q_bypass")
        self.use_raw_residual = (variant == "raw_residual")
        self.use_qk_norm      = (variant == "qk_norm")
        self.comparator_mode  = config.comparator_mode

        self.score_stats_dim  = self.num_heads * 3 if self.use_score_stats  else 0
        self.q_bypass_dim     = config.q_bypass_dim if self.use_q_bypass    else 0
        self.raw_residual_dim = self.attn_dim * 4   if self.use_raw_residual else 0

        if self.use_q_bypass:
            self.q_bypass_proj = nn.Linear(self.attn_dim, self.q_bypass_dim)

        if self.use_qk_norm:
            self.q_norm = nn.RMSNorm(self.head_dim)
            self.k_norm = nn.RMSNorm(self.head_dim)

        # Pre-layer norm on raw LLM hidden states (post-residual, un-normalized).
        # Stabilizes input magnitudes before Q/K/V projection; mirrors Llama's own pre-norm.
        self.use_input_norm = config.use_input_norm
        self.input_norm = nn.RMSNorm(hidden_dim) if self.use_input_norm else nn.Identity()

        # "de_attended" mode feeds only de_attended (attn_dim); both "full" and "residual" feed 4 vectors
        base_dim = self.attn_dim if self.comparator_mode == "de_attended" else self.attn_dim * 4
        comparator_input_dim = base_dim + self.score_stats_dim + self.q_bypass_dim + self.raw_residual_dim
        self.token_comparator = build_mlp(
            input_dim=comparator_input_dim,
            hidden_dims=config.comparator_hidden_dims,
            output_dim=self.comparison_dim,
            dropout=config.dropout
        )

        # === Step 5: Alignment head ===
        self.alignment_head = build_mlp(
            input_dim=self.comparison_dim,
            hidden_dims=config.alignment_hidden_dims,
            output_dim=1,
            dropout=config.dropout
        )

        # Store attention for visualization
        self.last_attention_weights = None
        self.last_effective_log_temp = None

        # Initialize projections
        self._init_projections()

    def _manual_cross_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        key_padding_mask: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Manual multi-head scaled dot-product cross-attention.

        No internal re-projection — uses pre-projected Q, K, V directly.

        Args:
            q: [batch, seq_de, attn_dim] pre-projected queries
            k: [batch, seq_en, attn_dim] pre-projected keys
            v: [batch, seq_en, attn_dim] pre-projected values
            key_padding_mask: [batch, seq_en] True = position to ignore

        Returns:
            output: [batch, seq_de, attn_dim]
            attn_weights: [batch, num_heads, seq_de, seq_en]
            score_stats: [batch, seq_de, score_stats_dim] or None (when score_stats_dim==0)
            q_flat: [batch, seq_de, attn_dim] reshaped queries, for q_bypass variant; else None
        """
        batch_size, seq_de, _ = q.shape
        seq_en = k.shape[1]

        # Reshape: [batch, seq, attn_dim] -> [batch, num_heads, seq, head_dim]
        q = q.view(batch_size, seq_de, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_en, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_en, self.num_heads, self.head_dim).transpose(1, 2)

        # Per-head RMSNorm on Q and K: bounds cosine logits to [-1, 1], preventing saturation
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # For q_bypass: capture q before it gets consumed by the attention computation
        q_flat = q.transpose(1, 2).contiguous().view(batch_size, seq_de, self.attn_dim) \
            if self.use_q_bypass else None

        # Scaled dot-product with soft-clamped learnable temperature
        log_temp = self._temp_center + self._temp_half_range * torch.tanh(self._temp_raw)
        self.last_effective_log_temp = log_temp.detach()
        temperature = torch.exp(log_temp) / (self.head_dim ** 0.5)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * temperature

        # Store pre-softmax scores (non-detached) for qk_direct auxiliary contrastive loss.
        # Used in forward() to compute _last_qk_alignment_score. Only the qk_direct variant
        # ever reads this — gate the write too, since a non-detached [batch,heads,seq,seq]
        # tensor (~2GB at batch=16,seq=2048) kept as a persistent module attribute holds its
        # autograd backward buffers alive past loss.backward() for every OTHER variant as well.
        if self.variant == "qk_direct":
            self._last_attn_scores = attn_scores  # [batch, heads, seq_de, seq_en]

        # === Score statistics: Q/K gradient bypass (score_stats variant only) ===
        # The normalization step (gates/sum) has O(1/N) gradient suppression for Q/K.
        # score_stats (mean+max+std per head = 24-dim) provides a more direct gradient path.
        score_mask = None
        if key_padding_mask is not None:
            score_mask = key_padding_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, seq_en]

        if self.use_score_stats:
            if score_mask is not None:
                scores_for_stats = attn_scores.masked_fill(score_mask, 0.0)
                valid_count = (~score_mask).float().sum(dim=-1, keepdim=True).clamp(min=1)
            else:
                scores_for_stats = attn_scores
                valid_count = torch.full((1,), float(seq_en), device=attn_scores.device)

            # Full stats: mean + max + std per head
            score_mean = scores_for_stats.sum(dim=-1, keepdim=True) / valid_count
            if score_mask is not None:
                score_max = attn_scores.masked_fill(score_mask, float('-inf')).max(dim=-1, keepdim=True).values
            else:
                score_max = attn_scores.max(dim=-1, keepdim=True).values
            score_std = ((scores_for_stats - score_mean).pow(2).sum(dim=-1, keepdim=True) / valid_count).sqrt()

            # [batch, heads, seq_de, 3] → [batch, seq_de, heads*3]
            score_stats = torch.cat([score_mean, score_max, score_std], dim=-1)
            score_stats = score_stats.transpose(1, 2).contiguous().view(batch_size, seq_de, self.num_heads * 3)
        else:
            score_stats = None

        # === Attention routing ===
        if self.config.use_softmax:
            # Standard softmax: positions compete for attention weight
            if score_mask is not None:
                attn_scores_masked = attn_scores.masked_fill(score_mask, float('-inf'))
            else:
                attn_scores_masked = attn_scores
            attn_weights = F.softmax(attn_scores_masked, dim=-1)
            # Guard against all-padding rows (softmax(-inf,...,-inf) = nan)
            attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
            # No gate stats for softmax path
            attn_weights_for_matmul = attn_weights
            if self.training and self.attention_dropout > 0:
                attn_weights_for_matmul = F.dropout(attn_weights, p=self.attention_dropout, training=True)
            attn_output = torch.matmul(attn_weights_for_matmul, v)
        else:
            # === Sigmoid attention with normalization ===
            # Mask padding positions (sigmoid(-1e9) ≈ 0, but we also zero out explicitly)
            if score_mask is not None:
                attn_scores = attn_scores.masked_fill(score_mask, -1e9)

            # Sigmoid gating: each position independently scored.
            attn_gates = torch.sigmoid(attn_scores)

            # Zero out padding explicitly (sigmoid(-1e9) is ~0 but not exact)
            if score_mask is not None:
                attn_gates = attn_gates.masked_fill(score_mask, 0.0)

            # Store gate stats for diagnostics (before normalization)
            self.last_gate_mean = attn_gates.mean().detach()
            self.last_gate_std = attn_gates.std().detach()
            self.last_gate_sparsity = (attn_gates < 0.1).float().mean().detach()

            # Normalize to weighted average (preserves downstream semantics)
            gate_sums = attn_gates.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            attn_weights = attn_gates / gate_sums

            # Apply dropout for the matmul but return clean weights for visualization
            attn_weights_for_matmul = attn_weights
            if self.training and self.attention_dropout > 0:
                attn_weights_for_matmul = F.dropout(attn_weights, p=self.attention_dropout, training=True)

            attn_output = torch.matmul(attn_weights_for_matmul, v)

        # [batch, num_heads, seq_de, head_dim] -> [batch, seq_de, attn_dim]
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_de, self.attn_dim)

        return attn_output, attn_weights, score_stats, q_flat

    def _init_projections(self):
        """Initialize projections with gradient-flow-aware strategies.

        - q_proj, k_proj: Xavier uniform (standard attention init).
        - v_proj: Near-identity (scale=1.0) so de_attended and v_de are
          directly comparable in the same space from step 0.
        """
        with torch.no_grad():
            # Q, K: Xavier uniform
            nn.init.xavier_uniform_(self.q_proj.weight)
            nn.init.zeros_(self.q_proj.bias)
            nn.init.xavier_uniform_(self.k_proj.weight)
            nn.init.zeros_(self.k_proj.bias)

            # V: near-identity, scale=1.0
            min_dim = min(self.hidden_dim, self.attn_dim)
            self.v_proj.weight.zero_()
            self.v_proj.bias.zero_()
            self.v_proj.weight[:min_dim, :min_dim] = torch.eye(min_dim)
            self.v_proj.weight.add_(torch.randn_like(self.v_proj.weight) * 0.01)

            # Q bypass: Xavier uniform (standard init — this projection learns independently)
            if self.use_q_bypass:
                nn.init.xavier_uniform_(self.q_bypass_proj.weight)
                nn.init.zeros_(self.q_bypass_proj.bias)

    def forward(
        self,
        de_hidden: torch.Tensor,
        en_hidden: torch.Tensor,
        de_mask: torch.Tensor = None,
        en_mask: torch.Tensor = None,
        collect_diagnostics: bool = False,
    ) -> torch.Tensor:
        """
        Compute alignment reward.

        Args:
            de_hidden: [batch, seq_de, hidden_dim] German hidden states
            en_hidden: [batch, seq_en, hidden_dim] English hidden states
            de_mask:   [batch, seq_de] optional, 1=valid 0=padding
            en_mask:   [batch, seq_en] optional, 1=valid 0=padding
            collect_diagnostics: if True, populate last_attention_weights/last_diff_norm/
                last_token_comparison for downstream logging/visualization (collect_attention_
                samples, the RM debug-sample block). Costs ~600MB extra per call — only pass
                True on the (rare) batches that actually need it.

        Returns:
            reward: [batch, 1] alignment score
        """
        # Validate input shapes
        if de_hidden.dim() != 3:
            raise ValueError(f"de_hidden must be 3D [batch, seq, dim], got shape {de_hidden.shape}")
        if en_hidden.dim() != 3:
            raise ValueError(f"en_hidden must be 3D [batch, seq, dim], got shape {en_hidden.shape}")

        # RM parameters are always fp32 (this module is never dtype-cast — see setup.py's
        # _setup_reward_models_and_optimizers), but the incoming hidden states come straight
        # from the (possibly bf16, when use_bf16_base_model=True) frozen base model — cast
        # here rather than relying on every upstream extractor to already produce fp32.
        de_hidden = de_hidden.float()
        en_hidden = en_hidden.float()

        # Masks may arrive on a different device than the hidden states (e.g. under
        # multi-GPU device_map, where hidden states are normalized to compute_device but
        # masks are prepared alongside input_ids on input_device) — normalize defensively.
        if de_mask is not None:
            de_mask = de_mask.to(de_hidden.device)
        if en_mask is not None:
            en_mask = en_mask.to(en_hidden.device)

        # === Step 1: Project ===
        de_hidden = self.input_norm(de_hidden)
        en_hidden = self.input_norm(en_hidden)
        q = self.q_proj(de_hidden)          # [batch, seq_de, attn_dim]
        k = self.k_proj(en_hidden)          # [batch, seq_en, attn_dim]
        v_en = self.v_proj(en_hidden)       # [batch, seq_en, attn_dim]
        v_de = self.v_proj(de_hidden)       # [batch, seq_de, attn_dim] - SAME v_proj!

        # === Step 2: Cross-attention ===
        # Mask both padding and BOS (position 0) from EN keys.
        # BOS is an attention sink artifact in decoder-only LLMs, not content.
        if en_mask is not None:
            en_key_padding_mask = (en_mask == 0)  # True = ignore padding
            en_key_padding_mask[:, 0] = True      # Also mask BOS
        else:
            en_key_padding_mask = torch.zeros(
                en_hidden.size(0), en_hidden.size(1),
                dtype=torch.bool, device=en_hidden.device
            )
            en_key_padding_mask[:, 0] = True

        de_attended, attn_weights, score_stats, q_flat = self._manual_cross_attention(
            q=q, k=k, v=v_en,
            key_padding_mask=en_key_padding_mask
        )
        # de_attended: [batch, seq_de, attn_dim]
        # attn_weights: [batch, num_heads, seq_de, seq_en]
        # score_stats: [batch, seq_de, score_stats_dim] or None
        # q_flat: [batch, seq_de, attn_dim] or None

        # Store for visualization (average over heads) — only when actually needed downstream
        if collect_diagnostics:
            self.last_attention_weights = attn_weights.mean(dim=1).detach()  # [batch, seq_de, seq_en]

        # === qk_direct: per-sequence QK alignment score for auxiliary contrastive loss ===
        # For each DE content token, find its best-matching EN token (max pre-softmax score),
        # then average over heads and DE content tokens → scalar per batch item.
        # Gradient path: score → Q (O(1) via argmax K) and K (O(1) at argmax position).
        if self.variant == "qk_direct":
            scores = self._last_attn_scores  # [batch, heads, seq_de, seq_en]
            # Build EN padding+BOS mask
            if en_mask is not None:
                en_pm = (en_mask == 0).clone()
            else:
                en_pm = torch.zeros(en_hidden.size(0), en_hidden.size(1),
                                    dtype=torch.bool, device=scores.device)
            en_pm[:, 0] = True  # also mask BOS (attention sink, not content)
            score_inf_mask = en_pm.unsqueeze(1).unsqueeze(2)  # [batch, 1, 1, seq_en]
            masked = scores.masked_fill(score_inf_mask, float('-inf'))
            # Per-DE-token best EN match; clamp to avoid -inf propagating in masked mean
            per_de_best = masked.max(dim=-1).values.clamp(min=-100.0)  # [batch, heads, seq_de]
            # DE content mask: exclude padding and BOS
            if de_mask is not None:
                de_cm = de_mask.clone().float()
            else:
                de_cm = torch.ones(de_hidden.size(0), de_hidden.size(1), device=scores.device)
            de_cm[:, 0] = 0.0  # exclude BOS
            de_cm = de_cm.unsqueeze(1)  # [batch, 1, seq_de]
            numer = (per_de_best * de_cm).sum(dim=-1)         # [batch, heads]
            denom = de_cm.sum(dim=-1).clamp(min=1)            # [batch, 1]
            self._last_qk_alignment_score = (numer / denom).mean(dim=-1)  # [batch]

        # === Step 3: Token-level comparison ===
        diff = de_attended - v_de           # [batch, seq_de, attn_dim]
        product = de_attended * v_de        # [batch, seq_de, attn_dim]

        if self.comparator_mode == "residual":
            # Subtract sentence-level mean(V_en) from de_attended so that flat/uniform
            # attention (de_attended ≈ mean(V_en)) gives near-zero residual, eliminating
            # the V-shortcut while keeping v_de for ZH-specific signal.
            if en_mask is not None:
                en_cm = en_mask.float().clone()
            else:
                en_cm = torch.ones(en_hidden.size(0), en_hidden.size(1), device=v_en.device)
            en_cm[:, 0] = 0.0  # exclude BOS (same as cross-attention mask)
            en_cm = en_cm.unsqueeze(-1)  # [batch, seq_en, 1]
            mean_v_en = (v_en * en_cm).sum(dim=1, keepdim=True) / en_cm.sum(dim=1, keepdim=True).clamp(min=1)
            de_att_res = de_attended - mean_v_en   # [batch, seq_de, attn_dim]
            base_features = [de_att_res, v_de, de_att_res - v_de, de_att_res * v_de]
        elif self.comparator_mode == "de_attended":
            base_features = [de_attended]
        else:  # "full" (default)
            base_features = [de_attended, v_de, diff, product]

        if self.use_raw_residual:
            # Apply the same attention weights to raw EN hidden states (no v_proj).
            # Since attn_dim == hidden_dim, de_raw (raw DE hidden states) is directly
            # comparable to de_attended_raw in the same representation space.
            batch, seq_de_dim, _ = de_hidden.shape
            _, seq_en_dim, _ = en_hidden.shape
            en_hidden_heads = en_hidden.view(batch, seq_en_dim, self.num_heads, self.head_dim).transpose(1, 2)
            # attn_weights: [batch, num_heads, seq_de, seq_en] → de_attended_raw: [batch, seq_de, attn_dim]
            de_attended_raw = torch.matmul(attn_weights, en_hidden_heads)
            de_attended_raw = de_attended_raw.transpose(1, 2).contiguous().view(batch, seq_de_dim, self.attn_dim)
            de_raw = de_hidden   # [batch, seq_de, hidden_dim == attn_dim]
            diff_raw    = de_attended_raw - de_raw
            product_raw = de_attended_raw * de_raw
            token_features = torch.cat(base_features + [de_attended_raw, de_raw, diff_raw, product_raw], dim=-1)
        elif self.use_q_bypass:
            # Direct per-token Q projection — fully linear, O(1) gradient to q_proj
            q_bypass = self.q_bypass_proj(q_flat)   # [batch, seq_de, q_bypass_dim]
            token_features = torch.cat(base_features + [q_bypass], dim=-1)
        elif self.use_score_stats:
            token_features = torch.cat(base_features + [score_stats], dim=-1)
        else:
            token_features = torch.cat(base_features, dim=-1)

        token_comparison = self.token_comparator(token_features)
        # token_comparison: [batch, seq_de, comparison_dim]

        # === Step 4: Pool over sequence (exclude BOS) ===
        # BOS position comparison is noise (DE attention sink vs EN content mean).
        # Only pool over content tokens.
        if de_mask is not None:
            de_content_mask = de_mask.clone()
            de_content_mask[:, 0] = 0
        else:
            de_content_mask = torch.ones(
                de_hidden.size(0), de_hidden.size(1),
                device=de_hidden.device
            )
            de_content_mask[:, 0] = 0
        pooled_comparison = self._masked_mean(token_comparison, de_content_mask)
        # pooled_comparison: [batch, comparison_dim]

        # === Step 5: Predict reward ===
        reward = self.alignment_head(pooled_comparison)
        # reward: [batch, 1]

        # Store intermediate values for diagnostics (detached; only when needed downstream —
        # see collect_diagnostics docstring above)
        if collect_diagnostics:
            self.last_diff_norm = diff.detach().norm(dim=-1)      # [batch, seq_de] per-token L2 distance
            self.last_token_comparison = token_comparison.detach() # [batch, seq_de, comparison_dim]

        return reward

    def get_attention_weights(self) -> torch.Tensor:
        """Return last attention weights for visualization."""
        return self.last_attention_weights


class AttnVOnlyRM(_MaskedMeanPoolMixin, nn.Module):
    """
    Reward model comparing each German token against mean-pooled English.

    Explicit implementation of what uniform cross-attention computes:
    when attention weights are uniform, de_attended = mean(v_en) for all tokens.

    Architecture:
    1. Project both languages to shared space via v_proj (near-identity init)
    2. Mean-pool English tokens (BOS excluded) -> single sentence vector
    3. Broadcast English vector to each German token position
    4. Per-token features: [v_de, en_pooled, diff, product] -> token_comparator MLP
    5. Mean-pool token scores (BOS excluded) -> alignment_head -> scalar reward

    Config fields used from RewardModelConfig:
        attn_dim                            -> projection dimension for shared v_proj
        comparator_hidden_dims, comparison_dim -> token comparator MLP
        alignment_hidden_dims               -> alignment head MLP
        dropout
    """

    def __init__(self, hidden_dim: int, config: RewardModelConfig):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.proj_dim = config.attn_dim  # reuse attn_dim as projection dim

        # Shared projection: both German and English -> same space
        self.v_proj = nn.Linear(hidden_dim, self.proj_dim)

        # Token comparator: [v_de, en_pooled, diff, product] = 4 x proj_dim
        self.token_comparator = build_mlp(
            input_dim=self.proj_dim * 4,
            hidden_dims=config.comparator_hidden_dims,
            output_dim=config.comparison_dim,
            dropout=config.dropout,
        )

        # Alignment head: pooled comparison -> scalar
        self.alignment_head = build_mlp(
            input_dim=config.comparison_dim,
            hidden_dims=config.alignment_hidden_dims,
            output_dim=1,
            dropout=config.dropout,
        )

        self._init_projection()

    def _init_projection(self):
        """Near-identity init so v_de and en_pooled are directly comparable at step 0."""
        with torch.no_grad():
            min_dim = min(self.hidden_dim, self.proj_dim)
            self.v_proj.weight.zero_()
            self.v_proj.bias.zero_()
            self.v_proj.weight[:min_dim, :min_dim] = torch.eye(min_dim)
            self.v_proj.weight.add_(torch.randn_like(self.v_proj.weight) * 0.01)

    def forward(
        self,
        de_hidden: torch.Tensor,
        en_hidden: torch.Tensor,
        de_mask: torch.Tensor = None,
        en_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            de_hidden: [batch, seq_de, hidden_dim]
            en_hidden: [batch, seq_en, hidden_dim]
            de_mask:   [batch, seq_de] 1=valid, 0=padding
            en_mask:   [batch, seq_en] 1=valid, 0=padding
        Returns:
            reward: [batch, 1]
        """
        # RM parameters are always fp32; cast in case the upstream extractor is bf16
        # (use_bf16_base_model=True) — see CrossAttentionRM.forward for the same fix.
        de_hidden = de_hidden.float()
        en_hidden = en_hidden.float()

        # Step 1: Project both to shared space
        v_de = self.v_proj(de_hidden)   # [batch, seq_de, proj_dim]
        v_en = self.v_proj(en_hidden)   # [batch, seq_en, proj_dim]

        # Step 2: Mean-pool English (exclude BOS -- attention sink)
        en_pooled = self._masked_mean(v_en, en_mask, exclude_bos=True)
        # en_pooled: [batch, proj_dim]

        # Step 3: Broadcast English to each German token position
        seq_de = de_hidden.size(1)
        en_broadcast = en_pooled.unsqueeze(1).expand(-1, seq_de, -1)
        # en_broadcast: [batch, seq_de, proj_dim]

        # Step 4: Per-token comparison features
        diff    = v_de - en_broadcast        # signed distance
        product = v_de * en_broadcast        # interaction
        token_features = torch.cat([v_de, en_broadcast, diff, product], dim=-1)
        # token_features: [batch, seq_de, proj_dim * 4]

        # Step 5: Token comparator MLP
        token_scores = self.token_comparator(token_features)
        # token_scores: [batch, seq_de, comparison_dim]

        # Step 6: Aggregate over German tokens (exclude BOS)
        pooled = self._masked_mean(token_scores, de_mask, exclude_bos=True)
        # pooled: [batch, comparison_dim]

        # Step 7: Final reward
        return self.alignment_head(pooled)  # [batch, 1]


class RewardModel(_MaskedMeanPoolMixin, nn.Module):
    """
    Reward model that compares German and English hidden states.

    Architecture:
    1. Pool both hidden states separately (mean/max over sequence length)
    2. Concatenate pooled representations
    3. MLP: concat → intermediate → scalar reward
    """

    def __init__(self, hidden_dim: int, config: RewardModelConfig):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.config = config

        # MLP layers
        self.mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, config.intermediate_dim),
            nn.LayerNorm(config.intermediate_dim),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.intermediate_dim, config.intermediate_dim // 2),
            nn.LayerNorm(config.intermediate_dim // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.intermediate_dim // 2, 1)
        )

    def pool_hidden_states(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Pool hidden states over sequence length with optional mask.

        Args:
            hidden_states: [batch, seq_len, hidden_dim]
            attention_mask: [batch, seq_len] optional, 1=valid 0=padding

        Returns:
            pooled: [batch, hidden_dim]
        """
        if self.config.pooling_strategy == "mean":
            return self._masked_mean(hidden_states, attention_mask)
        elif self.config.pooling_strategy == "max":
            return self._masked_max(hidden_states, attention_mask)
        else:
            raise ValueError(f"Unknown pooling strategy: {self.config.pooling_strategy}")

    def forward(
        self,
        de_hidden: torch.Tensor,
        en_hidden: torch.Tensor,
        de_mask: torch.Tensor = None,
        en_mask: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Compute reward for a pair of hidden states.

        Args:
            de_hidden: [batch, seq_len_de, hidden_dim]
            en_hidden: [batch, seq_len_en, hidden_dim]
            de_mask: [batch, seq_len_de] optional, 1=valid 0=padding
            en_mask: [batch, seq_len_en] optional, 1=valid 0=padding

        Returns:
            reward: [batch, 1] - higher means more aligned
        """
        # RM parameters are always fp32; cast in case the upstream extractor is bf16
        # (use_bf16_base_model=True) — see CrossAttentionRM.forward for the same fix.
        de_hidden = de_hidden.float()
        en_hidden = en_hidden.float()

        # Pool both sequences (now with optional masks)
        de_pooled = self.pool_hidden_states(de_hidden, de_mask)  # [batch, hidden_dim]
        en_pooled = self.pool_hidden_states(en_hidden, en_mask)  # [batch, hidden_dim]

        # Concatenate
        combined = torch.cat([de_pooled, en_pooled], dim=1)  # [batch, 2*hidden_dim]

        # MLP to scalar
        reward = self.mlp(combined)  # [batch, 1]

        return reward


class LayerwiseRewardModels(nn.Module):
    """Container for per-layer reward models."""

    def __init__(self, num_layers: int, hidden_dim: int, config: RewardModelConfig, layer_indices: List[int] = None):
        """
        Args:
            num_layers: Total number of layers in the transformer (for reference)
            hidden_dim: Hidden dimension of the transformer
            config: RewardModelConfig
            layer_indices: If provided, only create RMs for these specific layers.
                          If None, create RMs for all layers (0 to num_layers-1).
        """
        super().__init__()
        self.num_layers = num_layers
        self.config = config

        # Determine which layers to create RMs for
        if layer_indices is None:
            self.layer_indices = list(range(num_layers))
        else:
            self.layer_indices = sorted(layer_indices)

        # Create mapping from layer_idx to RM index
        self.layer_to_rm_idx = {layer_idx: i for i, layer_idx in enumerate(self.layer_indices)}

        # Map pooling_strategy to CrossAttentionRM variant (or legacy classes)
        _CROSS_ATTN_VARIANTS = {
            "cross_attn_score_stats":    "score_stats",
            "cross_attn_only":           "attn_only",
            "cross_attn_q_bypass":       "q_bypass",
            "cross_attn_raw_residual":   "raw_residual",
            "cross_attn_qk_direct":      "qk_direct",
            "cross_attn_qk_norm":        "qk_norm",
        }

        # Create RMs based on pooling strategy
        if config.pooling_strategy in _CROSS_ATTN_VARIANTS:
            variant = _CROSS_ATTN_VARIANTS[config.pooling_strategy]
            self.reward_models = nn.ModuleList([
                CrossAttentionRM(hidden_dim, config, variant=variant) for _ in self.layer_indices
            ])
        elif config.pooling_strategy == "attn_v_only":
            self.reward_models = nn.ModuleList([
                AttnVOnlyRM(hidden_dim, config) for _ in self.layer_indices
            ])
        elif config.pooling_strategy in ("mean", "max"):
            self.reward_models = nn.ModuleList([
                RewardModel(hidden_dim, config) for _ in self.layer_indices
            ])
        else:
            raise ValueError(
                f"Unknown pooling_strategy: {config.pooling_strategy!r}. "
                f"Valid options: 'cross_attn_score_stats', 'cross_attn_only', 'cross_attn_q_bypass', "
                f"'cross_attn_raw_residual', 'cross_attn_qk_direct', 'cross_attn_qk_norm', "
                f"'attn_v_only', 'mean', 'max'"
            )

    def forward(
        self,
        de_hiddens: Dict[int, torch.Tensor],
        en_hiddens: Dict[int, torch.Tensor],
        de_masks: Dict[int, torch.Tensor] = None,
        en_masks: Dict[int, torch.Tensor] = None,
        collect_diagnostics: bool = False,
    ) -> Dict[int, torch.Tensor]:
        """
        Compute rewards for managed layers.

        Args:
            de_hiddens: Dict mapping layer_idx to [batch, seq_len, hidden_dim]
            en_hiddens: Dict mapping layer_idx to [batch, seq_len, hidden_dim]
            de_masks: Dict mapping layer_idx to [batch, seq_len] (optional)
            en_masks: Dict mapping layer_idx to [batch, seq_len] (optional)
            collect_diagnostics: forwarded to CrossAttentionRM instances only (see its
                forward() docstring) — ignored by other RM classes, which don't collect
                these diagnostics at all.

        Returns:
            Dict mapping layer_idx to [batch, 1] rewards
        """
        rewards = {}
        for layer_idx in self.layer_indices:
            if layer_idx in de_hiddens and layer_idx in en_hiddens:
                rm_idx = self.layer_to_rm_idx[layer_idx]
                rm = self.reward_models[rm_idx]

                # Get masks for this layer (if provided)
                de_mask = de_masks.get(layer_idx) if de_masks else None
                en_mask = en_masks.get(layer_idx) if en_masks else None

                if isinstance(rm, CrossAttentionRM):
                    reward = rm(de_hiddens[layer_idx], en_hiddens[layer_idx], de_mask, en_mask,
                                collect_diagnostics=collect_diagnostics)
                else:
                    reward = rm(de_hiddens[layer_idx], en_hiddens[layer_idx], de_mask, en_mask)
                rewards[layer_idx] = reward
        return rewards

    def get_rm(self, layer_idx: int) -> nn.Module:
        """Get reward model for specific layer."""
        if layer_idx not in self.layer_to_rm_idx:
            raise ValueError(f"No reward model for layer {layer_idx}. Available layers: {self.layer_indices}")
        rm_idx = self.layer_to_rm_idx[layer_idx]
        return self.reward_models[rm_idx]

    def get_layer_indices(self) -> List[int]:
        """Get list of layer indices that have reward models."""
        return self.layer_indices

    def uses_cross_attention(self) -> bool:
        """Check if using cross-attention RMs (for visualization)."""
        return self.config.pooling_strategy in (
            "cross_attn_score_stats", "cross_attn_only", "cross_attn_q_bypass", "cross_attn_raw_residual",
            "cross_attn_qk_direct", "cross_attn_qk_norm",
        )


def collect_attention_samples(
    tokenizer,
    de_input_ids: torch.Tensor,
    en_input_ids: torch.Tensor,
    de_mask: torch.Tensor,
    en_mask: torch.Tensor,
    reward_models: LayerwiseRewardModels,
    viz_layers: List[int],
    num_samples: int,
    labels: torch.Tensor = None
) -> List[Dict]:
    """
    Collect attention visualization samples from cross-attention RMs.

    Args:
        tokenizer: Tokenizer for decoding
        de_input_ids: [batch, seq_de] German input IDs
        en_input_ids: [batch, seq_en] English input IDs
        de_mask: [batch, seq_de] German attention mask
        en_mask: [batch, seq_en] English attention mask
        reward_models: LayerwiseRewardModels with cross-attention RMs
        viz_layers: List of layer indices to visualize
        num_samples: Number of samples to collect
        labels: [batch] Optional labels (for Phase A parallel/non-parallel)

    Returns:
        List of sample dicts for visualization
    """
    samples = []
    batch_size = de_input_ids.size(0)
    num_samples = min(num_samples, batch_size)

    for i in range(num_samples):
        # Get valid token lengths
        de_len = int(de_mask[i].sum().item())
        en_len = int(en_mask[i].sum().item())

        # Decode tokens (only valid positions)
        de_tokens = [tokenizer.decode([tid], skip_special_tokens=False)
                     for tid in de_input_ids[i, :de_len].tolist()]
        en_tokens = [tokenizer.decode([tid], skip_special_tokens=False)
                     for tid in en_input_ids[i, :en_len].tolist()]

        # Collect attention weights and rewards for each layer
        attention_weights = {}
        rewards = {}

        for layer_idx in viz_layers:
            rm = reward_models.get_rm(layer_idx)
            if hasattr(rm, 'get_attention_weights') and rm.last_attention_weights is not None:
                # Get attention weights [batch, seq_de, seq_en]
                attn = rm.last_attention_weights[i, :de_len, :en_len]
                attention_weights[layer_idx] = attn.cpu().numpy()

            # Get reward (already computed in forward pass)
            # Note: This assumes rewards were already computed
            # We'll need the reward value from the forward pass
            rewards[layer_idx] = 0.0  # Placeholder, will be filled by caller

        sample = {
            'de_tokens': de_tokens,
            'en_tokens': en_tokens,
            'attention_weights': attention_weights,
            'reward': rewards,
            'is_parallel': bool(labels[i].item()) if labels is not None else None
        }
        samples.append(sample)

    return samples
