"""Configuration dataclasses and metric tracking for layerwise multilingual-alignment training."""

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch


class MetricsTracker:
    """Track and compute rolling averages of training metrics."""

    def __init__(self, window_size: int = 100):
        """
        Args:
            window_size: Number of recent datapoints to average
        """
        self.window_size = window_size
        self.reset()

    def reset(self):
        """Reset all tracked metrics."""
        # Per-layer RM rewards (raw values)
        self.rm_rewards = {}  # {layer_idx: deque}
        # Per-layer RM losses
        self.rm_losses = {}  # {layer_idx: deque}
        # Per-layer transformer logprobs
        self.transformer_logprobs = {}  # {layer_idx: deque}
        # Global (non-layerwise) German sentence logprobs for Phase A
        self.de_logprobs = deque(maxlen=self.window_size)
        # Global steps corresponding to metrics
        self.global_steps = {}  # {layer_idx: deque}
        self.de_logprob_steps = deque(maxlen=self.window_size)
        # NTP regularization metrics
        self.ntp_losses = {}  # {layer_idx: deque}
        self.ntp_grad_norms = {}  # {layer_idx: deque}
        self.align_grad_norms = {}  # {layer_idx: deque}
        self.grad_norm_ratios = {}  # {layer_idx: deque}
        # Phase B1 vocab-KL regularizer loss (one value per batch, not per-layer)
        self.kl_losses = deque(maxlen=self.window_size)

    def update_rm_reward(self, layer_idx: int, reward: float, global_step: int = None):
        """Update RM reward for a specific layer."""
        if layer_idx not in self.rm_rewards:
            self.rm_rewards[layer_idx] = deque(maxlen=self.window_size)
            self.global_steps[layer_idx] = deque(maxlen=self.window_size)
        self.rm_rewards[layer_idx].append(reward)
        if global_step is not None:
            self.global_steps[layer_idx].append(global_step)

    def update_rm_loss(self, layer_idx: int, loss: float, global_step: int = None):
        """Update RM loss for a specific layer."""
        if layer_idx not in self.rm_losses:
            self.rm_losses[layer_idx] = deque(maxlen=self.window_size)
        self.rm_losses[layer_idx].append(loss)

    def update_transformer_logprob(self, layer_idx: int, logprob: float, global_step: int = None):
        """Update transformer logprob for a specific layer."""
        if layer_idx not in self.transformer_logprobs:
            self.transformer_logprobs[layer_idx] = deque(maxlen=self.window_size)
        self.transformer_logprobs[layer_idx].append(logprob)

    def get_rm_reward_avg(self, layer_idx: int) -> Optional[float]:
        """Get rolling average of RM reward for a layer."""
        if layer_idx in self.rm_rewards and len(self.rm_rewards[layer_idx]) > 0:
            return sum(self.rm_rewards[layer_idx]) / len(self.rm_rewards[layer_idx])
        return None

    def get_rm_loss_avg(self, layer_idx: int) -> Optional[float]:
        """Get rolling average of RM loss for a layer."""
        if layer_idx in self.rm_losses and len(self.rm_losses[layer_idx]) > 0:
            return sum(self.rm_losses[layer_idx]) / len(self.rm_losses[layer_idx])
        return None

    def get_transformer_logprob_avg(self, layer_idx: int) -> Optional[float]:
        """Get rolling average of transformer logprob for a layer."""
        if layer_idx in self.transformer_logprobs and len(self.transformer_logprobs[layer_idx]) > 0:
            return sum(self.transformer_logprobs[layer_idx]) / len(self.transformer_logprobs[layer_idx])
        return None

    def update_de_logprob(self, logprob: float, global_step: int = None):
        """Update global German sentence logprob (for Phase A)."""
        self.de_logprobs.append(logprob)
        if global_step is not None:
            self.de_logprob_steps.append(global_step)

    def get_de_logprob_avg(self) -> Optional[float]:
        """Get rolling average of German sentence logprob."""
        if len(self.de_logprobs) > 0:
            return sum(self.de_logprobs) / len(self.de_logprobs)
        return None

    def update_ntp_loss(self, layer_idx: int, loss: float):
        """Update NTP loss for a specific layer."""
        if layer_idx not in self.ntp_losses:
            self.ntp_losses[layer_idx] = deque(maxlen=self.window_size)
        self.ntp_losses[layer_idx].append(loss)

    def get_ntp_loss_avg(self, layer_idx: int) -> Optional[float]:
        """Get rolling average of NTP loss for a layer."""
        if layer_idx in self.ntp_losses and len(self.ntp_losses[layer_idx]) > 0:
            return sum(self.ntp_losses[layer_idx]) / len(self.ntp_losses[layer_idx])
        return None

    def update_ntp_grad_norm(self, layer_idx: int, norm: float):
        """Update NTP gradient norm for a specific layer."""
        if layer_idx not in self.ntp_grad_norms:
            self.ntp_grad_norms[layer_idx] = deque(maxlen=self.window_size)
        self.ntp_grad_norms[layer_idx].append(norm)

    def update_align_grad_norm(self, layer_idx: int, norm: float):
        """Update alignment gradient norm for a specific layer."""
        if layer_idx not in self.align_grad_norms:
            self.align_grad_norms[layer_idx] = deque(maxlen=self.window_size)
        self.align_grad_norms[layer_idx].append(norm)

    def update_grad_norm_ratio(self, layer_idx: int, ratio: float):
        """Update gradient norm ratio (align/ntp) for a specific layer."""
        if layer_idx not in self.grad_norm_ratios:
            self.grad_norm_ratios[layer_idx] = deque(maxlen=self.window_size)
        self.grad_norm_ratios[layer_idx].append(ratio)

    def update_kl_loss(self, loss: float):
        """Update the Phase B1 vocab-KL regularizer loss."""
        self.kl_losses.append(loss)

    def get_kl_loss_avg(self) -> Optional[float]:
        """Get rolling average of the KL regularizer loss."""
        if len(self.kl_losses) > 0:
            return sum(self.kl_losses) / len(self.kl_losses)
        return None

    def get_all_metrics(self) -> Dict:
        """Get all current metrics as a dict."""
        metrics = {}

        # Latest RM rewards per layer
        for layer_idx, rewards in self.rm_rewards.items():
            if len(rewards) > 0:
                metrics[f'rm_reward/layer_{layer_idx}'] = rewards[-1]
                metrics[f'rm_reward_avg/layer_{layer_idx}'] = self.get_rm_reward_avg(layer_idx)

        # Latest RM losses per layer
        for layer_idx, losses in self.rm_losses.items():
            if len(losses) > 0:
                metrics[f'rm_loss/layer_{layer_idx}'] = losses[-1]
                metrics[f'rm_loss_avg/layer_{layer_idx}'] = self.get_rm_loss_avg(layer_idx)

        # Latest transformer logprobs per layer
        for layer_idx, logprobs in self.transformer_logprobs.items():
            if len(logprobs) > 0:
                metrics[f'transformer_logprob/layer_{layer_idx}'] = logprobs[-1]
                metrics[f'transformer_logprob_avg/layer_{layer_idx}'] = self.get_transformer_logprob_avg(layer_idx)

        return metrics


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class RewardModelConfig:
    """Configuration for reward model architecture."""
    # Pooling strategy
    pooling_strategy: str = "mean"  # "mean", "max", "cross_attn_score_stats", "cross_attn_only", "cross_attn_q_bypass", "cross_attn_raw_residual", "cross_attn_qk_direct"
    dropout: float = 0.1

    # Legacy parameter (used by mean/max pooling)
    intermediate_dim: int = 512

    # Cross-attention parameters (used by cross_attn_* pooling strategies)
    attn_dim: int = 1024  # Dimension for Q, K, V projections
    num_attention_heads: int = 8
    attention_dropout: float = 0.1

    # Token comparator MLP (processes per-token features)
    # Input: 4 * attn_dim (de_attended, v_de, diff, product)
    comparator_hidden_dims: List[int] = field(default_factory=lambda: [1024])
    comparison_dim: int = 512  # Output dim of token comparator

    # Alignment head MLP (aggregates to final reward)
    alignment_hidden_dims: List[int] = field(default_factory=lambda: [256])

    # Q bypass projection (used by "q_bypass" variant)
    # Direct per-token Q projection to comparator, bypassing normalization entirely.
    q_bypass_dim: int = 256

    # Attention weighting: softmax vs sigmoid+normalize
    # False (default): sigmoid gating — each EN position scored independently, then normalized.
    # True: standard softmax — positions compete for attention weight.
    # Orthogonal to all CrossAttentionRM variants.
    use_softmax: bool = False

    # Pre-projection RMSNorm on raw DE/EN hidden states, before Q/K/V projections.
    # Orthogonal to all CrossAttentionRM variants (including qk_norm).
    use_input_norm: bool = True

    # Controls what features are fed to the comparator MLP:
    #   "full"       - [de_attended, v_de, diff, product] (default; V-shortcut active)
    #   "de_attended"- [de_attended] only; uniform attention → mean(V_en), no ZH signal, forces Q/K
    #   "residual"   - [de_attended − mean(V_en), v_de, diff_res, product_res];
    #                  flat attention → residual ≈ 0, eliminates shortcut while keeping v_de
    comparator_mode: str = "full"

    # Freeze token_comparator + alignment_head for this many Phase A epochs so Q/K
    # must develop selective attention before the MLP can exploit mean(V_en).
    qk_warmup_epochs: int = 0


# Maps rm_loss_type -> the real validation metric that reflects RM convergence for that mode,
# plus its comparison direction. Every rm_loss_type MUST have an entry here — this is what
# prevents early stopping from ever silently keying off a hardcoded/placeholder metric again
# (see evaluate_reward_models / _run_phase_a_initial).
RM_METRIC_REGISTRY = {
    "bce":            {"metric": "accuracy",           "mode": "max"},
    "competence_gap": {"metric": "reward_target_corr", "mode": "max"},
    "direct_logprob": {"metric": "reward_target_corr", "mode": "max"},
}


@dataclass
class TrainingConfig:
    """Main training configuration."""
    # Model
    # An HF repo id, a local full-model dir, or a PEFT LoRA-adapter dir. An adapter dir loads its
    # recorded base model and continues training *that adapter* (forces use_lora=True — the full
    # model is never finetuned), and supplies the default KL reference. See resolve_base_model.
    model_name: str = "google/gemma-3-1b-pt"
    hidden_dim: int = None  # Auto-detected from model

    # Data paths
    llm_train_path: str = None
    llm_dev_path: str = None

    # Training
    num_epochs: int = 10
    batch_size: int = 16
    learning_rate_rm: float = 1e-4
    # Separate (typically lower) LR for the RM's token_comparator + alignment_head MLPs,
    # which showed a tendency to collapse to a near-constant output at learning_rate_rm once
    # unfrozen. None (default) = same LR as the rest of the RM (q_proj/k_proj/v_proj/etc.),
    # i.e. today's single-LR behavior is unchanged.
    alignment_head_lr: Optional[float] = None
    learning_rate_transformer: float = 5e-6
    gradient_accumulation_steps: int = 4
    warmup_steps: int = 100
    layer_update_pattern: str = "odd_even"  # "odd_even", "sequential", "all" (ignored if train_layers is set)
    train_layers: List[int] = None  # If set, only train these specific layers (e.g., [13, 14]). Simplified 2-phase training.
    max_length: int = 256
    max_batches_per_epoch: int = 0  # 0 = no limit, >0 = sample this many batches per epoch
    max_eval_batches: int = 0  # 0 = no limit, >0 = use this many batches for eval (fixed across epochs)
    # Batch size for evaluation (custom/official MASSIVE generation + completion-logprob passes).
    # 0 = fall back to batch_size. Eval runs under no_grad with no optimizer state, so it fits a far
    # larger batch than training: at batch_size=4 an 8B model reloads all its weights per decode step
    # to serve 4 sequences and is purely memory-bandwidth-bound. Raising this does NOT change what is
    # scored, but it does change batch composition, so left-padded logits shift in the last decimals
    # and scores are not bit-identical to a run at a different value.
    eval_batch_size: int = 0
    max_train_samples: int = 0  # 0 = no limit, >0 = limit dataset size (applies to both mixed and parallel)
    max_dev_samples: int = 0  # 0 = no limit, >0 = limit dev dataset size
    sanity_check: bool = False  # If True, caps max_train_samples/max_dev_samples at 20000 (see __post_init__) to run the script quickly without loading the full dataset
    num_workers: int = 0  # Number of DataLoader workers (0 = main process only)

    # If True, load the base model (and, if config.reference_model_path is set, the
    # separate KL reference model) in bfloat16 instead of float32. The base model is
    # always frozen (only LoRA adapters / RM heads / unfrozen layers actually train), so
    # this halves weight memory and every full-vocab logits tensor derived from it with no
    # training-quality cost. Defaults to False (float32) to preserve existing behavior —
    # opt in per-config.
    use_bf16_base_model: bool = False

    # LoRA
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    freeze_embeddings: bool = True
    freeze_lm_head: bool = True
    # If True, unfreeze the LM head during Phase B/C so it adapts to the new hidden state
    # distribution produced by aligned layers. Its gradients come from NTP only (not alignment).
    # Recommended when training all layers (train_layers=null); keep False for 3-layer experiments.
    freeze_lm_head_phase_bc: bool = True

    # Reward model
    reward_model: RewardModelConfig = field(default_factory=RewardModelConfig)

    # Optimization
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    # Logging
    wandb_project: str = "layerwise-multilingual-alignment"
    wandb_run_name: str = None
    log_steps: int = 1  # Log to wandb every N steps (1 = every step)
    log_max_new_tokens: int = 50  # Max tokens for model continuation in generation logs
    eval_steps: int = 500
    save_steps: int = 1000
    save_frequency: str = "steps"  # "steps" or "epochs"
    save_total_limit: int = 5
    save_name: str = None   # Short name for this run (e.g. "cross_attn_qk_direct_141516")
    root_path: str = None   # Project root (e.g. "/home/rliu79/mllm-align")
    remote_models_dir: Optional[str] = None  # Large-storage base dir (e.g. "/export/fs05/rliu79/models"); checkpoints/logs go here
    metrics_window_size: int = 100  # Rolling average window for metrics

    # Attention visualization (for cross-attention RM)
    num_viz_attention: int = 4  # Number of samples to visualize (clamped to batch_size)
    viz_layers: List[int] = None  # Which layers' attention to visualize (None = train_layers)

    # Early stopping (for initial Phase A RM training)
    early_stopping_patience: int = 3
    early_stopping_min_delta: float = 0.001
    early_stopping_metric: str = "val_accuracy"
    max_epoch_initial_A: int = 10
    num_retrain_epochs_A: int = 2  # RM retraining epochs per A-retrain (once per round)
    # Round-based alternation (B1->B2->A branch): each round runs num_epochs_B1 B1-only epochs,
    # then num_epochs_B2 B2-only epochs (separate epochs, not mixed), then one A retrain. Lets B1
    # and B2 get different amounts of training (B2/NTP overfits its small set faster). num_epochs
    # then counts rounds.
    num_epochs_B1: int = 1
    num_epochs_B2: int = 1
    skip_initial_A: bool = False  # If True, skip initial Phase A and load from checkpoint

    # Step-level dev-set early stopping (LLM)
    eval_interval_steps: int = 300       # evaluate on dev every N training steps
    llm_eval_batches: int = 30           # fixed dev_parallel batches for LLM early stopping
    pretrain_eval_patience: int = 5      # patience (# evals) for dev early stopping
    llm_dev_eval_patience: int = 10      # patience (# evals) for LLM step-level dev early stopping

    # NTP loss (Phase B2 — force-decoded completion logprob, or whole target sequence
    # when prompt_completion_format=False)
    ntp_loss_enabled: bool = True  # Also controls whether Phase B2 runs each epoch
    ntp_coeff: float = 0.5  # Scalar multiplier on the Phase B2 NTP loss (plain multiplier,
                             # not a gradient-norm-matching ratio — re-tune after migrating
                             # from the old combined-step design)

    # Auxiliary pre-softmax QK contrastive loss (cross_attn_qk_direct variant only).
    # Ranks parallel pairs above non-parallel pairs on pre-softmax attention scores,
    # giving O(1) gradients to Q and K that bypass the peaked-softmax vanishing problem.
    # 0.0 = disabled (default); recommended starting value: 0.1.
    score_contrastive_coeff: float = 0.0
    score_contrastive_margin: float = 1.0

    # Phase B1 vocab-level forward KL regularizer: KL(pi_theta || pi_ref), full vocabulary,
    # masked to completion positions only, computed from the same forward pass as the RM.
    kl_enabled: bool = False
    kl_coeff: float = 0.1                        # beta: constraint strength (re-tune — not
                                                   # comparable to the old cosine-distance coeff)
    reference_model_path: Optional[str] = None    # frozen reference checkpoint; None = the
                                                   # model's own untrained/pretrained weights
    full_update_for_KL: bool = False              # if True, also .step() layers beyond
                                                   # max(train_layers) using their KL-only
                                                   # gradient; if False, that gradient is
                                                   # computed but never applied

    # Source language (for data loading)
    src_lang_key: str = "de"    # JSONL field name for the non-English text (e.g. "es", "zh")
    src_lang_name: str = "German"  # display name used in logs

    # Multi-language RM training (Phase A only; Phase B/C always uses src_lang_key).
    # The mixed data file may contain lines from several languages, each using its own
    # lang code as the JSONL key.  List them here so the RM sees all pairs.
    # Default (None) falls back to [src_lang_key] — single-language, backward-compatible.
    rm_lang_keys: Optional[List[str]] = None

    # Mixed-language EN-X data where the non-English language X varies per line (English is
    # always one side): RM Phase A + the Phase B1 alignment fallback (and the ParallelDataset
    # used for LLM eval / generation samples) auto-detect X per record and align it to EN
    # instead of using the fixed src_lang_key. On single-language data this is a no-op.
    # (Phase B2 NTP is language-agnostic — it trains on every line regardless of language —
    # so there is no separate mixed_lang_ntp knob.)
    mixed_lang_alignment: bool = False

    loss_type: str = "rm"              # "rm" | "direct"
    ntp_only: bool = False             # If True, skip Phase A (RM) and Phase B1 (RM+KL) entirely and
                                        # only run Phase B2 (NTP) every epoch. rm_loss_type is ignored
                                        # in this mode. Requires llm_ntp_train_path and eval_benchmark=
                                        # "custom" + custom_test_path (see __post_init__).

    # Competence-gap / direct-logprob RM training (active when rm_loss_type != "bce")
    rm_loss_type: str = "bce"                    # "bce" (binary classification, default) | "competence_gap" (MSE regression on en-src logprob gap) | "direct_logprob" (regression on raw src completion logprob)
    rm_train_path: Optional[str] = None          # RMPairDataset JSONL for RM Phase A (competence_gap/direct_logprob mode)
    rm_dev_path: Optional[str] = None
    rm_competence_length_normalize: bool = True
    rm_loss_fn: str = "huber"                    # "huber" (SmoothL1, default) | "mse" — criterion for competence_gap/direct_logprob regression
    # If True, read {lang}_prompt/{lang}_completion fields (both src and en) instead of flat
    # full-sentence fields, for both the rm_train_path/rm_dev_path pair and the llm_train_path/
    # llm_dev_path pair. RM (competence_gap) mode also switches from whole-sequence completion
    # spans to one fixed prompt/completion example per record.
    prompt_completion_format: bool = False
    # Cap on the COMPLETION alone, in tokens — distinct from max_length, which caps the whole
    # sequence and applies everywhere. Only meaningful where data is split into prompt/completion
    # (prompt_completion_format for the RM/B1 pair data, ntp_prompt_completion_format for B2/NTP);
    # flat whole-sentence data has no completion to bound. 0 = no separate cap.
    #
    # Used for two things that must agree: records whose completion exceeds it are DROPPED at load
    # (the same drop-don't-truncate rule max_length already follows — a truncated target teaches the
    # model to stop mid-utterance), and it is the max_new_tokens budget for official MASSIVE eval
    # generation. Tying them means the model is never trained on a completion longer than it is
    # allowed to generate at eval. MASSIVE completions measure mean 6.2 / p99 24 / max 48 tokens,
    # so 32 keeps 99.8% of them and cuts worst-case decode steps 4x versus the old hardcoded 128.
    completion_max_length: int = 32

    # SAE-as-reward-model mode (see sae_reward.py and layer_hidden_state_alignment/README_sae.md).
    # Setting sae_reward_checkpoint replaces the CrossAttentionRM entirely: Phase B1's reward
    # becomes -||(pool(f_en) - pool(f_src)) * mask|| from a fine-tuned SAE, and Phase A initial is
    # skipped (there is no RM to fit). layer/mask/pooling are read from the checkpoint's own
    # embedded config, not restated here, so the reward cannot drift from what the SAE learned.
    sae_reward_checkpoint: str = ""       # path to a sae_finetune.py sae_finetuned.pt; "" = off
    sae_reward_coeff: float = 1.0         # scale on -d; d is an unnormalized L2 over the kept dims
    sae_reward_leak_eps: float = 0.0      # pre_act_leak_eps at reward time. 0 = the hard JumpReLU
                                          # gate, i.e. the policy only gets gradient through
                                          # already-firing features (~89 of 65536). Raise to give
                                          # below-threshold features a gradient too.
    sae_retrain_config: str = ""          # SAEFinetuneConfig JSON driving Phase A's continued SAE
                                          # fine-tune; required when num_retrain_epochs_A > 0
    sae_retrain_start_frac: float = 0.5   # byte fraction of rm_train_path the retrain cursor starts
                                          # at, holding it out from the SAE's initial training pool

    # Decoupled Phase B2 (NTP) data source. If llm_ntp_train_path is unset, Phase B2 falls
    # back to llm_train_path/llm_dev_path. If set, Phase B2 trains on this separate file
    # instead — e.g. in-domain MASSIVE SFT data while Phase B1 (RM+KL) still trains on the
    # general-domain llm_train_path pair. The file is read one language per line (no language
    # selection): every line is used regardless of its language.
    llm_ntp_train_path: Optional[str] = None
    # DEV set for early stopping / checkpoint selection: a DIRECTORY of per-language dev files
    # (same layout/glob as custom_test_path — prefer *.test.jsonl, else *.jsonl; a single file also
    # works), disjoint from custom_test_path. Each dev file is scored with official MASSIVE slot F1
    # on a custom_official_dev_count-example subset, and the per-language F1 is macro-averaged into
    # the selection metric (dev_macro_f1), for ALL modes. When unset, selection falls back to the
    # test macro logprob.
    llm_ntp_dev_path: Optional[str] = None
    ntp_prompt_completion_format: bool = False  # schema of the NTP file, and of custom_test_path below
    # Phase B2 (NTP/SFT) training regime, applied in both ntp_only and alignment mode:
    #   ntp_full_epoch: each B2 epoch iterates the ENTIRE NTP train set (not capped to
    #     max_batches_per_epoch). Decoupled from B1/A, which keep max_batches_per_epoch.
    #   ntp_inverse_sqrt_schedule: apply an inverse-sqrt LR schedule with warmup_steps linear
    #     warmup to the transformer LR during B2 (base lr restored on exit). Matches the paper's
    #     inverse_sqrt scheduler. Both default False (fully backward-compatible).
    ntp_full_epoch: bool = False
    ntp_inverse_sqrt_schedule: bool = False

    # XStoryCloze benchmark evaluation (run after every alternation epoch)
    xstorycloze_baseline_model: Optional[str] = None
    xstorycloze_baseline_model_name: Optional[str] = None
    xstorycloze_lang_1: str = "en"
    xstorycloze_lang_2: str = "de"
    xstorycloze_lang_1_name: str = "English"
    xstorycloze_lang_2_name: str = "German"
    xstorycloze_count: int = 0   # 0 = all stories
    xstorycloze_cache_dir: Optional[str] = None  # pickle cache dir for dataset

    # Evaluation benchmark selection. Only one runs per training run, at the same trigger
    # points ("xstorycloze" is today's default/existing behavior — zero change for existing
    # configs). Baseline model reuses xstorycloze_baseline_model/xstorycloze_baseline_model_name
    # regardless of which benchmark is active.
    eval_benchmark: str = "xstorycloze"   # "xstorycloze" | "mmmlu" | "custom"

    # Custom eval benchmark (used when eval_benchmark == "custom"): custom_test_path is a
    # DIRECTORY of per-language test JSONs (prefer *.test.jsonl, else *.jsonl) — or a single
    # file. Each file is evaluated separately (current-model completion logprob + official
    # MASSIVE F1); per-language and macro-aggregate scores are logged. Checkpoint selection /
    # early stopping use the macro dev F1 over the llm_ntp_dev_path directory, never the test set.
    # Schema controlled by ntp_prompt_completion_format.
    custom_test_path: Optional[str] = None
    # Which task the custom eval directory holds, i.e. which scorer runs alongside the completion
    # logprob:
    #   "massive"   -- greedy-generate and score official intent acc / micro slot F1 / EMA. Needs
    #                  'annot_utt' on each record. Selection metric: custom_eval/dev_macro_f1.
    #   "hellaswag" -- length-normalized logprob accuracy: an item is correct iff the gold
    #                  'completion' outscores every entry in 'wrong_completions'. No generation.
    #                  Selection metric: custom_eval/dev_macro_acc.
    # Defaults to "massive" so existing configs are unchanged.
    custom_eval_task: str = "massive"
    # When the custom eval data carries MASSIVE slot spans (annot_utt), each custom eval
    # additionally generates + scores the official MASSIVE metrics (intent acc / micro slot F1 /
    # EMA) and logs them alongside logprob. Early stopping / checkpoint selection stay on logprob.
    # >0 caps BOTH the per-language logprob and F1 evals to a FIXED deterministic subset of this
    # many examples per language (same subset every epoch and every run — see benchmarks._fixed_
    # eval_indices), which is the dominant eval cost (greedy generation). 0 = score the full set.
    custom_official_eval_count: int = 150
    # Same role as custom_official_eval_count, but for the DEV set (llm_ntp_dev_path): >0 caps the
    # per-language dev F1 eval to a FIXED deterministic subset of this many examples per language
    # (same seed-0 _fixed_eval_indices mechanism as the test set — identical subset every epoch and
    # across runs given the same files + count, independent of config.seed). 0 = score the full dev set.
    custom_official_dev_count: int = 150

    # MMMLU benchmark evaluation (used when eval_benchmark == "mmmlu"). Both lang fields use
    # benchmark_bilingual.py's locale-code convention ("EN_US", "DE_DE", ...) — NOT the
    # 2-letter style used by xstorycloze_lang_2/src_lang_key.
    mmmlu_lang_1: str = "EN_US"
    mmmlu_lang_2: str = "DE_DE"
    mmmlu_lang_1_name: str = "English"
    mmmlu_lang_2_name: str = "German"
    mmmlu_count: int = 0                   # 0 = all matched questions (mirrors xstorycloze_count)
    mmmlu_cache_dir: Optional[str] = None  # pickle cache dir for dataset (mirrors xstorycloze_cache_dir)

    # Other
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Hyperparameter tuning (non-combinatorial grid search)
    # Maps param name → list of values to try independently.
    # Nested reward_model fields are referenced by name directly (e.g., "attn_dim").
    # tune_params: {"max_length": [128, 256], "train_layers": [[14,15,16], [15]], "attn_dim": [1024, 512]}
    tune_params: Optional[Dict] = None

    def __post_init__(self):
        """Derive output_dir, viz_log_dir, and xstorycloze_results_dir from save_name + root_path."""
        if self.save_name is None or self.root_path is None:
            raise ValueError("TrainingConfig requires both 'save_name' and 'root_path' to be set.")
        base = f"{self.root_path}/models/{self.save_name}"
        # local_output_dir always points to the local models dir; used only for summary.html.
        # It is a plain attribute, not a dataclass field, so asdict() does not include it.
        self.local_output_dir = base
        if self.remote_models_dir:
            remote_base = f"{self.remote_models_dir}/{self.save_name}"
            self.output_dir              = remote_base
            self.xstorycloze_results_dir = f"{remote_base}/xstorycloze_results"
            self.mmmlu_results_dir       = f"{remote_base}/mmmlu_results"
            self.custom_results_dir      = f"{remote_base}/custom_eval_results"
            self.viz_log_dir             = f"{remote_base}_viz"
        else:
            self.output_dir              = base
            self.xstorycloze_results_dir = f"{base}/xstorycloze_results"
            self.mmmlu_results_dir       = f"{base}/mmmlu_results"
            self.custom_results_dir      = f"{base}/custom_eval_results"
            self.viz_log_dir             = f"{base}_viz"

        # Auto-migrate early_stopping_metric: if it's still at the literal dataclass default
        # ("val_accuracy") but rm_loss_type is a regression mode (where accuracy is not
        # computed), point it at that mode's real metric instead. Without this, early
        # stopping would silently compare against a metric the mode never populates.
        if self.early_stopping_metric == "val_accuracy" and self.rm_loss_type != "bce":
            registry_entry = RM_METRIC_REGISTRY.get(self.rm_loss_type)
            if registry_entry is not None:
                self.early_stopping_metric = f"val_{registry_entry['metric']}"

        if self.sae_reward_checkpoint:
            if not self.train_layers:
                raise ValueError(
                    "sae_reward_checkpoint requires train_layers to be set to the SAE's layer.")
            if self.num_retrain_epochs_A > 0 and not self.sae_retrain_config:
                raise ValueError(
                    "num_retrain_epochs_A > 0 in SAE-reward mode requires sae_retrain_config "
                    "(the SAEFinetuneConfig JSON that drives the continued fine-tune).")
            if not 0.0 <= self.sae_retrain_start_frac < 1.0:
                raise ValueError(
                    f"sae_retrain_start_frac must be in [0, 1), got {self.sae_retrain_start_frac}")

        if self.custom_eval_task not in ("massive", "hellaswag"):
            raise ValueError(
                f"custom_eval_task must be 'massive' or 'hellaswag', got {self.custom_eval_task!r}")

        if self.ntp_only:
            if self.loss_type == "direct":
                raise ValueError("ntp_only and loss_type='direct' are mutually exclusive.")
            if not self.llm_ntp_train_path:
                raise ValueError("ntp_only=True requires llm_ntp_train_path to be set.")
            if self.eval_benchmark != "custom" or not self.custom_test_path:
                raise ValueError(
                    "ntp_only=True requires eval_benchmark='custom' and custom_test_path to be "
                    "set (used as the checkpoint/early-stopping signal)."
                )

        if self.sanity_check:
            cap = 20000
            if self.max_train_samples == 0 or self.max_train_samples > cap:
                self.max_train_samples = cap
            if self.max_dev_samples == 0 or self.max_dev_samples > cap:
                self.max_dev_samples = cap

