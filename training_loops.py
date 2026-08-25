"""Phase trainers (A, B/C/Direct, B1, B2), the eval-mode twin of Phase A, GPU/CPU layer-offload
helpers for the standard odd/even alternation mode, and generation/alignment-metric logging."""

import logging
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import wandb

from train_layerwise_viz import generate_attention_html_report

from .config import MetricsTracker, TrainingConfig
from .hidden_states import HiddenStateExtractor, _mean_pool_excl_bos, extract_hidden_states_with_local_gradients
from .kl_reference import compute_forward_kl_loss, get_reference_logits
from .logprob_utils import (
    compute_completion_logprob,
    compute_ntp_loss,
    compute_param_grad_norm,
    compute_sentence_logprob,
    compute_sentence_logprob_and_logits,
)
from .model_utils import _binary_preds, _compute_regression_metrics, _get_text_model, freeze_layers_except, set_requires_grad
from .reward_models import CrossAttentionRM, LayerwiseRewardModels, collect_attention_samples


def _free_layer_grads(model, layer_indices):
    """Set .grad to None for all parameters in the given transformer layers.

    Frees GPU gradient buffers left over from the retiring phase's last backward pass.
    These are NOT freed by _offload_layers_to_cpu (which only handles optimizer states).
    """
    tm = _get_text_model(model)
    for idx in layer_indices:
        for p in tm.layers[idx].parameters():
            p.grad = None


def _offload_layers_to_cpu(reward_models, layer_optimizers, layer_indices):
    for idx in layer_indices:
        rm_idx = reward_models.layer_to_rm_idx[idx]
        reward_models.reward_models[rm_idx].cpu()
        if idx in layer_optimizers:
            for state in layer_optimizers[idx].state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.cpu()


def _restore_layers_to_device(reward_models, layer_optimizers, layer_indices, device):
    """device: where to restore the RM heads to (the reward-model compute device).

    Layer idx's own optimizer state is restored to THAT layer's own parameter device
    instead — under multi-GPU device_map, each transformer layer is pinned to whichever
    GPU accelerate dispatched it to, which may differ from where the RM heads live.
    """
    for idx in layer_indices:
        rm_idx = reward_models.layer_to_rm_idx[idx]
        reward_models.reward_models[rm_idx].to(device)
        if idx in layer_optimizers:
            layer_params = layer_optimizers[idx].param_groups[0]['params']
            layer_device = layer_params[0].device if layer_params else device
            for state in layer_optimizers[idx].state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(layer_device)


def _offload_optimizer_to_cpu(optimizer):
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.cpu()


def _restore_optimizer_to_device(optimizer, device):
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device)



def _sample_epoch_batches(dataloader: DataLoader, config: TrainingConfig, logger: logging.Logger) -> Tuple[object, int]:
    """Returns (sampled_loader, max_batches). If config.max_batches_per_epoch > 0, returns a
    randomly-subsampled DataLoader over a lightweight Subset (not materializing all batches into
    memory); otherwise returns the original dataloader unchanged.

    Replaces an identical ~20-line block that was previously duplicated verbatim in
    train_reward_models, train_transformer_layers, train_phase_b1_rm_kl, and train_phase_b2_ntp.

    If `dataloader` is actually a cursor provider (has next_loader) — as passed for B1/B2/A in
    the sequential-cursor data mode — delegate to it: it reads the next non-shuffled slab from a
    persistent per-file cursor instead of random.sample over a fully-loaded dataset.
    """
    if hasattr(dataloader, 'next_loader'):
        return dataloader.next_loader()
    dataset_len = len(dataloader)
    if hasattr(config, 'max_batches_per_epoch') and config.max_batches_per_epoch > 0:
        num_samples = min(config.max_batches_per_epoch * dataloader.batch_size, len(dataloader.dataset))
        max_batches = (num_samples + dataloader.batch_size - 1) // dataloader.batch_size
        logger.info(f"Sampling {max_batches} random batches (~{num_samples} samples) out of {dataset_len} total batches")
        sampled_indices = random.sample(range(len(dataloader.dataset)), num_samples)
        subset = Subset(dataloader.dataset, sampled_indices)
        sampled_loader = DataLoader(
            subset, batch_size=dataloader.batch_size, shuffle=False,
            num_workers=dataloader.num_workers, pin_memory=getattr(dataloader, 'pin_memory', False),
        )
        return sampled_loader, max_batches
    return dataloader, dataset_len


def train_reward_models(
    model: nn.Module,
    reward_models: LayerwiseRewardModels,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
    config: TrainingConfig,
    global_step: int,
    logger: logging.Logger,
    metrics_tracker: MetricsTracker,
    phase_name: str = "A",
    tokenizer=None,
    epoch: int = 0,
    freeze_comparator: bool = False,
) -> Tuple[int, float, Dict]:
    """
    Train reward models for one epoch.

    Args:
        model: Frozen transformer model
        reward_models: Trainable reward models
        dataloader: ContrastiveDataset dataloader
        optimizer: RM optimizer
        device: Device to train on
        config: Training configuration
        global_step: Current global step
        logger: Logger
        metrics_tracker: Metrics tracker
        phase_name: Phase name for logging

    Returns:
        Tuple of (updated_global_step, average_loss, metrics_dict)
    """
    # Set modes
    model.eval()
    reward_models.train()
    set_requires_grad(model, False)
    set_requires_grad(reward_models, True)

    # Q/K warmup: keep comparator frozen so Q/K must develop selective attention first
    if freeze_comparator:
        for rm in reward_models.reward_models:
            if hasattr(rm, 'token_comparator'):
                set_requires_grad(rm.token_comparator, False)
            if hasattr(rm, 'alignment_head'):
                set_requires_grad(rm.alignment_head, False)

    # Get which layers the reward models manage
    rm_layer_indices = reward_models.get_layer_indices()

    # Create hidden state extractor for only the layers we need
    extractor = HiddenStateExtractor(
        model, layer_indices=rm_layer_indices,
        compute_device=next(reward_models.parameters()).device,
    )
    extractor.register_hooks()

    rm_loss_type = getattr(config, 'rm_loss_type', 'bce')
    is_competence_gap = rm_loss_type == 'competence_gap'
    is_direct_logprob = rm_loss_type == 'direct_logprob'
    uses_regression = is_competence_gap or is_direct_logprob

    total_loss = 0
    total_correct = 0
    total_correct_per_layer = {idx: 0 for idx in reward_models.get_layer_indices()}
    total_samples = 0
    num_batches = 0
    all_rewards = []  # accumulated per-sample predictions, regression modes only
    all_targets = []  # accumulated per-sample targets, regression modes only

    if uses_regression:
        criterion = nn.SmoothL1Loss() if getattr(config, 'rm_loss_fn', 'huber') == 'huber' else nn.MSELoss()
    else:
        criterion = nn.BCEWithLogitsLoss()

    sampled_loader, max_batches = _sample_epoch_batches(dataloader, config, logger)

    progress_bar = tqdm(sampled_loader, desc="RM Training", total=max_batches)
    for batch in progress_bar:

        # Move to device — keys differ by rm_loss_type
        if uses_regression:
            de_input_ids      = batch['src_input_ids'].to(device)
            de_attention_mask = batch['src_attention_mask'].to(device)
            src_completion_mask = batch['src_completion_mask'].to(device)
            en_input_ids      = batch['en_input_ids'].to(device)
            en_attention_mask = batch['en_attention_mask'].to(device)
            en_completion_mask  = batch['en_completion_mask'].to(device)
            labels = None
        else:
            de_input_ids      = batch['de_input_ids'].to(device)
            de_attention_mask = batch['de_attention_mask'].to(device)
            en_input_ids      = batch['en_input_ids'].to(device)
            en_attention_mask = batch['en_attention_mask'].to(device)
            labels = batch['label'].to(device).float()

        # Extract hidden states (no grad through transformer)
        with torch.no_grad():
            # Debug: print input shapes
            if num_batches == 0:
                logger.info(f"[DEBUG] de_input_ids shape: {de_input_ids.shape}")
                logger.info(f"[DEBUG] de_attention_mask shape: {de_attention_mask.shape}")

            # en_outputs (full logits) is only requested when is_competence_gap actually needs
            # en_lp — for direct_logprob/BCE modes this avoids materializing and holding an
            # entire unused [batch, seq_len, vocab_size] tensor (and its KV cache) every batch.
            en_outputs = None
            if uses_regression:
                # Completion-only mask: RM's own hidden-state pooling sees only the
                # completion span (matches how Phase B1 queries the RM — force-decoded
                # completion hidden states, never the prompt).
                rm_mask_src = src_completion_mask
                rm_mask_en  = en_completion_mask
                de_hiddens_list, de_outputs = extractor.extract(de_input_ids, de_attention_mask, return_outputs=True)
                if is_competence_gap:
                    en_hiddens_list, en_outputs = extractor.extract(en_input_ids, en_attention_mask, return_outputs=True)
                else:
                    en_hiddens_list = extractor.extract(en_input_ids, en_attention_mask)

                length_norm = getattr(config, 'rm_competence_length_normalize', True)
                src_lp = compute_completion_logprob(de_outputs.logits, de_input_ids, src_completion_mask, length_norm)
                if is_competence_gap:
                    # Compute the regression target: (en_lp - src_lp) / en_lp
                    # Normalizes by EN difficulty so hard sentences don't dominate scale.
                    # en_lp <= 0 always, so dividing flips sign: negative = src lags EN, positive = src >= EN.
                    en_lp  = compute_completion_logprob(en_outputs.logits, en_input_ids, en_completion_mask, length_norm)
                    target = ((en_lp - src_lp) / en_lp.clamp(max=-1e-8)).detach()   # [B]
                else:  # direct_logprob
                    # Target is simply the frozen LM's own log-prob on the true completion —
                    # no ratio, no division, no en_lp dependence in the label itself.
                    target = src_lp.detach()
            else:
                # Standard BCE mode
                rm_mask_src = de_attention_mask
                rm_mask_en  = en_attention_mask
                de_hiddens_list, de_outputs = extractor.extract(de_input_ids, de_attention_mask, return_outputs=True)
                en_hiddens_list = extractor.extract(en_input_ids, en_attention_mask)

            # Debug: print extracted hidden state shapes
            if num_batches == 0:
                logger.info(f"[DEBUG] de_hiddens_list[0] shape: {de_hiddens_list[0].shape}")

            # Convert lists to dicts mapping layer_idx to hidden states
            de_hiddens = {layer_idx: de_hiddens_list[i] for i, layer_idx in enumerate(rm_layer_indices)}
            en_hiddens = {layer_idx: en_hiddens_list[i] for i, layer_idx in enumerate(rm_layer_indices)}

            # Compute source sentence logprobs for Phase A tracking. Uses the same
            # F.cross_entropy(reduction='none') pattern as compute_completion_logprob (see its
            # comment) instead of a separate log_softmax(...).gather(...) — that would
            # materialize a second full [batch, seq_len, vocab_size] tensor on top of
            # de_outputs.logits for no benefit.
            shift_logits = de_outputs.logits[:, :-1, :].contiguous()
            shift_labels = de_input_ids[:, 1:].to(shift_logits.device).contiguous()
            shift_mask   = de_attention_mask[:, 1:].to(shift_logits.device).contiguous().float()
            token_nll = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction='none',
            ).view(shift_labels.shape)
            token_log_probs = -token_nll * shift_mask
            normalized_log_probs = token_log_probs.sum(dim=1) / shift_mask.sum(dim=1).clamp(min=1)
            avg_normalized_logprob = normalized_log_probs.mean().item()
            metrics_tracker.update_de_logprob(avg_normalized_logprob)

            # The generation-logging block below (guarded by the same condition) needs
            # de_outputs.logits when it's about to fire — capture it before freeing de_outputs.
            # global_step is incremented after this point (see `global_step += 1` below); use
            # +1 to match the log condition the later block actually checks against, so this
            # doesn't fire (and retain an extra full-vocab logits tensor) one step early.
            will_log = (tokenizer is not None and config.log_steps > 0
                        and (global_step + 1) % config.log_steps == 0)
            de_logits = de_outputs.logits.detach() if will_log else None

            # de_outputs/en_outputs (each holding a full [batch, seq_len, vocab_size] logits
            # tensor), plus shift_logits (a separate ~full-size .contiguous() copy, not a
            # view), are no longer needed past this point. Python does not scope-free loop-
            # body locals at the end of a block — without an explicit del, shift_logits stays
            # referenced through the rest of THIS iteration (RM forward/backward/step) and
            # into the NEXT iteration's extraction (until this same line reassigns it again),
            # so two iterations' worth of ~full-size tensors end up resident simultaneously.
            del de_outputs, shift_logits, shift_labels, shift_mask, token_nll, token_log_probs
            if en_outputs is not None:
                del en_outputs

        # Create mask dicts: completion-only in competence_gap/direct_logprob mode,
        # full-sequence in BCE mode (see rm_mask_src/rm_mask_en above)
        de_masks = {layer_idx: rm_mask_src for layer_idx in rm_layer_indices}
        en_masks = {layer_idx: rm_mask_en  for layer_idx in rm_layer_indices}

        # Diagnostics (attention weights / value-distance / comparator-magnitude) are only
        # ever read by the two logging blocks below, gated the same way `will_log` is (see
        # its comment above) — mirror both conditions with +1 since global_step hasn't been
        # incremented yet at this point in the loop.
        will_viz = (tokenizer is not None and config.num_viz_attention > 0
                    and config.eval_steps > 0 and (global_step + 1) % config.eval_steps == 0
                    and reward_models.uses_cross_attention() and bool(config.viz_log_dir))
        collect_diagnostics = will_log or will_viz

        # Compute rewards from RMs (returns dict: layer_idx -> reward)
        rewards = reward_models(de_hiddens, en_hiddens, de_masks, en_masks,
                                 collect_diagnostics=collect_diagnostics)

        # Compute loss for each layer
        loss = 0
        layer_losses = []
        score_contrastive_losses = {}  # layer_idx -> float, for WandB logging
        for layer_idx in rm_layer_indices:
            reward = rewards[layer_idx]
            if uses_regression:
                # Regression on the continuous target (competence_gap ratio or direct_logprob)
                layer_loss = criterion(reward.squeeze(), target.to(reward.device))
            else:
                layer_loss = criterion(reward.squeeze(), labels.to(reward.device))
                # Auxiliary pre-softmax QK contrastive loss (qk_direct variant, bce mode only)
                if config.score_contrastive_coeff > 0:
                    rm = reward_models.get_rm(layer_idx)
                    if isinstance(rm, CrossAttentionRM) and hasattr(rm, '_last_qk_alignment_score'):
                        align_scores = rm._last_qk_alignment_score
                        labels_on_scores = labels.to(align_scores.device)
                        pos_mask = labels_on_scores == 1
                        neg_mask = labels_on_scores == 0
                        if pos_mask.any() and neg_mask.any():
                            score_loss = F.relu(
                                config.score_contrastive_margin
                                - (align_scores[pos_mask].mean() - align_scores[neg_mask].mean())
                            )
                            layer_loss = layer_loss + config.score_contrastive_coeff * score_loss
                            score_contrastive_losses[layer_idx] = score_loss.item()

            layer_losses.append(layer_loss.item())
            loss += layer_loss

            # Track per-layer metrics
            with torch.no_grad():
                metrics_tracker.update_rm_loss(layer_idx, layer_loss.item())
                metrics_tracker.update_rm_reward(layer_idx, reward.mean().item())

        # Average across layers
        loss = loss / len(rewards)

        # Backward
        loss.backward()

        # Compute per-component gradient norms (before clipping)
        grad_norms = {}
        for layer_idx in rm_layer_indices:
            rm = reward_models.get_rm(layer_idx)
            if isinstance(rm, CrossAttentionRM):
                components = [('q_proj', rm.q_proj), ('k_proj', rm.k_proj),
                               ('v_proj', rm.v_proj),
                               ('token_comparator', rm.token_comparator),
                               ('alignment_head', rm.alignment_head)]
                if rm.use_q_bypass:
                    components.append(('q_bypass_proj', rm.q_bypass_proj))
                for name, module in components:
                    total_norm = 0.0
                    num_params = 0
                    for p in module.parameters():
                        if p.grad is not None:
                            total_norm += p.grad.data.norm(2).item() ** 2
                            num_params += 1
                    if num_params > 0:
                        grad_norms[(layer_idx, name)] = total_norm ** 0.5
                # Log temperature raw param gradient separately (single scalar)
                if rm._temp_raw.grad is not None:
                    grad_norms[(layer_idx, 'temp_raw')] = rm._temp_raw.grad.data.norm(2).item()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(reward_models.parameters(), config.max_grad_norm)

        # Optimizer step
        optimizer.step()
        optimizer.zero_grad()

        # Metrics
        with torch.no_grad():
            if uses_regression:
                avg_reward = torch.stack([rewards[idx].squeeze(-1) for idx in rm_layer_indices]).mean(dim=0)
                all_rewards.append(avg_reward.detach().cpu())
                all_targets.append(target.detach().cpu())
                total_samples += target.size(0)
            else:
                labels_long = labels.to(next(iter(rewards.values())).device).long()
                for idx in rm_layer_indices:
                    layer_preds = _binary_preds(rewards[idx])
                    total_correct_per_layer[idx] += (layer_preds == labels_long).sum().item()
                avg_reward = torch.stack([rewards[idx].squeeze() for idx in rm_layer_indices]).mean(dim=0)
                preds = _binary_preds(avg_reward)
                correct = (preds == labels_long).sum().item()
                total_correct += correct
                total_samples += labels.size(0)

        total_loss += loss.item()
        num_batches += 1

        # Update progress bar
        if uses_regression:
            progress_bar.set_postfix({'loss': loss.item()})
        else:
            progress_bar.set_postfix({'loss': loss.item(), 'acc': correct / labels.size(0)})

        global_step += 1

        # Log to wandb
        if config.wandb_project and config.log_steps > 0 and global_step % config.log_steps == 0:
            if uses_regression:
                batch_metrics = _compute_regression_metrics(avg_reward, target)
                phase_metrics = {
                    f'phase_{phase_name}/rm_train/loss': loss.item(),
                    f'phase_{phase_name}/rm_train/reward_target_corr': batch_metrics['reward_target_corr'],
                    f'phase_{phase_name}/rm_train/reward_target_mae': batch_metrics['reward_target_mae'],
                    f'phase_{phase_name}/rm_train/reward_mean': batch_metrics['reward_mean'],
                    f'phase_{phase_name}/rm_train/reward_std': batch_metrics['reward_std'],
                    f'phase_{phase_name}/rm_train/target_mean': batch_metrics['target_mean'],
                    f'phase_{phase_name}/rm_train/target_std': batch_metrics['target_std'],
                    f'phase_{phase_name}/rm_train/target_min': batch_metrics['target_min'],
                    f'phase_{phase_name}/rm_train/target_max': batch_metrics['target_max'],
                    'global_step': global_step
                }
            else:
                phase_metrics = {
                    f'phase_{phase_name}/rm_train/loss': loss.item(),
                    f'phase_{phase_name}/rm_train/accuracy': correct / labels.size(0),
                    'global_step': global_step
                }
                for idx in rm_layer_indices:
                    layer_preds = _binary_preds(rewards[idx])
                    layer_acc = (layer_preds == labels.long()).sum().item() / labels.size(0)
                    phase_metrics[f'phase_{phase_name}/rm_train/accuracy/layer_{idx}'] = layer_acc

            # Log per-layer instantaneous and rolling average metrics
            for layer_idx in rm_layer_indices:
                # Instantaneous RM reward (latest value)
                rm_reward_latest = metrics_tracker.rm_rewards.get(layer_idx)
                if rm_reward_latest and len(rm_reward_latest) > 0:
                    phase_metrics[f'phase_{phase_name}/rm_reward_instant/layer_{layer_idx}'] = rm_reward_latest[-1]

                # Rolling average RM reward
                rm_reward_avg = metrics_tracker.get_rm_reward_avg(layer_idx)
                if rm_reward_avg is not None:
                    phase_metrics[f'phase_{phase_name}/rm_reward_avg/layer_{layer_idx}'] = rm_reward_avg

                # Instantaneous RM loss (latest value)
                rm_loss_latest = metrics_tracker.rm_losses.get(layer_idx)
                if rm_loss_latest and len(rm_loss_latest) > 0:
                    phase_metrics[f'phase_{phase_name}/rm_loss_instant/layer_{layer_idx}'] = rm_loss_latest[-1]

                # Rolling average RM loss
                rm_loss_avg = metrics_tracker.get_rm_loss_avg(layer_idx)
                if rm_loss_avg is not None:
                    phase_metrics[f'phase_{phase_name}/rm_loss_avg/layer_{layer_idx}'] = rm_loss_avg

            # Log global German sentence logprob (instantaneous and rolling average)
            if len(metrics_tracker.de_logprobs) > 0:
                phase_metrics[f'phase_{phase_name}/de_logprob_instant'] = metrics_tracker.de_logprobs[-1]
            de_logprob_avg = metrics_tracker.get_de_logprob_avg()
            if de_logprob_avg is not None:
                phase_metrics[f'phase_{phase_name}/de_logprob_avg'] = de_logprob_avg

            # Log per-component gradient norms (comprehensive wandb, light console)
            if grad_norms:
                for (layer_idx, comp_name), gn in grad_norms.items():
                    phase_metrics[f'phase_{phase_name}/grad_norm/{comp_name}/layer_{layer_idx}'] = gn

                # Log gate statistics and effective temperature to wandb
                for layer_idx in rm_layer_indices:
                    rm = reward_models.get_rm(layer_idx)
                    if isinstance(rm, CrossAttentionRM):
                        # Gate stats only exist when using sigmoid gating (not softmax)
                        if hasattr(rm, 'last_gate_mean'):
                            phase_metrics[f'phase_{phase_name}/gate_mean/layer_{layer_idx}'] = rm.last_gate_mean.item()
                            phase_metrics[f'phase_{phase_name}/gate_std/layer_{layer_idx}'] = rm.last_gate_std.item()
                            phase_metrics[f'phase_{phase_name}/gate_sparsity/layer_{layer_idx}'] = rm.last_gate_sparsity.item()
                        # Log effective temperature (cached from last forward pass)
                        if rm.last_effective_log_temp is not None:
                            phase_metrics[f'phase_{phase_name}/effective_log_temp/layer_{layer_idx}'] = rm.last_effective_log_temp.item()
                        # Log qk_direct auxiliary contrastive loss (if active)
                        if layer_idx in score_contrastive_losses:
                            phase_metrics[f'phase_{phase_name}/score_contrastive_loss/layer_{layer_idx}'] = score_contrastive_losses[layer_idx]

                # Light console summary: one line per layer with all components
                for layer_idx in rm_layer_indices:
                    parts = []
                    for comp_name in ['q_proj', 'k_proj', 'v_proj',
                                      'token_comparator', 'alignment_head',
                                      'temp_raw']:
                        gn = grad_norms.get((layer_idx, comp_name))
                        if gn is not None:
                            parts.append(f"{comp_name}={gn:.2e}")
                    if parts:
                        logger.info(f"[Grad L{layer_idx}] {', '.join(parts)}")

            wandb.log(phase_metrics, step=global_step)

        # === Log batch input pairs, labels, RM internals, and model outputs at log_steps ===
        if tokenizer is not None and config.log_steps > 0 and global_step % config.log_steps == 0:
            num_to_log = min(2, de_input_ids.size(0))
            logger.info(f"\n{'='*80}")
            logger.info(f"[Step {global_step}] Phase {phase_name} - RM Debug Samples")
            logger.info(f"{'='*80}")

            for i in range(num_to_log):
                if uses_regression:
                    label_str = f"target={target[i].item():.4f}"
                else:
                    label_str = "PARALLEL" if labels[i].item() > 0.5 else "NON-PARALLEL"
                de_valid_len = int(de_attention_mask[i].sum().item())
                en_valid_len = int(en_attention_mask[i].sum().item())

                # Decode text
                de_text = tokenizer.decode(de_input_ids[i, :de_valid_len].tolist(), skip_special_tokens=True)
                en_text = tokenizer.decode(en_input_ids[i, :en_valid_len].tolist(), skip_special_tokens=True)

                logger.info(f"\n--- Sample {i+1} (label={label_str}) ---")
                logger.info(f"[{config.src_lang_name}]: {de_text[:300]}{'...' if len(de_text) > 300 else ''}")
                logger.info(f"[English]: {en_text[:300]}{'...' if len(en_text) > 300 else ''}")

                # Per-layer RM diagnostics (cross-attention only)
                for layer_idx in rm_layer_indices:
                    rm = reward_models.get_rm(layer_idx)
                    r = rewards[layer_idx][i].item()
                    if uses_regression:
                        logger.info(f"  [Layer {layer_idx}] Reward: {r:.4f}  |abs error|: {abs(r - target[i].item()):.4f}")
                    else:
                        logger.info(f"  [Layer {layer_idx}] Reward: {r:.4f}")

                    if isinstance(rm, CrossAttentionRM) and rm.last_attention_weights is not None:
                        # (1) Cross-attention weights: show top-3 attended EN tokens per DE token.
                        if True:
                            attn_w = rm.last_attention_weights[i]  # [seq_de, seq_en]
                            de_tokens = [tokenizer.decode([tid]) for tid in de_input_ids[i, :de_valid_len].tolist()]
                            en_tokens = [tokenizer.decode([tid]) for tid in en_input_ids[i, :en_valid_len].tolist()]
                            # Show first 8 DE tokens to keep output manageable
                            show_de = min(8, de_valid_len)
                            attn_lines = []
                            for t in range(show_de):
                                weights_valid = attn_w[t, :en_valid_len]
                                top_vals, top_idx = weights_valid.topk(min(3, en_valid_len))
                                top_strs = [f"'{en_tokens[j]}'({v:.3f})" for j, v in zip(top_idx.tolist(), top_vals.tolist())]
                                attn_lines.append(f"    '{de_tokens[t]}' -> {', '.join(top_strs)}")
                            logger.info(f"  [Attention] (first {show_de} DE tokens):")
                            for line in attn_lines:
                                logger.info(line)

                        # (2) Distance between attended value and direct German value
                        diff_norm = rm.last_diff_norm[i, :de_valid_len]  # [valid_de]
                        logger.info(f"  [Value Distance] mean={diff_norm.mean():.4f}, "
                                    f"std={diff_norm.std():.4f}, "
                                    f"min={diff_norm.min():.4f}, max={diff_norm.max():.4f}")

                        # (3) Token comparator output magnitude
                        comp = rm.last_token_comparison[i, :de_valid_len]  # [valid_de, comparison_dim]
                        comp_norms = comp.norm(dim=-1)  # [valid_de]
                        logger.info(f"  [Comparator Mag] mean={comp_norms.mean():.4f}, "
                                    f"std={comp_norms.std():.4f}, "
                                    f"min={comp_norms.min():.4f}, max={comp_norms.max():.4f}")

                        # (4) Reward already printed above

            logger.info(f"{'='*80}")

            log_generation_samples(
                model=model,
                tokenizer=tokenizer,
                de_input_ids=de_input_ids,
                de_attention_mask=de_attention_mask,
                en_input_ids=en_input_ids,
                en_attention_mask=en_attention_mask,
                de_logits=de_logits,
                logger=logger,
                global_step=global_step,
                phase_name=phase_name,
                de_completions=None,
                en_completions=None,
                num_samples=2,
                max_new_tokens=config.log_max_new_tokens
            )

        # === Generate attention visualization at eval_steps (for cross-attention RMs) ===
        if (tokenizer is not None and
            config.num_viz_attention > 0 and
            config.eval_steps > 0 and
            global_step % config.eval_steps == 0 and
            reward_models.uses_cross_attention() and
            config.viz_log_dir):

            # Determine which layers to visualize
            viz_layers = config.viz_layers if config.viz_layers else rm_layer_indices
            valid_viz_layers = [l for l in viz_layers if l in rm_layer_indices]

            if len(valid_viz_layers) < len(viz_layers):
                invalid = set(viz_layers) - set(valid_viz_layers)
                logger.warning(f"viz_layers {invalid} not in rm_layer_indices, ignoring")

            if valid_viz_layers:
                # Clamp num_viz_attention to batch size
                batch_size = de_input_ids.size(0)
                num_viz = min(config.num_viz_attention, batch_size)
                if config.num_viz_attention > batch_size:
                    logger.warning(f"num_viz_attention ({config.num_viz_attention}) > batch_size ({batch_size}), using {batch_size}")

                # Collect attention samples (rewards already computed, attention stored)
                samples = collect_attention_samples(
                    tokenizer=tokenizer,
                    de_input_ids=de_input_ids,
                    en_input_ids=en_input_ids,
                    de_mask=de_attention_mask,
                    en_mask=en_attention_mask,
                    reward_models=reward_models,
                    viz_layers=valid_viz_layers,
                    num_samples=num_viz,
                    labels=labels  # Phase A has labels
                )

                # Fill in rewards from the current batch
                for sample_idx, sample in enumerate(samples):
                    for layer_idx in valid_viz_layers:
                        if layer_idx in rewards:
                            sample['reward'][layer_idx] = rewards[layer_idx][sample_idx].item()

                # Generate HTML
                viz_path = Path(config.viz_log_dir) / f"attention_{phase_name}_step_{global_step}.html"
                generate_attention_html_report(samples, viz_path, phase_name, epoch, global_step)
                logger.info(f"Generated attention visualization: {viz_path}")

    # Clean up
    extractor.clear()

    avg_loss = total_loss / max(num_batches, 1)
    if uses_regression:
        epoch_metrics = _compute_regression_metrics(torch.cat(all_rewards), torch.cat(all_targets))
        logger.info(
            f"RM Training ({rm_loss_type}) - Loss: {avg_loss:.4f}, "
            f"reward_target_corr: {epoch_metrics['reward_target_corr']:.4f}, "
            f"reward_target_mae: {epoch_metrics['reward_target_mae']:.4f}"
        )
        metrics = {'loss': avg_loss, 'accuracy': 0.0, **epoch_metrics}
    else:
        accuracy = total_correct / max(total_samples, 1)
        accuracy_per_layer = {idx: total_correct_per_layer[idx] / max(total_samples, 1) for idx in rm_layer_indices}
        logger.info(f"RM Training - Loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}")
        metrics = {'loss': avg_loss, 'accuracy': accuracy}
        metrics.update({f'accuracy/layer_{idx}': acc for idx, acc in accuracy_per_layer.items()})
    return global_step, avg_loss, metrics


def log_generation_samples(
    model: nn.Module,
    tokenizer,
    de_input_ids: torch.Tensor,
    de_attention_mask: torch.Tensor,
    en_input_ids: torch.Tensor,
    en_attention_mask: torch.Tensor,
    de_logits: torch.Tensor,
    logger: logging.Logger,
    global_step: int,
    phase_name: str,
    de_completions: List[str] = None,
    en_completions: List[str] = None,
    num_samples: int = 2,
    max_new_tokens: int = 20
):
    """
    Log input samples and what the model predicts as next tokens.

    Uses the logits from the forward pass (no separate forward pass needed).
    Also generates a short continuation using the model's generate() method.

    Args:
        model: Transformer model
        tokenizer: Tokenizer for decoding
        de_input_ids: German input IDs [batch, seq_len]
        de_attention_mask: German attention mask [batch, seq_len]
        en_input_ids: English input IDs [batch, seq_len]
        en_attention_mask: English attention mask [batch, seq_len]
        de_logits: Logits from forward pass [batch, seq_len, vocab_size]
        logger: Logger instance
        global_step: Current global step
        phase_name: Phase name (B, C, etc.)
        de_completions: List of ground truth German completions (one per sample)
        en_completions: List of ground truth English completions (one per sample)
        num_samples: Number of samples to log from the batch
        max_new_tokens: Maximum tokens to generate for continuation
    """
    num_samples = min(num_samples, de_input_ids.size(0))

    logger.info(f"\n{'='*80}")
    logger.info(f"[Step {global_step}] Phase {phase_name} - Generation Samples")
    logger.info(f"{'='*80}")

    with torch.no_grad():
        for i in range(num_samples):
            de_valid_len = int(de_attention_mask[i].sum().item())
            en_valid_len = int(en_attention_mask[i].sum().item())

            logger.info(f"\n--- Sample {i+1} ---")

            # Decode original inputs
            if de_valid_len > 0:
                de_original = tokenizer.decode(de_input_ids[i, :de_valid_len].tolist(), skip_special_tokens=True)
            else:
                de_original = f"[EMPTY - first 10 token IDs: {de_input_ids[i, :10].tolist()}]"

            if en_valid_len > 0:
                en_original = tokenizer.decode(en_input_ids[i, :en_valid_len].tolist(), skip_special_tokens=True)
            else:
                en_original = f"[EMPTY - first 10 token IDs: {en_input_ids[i, :10].tolist()}]"

            logger.info(f"[DE Input]: {de_original[:300]}{'...' if len(de_original) > 300 else ''}")
            logger.info(f"[EN Input]: {en_original[:300]}{'...' if len(en_original) > 300 else ''}")

            # Show ground truth completion (label) if available
            if de_completions is not None and i < len(de_completions) and de_completions[i]:
                logger.info(f"[Ground Truth DE]: {de_completions[i][:200]}{'...' if len(de_completions[i]) > 200 else ''}")
            if en_completions is not None and i < len(en_completions) and en_completions[i]:
                logger.info(f"[Ground Truth EN]: {en_completions[i][:200]}{'...' if len(en_completions[i]) > 200 else ''}")

            # Get next token prediction from logits (reusing the forward pass)
            if de_valid_len > 0:
                last_logits = de_logits[i, de_valid_len - 1, :]  # [vocab_size]
                probs = F.softmax(last_logits, dim=-1)
                top_probs, top_indices = torch.topk(probs, k=5)

                top_tokens_str = ", ".join([
                    f"'{tokenizer.decode([idx])}' ({prob:.3f})"
                    for idx, prob in zip(top_indices.tolist(), top_probs.tolist())
                ])
                logger.info(f"[Next Token Prediction]: {top_tokens_str}")

            # Generate continuation using the model normally
            # Use only the valid (non-padded) portion of the input
            if de_valid_len > 0:
                input_for_gen = de_input_ids[i:i+1, :de_valid_len]
                try:
                    # Temporarily set model to eval mode for generation
                    was_training = model.training
                    model.eval()
                    generated_ids = model.generate(
                        input_for_gen,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,  # Greedy decoding
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                    if was_training:
                        model.train()
                    # Decode only the newly generated tokens
                    new_tokens = generated_ids[0, de_valid_len:]
                    continuation = tokenizer.decode(new_tokens, skip_special_tokens=True)
                    logger.info(f"[Model Continuation]: {continuation[:200]}{'...' if len(continuation) > 200 else ''}")
                except Exception as e:
                    logger.info(f"[Model Continuation]: Error during generation: {e}")
                    if was_training:
                        model.train()

    logger.info(f"{'='*80}\n")


def _eval_llm_alignment_on_dev(
    model, batches, layer_indices, reward_models, config, device
):
    """Compute mean alignment metric on dev_parallel batches. Higher = better.

    Uses the same logic as the training loss branch (Steps A+B), but without gradients
    and without probe penalties (those are a regularizer, not the alignment signal).
    Returns a scalar float (mean across layers and batches).
    """
    extractor = HiddenStateExtractor(
        model, layer_indices=layer_indices,
        compute_device=next(reward_models.parameters()).device,
    )
    extractor.register_hooks()
    total_metric = 0.0
    n_evals = 0
    model.eval()
    with torch.no_grad():
        for batch in batches:
            de_input_ids      = batch['de_input_ids'].to(device)
            de_attention_mask = batch['de_attention_mask'].to(device)
            en_input_ids      = batch['en_input_ids'].to(device)
            en_attention_mask = batch['en_attention_mask'].to(device)
            de_hiddens_list = extractor.extract(de_input_ids, de_attention_mask)
            en_hiddens_list = extractor.extract(en_input_ids, en_attention_mask)
            for i, layer_idx in enumerate(layer_indices):
                de_h = de_hiddens_list[i]
                en_h = en_hiddens_list[i]
                if config.loss_type == "direct":
                    z_src = _mean_pool_excl_bos(de_h, de_attention_mask)
                    z_en  = _mean_pool_excl_bos(en_h, en_attention_mask)
                    metric = F.cosine_similarity(z_src, z_en, dim=-1).mean().item()
                else:
                    rm = reward_models.get_rm(layer_idx)
                    reward = rm(de_h, en_h, de_attention_mask, en_attention_mask)
                    metric = reward.mean().item()
                total_metric += metric
                n_evals += 1
    extractor.clear()
    return total_metric / max(n_evals, 1)


def _dev_eval_early_stop_check(
    model, fixed_dev_parallel_batches, layer_indices, reward_models, config, device,
    global_step: int, dev_best_metric: float, dev_patience_counter: int,
    phase_label: str, logger: logging.Logger,
) -> Tuple[float, int, bool]:
    """Runs the step-level dev-parallel alignment check via _eval_llm_alignment_on_dev if due
    this step (config.eval_interval_steps), and returns
    (updated_dev_best_metric, updated_dev_patience_counter, should_stop). No-op (inputs
    unchanged, should_stop=False) if not due. Restores model.train() unless stopping.

    Replaces an identical ~18-line block that was previously duplicated verbatim in
    train_transformer_layers and train_phase_b1_rm_kl.
    """
    if not (fixed_dev_parallel_batches and config.eval_interval_steps > 0
            and global_step % config.eval_interval_steps == 0):
        return dev_best_metric, dev_patience_counter, False

    dev_metric = _eval_llm_alignment_on_dev(
        model, fixed_dev_parallel_batches, layer_indices, reward_models, config, device)
    logger.info(f"[LLM/{phase_label}] step {global_step} dev_alignment={dev_metric:.4f} "
                f"(best={dev_best_metric:.4f}, patience={dev_patience_counter}/{config.llm_dev_eval_patience})")
    should_stop = False
    if dev_metric > dev_best_metric + config.early_stopping_min_delta:
        dev_best_metric = dev_metric
        dev_patience_counter = 0
    else:
        dev_patience_counter += 1
        if dev_patience_counter >= config.llm_dev_eval_patience:
            logger.info(f"[LLM/{phase_label}] Dev early stop at step {global_step}")
            should_stop = True
    if not should_stop:
        model.train()  # restore train mode after eval
    return dev_best_metric, dev_patience_counter, should_stop




def train_transformer_layers(
    model: nn.Module,
    reward_models: Optional[LayerwiseRewardModels],
    dataloader: DataLoader,
    optimizers: Dict[int, torch.optim.Optimizer],
    device: str,
    config: 'TrainingConfig',
    trainable_layers: List[int],
    global_step: int,
    logger: logging.Logger,
    metrics_tracker: MetricsTracker,
    phase_name: str = "B",
    tokenizer=None,
    fixed_eval_samples: List[Dict] = None,
    epoch: int = 0,
    layer_snapshots: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,
    lm_head_optimizer: Optional[torch.optim.Optimizer] = None,
    fixed_dev_parallel_batches: list = None,
) -> Tuple[int, float, Dict, bool]:
    """
    Train specific transformer layers using reward signals with TRUE LOCAL LEARNING.

    Efficiency: ONE forward pass per batch, with detached inputs per trainable layer.
    Each layer's gradient flows only to that layer's parameters (not to previous layers).

    Args:
        model: Transformer model (specific layers trainable)
        reward_models: Frozen reward models
        dataloader: ParallelDataset dataloader
        optimizers: Dict mapping layer_idx to optimizer
        device: Device to train on
        config: Training configuration
        trainable_layers: List of layer indices to train
        global_step: Current global step
        logger: Logger
        metrics_tracker: Metrics tracker
        phase_name: Phase name for logging
        tokenizer: Tokenizer for decoding generated text (optional, for logging)
        fixed_eval_samples: Fixed samples for consistent eval generation logging (optional)

    Returns:
        Tuple of (updated_global_step, average_reward, metrics_dict)
    """
    tm = _get_text_model(model)

    # Set modes
    model.train()
    if reward_models is not None:
        reward_models.eval()
        set_requires_grad(reward_models, False)

    # Freeze all layers except trainable ones
    freeze_layers_except(model, trainable_layers, use_lora=config.use_lora)

    total_reward = 0
    layer_rewards = {idx: 0.0 for idx in trainable_layers}
    num_batches = 0

    # Step-level dev-parallel early stopping state
    dev_best_metric = -float('inf')
    dev_patience_counter = 0
    dev_early_stopped = False

    sampled_loader, max_batches = _sample_epoch_batches(dataloader, config, logger)

    progress_bar = tqdm(sampled_loader, desc=f"Training layers {trainable_layers}", total=max_batches)
    for batch in progress_bar:

        # Move to device
        de_input_ids = batch['de_input_ids'].to(device)
        de_attention_mask = batch['de_attention_mask'].to(device)
        en_input_ids = batch['en_input_ids'].to(device)
        en_attention_mask = batch['en_attention_mask'].to(device)

        # === Step 0 (NTP): Full forward+backward for NTP regularization ===
        ntp_saved_grads = {}   # {layer_idx: {param_name: grad_tensor}}
        ntp_grad_norms = {}    # {layer_idx: float}
        ntp_loss_value = None

        if config.ntp_loss_enabled:
            # Zero all grads before NTP pass
            for layer_idx in trainable_layers:
                optimizers[layer_idx].zero_grad()

            # Full forward pass with gradients (through frozen LM head to trainable layers)
            ntp_loss = compute_ntp_loss(model, de_input_ids, de_attention_mask)
            ntp_loss_value = ntp_loss.item()

            # Backward: gradients flow through frozen layers/LM head to trainable layers
            ntp_loss.backward()

            # Save per-layer NTP gradients and compute norms
            for layer_idx in trainable_layers:
                layer = tm.layers[layer_idx]
                ntp_saved_grads[layer_idx] = {}
                for name, p in layer.named_parameters():
                    if p.grad is not None:
                        ntp_saved_grads[layer_idx][name] = p.grad.clone()
                ntp_grad_norms[layer_idx] = compute_param_grad_norm(layer)

                # Track NTP loss per layer (same value, but tracked per-layer for consistency)
                metrics_tracker.update_ntp_loss(layer_idx, ntp_loss_value)

            # Step LM head with NTP gradients (before zeroing layer grads)
            if lm_head_optimizer is not None:
                torch.nn.utils.clip_grad_norm_(model.lm_head.parameters(), config.max_grad_norm)
                lm_head_optimizer.step()
                lm_head_optimizer.zero_grad()

            # Zero grads before alignment pass
            for layer_idx in trainable_layers:
                optimizers[layer_idx].zero_grad()

        # === Step 1: Extract English hidden states (completely frozen reference) ===
        # keep_layers=trainable_layers: only the layers this call actually indexes below
        # (en_hiddens[layer_idx] for layer_idx in trainable_layers) need to be retained —
        # storing every one of the model's layers here would waste a
        # [batch, seq_len, hidden_dim] tensor per unused layer.
        with torch.no_grad():
            _, en_hiddens = extract_hidden_states_with_local_gradients(
                model, en_input_ids, en_attention_mask,
                trainable_layers=[],  # No trainable layers for English
                compute_device=config.compute_device,
                keep_layers=trainable_layers,
            )

        # === Step 2: Compute German logprob (and logits only when about to log) ===
        # de_logits is [batch, seq, vocab] ~2 GiB; computing it every batch wastes
        # that memory for the entire batch on the 95% of steps that don't log.
        # global_step is incremented after this step; use +1 to match the log condition
        _need_logits = (tokenizer is not None and config.log_steps > 0
                        and (global_step + 1) % config.log_steps == 0)
        with torch.no_grad():
            if _need_logits:
                german_logprob, de_logits = compute_sentence_logprob_and_logits(
                    model, de_input_ids, de_attention_mask)
            else:
                german_logprob = compute_sentence_logprob(model, de_input_ids, de_attention_mask)
                de_logits = None

        # === Step 3: ONE forward pass through German with local gradient setup ===
        # This is the key efficiency gain: single forward pass for all layers!
        # de_all_hiddens (all NON-trainable layers) is never read below — keep_layers=[]
        # so only the trainable layers get stored (free, shared storage with
        # de_trainable_outputs), avoiding a wasted [batch, seq_len, hidden_dim] tensor per
        # non-trainable layer.
        de_trainable_outputs, de_all_hiddens = extract_hidden_states_with_local_gradients(
            model, de_input_ids, de_attention_mask,
            trainable_layers=trainable_layers,
            compute_device=config.compute_device,
            keep_layers=[],
        )

        # === Step 4: Local backward pass for each trainable layer ===
        # Each layer trains independently; gradients don't cross layer boundaries
        for layer_idx in trainable_layers:
            optimizer = optimizers[layer_idx]
            optimizer.zero_grad()

            # Get hidden states for this layer
            # de_trainable_outputs[layer_idx] has gradient connection to layer_idx params ONLY
            # (input was detached, so gradient stops at this layer)
            de_hidden = de_trainable_outputs[layer_idx]
            en_hidden = en_hiddens[layer_idx]

            de_for_loss, en_for_loss = de_hidden, en_hidden

            # Step B: primary alignment loss — RM or direct cosine similarity
            if config.loss_type == "direct":
                z_src  = _mean_pool_excl_bos(de_for_loss, de_attention_mask)
                z_en   = _mean_pool_excl_bos(en_for_loss, en_attention_mask).detach()
                loss   = -F.cosine_similarity(z_src, z_en, dim=-1).mean()
                reward = -loss.detach().unsqueeze(0).unsqueeze(-1)  # for metrics compat
            else:  # "rm"
                rm     = reward_models.get_rm(layer_idx)
                reward = rm(de_for_loss, en_for_loss, de_attention_mask, en_attention_mask)
                if getattr(config, 'rm_loss_type', 'bce') == 'competence_gap':
                    # RM predicts (en_lp - src_lp) / en_lp: negative = src lags EN, positive = src >= EN.
                    # relu(-reward) gives gradient when reward < 0 (src lagging), zero at parity or better.
                    loss = F.relu(-reward).mean()
                elif getattr(config, 'rm_loss_type', 'bce') == 'direct_logprob':
                    # RM predicts the completion's own logprob directly (upper-bounded at 0,
                    # more negative = worse). No hinge needed — higher is always strictly better.
                    loss = -reward.mean()
                else:
                    loss = -reward.mean()

            # Backward: gradient flows loss → RM → de_hidden → layer_idx parameters → STOP
            # Gradients DON'T flow to previous layers because input was detached!
            loss.backward()

            # Combine alignment gradients with NTP gradients
            layer = tm.layers[layer_idx]

            if config.ntp_loss_enabled and layer_idx in ntp_saved_grads:
                align_grad_norm = compute_param_grad_norm(layer)
                ntp_norm = ntp_grad_norms[layer_idx]

                if ntp_norm > 1e-8 and align_grad_norm > 1e-8:
                    ntp_scale = (align_grad_norm / ntp_norm) * config.ntp_coeff

                    # Add scaled NTP gradients to alignment gradients
                    for name, p in layer.named_parameters():
                        if p.grad is not None and name in ntp_saved_grads[layer_idx]:
                            p.grad.add_(ntp_saved_grads[layer_idx][name], alpha=ntp_scale)

                # Track gradient norm metrics
                metrics_tracker.update_ntp_grad_norm(layer_idx, ntp_norm)
                metrics_tracker.update_align_grad_norm(layer_idx, align_grad_norm)
                if ntp_norm > 1e-8:
                    metrics_tracker.update_grad_norm_ratio(layer_idx, align_grad_norm / ntp_norm)

            # Gradient clipping for this layer only (on combined gradients)
            torch.nn.utils.clip_grad_norm_(layer.parameters(), config.max_grad_norm)

            # Update this layer
            optimizer.step()

            # Track metrics
            with torch.no_grad():
                mean_reward = reward.mean().item()
                layer_rewards[layer_idx] += mean_reward

                # Track per-layer RM reward
                metrics_tracker.update_rm_reward(layer_idx, mean_reward)

                # Track German logprob for this layer
                metrics_tracker.update_transformer_logprob(layer_idx, german_logprob)

        # Track total reward
        with torch.no_grad():
            batch_avg_reward = sum([layer_rewards[idx] for idx in trainable_layers]) / len(trainable_layers)
            total_reward += batch_avg_reward

        num_batches += 1

        # Update progress bar
        progress_bar.set_postfix({'avg_reward': batch_avg_reward / num_batches})

        global_step += 1

        # Step-level dev-parallel early stopping
        dev_best_metric, dev_patience_counter, dev_early_stopped = _dev_eval_early_stop_check(
            model, fixed_dev_parallel_batches, trainable_layers, reward_models, config, device,
            global_step, dev_best_metric, dev_patience_counter, phase_name, logger)
        if dev_early_stopped:
            break

        # Log to wandb
        if config.wandb_project and config.log_steps > 0 and global_step % config.log_steps == 0:
            phase_metrics = {
                f'phase_{phase_name}/transformer_avg_reward': batch_avg_reward,
                'global_step': global_step
            }

            # Log per-layer instantaneous and rolling average metrics
            for layer_idx in trainable_layers:
                # Instantaneous RM reward (latest value)
                rm_reward_latest = metrics_tracker.rm_rewards.get(layer_idx)
                if rm_reward_latest and len(rm_reward_latest) > 0:
                    phase_metrics[f'phase_{phase_name}/rm_reward_instant/layer_{layer_idx}'] = rm_reward_latest[-1]

                # Rolling average RM reward
                rm_reward_avg = metrics_tracker.get_rm_reward_avg(layer_idx)
                if rm_reward_avg is not None:
                    phase_metrics[f'phase_{phase_name}/rm_reward_avg/layer_{layer_idx}'] = rm_reward_avg

                # Instantaneous German logprob (latest value)
                logprob_latest = metrics_tracker.transformer_logprobs.get(layer_idx)
                if logprob_latest and len(logprob_latest) > 0:
                    phase_metrics[f'phase_{phase_name}/german_logprob_instant/layer_{layer_idx}'] = logprob_latest[-1]

                # Rolling average German logprob
                logprob_avg = metrics_tracker.get_transformer_logprob_avg(layer_idx)
                if logprob_avg is not None:
                    phase_metrics[f'phase_{phase_name}/german_logprob_avg/layer_{layer_idx}'] = logprob_avg

                # NTP regularization metrics
                if config.ntp_loss_enabled:
                    ntp_loss_latest = metrics_tracker.ntp_losses.get(layer_idx)
                    if ntp_loss_latest and len(ntp_loss_latest) > 0:
                        phase_metrics[f'phase_{phase_name}/ntp_loss_instant/layer_{layer_idx}'] = ntp_loss_latest[-1]

                    ntp_loss_avg = metrics_tracker.get_ntp_loss_avg(layer_idx)
                    if ntp_loss_avg is not None:
                        phase_metrics[f'phase_{phase_name}/ntp_loss_avg/layer_{layer_idx}'] = ntp_loss_avg

                    ntp_gn = metrics_tracker.ntp_grad_norms.get(layer_idx)
                    if ntp_gn and len(ntp_gn) > 0:
                        phase_metrics[f'phase_{phase_name}/ntp_grad_norm/layer_{layer_idx}'] = ntp_gn[-1]

                    align_gn = metrics_tracker.align_grad_norms.get(layer_idx)
                    if align_gn and len(align_gn) > 0:
                        phase_metrics[f'phase_{phase_name}/align_grad_norm/layer_{layer_idx}'] = align_gn[-1]

                    ratio = metrics_tracker.grad_norm_ratios.get(layer_idx)
                    if ratio and len(ratio) > 0:
                        phase_metrics[f'phase_{phase_name}/grad_norm_ratio/layer_{layer_idx}'] = ratio[-1]

            # Log global NTP loss (same for all layers in a batch)
            if config.ntp_loss_enabled and ntp_loss_value is not None:
                phase_metrics[f'phase_{phase_name}/ntp_loss'] = ntp_loss_value


            wandb.log(phase_metrics, step=global_step)

        # === Log batch generation samples at log_steps ===
        # Reuses de_logits from the forward pass above (no extra forward pass)
        if tokenizer is not None and config.log_steps > 0 and global_step % config.log_steps == 0:
            log_generation_samples(
                model=model,
                tokenizer=tokenizer,
                de_input_ids=de_input_ids,
                de_attention_mask=de_attention_mask,
                en_input_ids=en_input_ids,
                en_attention_mask=en_attention_mask,
                de_logits=de_logits,
                logger=logger,
                global_step=global_step,
                phase_name=phase_name,
                de_completions=None,
                en_completions=None,
                num_samples=2,
                max_new_tokens=config.log_max_new_tokens
            )

        # de_logits (when not None) holds a full [batch, seq_len, vocab_size] tensor. It's
        # reassigned every iteration (either a fresh tensor or None), so without this del it
        # would otherwise survive one extra iteration past its use here — same lazy-
        # reassignment pattern fixed elsewhere in this file, just rarer (only on iterations
        # where _need_logits was True).
        del de_logits

        # === Log fixed eval generation samples at eval_steps ===
        if tokenizer is not None and fixed_eval_samples is not None and config.eval_steps > 0 and global_step % config.eval_steps == 0:
            logger.info(f"\n{'#'*80}")
            logger.info(f"[Step {global_step}] EVAL Generation Samples (Fixed Samples for Comparison)")
            logger.info(f"{'#'*80}")

            for sample_idx, eval_sample in enumerate(fixed_eval_samples[:3]):  # Limit to 3 fixed samples
                # Move to device
                eval_de_input_ids = eval_sample['de_input_ids'].unsqueeze(0).to(device)
                eval_de_attention_mask = eval_sample['de_attention_mask'].unsqueeze(0).to(device)
                eval_en_input_ids = eval_sample['en_input_ids'].unsqueeze(0).to(device)
                eval_en_attention_mask = eval_sample['en_attention_mask'].unsqueeze(0).to(device)

                # Get logits for this eval sample
                with torch.no_grad():
                    _, eval_de_logits = compute_sentence_logprob_and_logits(
                        model, eval_de_input_ids, eval_de_attention_mask
                    )

                log_generation_samples(
                    model=model,
                    tokenizer=tokenizer,
                    de_input_ids=eval_de_input_ids,
                    de_attention_mask=eval_de_attention_mask,
                    en_input_ids=eval_en_input_ids,
                    en_attention_mask=eval_en_attention_mask,
                    de_logits=eval_de_logits,
                    logger=logger,
                    global_step=global_step,
                    phase_name=f"{phase_name}_eval_{sample_idx+1}",
                    de_completions=None,
                    en_completions=None,
                    num_samples=1,
                    max_new_tokens=config.log_max_new_tokens
                )
                del eval_de_logits

            logger.info(f"{'#'*80}\n")

        # === Generate attention visualization at eval_steps (for cross-attention RMs) ===
        if (config.num_viz_attention > 0 and
            config.eval_steps > 0 and
            global_step % config.eval_steps == 0 and
            reward_models.uses_cross_attention() and
            config.viz_log_dir):

            # Determine which layers to visualize
            viz_layers = config.viz_layers if config.viz_layers else trainable_layers
            valid_viz_layers = [l for l in viz_layers if l in trainable_layers]

            if len(valid_viz_layers) < len(viz_layers):
                invalid = set(viz_layers) - set(valid_viz_layers)
                logger.warning(f"viz_layers {invalid} not in trainable_layers, ignoring")

            if valid_viz_layers:
                # Clamp num_viz_attention to batch size
                batch_size = de_input_ids.size(0)
                num_viz = min(config.num_viz_attention, batch_size)
                if config.num_viz_attention > batch_size:
                    logger.warning(f"num_viz_attention ({config.num_viz_attention}) > batch_size ({batch_size}), using {batch_size}")

                # Collect attention samples (rewards already computed, attention stored)
                # Need to get rewards from the last forward pass
                samples = collect_attention_samples(
                    tokenizer=tokenizer,
                    de_input_ids=de_input_ids,
                    en_input_ids=en_input_ids,
                    de_mask=de_attention_mask,
                    en_mask=en_attention_mask,
                    reward_models=reward_models,
                    viz_layers=valid_viz_layers,
                    num_samples=num_viz,
                    labels=None  # Phase B/C doesn't have labels
                )

                # Fill in rewards from the last computation
                for sample in samples:
                    for layer_idx in valid_viz_layers:
                        if layer_idx in layer_rewards:
                            sample['reward'][layer_idx] = layer_rewards.get(layer_idx, 0.0) / max(1, num_batches)

                # Generate HTML
                viz_path = Path(config.viz_log_dir) / f"attention_{phase_name}_step_{global_step}.html"
                generate_attention_html_report(samples, viz_path, phase_name, epoch, global_step)
                logger.info(f"Generated attention visualization: {viz_path}")

    avg_reward = total_reward / num_batches
    avg_layer_rewards = {idx: layer_rewards[idx] / num_batches for idx in trainable_layers}

    logger.info(f"Transformer Training (layers {trainable_layers}) - Avg Reward: {avg_reward:.4f}")

    return global_step, avg_reward, {'avg_reward': avg_reward, 'layer_rewards': avg_layer_rewards}, dev_early_stopped




def train_phase_b1_rm_kl(
    model: nn.Module,
    reward_models: LayerwiseRewardModels,
    dataloader: DataLoader,
    layer_optimizers: Dict[int, torch.optim.Optimizer],
    device: str,
    config: 'TrainingConfig',
    train_layers: List[int],
    num_layers: int,
    global_step: int,
    logger: logging.Logger,
    metrics_tracker: MetricsTracker,
    reference_state: Dict,
    epoch: int = 0,
    fixed_dev_parallel_batches: list = None,
) -> Tuple[int, float, Dict, bool]:
    """Phase B1: cumulative RM + vocab-KL training, completion positions only.

    Single forward pass (no per-layer detach) through layers 0..K, where K =
    max(train_layers) (or every layer, if config.full_update_for_KL) — this is what makes
    the gradient cumulative: layer k's parameters receive gradient contributions from every
    RM at or above layer k, via plain backprop (deep-supervision / multi-exit pattern), with
    no manual gradient bookkeeping. RM and KL share this one forward pass — RM reads hidden
    states at each RM layer, KL reads the final logits — and both are masked to completion
    positions only (never the prompt), on both the source and English sides.

    Whether layers beyond K actually get updated is controlled entirely by which layers are
    unfrozen (requires_grad) going in: if full_update_for_KL is False, those layers are never
    unfrozen, so no gradient is ever computed or stored for them (not merely "computed but
    discarded" — autograd skips accumulating .grad for any param with requires_grad=False),
    and their optimizers are simply never touched here, leaving Adam's momentum buffers
    exactly as Phase B2 (or a prior epoch) left them.
    """
    tm = _get_text_model(model)
    max_rm_layer = max(train_layers)
    unfreeze_range = list(range(num_layers)) if config.full_update_for_KL else list(range(max_rm_layer + 1))

    model.train()
    reward_models.eval()
    set_requires_grad(reward_models, False)
    freeze_layers_except(model, unfreeze_range, use_lora=config.use_lora)

    # Hook-based extraction (mirrors Phase A's HiddenStateExtractor) instead of
    # output_hidden_states=True: HF's forward would otherwise materialize a Python
    # reference to every one of the model's ~28-32 layers' hidden states in
    # outputs.hidden_states, when only train_layers' entries are ever read below. Gradient
    # still flows through normally — register_hooks()'s .to(compute_device) is a
    # no-op/differentiable copy, not a detach.
    de_extractor = HiddenStateExtractor(
        model, layer_indices=train_layers, compute_device=config.compute_device,
    )
    de_extractor.register_hooks()

    total_reward = 0.0
    layer_rewards = {idx: 0.0 for idx in train_layers}
    num_batches = 0

    dev_best_metric = -float('inf')
    dev_patience_counter = 0
    dev_early_stopped = False

    sampled_loader, max_batches = _sample_epoch_batches(dataloader, config, logger)

    progress_bar = tqdm(sampled_loader, desc=f"Phase B1 (RM+KL) layers 0..{max_rm_layer}", total=max_batches)
    for batch in progress_bar:
        if config.prompt_completion_format:
            de_input_ids      = batch['de_input_ids'].to(device)
            de_attention_mask = batch['de_attention_mask'].to(device)
            de_completion_mask = batch['de_completion_mask'].to(device)
        else:
            de_input_ids      = batch['src_input_ids'].to(device)
            de_attention_mask = batch['src_attention_mask'].to(device)
            de_completion_mask = batch['src_completion_mask'].to(device)
        en_input_ids       = batch['en_input_ids'].to(device)
        en_attention_mask  = batch['en_attention_mask'].to(device)
        en_completion_mask = batch['en_completion_mask'].to(device)

        # English side: frozen reference, no grad, same completion-only content on both sides.
        # keep_layers=train_layers: only the RM layers indexed below need to be retained.
        with torch.no_grad():
            _, en_hiddens = extract_hidden_states_with_local_gradients(
                model, en_input_ids, en_attention_mask, trainable_layers=[],
                compute_device=config.compute_device,
                keep_layers=train_layers,
            )

        # Shared forward pass for RM (hidden states) and KL (logits) — one call, fully
        # connected graph (no detach), so gradient flows from every exit point (each RM,
        # and the final logits) all the way back through layers 0..max_rm_layer.
        # de_extractor's hooks capture only train_layers' hidden states (already normalized
        # to compute_device by the hook itself), instead of HF materializing every layer's
        # via output_hidden_states=True. outputs.logits is already on compute_device (it's
        # the lm_head's own output).
        de_hidden_list, outputs = de_extractor.extract(de_input_ids, de_attention_mask, return_outputs=True)
        de_logits = outputs.logits
        de_hidden_by_layer = dict(zip(train_layers, de_hidden_list))

        rm_losses = []
        rewards_by_layer = {}
        for layer_idx in train_layers:
            rm = reward_models.get_rm(layer_idx)
            reward = rm(de_hidden_by_layer[layer_idx], en_hiddens[layer_idx],
                        de_completion_mask, en_completion_mask)
            rewards_by_layer[layer_idx] = reward
            rm_loss_type = getattr(config, 'rm_loss_type', 'bce')
            if rm_loss_type == 'competence_gap':
                rm_loss = F.relu(-reward).mean()
            else:  # direct_logprob, bce, or unspecified — higher reward is always better
                rm_loss = -reward.mean()
            rm_losses.append(rm_loss)
        rm_loss_sum = sum(rm_losses)

        ref_logits = get_reference_logits(model, de_input_ids, de_attention_mask, reference_state,
                                           compute_device=config.compute_device)
        kl_loss = compute_forward_kl_loss(de_logits, ref_logits, de_completion_mask)

        # outputs/de_logits/de_hidden_by_layer/ref_logits (each holding a full
        # [batch, seq_len, vocab_size]-scale tensor) are no longer needed past this point —
        # autograd's internal graph (used by total_loss.backward() below) keeps whatever it
        # needs independently of these Python references, so deleting them here is safe and
        # frees the memory before backward()/optimizer.step() instead of leaving them resident
        # (via Python's lazy reassignment) through the rest of this iteration and into the
        # start of the next one's forward pass — the same bug pattern found and fixed in
        # train_reward_models's debug-tracking block.
        del outputs, de_logits, de_hidden_by_layer, de_hidden_list, ref_logits

        total_loss = rm_loss_sum + config.kl_coeff * kl_loss

        for idx in unfreeze_range:
            layer_optimizers[idx].zero_grad()
        total_loss.backward()
        for idx in unfreeze_range:
            torch.nn.utils.clip_grad_norm_(tm.layers[idx].parameters(), config.max_grad_norm)
            layer_optimizers[idx].step()

        with torch.no_grad():
            for layer_idx in train_layers:
                mean_reward = rewards_by_layer[layer_idx].mean().item()
                layer_rewards[layer_idx] += mean_reward
                metrics_tracker.update_rm_reward(layer_idx, mean_reward)
            metrics_tracker.update_kl_loss(kl_loss.item())

        num_batches += 1
        batch_avg_reward = sum(layer_rewards[idx] for idx in train_layers) / len(train_layers)
        total_reward += batch_avg_reward
        progress_bar.set_postfix({'avg_reward': batch_avg_reward / num_batches, 'kl': kl_loss.item()})

        global_step += 1

        # Step-level dev-parallel early stopping (reuses the existing odd/even-path helper)
        dev_best_metric, dev_patience_counter, dev_early_stopped = _dev_eval_early_stop_check(
            model, fixed_dev_parallel_batches, train_layers, reward_models, config, device,
            global_step, dev_best_metric, dev_patience_counter, "B1", logger)
        if dev_early_stopped:
            break

        if config.wandb_project and config.log_steps > 0 and global_step % config.log_steps == 0:
            phase_metrics = {
                'phase_B1/kl_loss_instant': kl_loss.item(),
                'global_step': global_step,
            }
            kl_avg = metrics_tracker.get_kl_loss_avg()
            if kl_avg is not None:
                phase_metrics['phase_B1/kl_loss_avg'] = kl_avg
            for layer_idx in train_layers:
                rm_reward_avg = metrics_tracker.get_rm_reward_avg(layer_idx)
                if rm_reward_avg is not None:
                    phase_metrics[f'phase_B1/rm_reward_avg/layer_{layer_idx}'] = rm_reward_avg
            wandb.log(phase_metrics)

    de_extractor.clear()

    avg_reward = total_reward / num_batches
    avg_layer_rewards = {idx: layer_rewards[idx] / num_batches for idx in train_layers}
    logger.info(f"Phase B1 (layers 0..{max_rm_layer}) - Avg Reward: {avg_reward:.4f}")

    return global_step, avg_reward, {'avg_reward': avg_reward, 'layer_rewards': avg_layer_rewards}, dev_early_stopped




def train_phase_b2_ntp(
    model: nn.Module,
    dataloader: DataLoader,
    layer_optimizers: Dict[int, torch.optim.Optimizer],
    lm_head_optimizer: Optional[torch.optim.Optimizer],
    device: str,
    config: 'TrainingConfig',
    num_layers: int,
    global_step: int,
    logger: logging.Logger,
    metrics_tracker: MetricsTracker,
    epoch: int = 0,
) -> Tuple[int, float, Dict, bool]:
    """Phase B2: NTP loss, always full-network.

    Unlike Phase B1 (scoped to layers 0..max(train_layers)), Phase B2 unfreezes every
    layer (or every layer's LoRA adapters) and steps every layer optimizer. The completion
    span is force-decoded and scored when prompt_completion_format=True; otherwise the
    whole target-language sequence counts (matches compute_ntp_loss's original behavior).
    No RM, no KL — NTP is the only signal in this phase.
    """
    tm = _get_text_model(model)
    model.train()
    freeze_layers_except(model, list(range(num_layers)), use_lora=config.use_lora)
    if lm_head_optimizer is not None and not config.freeze_lm_head_phase_bc:
        for param in model.lm_head.parameters():
            param.requires_grad_(True)

    total_ntp_loss = 0.0
    num_batches = 0

    sampled_loader, max_batches = _sample_epoch_batches(dataloader, config, logger)

    # Gradient accumulation: step once every accum_steps micro-batches, so the effective batch
    # is batch_size * accum_steps (the paper's supervised-FT baseline uses effective batch 128).
    accum_steps = max(1, getattr(config, 'gradient_accumulation_steps', 1))
    # Global grad-clip over all trainable params (layers + optional lm_head) — equivalent to a
    # single optimizer's clipping, rather than clipping each layer independently.
    clip_params = [p for idx in range(num_layers) for p in tm.layers[idx].parameters()]
    if lm_head_optimizer is not None and not config.freeze_lm_head_phase_bc:
        clip_params += list(model.lm_head.parameters())
    # Optional inverse-sqrt LR schedule with linear warmup (paper: inverse_sqrt + warmup_ratio).
    # global_step drives it (persists across epochs); base lr is restored on exit so a following
    # Phase B1/A in alignment mode is never left on a scaled lr.
    use_sched = getattr(config, 'ntp_inverse_sqrt_schedule', False)
    warmup = max(1, getattr(config, 'warmup_steps', 0))
    base_lr = config.learning_rate_transformer

    def _set_all_lr(lr):
        for idx in range(num_layers):
            for g in layer_optimizers[idx].param_groups:
                g['lr'] = lr
        if lm_head_optimizer is not None:
            for g in lm_head_optimizer.param_groups:
                g['lr'] = lr

    def _zero_grads():
        for idx in range(num_layers):
            layer_optimizers[idx].zero_grad()
        if lm_head_optimizer is not None:
            lm_head_optimizer.zero_grad()

    def _step_optimizers():
        if use_sched:
            scale = (global_step / warmup) if global_step < warmup else (warmup ** 0.5) / (max(1, global_step) ** 0.5)
            _set_all_lr(base_lr * scale)
        torch.nn.utils.clip_grad_norm_(clip_params, config.max_grad_norm)
        for idx in range(num_layers):
            layer_optimizers[idx].step()
        if lm_head_optimizer is not None and not config.freeze_lm_head_phase_bc:
            lm_head_optimizer.step()

    progress_bar = tqdm(sampled_loader, desc="Phase B2 (NTP, all layers)", total=max_batches)
    _zero_grads()
    for i, batch in enumerate(progress_bar):
        de_input_ids = batch['de_input_ids'].to(device)
        de_attention_mask = batch['de_attention_mask'].to(device)
        de_completion_mask = batch['de_completion_mask'].to(device) if 'de_completion_mask' in batch else None

        ntp_loss = compute_ntp_loss(model, de_input_ids, de_attention_mask, de_completion_mask)
        loss = (config.ntp_coeff * ntp_loss) / accum_steps
        loss.backward()

        if ((i + 1) % accum_steps == 0) or (i + 1 == max_batches):
            _step_optimizers()
            _zero_grads()

        num_batches += 1
        total_ntp_loss += ntp_loss.item()
        progress_bar.set_postfix({'ntp_loss': ntp_loss.item()})
        global_step += 1

        if config.wandb_project and config.log_steps > 0 and global_step % config.log_steps == 0:
            wandb.log({'phase_B2/ntp_loss': ntp_loss.item(), 'global_step': global_step})

    if use_sched:
        _set_all_lr(base_lr)  # restore base lr for any following phase (B1/A) in alignment mode

    avg_ntp_loss = total_ntp_loss / num_batches
    logger.info(f"Phase B2 (NTP, all layers) - Avg NTP Loss: {avg_ntp_loss:.4f}")
    return global_step, avg_ntp_loss, {'ntp_loss': avg_ntp_loss}, False




def evaluate_reward_models(
    model: nn.Module,
    reward_models: LayerwiseRewardModels,
    dataloader: DataLoader,
    device: str,
    logger: logging.Logger,
    fixed_batches: list = None,
    config: Optional['TrainingConfig'] = None,
) -> Dict:
    """
    Evaluate reward models on validation data.

    Args:
        model: Transformer model
        reward_models: Reward models
        dataloader: Validation dataloader
        device: Device
        logger: Logger
        fixed_batches: Optional list of fixed batches to use for evaluation

    Returns:
        Metrics dict with loss and accuracy
    """
    model.eval()
    reward_models.eval()

    # Get which layers the reward models manage
    rm_layer_indices = reward_models.get_layer_indices()

    extractor = HiddenStateExtractor(
        model, layer_indices=rm_layer_indices,
        compute_device=next(reward_models.parameters()).device,
    )
    extractor.register_hooks()

    rm_loss_type = getattr(config, 'rm_loss_type', 'bce') if config is not None else 'bce'
    is_competence_gap = rm_loss_type == 'competence_gap'
    is_direct_logprob = rm_loss_type == 'direct_logprob'
    uses_regression = is_competence_gap or is_direct_logprob

    total_loss = 0
    total_correct = 0
    total_correct_per_layer = {idx: 0 for idx in rm_layer_indices}
    total_samples = 0
    num_batches = 0
    all_rewards = []  # accumulated per-sample predictions, regression modes only
    all_targets = []  # accumulated per-sample targets, regression modes only

    if uses_regression:
        criterion = nn.SmoothL1Loss() if getattr(config, 'rm_loss_fn', 'huber') == 'huber' else nn.MSELoss()
    else:
        criterion = nn.BCEWithLogitsLoss()

    # Use fixed batches if provided, otherwise use full dataloader
    eval_data = fixed_batches if fixed_batches is not None else dataloader

    with torch.no_grad():
        for batch in tqdm(eval_data, desc="RM Evaluation"):
            if uses_regression:
                de_input_ids        = batch['src_input_ids'].to(device)
                de_attention_mask   = batch['src_attention_mask'].to(device)
                src_completion_mask = batch['src_completion_mask'].to(device)
                en_input_ids        = batch['en_input_ids'].to(device)
                en_attention_mask   = batch['en_attention_mask'].to(device)
                en_completion_mask  = batch['en_completion_mask'].to(device)
                rm_mask_src = src_completion_mask
                rm_mask_en  = en_completion_mask
            else:
                de_input_ids      = batch['de_input_ids'].to(device)
                de_attention_mask = batch['de_attention_mask'].to(device)
                en_input_ids      = batch['en_input_ids'].to(device)
                en_attention_mask = batch['en_attention_mask'].to(device)
                labels = batch['label'].to(device).float()
                rm_mask_src = de_attention_mask
                rm_mask_en  = en_attention_mask

            # Extract hidden states. en_outputs (full logits) is only requested when
            # is_competence_gap actually needs en_lp — see train_reward_models for rationale.
            en_outputs = None
            if uses_regression:
                de_hiddens_list, de_outputs = extractor.extract(de_input_ids, de_attention_mask, return_outputs=True)
                if is_competence_gap:
                    en_hiddens_list, en_outputs = extractor.extract(en_input_ids, en_attention_mask, return_outputs=True)
                else:
                    en_hiddens_list = extractor.extract(en_input_ids, en_attention_mask)
                length_norm = getattr(config, 'rm_competence_length_normalize', True)
                src_lp = compute_completion_logprob(de_outputs.logits, de_input_ids, src_completion_mask, length_norm)
                if is_competence_gap:
                    en_lp  = compute_completion_logprob(en_outputs.logits, en_input_ids, en_completion_mask, length_norm)
                    target = (en_lp - src_lp) / en_lp.clamp(max=-1e-8)
                else:  # direct_logprob — no ratio, no en_lp dependence in the label itself
                    target = src_lp
                del de_outputs
                if en_outputs is not None:
                    del en_outputs
            else:
                de_hiddens_list = extractor.extract(de_input_ids, de_attention_mask)
                en_hiddens_list = extractor.extract(en_input_ids, en_attention_mask)

            # Convert lists to dicts mapping layer_idx to hidden states
            de_hiddens = {layer_idx: de_hiddens_list[i] for i, layer_idx in enumerate(rm_layer_indices)}
            en_hiddens = {layer_idx: en_hiddens_list[i] for i, layer_idx in enumerate(rm_layer_indices)}

            # Create mask dicts (completion-only in competence_gap/direct_logprob mode)
            de_masks = {layer_idx: rm_mask_src for layer_idx in rm_layer_indices}
            en_masks = {layer_idx: rm_mask_en  for layer_idx in rm_layer_indices}

            # Compute rewards (returns dict: layer_idx -> reward)
            rewards = reward_models(de_hiddens, en_hiddens, de_masks, en_masks)

            # Compute loss
            loss = 0
            for layer_idx in rm_layer_indices:
                target_or_labels = target if uses_regression else labels
                loss += criterion(rewards[layer_idx].squeeze(),
                                  target_or_labels.to(rewards[layer_idx].device))
            loss = loss / len(rewards)

            total_loss += loss.item()
            if uses_regression:
                avg_reward = torch.stack([rewards[idx].squeeze(-1) for idx in rm_layer_indices]).mean(dim=0)
                all_rewards.append(avg_reward.detach().cpu())
                all_targets.append(target.detach().cpu())
                total_samples += target.size(0)
            else:
                labels_long = labels.to(next(iter(rewards.values())).device).long()
                for idx in rm_layer_indices:
                    layer_preds = _binary_preds(rewards[idx])
                    total_correct_per_layer[idx] += (layer_preds == labels_long).sum().item()
                avg_reward = torch.stack([rewards[idx].squeeze() for idx in rm_layer_indices]).mean(dim=0)
                preds = _binary_preds(avg_reward)
                correct = (preds == labels_long).sum().item()
                total_correct += correct
                total_samples += labels.size(0)
            num_batches += 1

    extractor.clear()

    avg_loss = total_loss / max(num_batches, 1)
    if uses_regression:
        regression_metrics = _compute_regression_metrics(torch.cat(all_rewards), torch.cat(all_targets))
        logger.info(
            f"RM Evaluation ({rm_loss_type}) - Loss: {avg_loss:.4f}, "
            f"reward_target_corr: {regression_metrics['reward_target_corr']:.4f}, "
            f"reward_target_mae: {regression_metrics['reward_target_mae']:.4f}"
        )
        metrics = {'loss': avg_loss, 'accuracy': 0.0, **regression_metrics}
        return metrics
    else:
        accuracy = total_correct / max(total_samples, 1)
        accuracy_per_layer = {idx: total_correct_per_layer[idx] / max(total_samples, 1) for idx in rm_layer_indices}

    logger.info(f"RM Evaluation - Loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}")

    metrics = {'loss': avg_loss, 'accuracy': accuracy}
    metrics.update({f'accuracy/layer_{idx}': acc for idx, acc in accuracy_per_layer.items()})
    return metrics


