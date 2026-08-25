"""Save/load/discover model checkpoints on disk."""

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from .benchmarks import _update_local_summary
from .config import TrainingConfig
from .reward_models import LayerwiseRewardModels


def save_checkpoint(
    model: nn.Module,
    reward_models: LayerwiseRewardModels,
    optimizers: Dict,
    global_step: int,
    phase: str,
    epoch: int,
    best_val_metric: float,
    patience_counter: int,
    output_dir: Path,
    config: TrainingConfig,
    logger: logging.Logger,
    tokenizer=None,
    current_val_metric: Optional[float] = None,
    best_checkpoints: Optional[List] = None,
    save_rm: bool = True,
    extra_state: Optional[Dict] = None,
):
    """Save training checkpoint. When save_rm=False (tuning LLM runs), skip reward_models.pt.

    extra_state: extra keys merged into training_state.json (e.g. data_cursors, alternation_round,
    b_epoch for the round-based sequential-cursor alternation) so a resume can restore data position."""
    checkpoint_dir = output_dir / f"checkpoint-epoch-{epoch}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Save transformer model.
    # During Phase A initial the transformer is frozen, so all checkpoints share identical
    # weights. We save it only once (the "owner") and write a transformer_ref.txt pointer in
    # subsequent checkpoints to avoid redundant multi-GB copies.
    # For Phase B/C/A_retrain the transformer changes each epoch, so every checkpoint saves
    # its own copy and we retire the Phase A owner tracking.
    transformer_owner_file = output_dir / "transformer_owner.txt"
    if phase == 'A_initial':
        if not transformer_owner_file.exists():
            model.save_pretrained(checkpoint_dir / "transformer")
            if tokenizer is not None:
                tokenizer.save_pretrained(checkpoint_dir / "transformer")
            with open(transformer_owner_file, 'w') as f:
                f.write(checkpoint_dir.name)
        else:
            with open(transformer_owner_file) as f:
                owner_name = f.read().strip()
            with open(checkpoint_dir / "transformer_ref.txt", 'w') as f:
                f.write(owner_name)
    else:
        model.save_pretrained(checkpoint_dir / "transformer")
        if tokenizer is not None:
            tokenizer.save_pretrained(checkpoint_dir / "transformer")
        # Phase A dedup is no longer valid once the transformer starts being trained
        if transformer_owner_file.exists():
            transformer_owner_file.unlink()

    # Save reward models (include all info needed to recreate the architecture)
    if save_rm:
        rm_state = {
            'state_dict': reward_models.state_dict(),
            'num_layers': reward_models.num_layers,
            'layer_indices': reward_models.layer_indices,
            'hidden_dim': config.hidden_dim,
            'rm_config': asdict(config.reward_model)
        }
        torch.save(rm_state, checkpoint_dir / "reward_models.pt")

    # Save optimizers (skip RM optimizer when save_rm=False)
    opt_state = {}
    for name, opt in optimizers.items():
        if name == 'rm' and not save_rm:
            continue
        if name == 'layers':
            opt_state['layers'] = {idx: optimizer.state_dict() for idx, optimizer in opt.items()}
        elif opt is not None:
            opt_state[name] = opt.state_dict()
    torch.save(opt_state, checkpoint_dir / "optimizers.pt")

    # Save training state
    training_state = {
        'global_step': global_step,
        'phase': phase,
        'epoch': epoch,
        'best_val_metric': best_val_metric,
        'patience_counter': patience_counter,
        'config': asdict(config)
    }
    if extra_state:
        training_state.update(extra_state)
    with open(checkpoint_dir / "training_state.json", 'w') as f:
        json.dump(training_state, f, indent=2)

    logger.info(f"Saved checkpoint to {checkpoint_dir}")

    # Save a "latest" symlink/marker
    latest_file = output_dir / "latest_checkpoint.txt"
    with open(latest_file, 'w') as f:
        f.write(str(checkpoint_dir.name))

    # Keep only top-3 best checkpoints (by val metric) plus the most recent one
    import shutil
    latest_name = checkpoint_dir.name

    if best_checkpoints is not None and current_val_metric is not None:
        best_checkpoints.append((current_val_metric, latest_name))
        best_checkpoints.sort(key=lambda x: x[0], reverse=True)
        if len(best_checkpoints) > 3:
            best_checkpoints[:] = best_checkpoints[:3]

    protected = set()
    if best_checkpoints:
        protected.update(name for _, name in best_checkpoints)
    protected.add(latest_name)

    transformer_owner_file = output_dir / "transformer_owner.txt"
    for ckpt in output_dir.glob("checkpoint-epoch-*"):
        if ckpt.is_dir() and ckpt.name not in protected:
            # If this checkpoint owns the shared Phase A transformer, migrate it first
            if transformer_owner_file.exists():
                with open(transformer_owner_file) as f:
                    owner_name = f.read().strip()
                if owner_name == ckpt.name:
                    new_owner = next(
                        (output_dir / pname for pname in protected
                         if (output_dir / pname).exists()
                         and not (output_dir / pname / "transformer").exists()),
                        None,
                    )
                    if new_owner:
                        shutil.move(str(ckpt / "transformer"), str(new_owner / "transformer"))
                        ref_file = new_owner / "transformer_ref.txt"
                        if ref_file.exists():
                            ref_file.unlink()
                        with open(transformer_owner_file, 'w') as f:
                            f.write(new_owner.name)
                        logger.info(f"Migrated transformer owner from {ckpt.name} to {new_owner.name}")
            logger.info(f"Removing checkpoint (not in top-3 or latest): {ckpt}")
            shutil.rmtree(ckpt)

    registry_path = output_dir / "best_checkpoints.json"
    with open(registry_path, 'w') as f:
        json.dump(best_checkpoints or [], f)

    _update_local_summary(config, logger)


def load_checkpoint(
    checkpoint_dir: Path,
    model: nn.Module,
    reward_models: LayerwiseRewardModels,
    optimizers: Dict,
    device: str,
    logger: logging.Logger
) -> Dict:
    """
    Load training checkpoint.

    Returns:
        Dictionary with training state (global_step, phase, epoch, etc.)
    """
    logger.info(f"Loading checkpoint from {checkpoint_dir}")

    # Load transformer model (may be stored in another checkpoint via transformer_ref.txt)
    ref_file = checkpoint_dir / "transformer_ref.txt"
    if ref_file.exists():
        with open(ref_file) as f:
            owner_name = f.read().strip()
        model_path = checkpoint_dir.parent / owner_name / "transformer"
        logger.info(f"Transformer stored in {owner_name}; loading from there")
    else:
        model_path = checkpoint_dir / "transformer"
    if model_path.exists():
        # Use HuggingFace's from_pretrained to handle various checkpoint formats
        # (safetensors, pytorch_model.bin, split files, etc.)
        # Loaded CPU-only (no .to(device)/device_map): this is a transient object whose
        # state_dict() is copied into the resident (possibly multi-GPU device_map'd) model
        # then discarded — load_state_dict's per-parameter .copy_() tolerates the
        # CPU->split-GPU device mismatch transparently, and this avoids ever needing the
        # transient copy to fit on a single GPU.
        from transformers import AutoModelForCausalLM
        loaded_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=model.dtype
        )
        model.load_state_dict(loaded_model.state_dict(), strict=False)
        del loaded_model  # Free memory
        logger.info("Loaded transformer model")

    # Load reward models — CPU-first (mirrors the transformer load above): the live
    # model/optimizers are already GPU-resident at this point (called from _handle_resume,
    # i.e. --resume), so deserializing straight to GPU is an avoidable transient spike.
    # load_state_dict's per-parameter .copy_() tolerates the CPU->GPU device mismatch.
    rm_path = checkpoint_dir / "reward_models.pt"
    if rm_path.exists():
        rm_state = torch.load(rm_path, map_location='cpu')
        reward_models.load_state_dict(rm_state['state_dict'], strict=False)
        del rm_state
        logger.warning("Loaded reward models with strict=False (cross_attn replaced with manual attention)")

    # Load optimizers — same CPU-first rationale. Adam's exp_avg/exp_avg_sq (2x param count
    # per already-trained layer) makes this the more severe of the two: Optimizer.load_state_dict
    # casts each tensor to its target parameter's own device internally, so loading CPU-side
    # here doesn't lose anything.
    opt_path = checkpoint_dir / "optimizers.pt"
    if opt_path.exists():
        opt_state = torch.load(opt_path, map_location='cpu')
        for name, state in opt_state.items():
            if name == 'layers':
                # Load per-layer optimizers
                for idx, layer_state in state.items():
                    if idx in optimizers['layers']:
                        optimizers['layers'][idx].load_state_dict(layer_state)
            elif name in optimizers:
                optimizers[name].load_state_dict(state)
        del opt_state
        logger.info("Loaded optimizers")

    # Load training state
    state_path = checkpoint_dir / "training_state.json"
    if state_path.exists():
        with open(state_path, 'r') as f:
            training_state = json.load(f)
        logger.info(f"Loaded training state: epoch={training_state.get('epoch', 0)}, "
                   f"global_step={training_state.get('global_step', 0)}, "
                   f"phase={training_state.get('phase', 'unknown')}")
        return training_state

    return {}


def find_latest_checkpoint(output_dir: Path, logger: logging.Logger) -> Optional[Path]:
    """Find the latest checkpoint in output directory."""
    latest_file = output_dir / "latest_checkpoint.txt"
    if latest_file.exists():
        with open(latest_file, 'r') as f:
            checkpoint_name = f.read().strip()
            checkpoint_dir = output_dir / checkpoint_name
            if checkpoint_dir.exists():
                logger.info(f"Found latest checkpoint: {checkpoint_dir}")
                return checkpoint_dir

    # Fallback: find highest epoch number
    checkpoints = sorted([d for d in output_dir.glob("checkpoint-epoch-*") if d.is_dir()],
                        key=lambda x: int(x.name.split('-')[-1]))
    if checkpoints:
        logger.info(f"Found latest checkpoint: {checkpoints[-1]}")
        return checkpoints[-1]

    return None


def find_best_phase_a_checkpoint(output_dir: Path, logger: logging.Logger) -> Optional[Path]:
    """Return the best Phase A initial checkpoint from best_checkpoints.json.

    Falls back to find_latest_checkpoint if the registry is missing or the best
    checkpoint directory no longer exists on disk.
    """
    registry_path = output_dir / "best_checkpoints.json"
    if registry_path.exists():
        with open(registry_path) as f:
            best = json.load(f)
        if best:
            best_metric, best_name = best[0]  # sorted descending; first = best
            best_dir = output_dir / best_name
            if best_dir.exists():
                logger.info(
                    f"Found best Phase A checkpoint: {best_dir} "
                    f"(metric={best_metric:.4f})"
                )
                return best_dir
            logger.warning(
                f"Best checkpoint '{best_name}' listed in best_checkpoints.json "
                f"but directory not found. Falling back to latest checkpoint."
            )
    return find_latest_checkpoint(output_dir, logger)


def _cleanup_initial_a_checkpoints(output_dir: Path, logger: logging.Logger):
    """Delete all Phase A initial checkpoints and reset metadata for a fresh Phase A run."""
    import shutil
    deleted = []
    for ckpt in sorted(output_dir.glob("checkpoint-epoch-*")):
        if not ckpt.is_dir():
            continue
        state_file = ckpt / "training_state.json"
        if not state_file.exists():
            continue
        with open(state_file) as f:
            state = json.load(f)
        if state.get('phase') == 'A_initial':
            shutil.rmtree(ckpt)
            deleted.append(ckpt.name)
            logger.info(f"Deleted Phase A initial checkpoint: {ckpt.name}")

    # Rebuild latest_checkpoint.txt from surviving checkpoints (B/C/A checkpoints, if any)
    remaining = sorted(
        [d for d in output_dir.glob("checkpoint-epoch-*") if d.is_dir()],
        key=lambda x: int(x.name.split('-')[-1]),
    )
    latest_file = output_dir / "latest_checkpoint.txt"
    if remaining:
        with open(latest_file, 'w') as f:
            f.write(remaining[-1].name)
    elif latest_file.exists():
        latest_file.unlink()

    registry_path = output_dir / "best_checkpoints.json"
    if registry_path.exists():
        registry_path.unlink()

    # The transformer owner was a Phase A checkpoint that is now deleted
    transformer_owner_file = output_dir / "transformer_owner.txt"
    if transformer_owner_file.exists():
        transformer_owner_file.unlink()

    if deleted:
        logger.info(
            f"Phase A cleanup complete: removed {len(deleted)} checkpoint(s) "
            f"({', '.join(deleted)}) and reset best_checkpoints.json."
        )
    else:
        logger.info("Phase A cleanup: no Phase A initial checkpoints found to remove.")

