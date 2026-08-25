"""RM-weight-caching registry, hyperparameter tuning, and the top-level phase orchestrators
that main() delegates to."""

import json
import logging
import random
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import wandb

from .benchmarks import _generate_tuning_grid_plot, _get_epoch_eval_fn, _get_epoch_eval_metric_key
from .checkpointing import load_checkpoint, save_checkpoint
from .config import RM_METRIC_REGISTRY, RewardModelConfig, TrainingConfig
from .eval_registry import (
    _compute_baseline_xsc_accuracy,
    _find_completed_llm_run,
    _is_improvement,
    _metric_mode,
    _read_last_epoch_num,
    _read_last_xsc_from_dir,
)
from .kl_reference import build_reference_state
from .model_utils import get_trainable_layer_indices
from .reward_models import LayerwiseRewardModels
from .setup import (
    _maybe_save_viz,
    _run_phase_a_retrain,
    _setup_dataloaders,
    _setup_model_and_tokenizer,
    _setup_reward_models_and_optimizers,
)
from .training_loops import (
    _free_layer_grads,
    _offload_layers_to_cpu,
    _offload_optimizer_to_cpu,
    _restore_layers_to_device,
    _restore_optimizer_to_device,
    evaluate_reward_models,
    train_phase_b1_rm_kl,
    train_phase_b2_ntp,
    train_reward_models,
    train_transformer_layers,
)


def _load_registry(registry_path: Path) -> Dict:
    if registry_path.exists():
        with open(registry_path) as f:
            return json.load(f)
    return {}


def _save_registry(registry_path: Path, registry: Dict):
    with open(registry_path, 'w') as f:
        json.dump(registry, f, indent=2)


def _find_in_registry(registry: Dict, key: Dict) -> Optional[int]:
    """Return registry index whose stored config matches key on all of key's fields, or None.
    A stored entry may contain extra fields beyond `key` (e.g. the info-only fields from
    _make_rm_info, or fields from an older key schema) — those are not required to match, so
    a cached RM stays reusable across runs that only differ in those fields."""
    for idx_str, entry in registry.items():
        cfg = entry["config"]
        if all(cfg.get(k) == v for k, v in key.items()):
            return int(idx_str)
    return None


def _next_registry_index(registry: Dict) -> int:
    return max((int(k) for k in registry), default=-1) + 1


def _make_rm_key(layer_idx: int, config: "TrainingConfig") -> Dict:
    key = asdict(config.reward_model)
    key.update({
        "layer_idx": layer_idx,
        "max_epoch_initial_A": config.max_epoch_initial_A,
        "score_contrastive_coeff": config.score_contrastive_coeff,
        "score_contrastive_margin": config.score_contrastive_margin,
        "max_batches_per_epoch": config.max_batches_per_epoch,
        "warmup_steps": config.warmup_steps,
        "weight_decay": config.weight_decay,
        "max_grad_norm": config.max_grad_norm,
        "model_name": config.model_name,
    })
    return key


def _make_rm_info(config: "TrainingConfig") -> Dict:
    """Fields that affect RM training mechanics (LR schedule, effective batch size, sequence
    truncation) but not what the trained RM actually is — stored in the registry entry for
    reference, but excluded from _make_rm_key so a cached RM stays reusable across runs that
    only differ in these knobs."""
    return {
        "learning_rate_rm": config.learning_rate_rm,
        "alignment_head_lr": config.alignment_head_lr,
        "learning_rate_transformer": config.learning_rate_transformer,
        "batch_size": config.batch_size,
        "max_length": config.max_length,
    }


def _save_layer_to_registry(component_dir: Path, registry: Dict, index: int,
                             layer_idx: int, state_dict: Dict, key: Dict, info: Optional[Dict] = None):
    """Persist a single-layer state_dict and record it in registry (caller must call _save_registry).
    `info` (see _make_rm_info) is stored alongside `key` for reference but is not matched on."""
    torch.save(state_dict, component_dir / f"{index}.pt")
    entry = {"layer_idx": layer_idx, "config": key}
    if info:
        entry["info"] = info
    registry[str(index)] = entry


def _load_layers_from_registry(component_dir: Path, registry: Dict,
                                required_layers: List[int], make_key_fn,
                                config: "TrainingConfig") -> Optional[Dict[int, Dict]]:
    """For each required layer, look up a matching registry entry.
    Returns {layer_idx: state_dict} if ALL layers found, else None."""
    result = {}
    for layer_idx in required_layers:
        key = make_key_fn(layer_idx, config)
        idx = _find_in_registry(registry, key)
        if idx is None:
            return None
        # map_location='cpu': without it, torch.load restores to the original CUDA device
        # the tensor was saved from — this fires once per required layer per tuning
        # iteration (_get_or_train_rm), so it compounds across a tune_params sweep.
        # load_state_dict's per-parameter .copy_() at the call site handles CPU->GPU.
        result[layer_idx] = torch.load(component_dir / f"{idx}.pt", weights_only=True, map_location='cpu')
    return result


def _get_run_id(param_name: str, value) -> str:
    """Generate a filesystem-safe directory name for one (param, value) tuning run."""
    if isinstance(value, list):
        val_str = "_".join(str(v) for v in value)
    else:
        val_str = str(value).replace("/", "_").replace(" ", "_")
    return f"{param_name}_{val_str}"


def _make_tune_config(base_config: "TrainingConfig", param_name: str, value) -> "TrainingConfig":
    """Return a copy of base_config with one field overridden. Sets tune_params=None."""
    d = asdict(base_config)
    d.pop("tune_params", None)
    rm_field_names = set(asdict(RewardModelConfig()).keys())
    if param_name in rm_field_names:
        d["reward_model"][param_name] = value
    else:
        d[param_name] = value
    d["reward_model"] = RewardModelConfig(**d["reward_model"])
    return TrainingConfig(**d)


def _make_run_logger(log_path: Path, parent_logger: logging.Logger) -> logging.Logger:
    """Create a child logger that writes to a per-run file as well as propagating to the parent."""
    run_logger = logging.getLogger(f"{parent_logger.name}.{log_path.parent.name}")
    run_logger.setLevel(logging.INFO)
    if not any(isinstance(h, logging.FileHandler) and h.baseFilename == str(log_path)
               for h in run_logger.handlers):
        fh = logging.FileHandler(log_path)
        fh.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        run_logger.addHandler(fh)
    run_logger.propagate = True
    return run_logger


def _run_phase_a_initial(
    model, reward_models, train_mixed_loader, rm_optimizer,
    dev_mixed_loader, fixed_eval_batches, config, global_step,
    logger, metrics_tracker, tokenizer, num_layers,
    output_dir, best_checkpoints,
    xsc_dir=None, baseline_xsc_data=None, all_epoch_xsc_data=None,
    start_epoch: int = 0,
    best_val_metric: float = float('-inf'),
    patience_counter: int = 0,
    optimizers: Dict = None,
    train_rm_loader=None,
    dev_rm_loader=None,
) -> Tuple[int, float, int, List, List]:
    """Run Phase A initial RM training loop.

    Returns (global_step, best_val_metric, patience_counter, best_checkpoints, all_epoch_xsc_data).
    When output_dir is None, checkpoint saving is skipped (used in tuning mode).
    """
    if all_epoch_xsc_data is None:
        all_epoch_xsc_data = []
    if best_checkpoints is None:
        best_checkpoints = []

    if start_epoch < config.max_epoch_initial_A:
        logger.info("=" * 80)
        logger.info("PHASE A (Initial): Training Reward Models Until Convergence")
        logger.info(f"Max epochs: {config.max_epoch_initial_A}, Early stopping patience: {config.early_stopping_patience}")
        if start_epoch > 0:
            logger.info(f"Resuming from epoch {start_epoch}")
        logger.info("=" * 80)

        _early_metric_history = []  # tripwire: catches a metric that never moves (e.g. a placeholder)

        for epoch in range(start_epoch, config.max_epoch_initial_A):
            logger.info(f"\nPhase A - Epoch {epoch + 1}/{config.max_epoch_initial_A}")

            _uses_regression = getattr(config, 'rm_loss_type', 'bce') in ('competence_gap', 'direct_logprob')
            _rm_train_loader = train_rm_loader if _uses_regression and train_rm_loader else train_mixed_loader
            _rm_dev_loader   = dev_rm_loader   if _uses_regression and dev_rm_loader   else dev_mixed_loader
            warmup_epochs = getattr(config.reward_model, 'qk_warmup_epochs', 0) or 0
            freeze_comparator = (epoch < warmup_epochs)
            if epoch == 0 and warmup_epochs > 0:
                logger.info(f"Q/K warmup: comparator frozen for epochs 0-{warmup_epochs - 1}")
            elif epoch == warmup_epochs and warmup_epochs > 0:
                logger.info(f"Q/K warmup complete: comparator unfrozen at epoch {epoch}")
            global_step, train_loss, train_metrics = train_reward_models(
                model, reward_models, _rm_train_loader, rm_optimizer,
                config.input_device, config, global_step, logger, metrics_tracker, phase_name="A_initial",
                tokenizer=tokenizer, epoch=epoch,
                freeze_comparator=freeze_comparator,
            )

            val_metrics = evaluate_reward_models(
                model, reward_models, _rm_dev_loader, config.input_device, logger, fixed_eval_batches,
                config=config,
            )

            if config.wandb_project:
                log_dict = {
                    'phase': 'A_initial', 'epoch': epoch,
                    'rm_train/loss': train_metrics['loss'],
                    'rm_train/accuracy': train_metrics['accuracy'],
                    'rm_val/loss': val_metrics['loss'],
                    'rm_val/accuracy': val_metrics['accuracy'],
                }
                log_dict.update({f'rm_train/{k}': v for k, v in train_metrics.items() if k.startswith('accuracy/layer_')})
                log_dict.update({f'rm_val/{k}': v for k, v in val_metrics.items() if k.startswith('accuracy/layer_')})
                for _k in ('reward_target_corr', 'reward_target_mae', 'reward_mean', 'reward_std',
                           'target_mean', 'target_std', 'target_min', 'target_max'):
                    if _k in train_metrics:
                        log_dict[f'rm_train/{_k}'] = train_metrics[_k]
                    if _k in val_metrics:
                        log_dict[f'rm_val/{_k}'] = val_metrics[_k]
                wandb.log(log_dict)

            bare_metric_name = config.early_stopping_metric.replace('val_', '')
            # Structural guard: fail loudly if the configured metric was never actually computed
            # for this rm_loss_type, instead of silently comparing against a stale/missing key
            # (this is what let val_accuracy==0.0 masquerade as a real signal previously).
            assert bare_metric_name in val_metrics, (
                f"early_stopping_metric='{config.early_stopping_metric}' resolves to key "
                f"'{bare_metric_name}', which is not present in val_metrics "
                f"({sorted(val_metrics.keys())}) for rm_loss_type="
                f"'{getattr(config, 'rm_loss_type', 'bce')}'. Check RM_METRIC_REGISTRY / "
                f"early_stopping_metric configuration."
            )
            val_metric = val_metrics[bare_metric_name]

            _early_metric_history.append(val_metric)
            if len(_early_metric_history) == 2 and abs(_early_metric_history[0] - _early_metric_history[1]) < 1e-9:
                logger.warning(
                    f"early_stopping_metric '{config.early_stopping_metric}' unchanged across "
                    f"the first 2 evaluations ({_early_metric_history[0]:.6f}) — verify it's "
                    f"not a placeholder."
                )

            if _is_improvement(val_metric, best_val_metric, config.early_stopping_min_delta,
                                _metric_mode(config, config.early_stopping_metric)):
                best_val_metric = val_metric
                patience_counter = 0
                logger.info(f"New best {config.early_stopping_metric}: {best_val_metric:.4f}")
            else:
                patience_counter += 1
                logger.info(f"No improvement. Patience: {patience_counter}/{config.early_stopping_patience}")

            if patience_counter >= config.early_stopping_patience:
                logger.info("Early stopping triggered. Phase A converged.")
                break

            if output_dir is not None and optimizers is not None:
                save_checkpoint(model, reward_models, optimizers, global_step, 'A_initial',
                               epoch, best_val_metric, patience_counter, output_dir, config, logger, tokenizer,
                               current_val_metric=val_metric, best_checkpoints=best_checkpoints)

            _maybe_save_viz(config, metrics_tracker, "A_initial", epoch, num_layers,
                            config.train_layers if config.train_layers else None, logger)

        if config.max_epoch_initial_A > 0 and epoch + 1 >= config.max_epoch_initial_A and patience_counter < config.early_stopping_patience:
            next_phase = "Phase B" if config.train_layers else "Phase B/C"
            logger.info(f"Phase A (Initial) reached maximum epochs ({config.max_epoch_initial_A}) without convergence. Proceeding to {next_phase}.")

        logger.info(f"Phase A (Initial) completed. Best {config.early_stopping_metric}: {best_val_metric:.4f}")

        if xsc_dir is not None and baseline_xsc_data is not None:
            logger.info("[XSC] Running one-time post-Phase-A eval (epoch 0).")
            epoch_fn = _get_epoch_eval_fn(config)
            all_epoch_xsc_data, _ = epoch_fn(
                model, tokenizer, "0", xsc_dir, config,
                baseline_xsc_data, all_epoch_xsc_data, config.input_device, logger,
            )
    else:
        next_phase = "Phase A/B alternation" if config.train_layers else "Phase B/C/A alternation"
        logger.info(f"Phase A (Initial) skipped. Proceeding to {next_phase}.")

    return global_step, best_val_metric, patience_counter, best_checkpoints, all_epoch_xsc_data


# ============================================================================
# Hyperparameter Tuning — Get-or-Train Component Functions
# ============================================================================

def _get_or_train_rm(model, reward_models, train_mixed_loader, rm_optimizer,
                     dev_mixed_loader, fixed_eval_batches, config, logger,
                     metrics_tracker, tokenizer, num_layers, rm_dir: Path,
                     train_rm_loader=None,
                     dev_rm_loader=None) -> "LayerwiseRewardModels":
    """Load RM layers from shared registry if all layers match; otherwise run Phase A and save."""
    rm_dir.mkdir(parents=True, exist_ok=True)
    registry = _load_registry(rm_dir / "registry.json")
    loaded = _load_layers_from_registry(rm_dir, registry, config.train_layers, _make_rm_key, config)
    if loaded is not None:
        logger.info("[Tune] Reusing all RM layers from registry.")
        for i, layer_idx in enumerate(sorted(config.train_layers)):
            reward_models.reward_models[i].load_state_dict(loaded[layer_idx])
        return reward_models
    # Run Phase A (no checkpoint saving — RM saved to registry below)
    _run_phase_a_initial(
        model=model, reward_models=reward_models, train_mixed_loader=train_mixed_loader,
        rm_optimizer=rm_optimizer, dev_mixed_loader=dev_mixed_loader,
        fixed_eval_batches=fixed_eval_batches, config=config, global_step=0,
        logger=logger, metrics_tracker=metrics_tracker, tokenizer=tokenizer,
        num_layers=num_layers, output_dir=None, best_checkpoints=None,
        optimizers=None,
        train_rm_loader=train_rm_loader, dev_rm_loader=dev_rm_loader,
    )
    registry = _load_registry(rm_dir / "registry.json")
    for i, layer_idx in enumerate(sorted(config.train_layers)):
        key = _make_rm_key(layer_idx, config)
        if _find_in_registry(registry, key) is None:
            idx = _next_registry_index(registry)
            _save_layer_to_registry(rm_dir, registry, idx, layer_idx,
                                    reward_models.reward_models[i].state_dict(), key, _make_rm_info(config))
    _save_registry(rm_dir / "registry.json", registry)
    return reward_models


def _run_tune_config(run_id: str, tune_config: "TrainingConfig", shared_dirs: Dict,
                     tokenizer, baseline_xsc_data, xsc_dir_base: Optional[Path],
                     args, logger,
                     initial_worst_xsc: float = float('inf'),
                     resume_dir: Optional[Path] = None) -> Optional[float]:
    """Run one complete tuning run (projection → probe → RM → LLM) for a single (param, value).

    Loads model fresh from disk. Returns best XSC metric, or None.
    When resume_dir is set, loads checkpoint from that directory and continues training.
    """
    import dataclasses as _dc

    # In resume mode, continue in the existing run directory; otherwise create a new one.
    if resume_dir is not None:
        llm_dir = resume_dir
    else:
        llm_dir = shared_dirs["llm"] / run_id
        llm_dir.mkdir(parents=True, exist_ok=True)
    run_logger = _make_run_logger(llm_dir / "training.log", logger)

    # Override XSC/MMMLU/custom results dir to be per-run
    if tune_config.eval_benchmark == "mmmlu":
        tune_config.mmmlu_results_dir = str(llm_dir / "mmmlu_results")
        run_xsc_dir = Path(tune_config.mmmlu_results_dir)
    elif tune_config.eval_benchmark == "custom":
        tune_config.custom_results_dir = str(llm_dir / "custom_eval_results")
        run_xsc_dir = Path(tune_config.custom_results_dir)
    else:
        tune_config.xstorycloze_results_dir = str(llm_dir / "xstorycloze_results")
        run_xsc_dir = Path(tune_config.xstorycloze_results_dir)
    run_xsc_dir.mkdir(parents=True, exist_ok=True)

    if resume_dir is None:
        # Save config.json for this run
        config_dict = _dc.asdict(tune_config)
        config_dict.pop("tune_params", None)
        with open(llm_dir / "config.json", 'w') as f:
            json.dump(config_dict, f, indent=2)

    # Load model fresh from HF/local cache (clean weight state for each run)
    run_logger.info(f"[Tune] Loading model for run: {run_id}")
    model, _, text_model, num_layers = _setup_model_and_tokenizer(tune_config, run_logger)

    # Pre-bind so the `finally` block below can always `del` them, even if an exception
    # strikes before a given one is actually assigned — otherwise relying on implicit
    # refcount GC at function-frame exit (which happens AFTER this `finally` block runs) is
    # fragile against extra references accumulating across the many tune_params iterations
    # this function is called in (exception tracebacks, logger/wandb closures capturing
    # locals) that would otherwise keep each iteration's model-sized state alive longer than
    # necessary.
    reward_models = optimizers = layer_optimizers = rm_optimizer = None
    train_mixed_loader = train_parallel_loader = dev_mixed_loader = None
    fixed_eval_batches = fixed_generation_samples = fixed_llm_eval_batches = None
    train_rm_loader = dev_rm_loader = train_b1_fallback_loader = train_ntp_loader = None

    try:
        # Dataloaders (use tune_config's max_length etc.)
        (train_mixed_loader, train_parallel_loader, dev_mixed_loader,
         fixed_eval_batches, fixed_generation_samples,
         fixed_llm_eval_batches,
         train_rm_loader, dev_rm_loader,
         train_b1_fallback_loader,
         train_ntp_loader,
         ) = _setup_dataloaders(tune_config, tokenizer, run_logger)

        # Reward models + optimizers (fresh)
        reward_models, layer_optimizers, optimizers, metrics_tracker = (
            _setup_reward_models_and_optimizers(tune_config, model, text_model, num_layers, run_logger)
        )
        rm_optimizer = optimizers['rm']

        global_step = 0
        best_val_metric = float('-inf')
        patience_counter = 0
        best_checkpoints = []
        all_epoch_xsc_data = []
        start_epoch_alternation = 0

        if resume_dir is not None:
            # Load checkpoint from the last real training epoch (not the unconditional 'final' one)
            last_epoch_num = _read_last_epoch_num(run_xsc_dir)
            # Bug fix: epoch 0 is falsy in Python, so `if last_epoch_num` previously treated a
            # legitimate resume-from-epoch-0 the same as "no epoch found" (None), silently
            # restarting the alternation loop from epoch 1 with unrestored state.
            checkpoint_path = llm_dir / f"checkpoint-epoch-{last_epoch_num}" if last_epoch_num is not None else None
            if checkpoint_path and checkpoint_path.exists():
                run_logger.info(f"[Tune] Resuming from checkpoint: {checkpoint_path}")
                training_state = load_checkpoint(
                    checkpoint_path, model, reward_models, optimizers, tune_config.device, run_logger)
                global_step = training_state.get('global_step', 0)
                best_val_metric = training_state.get('best_val_metric', float('-inf'))
                patience_counter = training_state.get('patience_counter', 0)
                start_epoch_alternation = training_state.get('epoch', 0)
            else:
                run_logger.warning(f"[Tune] Resume requested but no epoch checkpoint found; starting from epoch 1.")
            # Restore existing XSC data so the registry isn't reset
            registry_path = run_xsc_dir / "epoch_registry.json"
            if registry_path.exists():
                with open(registry_path) as f:
                    all_epoch_xsc_data = json.load(f)

        # RM Phase A: _get_or_train_rm loads from shared rm_dir if already trained
        if tune_config.loss_type == "rm" and not tune_config.ntp_only:
            reward_models = _get_or_train_rm(
                model=model, reward_models=reward_models, train_mixed_loader=train_mixed_loader,
                rm_optimizer=rm_optimizer, dev_mixed_loader=dev_mixed_loader,
                fixed_eval_batches=fixed_eval_batches, config=tune_config, logger=run_logger,
                metrics_tracker=metrics_tracker, tokenizer=tokenizer, num_layers=num_layers,
                rm_dir=shared_dirs["rm"],
                train_rm_loader=train_rm_loader, dev_rm_loader=dev_rm_loader)

        # LLM training (direct / BA / BCA alternation)
        best_xsc = _run_llm_phases(
            model=model, tokenizer=tokenizer, config=tune_config,
            reward_models=reward_models, layer_optimizers=layer_optimizers, optimizers=optimizers,
            train_mixed_loader=train_mixed_loader, train_parallel_loader=train_parallel_loader,
            dev_mixed_loader=dev_mixed_loader, fixed_eval_batches=fixed_eval_batches,
            fixed_generation_samples=fixed_generation_samples,
            fixed_llm_eval_batches=fixed_llm_eval_batches,
            metrics_tracker=metrics_tracker,
            xsc_dir=run_xsc_dir if baseline_xsc_data is not None else None,
            baseline_xsc_data=baseline_xsc_data, all_epoch_xsc_data=all_epoch_xsc_data,
            output_dir=llm_dir, best_checkpoints=best_checkpoints,
            global_step=global_step, best_val_metric=best_val_metric, patience_counter=patience_counter,
            logger=run_logger,
            num_layers=num_layers, start_epoch_alternation=start_epoch_alternation,
            rm_optimizer=rm_optimizer if tune_config.loss_type == "rm" else None,
            xsc_early_stop=True, save_rm=False,
            initial_worst_xsc=initial_worst_xsc,
            train_rm_loader=train_rm_loader, dev_rm_loader=dev_rm_loader,
            train_b1_fallback_loader=train_b1_fallback_loader,
            train_ntp_loader=train_ntp_loader,
        )

        # Final checkpoint
        final_epoch = tune_config.max_epoch_initial_A + tune_config.num_epochs
        save_checkpoint(model, reward_models, optimizers, global_step, 'final',
                       final_epoch, best_val_metric, patience_counter, llm_dir, tune_config,
                       run_logger, tokenizer, current_val_metric=None, best_checkpoints=best_checkpoints,
                       save_rm=False)
        run_logger.info(f"[Tune] Run {run_id} complete. Best XSC: {best_xsc}")
        return best_xsc

    finally:
        del model, reward_models, optimizers, layer_optimizers, rm_optimizer
        del train_mixed_loader, train_parallel_loader, dev_mixed_loader
        del fixed_eval_batches, fixed_generation_samples, fixed_llm_eval_batches
        del train_rm_loader, dev_rm_loader, train_b1_fallback_loader, train_ntp_loader
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _run_hyperparameter_tuning(base_config: "TrainingConfig", args, tokenizer,
                                baseline_xsc_data, xsc_dir_base: Optional[Path],
                                logger):
    """Run non-combinatorial hyperparameter sweep. Model loaded fresh per run."""
    base_dir = Path(base_config.output_dir)
    shared_dirs = {
        "rm":         base_dir / "rm",
        "probe":      base_dir / "probe",
        "projection": base_dir / "projection",
        "llm":        base_dir / "llm",
    }
    for d in shared_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    results_path = base_dir / "tuning_results.json"
    # Load existing results (crash-resume)
    if results_path.exists():
        with open(results_path) as f:
            tuning_results = json.load(f)
        logger.info(f"[Tune] Loaded {sum(len(v) for v in tuning_results.values())} existing results.")
    else:
        tuning_results = {}

    for param_name, values in base_config.tune_params.items():
        if param_name not in tuning_results:
            tuning_results[param_name] = {}
        for value in values:
            run_id = _get_run_id(param_name, value)

            tune_config = _make_tune_config(base_config, param_name, value)
            is_mmmlu = tune_config.eval_benchmark == "mmmlu"
            is_custom = tune_config.eval_benchmark == "custom"
            target_lang = tune_config.mmmlu_lang_2 if is_mmmlu else tune_config.xstorycloze_lang_2
            results_subdir = "mmmlu_results" if is_mmmlu else ("custom_eval_results" if is_custom else "xstorycloze_results")
            if is_custom:
                # No "worse than baseline accuracy" concept for logprob — disable this
                # particular early-stop threshold (patience-based early stopping still
                # applies normally); computing a proper reference-logprob threshold here
                # would need a live model instance, not yet loaded at this point in tuning setup.
                baseline_xsc_acc = float('-inf')
            else:
                # Baseline target-language accuracy as stopping threshold
                baseline_xsc_acc = _compute_baseline_xsc_accuracy(
                    baseline_xsc_data, target_lang, key_field="key" if is_mmmlu else "story_id"
                )

            if run_id in tuning_results[param_name]:
                # Check if this run should be resumed (stopped early when it was still improving)
                run_dir = shared_dirs["llm"] / run_id
                last_xsc = _read_last_xsc_from_dir(run_dir / results_subdir, lang=target_lang)
                if last_xsc is not None and last_xsc > baseline_xsc_acc:
                    logger.info(
                        f"[Tune] {run_id}: last XSC {last_xsc:.4f} > baseline {baseline_xsc_acc:.4f}. Resuming.")
                    del tuning_results[param_name][run_id]
                    # fall through to run with resume_dir set
                else:
                    logger.info(f"[Tune] Skipping {run_id} (already in results).")
                    continue

            # Check for semantic duplicate (same config, different run_id)
            dup = _find_completed_llm_run(shared_dirs["llm"], tune_config)
            if dup is not None:
                prior_run_id, _ = dup
                prior_run_dir = shared_dirs["llm"] / prior_run_id
                last_xsc = _read_last_xsc_from_dir(prior_run_dir / results_subdir, lang=target_lang)
                if last_xsc is not None and last_xsc > baseline_xsc_acc:
                    logger.info(
                        f"[Tune] {run_id}: prior run '{prior_run_id}' resumeable "
                        f"(last XSC={last_xsc:.4f} > baseline {baseline_xsc_acc:.4f}). Resuming.")
                    xsc_metric = _run_tune_config(
                        run_id=run_id, tune_config=tune_config, shared_dirs=shared_dirs,
                        tokenizer=tokenizer, baseline_xsc_data=baseline_xsc_data,
                        xsc_dir_base=xsc_dir_base, args=args, logger=logger,
                        initial_worst_xsc=baseline_xsc_acc, resume_dir=prior_run_dir)
                else:
                    logger.info(
                        f"[Tune] {run_id}: matches completed run '{prior_run_id}', skipping training.")
                    xsc_metric = _read_last_xsc_from_dir(prior_run_dir / results_subdir, lang=target_lang)
                if xsc_metric is not None:
                    tuning_results[param_name][run_id] = xsc_metric
            else:
                logger.info(f"[Tune] Starting run: {run_id} ({param_name}={value})")
                xsc_metric = _run_tune_config(
                    run_id=run_id, tune_config=tune_config, shared_dirs=shared_dirs,
                    tokenizer=tokenizer, baseline_xsc_data=baseline_xsc_data,
                    xsc_dir_base=xsc_dir_base, args=args, logger=logger,
                    initial_worst_xsc=baseline_xsc_acc)
                if xsc_metric is not None:
                    tuning_results[param_name][run_id] = xsc_metric

            with open(results_path, 'w') as f:
                json.dump(tuning_results, f, indent=2)

    _generate_tuning_grid_plot(results_path, base_dir / "tuning_grid.png", logger)
    logger.info(f"[Tune] Hyperparameter tuning complete. Results: {results_path}")


def _run_direct_alignment(
    model, tokenizer, config, reward_models,
    train_mixed_loader, train_parallel_loader,
    layer_optimizers, optimizers, metrics_tracker,
    xsc_dir, baseline_xsc_data, all_epoch_xsc_data,
    output_dir, best_checkpoints, global_step,
    best_val_metric, patience_counter,
    start_epoch, logger,
    fixed_dev_parallel_batches=None,
    save_rm: bool = True,
    xsc_early_stop: bool = False,
    initial_worst_xsc: float = float('inf'),
) -> Optional[float]:
    """Training loop for loss_type='direct' (no Phase A/C RM alternation).

    Returns best XSC metric seen (or None). save_rm=False skips RM checkpoint saving.
    """
    device = config.input_device

    # Unfreeze LM head for Phase B if configured
    if not config.freeze_lm_head_phase_bc:
        for param in model.lm_head.parameters():
            param.requires_grad_(True)
        logger.info("LM head unfrozen for alignment (freeze_lm_head_phase_bc=False).")

    fixed_generation_samples = None
    if len(train_parallel_loader.dataset) > 0:
        gen_rng = random.Random(config.seed + 1)
        sample_indices = gen_rng.sample(
            range(len(train_parallel_loader.dataset)),
            min(5, len(train_parallel_loader.dataset))
        )
        fixed_generation_samples = [train_parallel_loader.dataset[i] for i in sample_indices]

    best_xsc_metric = None
    worst_xsc_so_far = initial_worst_xsc

    for epoch in range(start_epoch, config.num_epochs):
        logger.info(f"\n[DIRECT] Epoch {epoch + 1}/{config.num_epochs}")

        global_step, layer_reward, layer_metrics, dev_early_stopped = train_transformer_layers(
            model=model,
            reward_models=reward_models,
            dataloader=train_parallel_loader,
            optimizers=layer_optimizers,
            device=device,
            config=config,
            trainable_layers=config.train_layers,
            global_step=global_step,
            logger=logger,
            metrics_tracker=metrics_tracker,
            phase_name="Direct",
            tokenizer=tokenizer,
            fixed_eval_samples=fixed_generation_samples,
            epoch=epoch,
            lm_head_optimizer=optimizers.get('lm_head'),
            fixed_dev_parallel_batches=fixed_dev_parallel_batches,
        )

        # Log to wandb
        if config.wandb_project:
            wandb.log({
                'phase': 'direct',
                'epoch': epoch,
                'transformer/avg_alignment': layer_reward,
            })

        # XSC/MMMLU evaluation
        alternation_epoch_num = epoch + 1
        xsc_metric = None
        if xsc_dir is not None and baseline_xsc_data is not None:
            epoch_fn = _get_epoch_eval_fn(config)
            all_epoch_xsc_data, xsc_metric = epoch_fn(
                model, tokenizer, str(alternation_epoch_num), xsc_dir, config,
                baseline_xsc_data, all_epoch_xsc_data, device, logger,
            )
            if config.wandb_project:
                metric_key = _get_epoch_eval_metric_key(config)
                wandb.log({metric_key: xsc_metric, 'epoch': alternation_epoch_num})

        ckpt_metric = xsc_metric if xsc_metric is not None else layer_reward

        if xsc_metric is not None:
            if best_xsc_metric is None or xsc_metric > best_xsc_metric:
                best_xsc_metric = xsc_metric
            if xsc_early_stop:
                if epoch > start_epoch and xsc_metric <= worst_xsc_so_far:
                    logger.info(f"[TuneStop] XSC {xsc_metric:.4f} <= worst {worst_xsc_so_far:.4f}. Stopping early.")
                    break
                worst_xsc_so_far = min(worst_xsc_so_far, xsc_metric)

        save_checkpoint(
            model, reward_models, optimizers, global_step,
            f'direct_epoch_{epoch+1}',
            alternation_epoch_num, best_val_metric, patience_counter,
            output_dir, config, logger, tokenizer,
            current_val_metric=ckpt_metric, best_checkpoints=best_checkpoints,
            save_rm=save_rm,
        )

        # Early stopping (direction-aware — a hardcoded higher-is-better `>` here was
        # silently wrong for any min-mode early_stopping_metric, e.g. a loss-based one)
        if ckpt_metric is not None:
            if _is_improvement(ckpt_metric, best_val_metric, config.early_stopping_min_delta,
                                _metric_mode(config, config.early_stopping_metric)):
                best_val_metric = ckpt_metric
                patience_counter = 0
            else:
                patience_counter += 1
                logger.info(
                    f"[EarlyStopping] No improvement ({ckpt_metric:.4f} vs best "
                    f"{best_val_metric:.4f}). Patience {patience_counter}/"
                    f"{config.early_stopping_patience}."
                )
                if patience_counter >= config.early_stopping_patience:
                    logger.info("[EarlyStopping] Stopping.")
                    break

        if dev_early_stopped:
            break

    return best_xsc_metric


def _run_ntp_only_alignment(
    model, tokenizer, config,
    train_ntp_loader,
    layer_optimizers, optimizers, metrics_tracker,
    xsc_dir, baseline_xsc_data, all_epoch_xsc_data,
    output_dir, best_checkpoints, global_step,
    best_val_metric, patience_counter,
    start_epoch, logger, num_layers,
    xsc_early_stop: bool = False,
    initial_worst_xsc: float = float('inf'),
) -> Optional[float]:
    """Training loop for config.ntp_only=True: Phase B2 (NTP, all layers) every epoch, no RM
    anywhere — no Phase A, no Phase B1 (RM+KL). reward_models is never touched (always None
    at the call site); every checkpoint write uses save_rm=False.

    config.__post_init__ enforces eval_benchmark='custom' + custom_test_path whenever
    ntp_only=True, so the custom-eval selection metric (xsc_metric below — macro dev F1 over the
    llm_ntp_dev_path directory, else test macro logprob) is always available — unlike
    _run_direct_alignment, there is no layer_reward/loss fallback and therefore no
    early-stopping-direction ambiguity to worry about (both candidates are higher-is-better).

    Returns the best custom-eval selection metric seen (or None if the loop never executed an epoch).
    """
    device = config.input_device

    if train_ntp_loader is None:
        raise ValueError(
            "ntp_only=True but train_ntp_loader is None — check config.llm_ntp_train_path."
        )
    if xsc_dir is None or baseline_xsc_data is None:
        raise RuntimeError(
            "ntp_only=True requires eval_benchmark='custom' with a baseline already built "
            "(enforced by TrainingConfig.__post_init__); got xsc_dir/baseline_xsc_data=None."
        )

    # train_phase_b2_ntp re-applies this unfreeze on every call itself; doing it once here
    # too is redundant but mirrors _run_direct_alignment/_run_llm_phases for log parity.
    if not config.freeze_lm_head_phase_bc:
        for param in model.lm_head.parameters():
            param.requires_grad_(True)
        logger.info("LM head unfrozen for NTP-only training (freeze_lm_head_phase_bc=False).")

    best_xsc_metric = None
    worst_xsc_so_far = initial_worst_xsc

    for epoch in range(start_epoch, config.num_epochs):
        logger.info(f"\n[NTP-ONLY] Epoch {epoch + 1}/{config.num_epochs}")

        global_step, ntp_avg, ntp_metrics, _ = train_phase_b2_ntp(
            model, train_ntp_loader,
            layer_optimizers, optimizers.get('lm_head'),
            device, config, num_layers,
            global_step, logger, metrics_tracker,
            epoch=epoch,
        )

        if config.wandb_project:
            wandb.log({
                'phase': 'ntp_only',
                'epoch': epoch,
                'ntp_only/avg_ntp_loss': ntp_avg,
            })

        # Custom-eval logprob (higher = better) is the *only* checkpoint/early-stopping
        # signal in this mode — always computed (see the guard above).
        alternation_epoch_num = epoch + 1
        epoch_fn = _get_epoch_eval_fn(config)
        all_epoch_xsc_data, xsc_metric = epoch_fn(
            model, tokenizer, str(alternation_epoch_num), xsc_dir, config,
            baseline_xsc_data, all_epoch_xsc_data, device, logger,
        )
        if config.wandb_project:
            metric_key = _get_epoch_eval_metric_key(config)
            wandb.log({metric_key: xsc_metric, 'epoch': alternation_epoch_num})

        if best_xsc_metric is None or xsc_metric > best_xsc_metric:
            best_xsc_metric = xsc_metric
        if xsc_early_stop:
            if epoch > start_epoch and xsc_metric <= worst_xsc_so_far:
                logger.info(f"[TuneStop] XSC {xsc_metric:.4f} <= worst {worst_xsc_so_far:.4f}. Stopping early.")
                break
            worst_xsc_so_far = min(worst_xsc_so_far, xsc_metric)

        # xsc_metric here is the selection metric returned by run_custom_eval_epoch (higher =
        # better): macro dev F1 over the llm_ntp_dev_path directory (a held-out dev language set),
        # never the reported test set.
        ckpt_metric = xsc_metric

        save_checkpoint(
            model, None, optimizers, global_step,
            f'ntp_only_epoch_{epoch+1}',
            alternation_epoch_num, best_val_metric, patience_counter,
            output_dir, config, logger, tokenizer,
            current_val_metric=ckpt_metric, best_checkpoints=best_checkpoints,
            save_rm=False,
        )

        # This mode's selection metric is always higher-is-better (logprob or -dev_nll), so mode='max'.
        if _is_improvement(ckpt_metric, best_val_metric, config.early_stopping_min_delta, 'max'):
            best_val_metric = ckpt_metric
            patience_counter = 0
        else:
            patience_counter += 1
            logger.info(
                f"[EarlyStopping] No improvement ({ckpt_metric:.4f} vs best "
                f"{best_val_metric:.4f}). Patience {patience_counter}/"
                f"{config.early_stopping_patience}."
            )
            if patience_counter >= config.early_stopping_patience:
                logger.info("[EarlyStopping] Stopping.")
                break

    return best_xsc_metric


def _restore_round_resume(output_dir, b1_ldr, b2_ldr, a_ldr, logger):
    """Restore (start_round, next_b_epoch) and per-file data cursors from the latest checkpoint's
    training_state.json so a resumed round-based alternation continues from the same data position.
    Falls back to (0, 0) if nothing is found or the state predates this feature."""
    try:
        latest = output_dir / "latest_checkpoint.txt"
        if not latest.exists():
            return 0, 0
        state_path = output_dir / latest.read_text().strip() / "training_state.json"
        if not state_path.exists():
            return 0, 0
        with open(state_path) as f:
            st = json.load(f)
        start_round = int(st.get('alternation_round', 0))
        next_b_epoch = int(st.get('b_epoch', 0)) + 1
        cursors = st.get('data_cursors', {}) or {}
        for nm, ldr in (('b1', b1_ldr), ('b2', b2_ldr), ('a', a_ldr)):
            if nm in cursors and hasattr(ldr, 'load_state'):
                ldr.load_state(cursors[nm])
        logger.info(f"[Resume] alternation round={start_round}, b_epoch={next_b_epoch}, "
                    f"restored data cursors: {cursors}")
        return start_round, next_b_epoch
    except Exception as e:
        logger.warning(f"[Resume] could not restore round/cursor state ({e}); starting from 0.")
        return 0, 0


def _run_llm_phases(
    model, tokenizer, config,
    reward_models, layer_optimizers, optimizers,
    train_mixed_loader, train_parallel_loader, dev_mixed_loader,
    fixed_eval_batches, fixed_generation_samples, fixed_llm_eval_batches,
    metrics_tracker, xsc_dir, baseline_xsc_data, all_epoch_xsc_data,
    output_dir, best_checkpoints, global_step, best_val_metric, patience_counter,
    logger, num_layers,
    start_epoch_alternation: int = 0,
    rm_optimizer=None,
    xsc_early_stop: bool = False,
    save_rm: bool = True,
    initial_worst_xsc: float = float('inf'),
    train_rm_loader=None,
    dev_rm_loader=None,
    train_b1_fallback_loader=None,
    train_ntp_loader=None,
    reference_state=None,
) -> Optional[float]:
    """Run the LLM alignment phases (direct / BA / BCA alternation).

    Handles all three training modes. Returns best XSC metric (or None).
    In tuning mode: save_rm=False, xsc_early_stop=True.
    """
    # NTP-only mode: delegate entirely to its own function, no RM anywhere.
    if config.ntp_only:
        return _run_ntp_only_alignment(
            model=model, tokenizer=tokenizer, config=config,
            train_ntp_loader=train_ntp_loader,
            layer_optimizers=layer_optimizers, optimizers=optimizers, metrics_tracker=metrics_tracker,
            xsc_dir=xsc_dir, baseline_xsc_data=baseline_xsc_data, all_epoch_xsc_data=all_epoch_xsc_data,
            output_dir=output_dir, best_checkpoints=best_checkpoints, global_step=global_step,
            best_val_metric=best_val_metric, patience_counter=patience_counter,
            start_epoch=start_epoch_alternation, logger=logger, num_layers=num_layers,
            xsc_early_stop=xsc_early_stop, initial_worst_xsc=initial_worst_xsc,
        )

    # Direct alignment mode: delegate entirely to its own function
    if config.loss_type == "direct":
        return _run_direct_alignment(
            model=model, tokenizer=tokenizer, config=config, reward_models=reward_models,
            train_mixed_loader=train_mixed_loader, train_parallel_loader=train_parallel_loader,
            layer_optimizers=layer_optimizers, optimizers=optimizers, metrics_tracker=metrics_tracker,
            xsc_dir=xsc_dir, baseline_xsc_data=baseline_xsc_data, all_epoch_xsc_data=all_epoch_xsc_data,
            output_dir=output_dir, best_checkpoints=best_checkpoints, global_step=global_step,
            best_val_metric=best_val_metric, patience_counter=patience_counter,
            start_epoch=start_epoch_alternation, logger=logger,
            fixed_dev_parallel_batches=fixed_llm_eval_batches,
            save_rm=save_rm, xsc_early_stop=xsc_early_stop,
            initial_worst_xsc=initial_worst_xsc,
        )

    # Reset early stopping for alternation phase
    if xsc_dir is not None and baseline_xsc_data is not None:
        best_val_metric = float('-inf')
        patience_counter = 0
        logger.info(
            "[XSC] Resetting early stopping state for alternation phase "
            "(criterion: xstorycloze accuracy)."
        )

    # Unfreeze LM head for Phase B/C if configured
    if not config.freeze_lm_head_phase_bc:
        for param in model.lm_head.parameters():
            param.requires_grad_(True)
        logger.info("LM head unfrozen for Phase B/C (freeze_lm_head_phase_bc=False).")

    best_xsc_metric = None
    worst_xsc_so_far = initial_worst_xsc
    _current_round = start_epoch_alternation   # tracked by the round loop; saved for resume

    def _collect_data_cursors() -> Dict:
        # Persist the sequential-cursor position of each training file (B1/B2/A providers) so a
        # resume continues from the same record. Non-provider loaders (no .state) are skipped.
        cur = {}
        for _name, _ldr in (('b1', train_b1_fallback_loader), ('b2', train_ntp_loader),
                            ('a', train_rm_loader)):
            if hasattr(_ldr, 'state'):
                cur[_name] = _ldr.state()
        return cur

    def _check_xsc_and_stop(xsc_metric, epoch: int):
        nonlocal best_xsc_metric, worst_xsc_so_far
        if xsc_metric is None:
            return False
        if best_xsc_metric is None or xsc_metric > best_xsc_metric:
            best_xsc_metric = xsc_metric
        if xsc_early_stop:
            if epoch > 0 and xsc_metric <= worst_xsc_so_far:
                logger.info(f"[TuneStop] XSC {xsc_metric:.4f} <= worst {worst_xsc_so_far:.4f}. Stopping early.")
                return True
            worst_xsc_so_far = min(worst_xsc_so_far, xsc_metric)
        return False

    def _end_of_alternation_epoch(epoch: int, val_metrics: Dict, ckpt_name_prefix: str) -> bool:
        """Run XSC eval, save checkpoint, apply early stopping. Returns True if should stop."""
        nonlocal best_val_metric, patience_counter, all_epoch_xsc_data

        alternation_epoch_num = epoch + 1
        xsc_metric = None
        if xsc_dir is not None and baseline_xsc_data is not None:
            epoch_fn = _get_epoch_eval_fn(config)
            all_epoch_xsc_data, xsc_metric = epoch_fn(
                model, tokenizer, str(alternation_epoch_num), xsc_dir, config,
                baseline_xsc_data, all_epoch_xsc_data, config.input_device, logger,
            )
            if config.wandb_project:
                metric_key = _get_epoch_eval_metric_key(config)
                wandb.log({metric_key: xsc_metric, 'epoch': alternation_epoch_num})

        # Same dead-metric hazard as Phase A initial: 'accuracy' is a real signal only in bce
        # mode. When no xsc/mmmlu benchmark is configured (xsc_metric is None), fall back to
        # the metric the registry says this rm_loss_type actually computes.
        _fallback_metric_name = RM_METRIC_REGISTRY.get(
            getattr(config, 'rm_loss_type', 'bce'), {}
        ).get('metric', 'accuracy')
        ckpt_metric = xsc_metric if xsc_metric is not None else val_metrics.get(_fallback_metric_name, val_metrics.get('accuracy', 0.0))

        save_checkpoint(
            model, reward_models, optimizers, global_step,
            f'{ckpt_name_prefix}_epoch_{epoch+1}',
            alternation_epoch_num, best_val_metric, patience_counter, output_dir, config, logger, tokenizer,
            current_val_metric=ckpt_metric, best_checkpoints=best_checkpoints,
            save_rm=save_rm,
            extra_state={'alternation_round': _current_round, 'b_epoch': epoch,
                         'data_cursors': _collect_data_cursors()},
        )

        if _check_xsc_and_stop(xsc_metric, epoch):
            return True

        # Direction-aware — see the analogous fix in _run_direct_alignment.
        if _is_improvement(ckpt_metric, best_val_metric, config.early_stopping_min_delta,
                            _metric_mode(config, config.early_stopping_metric)):
            best_val_metric = ckpt_metric
            patience_counter = 0
        else:
            patience_counter += 1
            logger.info(
                f"[EarlyStopping] No improvement in alternation metric "
                f"({ckpt_metric:.4f} vs best {best_val_metric:.4f}). "
                f"Patience {patience_counter}/{config.early_stopping_patience}."
            )
            if patience_counter >= config.early_stopping_patience:
                logger.info(
                    f"[EarlyStopping] Stopping alternation after epoch {epoch + 1} "
                    f"(patience exhausted)."
                )
                return True

        return False

    if config.train_layers:
        # SINGLE-LAYER MODE: A → B1 → B2 alternation
        logger.info("\n" + "=" * 80)
        logger.info(f"SINGLE-LAYER MODE: Training layers {config.train_layers}")
        logger.info("Starting A → B1 (RM+KL) → B2 (NTP) Alternation (no odd/even split)")
        if start_epoch_alternation > 0:
            logger.info(f"Resuming from alternation epoch {start_epoch_alternation + 1}")
        logger.info("=" * 80)

        if reference_state is None:
            reference_state = build_reference_state(model, config, num_layers, config.device, logger)
        b1_dataloader = train_parallel_loader if config.prompt_completion_format else train_b1_fallback_loader
        b2_dataloader = train_ntp_loader if train_ntp_loader is not None else train_parallel_loader
        if b1_dataloader is None:
            raise ValueError(
                "Phase B1 has no data source: prompt_completion_format=False but "
                "train_b1_fallback_loader is None (check config.llm_train_path)."
            )

        # Round-based schedule: each round runs num_epochs_B1 B1-only epochs, then num_epochs_B2
        # B2-only epochs (separate epochs, not mixed), then one A retrain. Custom eval + early-stop
        # + checkpoint run after EVERY B-epoch (A doesn't change the policy, so no eval after it).
        # Resume restores the round/b_epoch counters + per-file data cursors; a fresh run starts each
        # provider at cursor 0.
        start_round, b_epoch = start_epoch_alternation, start_epoch_alternation
        if start_epoch_alternation > 0:
            start_round, b_epoch = _restore_round_resume(
                output_dir, train_b1_fallback_loader, train_ntp_loader, train_rm_loader, logger)
        last_val_metrics: Dict = {}
        should_stop = False

        for round_idx in range(start_round, config.num_epochs):
            _current_round = round_idx
            logger.info(f"\n=== Alternation Round {round_idx + 1}/{config.num_epochs} "
                        f"(B1 x{config.num_epochs_B1}, B2 x{config.num_epochs_B2}, then A) ===")

            for _ in range(config.num_epochs_B1):
                logger.info(f"\n--- Phase B1 (round {round_idx+1}, B-epoch {b_epoch+1}): "
                            f"RM + KL, layers 0..{max(config.train_layers)} ---")
                global_step, layer_reward, layer_metrics, llm_dev_stopped = train_phase_b1_rm_kl(
                    model, reward_models, b1_dataloader,
                    layer_optimizers, config.input_device, config, config.train_layers, num_layers,
                    global_step, logger, metrics_tracker, reference_state,
                    epoch=b_epoch, fixed_dev_parallel_batches=fixed_llm_eval_batches,
                )
                _maybe_save_viz(config, metrics_tracker, "B1", b_epoch, num_layers, config.train_layers, logger)
                if config.wandb_project:
                    wandb.log({'phase': 'B1', 'round': round_idx, 'b_epoch': b_epoch,
                               'transformer/avg_reward': layer_reward})
                if llm_dev_stopped or _end_of_alternation_epoch(b_epoch, last_val_metrics, 'B1'):
                    should_stop = True
                    break
                b_epoch += 1
            if should_stop:
                break

            if config.ntp_loss_enabled:
                for _ in range(config.num_epochs_B2):
                    logger.info(f"\n--- Phase B2 (round {round_idx+1}, B-epoch {b_epoch+1}): NTP, all layers ---")
                    global_step, ntp_avg, ntp_metrics, _ = train_phase_b2_ntp(
                        model, b2_dataloader,
                        layer_optimizers, optimizers.get('lm_head'),
                        config.input_device, config, num_layers,
                        global_step, logger, metrics_tracker, epoch=b_epoch,
                    )
                    if config.wandb_project:
                        wandb.log({'phase': 'B2', 'round': round_idx, 'b_epoch': b_epoch, 'ntp/avg_loss': ntp_avg})
                    if _end_of_alternation_epoch(b_epoch, last_val_metrics, 'B2'):
                        should_stop = True
                        break
                    b_epoch += 1
                if should_stop:
                    break

            # SAE-reward mode has no rm_optimizer (the SAE builds its own inside the retrain), so it
            # needs its own way past this gate.
            if rm_optimizer is not None or config.sae_reward_checkpoint:
                _cg = getattr(config, 'rm_loss_type', 'bce') in ('competence_gap', 'direct_logprob')
                global_step, train_metrics, last_val_metrics = _run_phase_a_retrain(
                    model, reward_models,
                    train_rm_loader if _cg and train_rm_loader else train_mixed_loader, rm_optimizer,
                    dev_rm_loader   if _cg and dev_rm_loader   else dev_mixed_loader,
                    fixed_eval_batches, config, global_step,
                    logger, metrics_tracker, tokenizer, round_idx, num_layers, config.train_layers,
                    reference_state=reference_state,
                )
                if config.wandb_project:
                    log_dict = {'phase': 'A_retrain', 'round': round_idx,
                                'rm_train/loss': train_metrics['loss'],
                                'rm_val/accuracy': last_val_metrics['accuracy']}
                    log_dict.update({f'rm_val/{k}': v for k, v in last_val_metrics.items()
                                     if k.startswith('accuracy/layer_')})
                    wandb.log(log_dict)

    else:
        # STANDARD MODE: B → C → A alternation (odd/even layers)
        logger.info("\n" + "=" * 80)
        logger.info("Starting B → C → A Alternation")
        if start_epoch_alternation > 0:
            logger.info(f"Resuming from alternation epoch {start_epoch_alternation + 1}")
        logger.info("=" * 80)

        if rm_optimizer is not None:
            _offload_optimizer_to_cpu(rm_optimizer)
            torch.cuda.empty_cache()
            logger.info("rm_optimizer offloaded to CPU (idle during B/C phases)")

        for epoch in range(start_epoch_alternation, config.num_epochs):
            logger.info(f"\nAlternation Epoch {epoch + 1}")

            even_layers = get_trainable_layer_indices(config, "even_layers", num_layers)
            odd_layers = get_trainable_layer_indices(config, "odd_layers", num_layers)

            if epoch > start_epoch_alternation:
                _restore_layers_to_device(reward_models, layer_optimizers, even_layers, config.compute_device)
                logger.info(f"Restored even-layer RMs and optimizer states to GPU for Phase B (epoch {epoch + 1})")

            _offload_layers_to_cpu(reward_models, layer_optimizers, odd_layers)
            _free_layer_grads(model, odd_layers)
            torch.cuda.empty_cache()
            logger.info(f"Offloaded odd-layer RMs and optimizer states to CPU for Phase B (epoch {epoch + 1})")

            logger.info("\n--- Phase B: Training Even Layers ---")
            global_step, even_reward, even_metrics, even_dev_stopped = train_transformer_layers(
                model, reward_models, train_parallel_loader,
                layer_optimizers, config.input_device, config, even_layers,
                global_step, logger, metrics_tracker, phase_name="B",
                tokenizer=tokenizer, fixed_eval_samples=fixed_generation_samples,
                epoch=epoch,
                lm_head_optimizer=optimizers.get('lm_head'),
                fixed_dev_parallel_batches=fixed_llm_eval_batches,
            )

            _maybe_save_viz(config, metrics_tracker, "B", epoch, num_layers, even_layers, logger)

            if even_dev_stopped:
                break

            _offload_layers_to_cpu(reward_models, layer_optimizers, even_layers)
            _free_layer_grads(model, even_layers)
            _restore_layers_to_device(reward_models, layer_optimizers, odd_layers, config.compute_device)
            torch.cuda.empty_cache()
            logger.info(f"Swapped even→CPU, odd→GPU for Phase C (epoch {epoch + 1})")

            logger.info("\n--- Phase C: Training Odd Layers ---")
            global_step, odd_reward, odd_metrics, odd_dev_stopped = train_transformer_layers(
                model, reward_models, train_parallel_loader,
                layer_optimizers, config.input_device, config, odd_layers,
                global_step, logger, metrics_tracker, phase_name="C",
                tokenizer=tokenizer, fixed_eval_samples=fixed_generation_samples,
                epoch=epoch,
                lm_head_optimizer=optimizers.get('lm_head'),
                fixed_dev_parallel_batches=fixed_llm_eval_batches,
            )

            _maybe_save_viz(config, metrics_tracker, "C", epoch, num_layers, odd_layers, logger)

            if odd_dev_stopped:
                break

            if rm_optimizer is not None:
                _restore_layers_to_device(reward_models, layer_optimizers, even_layers, config.compute_device)
                _restore_optimizer_to_device(rm_optimizer, config.compute_device)
                torch.cuda.empty_cache()
                logger.info(f"Restored even-layer RMs and rm_optimizer to GPU for Phase A retrain (epoch {epoch + 1})")

                _cg = getattr(config, 'rm_loss_type', 'bce') in ('competence_gap', 'direct_logprob')
                global_step, train_metrics, val_metrics = _run_phase_a_retrain(
                    model, reward_models,
                    train_rm_loader if _cg and train_rm_loader else train_mixed_loader, rm_optimizer,
                    dev_rm_loader   if _cg and dev_rm_loader   else dev_mixed_loader,
                    fixed_eval_batches, config, global_step,
                    logger, metrics_tracker, tokenizer, epoch, num_layers, None,
                )

                _offload_optimizer_to_cpu(rm_optimizer)
                torch.cuda.empty_cache()
            else:
                train_metrics = {'loss': 0.0, 'accuracy': 0.0}
                val_metrics = {'loss': 0.0, 'accuracy': 0.0}

            if config.wandb_project:
                log_dict = {
                    'phase': 'BCA_alternation', 'epoch': epoch,
                    'transformer_even/avg_reward': even_reward,
                    'transformer_odd/avg_reward': odd_reward,
                    'rm_train/loss': train_metrics['loss'],
                    'rm_val/accuracy': val_metrics['accuracy'],
                }
                log_dict.update({f'rm_val/{k}': v for k, v in val_metrics.items() if k.startswith('accuracy/layer_')})
                wandb.log(log_dict)

            if _end_of_alternation_epoch(epoch, val_metrics, 'BCA'):
                break

    return best_xsc_metric


