"""CLI entry point: argument parsing and the top-level dispatch to tuning / direct-alignment /
the full Phase A + LLM-alternation pipeline."""

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

import torch
import wandb
from transformers import AutoTokenizer

from .benchmarks import run_mmmlu_baseline, run_xstorycloze_baseline, _validate_eval_language
from .checkpointing import save_checkpoint
from .config import RewardModelConfig, TrainingConfig
from .datasets import NTPTextDataset
from .kl_reference import build_reference_state
from .model_utils import resolve_base_model, set_seed, tokenizer_source
from .orchestration import _run_direct_alignment, _run_hyperparameter_tuning, _run_llm_phases, _run_phase_a_initial
from .setup import _handle_resume, _setup_dataloaders, _setup_model_and_tokenizer, _setup_reward_models_and_optimizers


def main():
    parser = argparse.ArgumentParser(description="Layerwise reward model training")
    parser.add_argument('--config', type=str, required=True, help='Path to config JSON file')
    parser.add_argument('--save_name', type=str, default=None, help='Override save_name from config')
    parser.add_argument('--resume', action='store_true', help='Resume from latest checkpoint')
    parser.add_argument('--resume_from', type=str, default=None, help='Resume from specific checkpoint directory')
    parser.add_argument('--max_steps', type=int, default=None, help='Max training steps (for debugging)')
    parser.add_argument('--wandb_mode', type=str, default='online', choices=['online', 'offline', 'disabled'])
    parser.add_argument('--debug', action='store_true', help='Debug mode')
    args = parser.parse_args()

    # Load config
    with open(args.config, 'r') as f:
        config_dict = json.load(f)

    # Convert nested reward_model dict to RewardModelConfig
    if 'reward_model' in config_dict and isinstance(config_dict['reward_model'], dict):
        config_dict['reward_model'] = RewardModelConfig(**config_dict['reward_model'])

    # Create config object
    config = TrainingConfig(**config_dict)

    # Override save_name if provided on command line (re-derives all paths)
    if args.save_name:
        config.save_name = args.save_name
        config.__post_init__()

    # Create output directory (may be remote when remote_models_dir is set)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Always create local dir for summary.html
    Path(config.local_output_dir).mkdir(parents=True, exist_ok=True)

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(output_dir / 'training.log'),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)

    # Set seed
    set_seed(config.seed)

    # XStoryCloze setup (done early; baseline eval happens after model load)
    xsc_dir = None
    baseline_xsc_data = None
    all_epoch_xsc_data = []

    if (config.xstorycloze_baseline_model and config.xstorycloze_baseline_model_name) \
            or config.eval_benchmark == "custom":
        _validate_eval_language(config)
        if config.eval_benchmark == "mmmlu":
            xsc_dir = Path(config.mmmlu_results_dir)
        elif config.eval_benchmark == "custom":
            xsc_dir = Path(config.custom_results_dir)
        else:
            xsc_dir = Path(config.xstorycloze_results_dir)
        xsc_dir.mkdir(parents=True, exist_ok=True)
        registry_path = xsc_dir / "epoch_registry.json"
        if registry_path.exists():
            with open(registry_path) as f:
                all_epoch_xsc_data = json.load(f)
            logger.info(
                f"[XSC] Loaded {len(all_epoch_xsc_data)} existing epoch entries from registry."
            )

    # Initialize wandb
    if config.wandb_project and args.wandb_mode != 'disabled':
        wandb.init(
            project=config.wandb_project,
            name=config.wandb_run_name,
            config=asdict(config),
            mode=args.wandb_mode
        )

    logger.info(f"Starting layerwise training with config: {config}")

    # --- Model, tokenizer, LoRA, and freezing ---
    # In tuning mode, _run_tune_config below loads its own fresh model per run — so this
    # initial load is wasted whenever nothing else here actually needs a real model
    # instance. That's true when config.use_lora and no reference_model_path is set:
    # build_reference_state's "disable_adapter" branch returns a plain {"mode": ...} dict
    # without touching its model/num_layers arguments at all (the KL reference and "custom"
    # eval baseline both just call model.disable_adapter() on whichever model is live at use
    # time — not tied to which model built this dict). All other combinations (use_lora=False,
    # or reference_model_path set) genuinely need real weights here (weight-swap snapshot /
    # external reference model), so fall back to the normal full load.
    # An adapter model_name also needs the real model here: build_reference_state defaults the
    # KL reference to that adapter, which it must load onto the live PeftModel.
    _base_model_id, _init_adapter = resolve_base_model(config.model_name)
    skip_model_load = (bool(config.tune_params) and config.use_lora
                       and not config.reference_model_path and _init_adapter is None)
    if skip_model_load:
        logger.info("[Tune] Skipping initial model load (each tune run loads its own).")
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_source(_base_model_id, _init_adapter))
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
        tokenizer.padding_side = 'right'
        model = None
    else:
        model, tokenizer, text_model, num_layers = _setup_model_and_tokenizer(config, logger)

    # KL reference model/snapshot — built once, here, ready before Phase B1 needs it for the KL
    # regularizer. (The custom eval logs raw logprob, not a delta, so it needs no reference.)
    reference_state = None
    if config.kl_enabled:
        reference_state = build_reference_state(
            model, config, None if skip_model_load else num_layers, config.device, logger)

    # XStoryCloze/MMMLU/custom baseline evaluation (done once here, after HF login, before LoRA/freeze)
    if xsc_dir is not None:
        logger.info("[XSC] Setting up baseline evaluation...")
        if config.eval_benchmark == "mmmlu":
            baseline_xsc_data = run_mmmlu_baseline(config, xsc_dir, config.device, logger, model=model, tokenizer=tokenizer)
        elif config.eval_benchmark == "custom":
            # custom_test_path is a directory of per-language test files (prefer *.test.jsonl;
            # fall back to *.jsonl) or a single file. Each becomes one entry in custom_datasets,
            # labeled by the locale prefix of the filename. run_custom_eval_epoch evaluates each
            # separately (per-language + macro-aggregate logprob/F1) and selects on macro dev F1
            # over the llm_ntp_dev_path directory, falling back to test macro logprob when unset.
            ctp = Path(config.custom_test_path)
            if ctp.is_dir():
                files = sorted(ctp.glob("*.test.jsonl")) or sorted(ctp.glob("*.jsonl"))
                if not files:
                    raise ValueError(f"custom_test_path directory {ctp} has no *.jsonl files")
            else:
                files = [ctp]
            custom_datasets = {
                f.name.split('.')[0]: NTPTextDataset(
                    str(f), tokenizer, config.max_length,
                    prompt_completion_format=config.ntp_prompt_completion_format)
                for f in files
            }
            # Held-out DEV language set for early-stopping/checkpoint selection (macro dev F1):
            # llm_ntp_dev_path is a DIRECTORY of per-language dev files, globbed exactly like
            # custom_test_path (a single file also works). Only the file paths are needed (F1 scores
            # raw records via _load_official_records), so no tokenized datasets are built here.
            dev_files = {}
            if config.llm_ntp_dev_path:
                dvp = Path(config.llm_ntp_dev_path)
                if dvp.is_dir():
                    dfiles = sorted(dvp.glob("*.test.jsonl")) or sorted(dvp.glob("*.jsonl"))
                    if not dfiles:
                        raise ValueError(f"llm_ntp_dev_path directory {dvp} has no *.jsonl files")
                else:
                    dfiles = [dvp]
                dev_files = {f.name.split('.')[0]: str(f) for f in dfiles}
            logger.info(f"[Custom] {len(custom_datasets)} eval file(s): {sorted(custom_datasets)}; "
                        f"dev F1 file(s)={len(dev_files)} {sorted(dev_files)}")
            baseline_xsc_data = {"custom_datasets": custom_datasets,
                                 "official_records_by_lang": {},
                                 "dev_files": dev_files, "dev_official_records_by_lang": {}}
        else:
            baseline_xsc_data = run_xstorycloze_baseline(config, xsc_dir, config.device, logger, model=model, tokenizer=tokenizer)

    # Hyperparameter tuning mode: free model (each run reloads it) and branch to tuning loop
    if config.tune_params:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _run_hyperparameter_tuning(config, args, tokenizer, baseline_xsc_data, xsc_dir, logger)
        if config.wandb_project:
            wandb.finish()
        return

    # --- Reward models, optimizers, metrics tracker ---
    reward_models, layer_optimizers, optimizers, metrics_tracker = (
        _setup_reward_models_and_optimizers(config, model, text_model, num_layers, logger)
    )
    rm_optimizer = optimizers['rm']

    # --- Datasets and dataloaders ---
    (train_mixed_loader, train_parallel_loader, dev_mixed_loader,
     fixed_eval_batches, fixed_generation_samples,
     fixed_llm_eval_batches,
     train_rm_loader, dev_rm_loader,
     train_b1_fallback_loader,
     train_ntp_loader,
     ) = _setup_dataloaders(config, tokenizer, logger)

    # --- Resume / skip logic ---
    (global_step, best_val_metric, patience_counter,
     start_epoch_initial_A, start_epoch_alternation, best_checkpoints) = (
        _handle_resume(args, config, output_dir, model, reward_models, optimizers, logger)
    )

    # Direct alignment (loss_type="direct") bypasses Phase A/B/C RM alternation entirely.
    if config.loss_type == "direct":
        logger.info("loss_type='direct': skipping RM Phase A, running direct alignment loop.")
        _run_direct_alignment(
            model=model, tokenizer=tokenizer, config=config,
            reward_models=reward_models,
            train_mixed_loader=train_mixed_loader,
            train_parallel_loader=train_parallel_loader,
            layer_optimizers=layer_optimizers, optimizers=optimizers,
            metrics_tracker=metrics_tracker,
            xsc_dir=xsc_dir, baseline_xsc_data=baseline_xsc_data,
            all_epoch_xsc_data=all_epoch_xsc_data,
            output_dir=output_dir, best_checkpoints=best_checkpoints,
            global_step=global_step, best_val_metric=best_val_metric,
            patience_counter=patience_counter,
            start_epoch=start_epoch_alternation,
            logger=logger,
            fixed_dev_parallel_batches=fixed_llm_eval_batches,
        )
        return

    # NTP-only mode: skip Phase A and Phase B1 entirely, no RM anywhere.
    if config.ntp_only:
        logger.info("ntp_only=True: skipping RM Phase A and Phase B1, running NTP-only alignment.")
        _run_llm_phases(
            model=model, tokenizer=tokenizer, config=config,
            reward_models=None, layer_optimizers=layer_optimizers, optimizers=optimizers,
            train_mixed_loader=train_mixed_loader, train_parallel_loader=train_parallel_loader,
            dev_mixed_loader=dev_mixed_loader, fixed_eval_batches=fixed_eval_batches,
            fixed_generation_samples=fixed_generation_samples, fixed_llm_eval_batches=fixed_llm_eval_batches,
            metrics_tracker=metrics_tracker, xsc_dir=xsc_dir,
            baseline_xsc_data=baseline_xsc_data, all_epoch_xsc_data=all_epoch_xsc_data,
            output_dir=output_dir, best_checkpoints=best_checkpoints,
            global_step=global_step, best_val_metric=best_val_metric, patience_counter=patience_counter,
            logger=logger,
            num_layers=num_layers, start_epoch_alternation=start_epoch_alternation,
            rm_optimizer=None, save_rm=False,
            train_rm_loader=train_rm_loader, dev_rm_loader=dev_rm_loader,
            train_b1_fallback_loader=train_b1_fallback_loader,
            train_ntp_loader=train_ntp_loader,
            reference_state=reference_state,
        )
        return

    # Phase A initial fits the CrossAttentionRM from scratch. In SAE-reward mode there is nothing
    # to fit — the SAE arrives already fine-tuned by sae_finetune.py — so it is skipped outright
    # rather than run against a frozen module.
    if config.sae_reward_checkpoint:
        logger.info("SAE-reward mode: skipping Phase A initial (the reward SAE is pre-trained).")
    else:
        # Phase A: Initial RM training until convergence
        global_step, best_val_metric, patience_counter, best_checkpoints, all_epoch_xsc_data = _run_phase_a_initial(
            model=model, reward_models=reward_models, train_mixed_loader=train_mixed_loader,
            rm_optimizer=rm_optimizer, dev_mixed_loader=dev_mixed_loader,
            fixed_eval_batches=fixed_eval_batches, config=config, global_step=global_step,
            logger=logger, metrics_tracker=metrics_tracker, tokenizer=tokenizer,
            num_layers=num_layers, output_dir=output_dir, best_checkpoints=best_checkpoints,
            xsc_dir=xsc_dir, baseline_xsc_data=baseline_xsc_data,
            all_epoch_xsc_data=all_epoch_xsc_data,
            start_epoch=start_epoch_initial_A,
            best_val_metric=best_val_metric,
            patience_counter=patience_counter,
            optimizers=optimizers,
            train_rm_loader=train_rm_loader,
            dev_rm_loader=dev_rm_loader,
        )

    # LLM alternation phases (BA or BCA depending on train_layers config)
    _run_llm_phases(
        model=model, tokenizer=tokenizer, config=config,
        reward_models=reward_models, layer_optimizers=layer_optimizers, optimizers=optimizers,
        train_mixed_loader=train_mixed_loader, train_parallel_loader=train_parallel_loader,
        dev_mixed_loader=dev_mixed_loader, fixed_eval_batches=fixed_eval_batches,
        fixed_generation_samples=fixed_generation_samples, fixed_llm_eval_batches=fixed_llm_eval_batches,
        metrics_tracker=metrics_tracker, xsc_dir=xsc_dir,
        baseline_xsc_data=baseline_xsc_data, all_epoch_xsc_data=all_epoch_xsc_data,
        output_dir=output_dir, best_checkpoints=best_checkpoints,
        global_step=global_step, best_val_metric=best_val_metric, patience_counter=patience_counter,
        logger=logger,
        num_layers=num_layers, start_epoch_alternation=start_epoch_alternation,
        rm_optimizer=rm_optimizer,
        # An SAE "reward model" is 2.1GB of frozen weights that already live on disk; writing it
        # into every checkpoint would cost save_total_limit x that for nothing. Phase A's retrain
        # writes its own sae_retrain/round_*/sae_finetuned.pt when the SAE actually changes.
        save_rm=not bool(config.sae_reward_checkpoint),
        train_rm_loader=train_rm_loader, dev_rm_loader=dev_rm_loader,
        train_b1_fallback_loader=train_b1_fallback_loader,
        train_ntp_loader=train_ntp_loader,
        reference_state=reference_state,
    )

    # Final save
    logger.info("\nTraining complete. Saving final checkpoint...")
    final_epoch = config.max_epoch_initial_A + config.num_epochs
    save_checkpoint(model, reward_models, optimizers, global_step, 'final',
                   final_epoch, best_val_metric, patience_counter, output_dir, config, logger, tokenizer,
                   current_val_metric=None, best_checkpoints=best_checkpoints,
                   save_rm=not bool(config.sae_reward_checkpoint))

    logger.info("Training finished successfully!")

    if config.wandb_project:
        wandb.finish()


