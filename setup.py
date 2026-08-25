"""One-time-per-run construction of model/tokenizer/reward-models/dataloaders, resume
handling, and the Phase-A-retrain sub-loop + viz helper it needs."""

import json
import logging
import os
import random
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from train_layerwise_viz import collect_phase_metrics, generate_html_report

from .checkpointing import (
    _cleanup_initial_a_checkpoints,
    find_best_phase_a_checkpoint,
    find_latest_checkpoint,
    load_checkpoint,
)
from .config import MetricsTracker, TrainingConfig
from .eval_registry import _metric_mode
from .datasets import (
    ContrastiveDataset, FileCursorProvider, JsonlCursorReader, MemoryCursorProvider,
    NTPTextDataset, ParallelDataset, RMPairDataset,
)
from .model_utils import (
    _assert_no_offload, _get_text_model, _resolve_pipeline_devices, resolve_base_model,
    set_requires_grad, tokenizer_source,
)
from .reward_models import LayerwiseRewardModels
from .training_loops import evaluate_reward_models, train_reward_models


def _setup_model_and_tokenizer(config: "TrainingConfig", logger: logging.Logger,
                                adapter_checkpoint: Optional[Path] = None):
    """Load model and tokenizer, apply LoRA and freezing. Returns (model, tokenizer, text_model, num_layers).

    adapter_checkpoint: if set (and config.use_lora=True), load a previously-trained LoRA
    adapter from this directory (via PeftModel.from_pretrained) instead of initializing a
    fresh one — used by eval-only entry points to load a trained checkpoint's weights.

    config.model_name may itself be a PEFT adapter dir (see resolve_base_model): its base model
    is loaded and the adapter becomes the *trainable* policy adapter, so training continues from
    those weights instead of a fresh LoRA. That forces use_lora=True — only the adapter is ever
    finetuned, never the full model.
    """
    if not os.environ.get("HF_TOKEN"):
        logger.warning("HF_TOKEN is not set; gated-model downloads will fail. "
                       "Export it before launching (see README).")

    base_model_id, init_adapter = resolve_base_model(config.model_name)
    if init_adapter is not None:
        logger.info(f"model_name is a LoRA adapter: {init_adapter}")
        logger.info(f"Resolved base model from its adapter_config.json: {base_model_id}")
        if not config.use_lora:
            logger.warning(
                "use_lora=False is ignored when model_name is a LoRA adapter — forcing "
                "use_lora=True so training continues on that adapter rather than the full model."
            )
            config.use_lora = True

    logger.info(f"Loading model: {base_model_id}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source(base_model_id, init_adapter))
    n_gpus = torch.cuda.device_count()
    # See TrainingConfig.use_bf16_base_model docstring: the base model is fully frozen, so
    # bf16 costs nothing in training quality and halves weight memory (opt-in, default fp32).
    model_dtype = torch.bfloat16 if config.use_bf16_base_model else torch.float32
    if n_gpus > 1:
        logger.info(f"{n_gpus} GPUs visible — loading with device_map='balanced'")
        model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            torch_dtype=model_dtype,
            device_map="balanced",
        )
        _assert_no_offload(model.hf_device_map, "main model")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            torch_dtype=model_dtype,
        ).to(config.device)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = 'right'
    logger.info(
        f"Tokenizer config: pad_token={tokenizer.pad_token}, "
        f"pad_token_id={tokenizer.pad_token_id}, padding_side={tokenizer.padding_side}"
    )

    text_model = _get_text_model(model)
    _text_cfg = getattr(model.config, 'text_config', model.config)
    config.hidden_dim = _text_cfg.hidden_size
    num_layers = len(text_model.layers)
    logger.info(f"Model has {num_layers} layers with hidden_dim={config.hidden_dim}")

    if config.use_lora:
        if adapter_checkpoint is not None or init_adapter is not None:
            # adapter_checkpoint (eval entry points) wins over init_adapter (model_name), since
            # it names a later checkpoint of the same lineage. It also stays frozen — only a
            # model_name-supplied adapter is loaded trainable, to be finetuned further.
            is_train = adapter_checkpoint is None
            adapter_path = str(adapter_checkpoint) if adapter_checkpoint is not None else init_adapter
            logger.info(f"Loading trained LoRA adapter from {adapter_path} (is_trainable={is_train})...")
            # is_trainable=True is required: adapters are saved with inference_mode=true, so the
            # default load would freeze every LoRA parameter and nothing would train.
            model = PeftModel.from_pretrained(model, adapter_path, is_trainable=is_train)
            _loaded = model.peft_config[model.active_adapter]
            logger.info(
                f"Adapter hyperparameters come from the loaded adapter (r={_loaded.r}, "
                f"lora_alpha={_loaded.lora_alpha}, lora_dropout={_loaded.lora_dropout}); "
                f"config lora_r/lora_alpha/lora_dropout "
                f"({config.lora_r}/{config.lora_alpha}/{config.lora_dropout}) are ignored."
            )
        else:
            logger.info("Applying LoRA...")
            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=config.lora_r,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                 "gate_proj", "up_proj", "down_proj"]
            )
            model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    if config.freeze_embeddings:
        set_requires_grad(text_model.embed_tokens, False)
    if config.freeze_lm_head:
        set_requires_grad(model.lm_head, False)

    config.input_device, config.compute_device = _resolve_pipeline_devices(model)
    logger.info(f"input_device={config.input_device}, compute_device={config.compute_device}")

    return model, tokenizer, text_model, num_layers


def _setup_reward_models_and_optimizers(config, model, text_model, num_layers, logger):
    """Initialize reward models, per-layer optimizers, and metrics tracker."""
    if config.ntp_only:
        logger.info("ntp_only=True: skipping reward-model construction.")
        reward_models = None
        rm_optimizer = None
    elif config.sae_reward_checkpoint:
        # Imported here, not at module top, so runs that don't use an SAE never pull the SAE stack.
        from .sae_reward import build_sae_rewards, latest_retrain_checkpoint
        resumed = latest_retrain_checkpoint(config)
        if resumed:
            logger.info("Resuming the SAE reward from the latest retrain checkpoint: %s", resumed)
            config.sae_reward_checkpoint = resumed
        reward_models = build_sae_rewards(config, logger)
        # No RM parameters to fit: the SAE is trained by sae_finetune (offline) and by Phase A's
        # retrain (which builds its own optimizer). A None here is also what keeps _run_llm_phases
        # from calling the CrossAttentionRM retrain path.
        rm_optimizer = None
    else:
        logger.info("Initializing reward models...")
        rm_layer_indices = config.train_layers if config.train_layers else None
        rm_hidden_dim = config.hidden_dim
        reward_models = LayerwiseRewardModels(
            num_layers=num_layers,
            hidden_dim=rm_hidden_dim,
            config=config.reward_model,
            layer_indices=rm_layer_indices,
        ).to(config.compute_device)

        if config.train_layers:
            logger.info(f"Single-layer mode: training only layers {config.train_layers}")
        logger.info(f"Total RM parameters: {sum(p.numel() for p in reward_models.parameters())}")

        alignment_head_lr = getattr(config, 'alignment_head_lr', None)
        if alignment_head_lr is not None:
            # Split params: token_comparator + alignment_head (the higher-capacity MLPs that
            # showed a tendency to collapse to a near-constant output) get their own, typically
            # lower, LR — everything else (q_proj/k_proj/v_proj/q_norm/k_norm/input_norm/
            # _temp_raw/q_bypass_proj) stays at learning_rate_rm.
            head_params = []
            other_params = []
            for name, p in reward_models.named_parameters():
                if 'token_comparator' in name or 'alignment_head' in name:
                    head_params.append(p)
                else:
                    other_params.append(p)
            rm_optimizer = torch.optim.Adam(
                [
                    {'params': other_params, 'lr': config.learning_rate_rm},
                    {'params': head_params, 'lr': alignment_head_lr},
                ],
                weight_decay=config.weight_decay,
            )
            logger.info(
                f"RM optimizer: {len(other_params)} attention params @ lr={config.learning_rate_rm}, "
                f"{len(head_params)} comparator/alignment_head params @ lr={alignment_head_lr}"
            )
        else:
            rm_optimizer = torch.optim.Adam(
                reward_models.parameters(),
                lr=config.learning_rate_rm,
                weight_decay=config.weight_decay,
            )

    # Transformer/LoRA optimizer (one per layer). This is what trains the NTP/SFT loss
    # (Phase B2) in both ntp_only and alignment mode, and — shared — the B1/A transformer
    # updates. AdamW with weight_decay=0 to match the paper's supervised-FT baseline (plain
    # Adam couples L2 decay into every step). Per-layer AdamW is equivalent to a single AdamW
    # over all params (Adam is per-parameter); global grad-clipping is applied in the loop.
    layer_optimizers = {}
    for idx in range(num_layers):
        layer_optimizers[idx] = torch.optim.AdamW(
            text_model.layers[idx].parameters(),
            lr=config.learning_rate_transformer,
            weight_decay=0.0,
        )

    # LM head optimizer — only used when freeze_lm_head_phase_bc=False.
    # It receives NTP gradients only (not alignment gradients).
    lm_head_optimizer = None
    if not config.freeze_lm_head_phase_bc:
        lm_head_optimizer = torch.optim.AdamW(
            model.lm_head.parameters(),
            lr=config.learning_rate_transformer,
            weight_decay=0.0,
        )
        logger.info("LM head optimizer created (freeze_lm_head_phase_bc=False).")

    optimizers = {'rm': rm_optimizer, 'layers': layer_optimizers, 'lm_head': lm_head_optimizer}
    metrics_tracker = MetricsTracker(window_size=config.metrics_window_size)
    return reward_models, layer_optimizers, optimizers, metrics_tracker


def _setup_dataloaders(config, tokenizer, logger):
    """Create datasets, dataloaders, and fixed eval/generation samples."""
    logger.info("Loading datasets...")
    rm_lang_keys = config.rm_lang_keys or [config.src_lang_key]

    # --- RM training dataset (competence_gap mode) ---
    train_rm_loader = None
    dev_rm_loader   = None
    uses_regression = getattr(config, 'rm_loss_type', 'bce') in ('competence_gap', 'direct_logprob')
    # Phase-A RM data: sequential cursor provider (read the next slab per epoch from rm_train_path,
    # no full-file load, no shuffle) instead of a fully-tokenized in-memory RMPairDataset.
    _rm_train_available = bool(uses_regression and getattr(config, 'rm_train_path', None))
    train_rm_provider = None
    if _rm_train_available:
        train_rm_provider = FileCursorProvider(
            JsonlCursorReader(config.rm_train_path),
            build_dataset=lambda recs: RMPairDataset(
                records=recs, tokenizer=tokenizer, max_length=config.max_length,
                src_lang_key=config.src_lang_key,
                prompt_completion_format=config.prompt_completion_format,
                completion_max_length=config.completion_max_length,
                mixed_lang=config.mixed_lang_alignment),
            batch_size=config.batch_size, num_workers=config.num_workers,
            max_batches_per_epoch=config.max_batches_per_epoch,
        )
        logger.info(f"RM train: sequential cursor provider over {config.rm_train_path}")
    if uses_regression and getattr(config, 'rm_dev_path', None):
        dev_rm_dataset = RMPairDataset(
            config.rm_dev_path, tokenizer, config.max_length,
            max_samples=config.max_dev_samples,
            src_lang_key=config.src_lang_key,
            prompt_completion_format=config.prompt_completion_format,
                completion_max_length=config.completion_max_length,
            mixed_lang=config.mixed_lang_alignment,
        )
        logger.info(f"Loaded {len(dev_rm_dataset)} RM dev records (competence_gap mode)")
    else:
        dev_rm_dataset = None

    # --- BCE mixed dataset (legacy / bce mode) ---
    # Every downstream call site falls back to train_mixed_loader/dev_mixed_loader only
    # when NOT in competence_gap mode (or when the RM dataset failed to build) — see e.g.
    # `train_rm_loader if _cg and train_rm_loader else train_mixed_loader`. So when
    # competence_gap mode already has valid RM datasets, ContrastiveDataset is unused here
    # and must be skipped: it reads config.src_lang_key from llm_train_path, which is a
    # different (LLM-side) data file that may use an unrelated language key entirely.
    _mixed_dataset_needed = not (uses_regression and _rm_train_available and dev_rm_dataset is not None)
    if config.llm_train_path and _mixed_dataset_needed:
        train_mixed_dataset = ContrastiveDataset(
            config.llm_train_path, tokenizer, config.max_length,
            max_samples=config.max_train_samples, src_lang_key=config.src_lang_key,
            lang_keys=rm_lang_keys, prompt_completion_format=config.prompt_completion_format,
        )
        dev_mixed_dataset = ContrastiveDataset(
            config.llm_dev_path, tokenizer, config.max_length,
            max_samples=config.max_dev_samples, src_lang_key=config.src_lang_key,
            lang_keys=rm_lang_keys, prompt_completion_format=config.prompt_completion_format,
        )
    else:
        train_mixed_dataset = None
        dev_mixed_dataset   = None

    # In prompt_completion_format mode ParallelDataset is the Phase-B1 source (full load). Otherwise
    # it's only used for a handful of generation-log samples, so load a small head slice instead of
    # tokenizing the whole multi-million-line llm_train file.
    train_parallel_dataset = None
    if not config.ntp_only:
        # Full load only when ParallelDataset is an actual training source: prompt_completion_format
        # (Phase B1 in single-layer mode) or standard B/C mode (not config.train_layers). In
        # single-layer + non-pcf mode it's used only for a few generation-log samples -> small head.
        _parallel_is_train_src = config.prompt_completion_format or not config.train_layers
        _parallel_cap = config.max_train_samples if _parallel_is_train_src else 256
        train_parallel_dataset = ParallelDataset(
            config.llm_train_path, tokenizer, config.max_length,
            max_samples=_parallel_cap, src_lang_key=config.src_lang_key,
            prompt_completion_format=config.prompt_completion_format,
                completion_max_length=config.completion_max_length,
            mixed_lang=config.mixed_lang_alignment,
        )

    # --- Phase B1 fallback (config.train_layers mode, prompt_completion_format=False) ---
    # RM+KL need a completion_mask, which ParallelDataset only provides in prompt_completion_format
    # mode. When there's no explicit prompt/completion split in the LLM data, Phase B1 instead
    # sources its data from RMPairDataset (whole sequence as the completion span), pointed at
    # llm_train_path rather than rm_train_path.
    train_b1_provider = None
    if config.train_layers and not config.prompt_completion_format and config.llm_train_path:
        train_b1_provider = FileCursorProvider(
            JsonlCursorReader(config.llm_train_path),
            build_dataset=lambda recs: RMPairDataset(
                records=recs, tokenizer=tokenizer, max_length=config.max_length,
                src_lang_key=config.src_lang_key, prompt_completion_format=False,
                mixed_lang=config.mixed_lang_alignment),
            batch_size=config.batch_size, num_workers=config.num_workers,
            max_batches_per_epoch=config.max_batches_per_epoch,
        )
        logger.info(f"Phase B1 fallback: sequential cursor provider over {config.llm_train_path}")

    # --- Decoupled Phase B2 (NTP) data source ---
    train_ntp_dataset = None
    if config.llm_ntp_train_path:
        train_ntp_dataset = NTPTextDataset(
            config.llm_ntp_train_path, tokenizer, config.max_length,
            prompt_completion_format=config.ntp_prompt_completion_format,
            completion_max_length=config.completion_max_length,
            max_samples=config.max_train_samples,
        )
        logger.info(f"Loaded {len(train_ntp_dataset)} Phase B2 NTP records "
                    f"from {config.llm_ntp_train_path}")

    logger.info(
        f"Loaded "
        f"{len(train_mixed_dataset) if train_mixed_dataset else 0} mixed samples, "
        f"{len(train_parallel_dataset) if train_parallel_dataset else 0} parallel samples, "
        f"{len(dev_mixed_dataset) if dev_mixed_dataset else 0} dev mixed samples"
    )

    dataloader_kwargs = {
        'batch_size': config.batch_size,
        'num_workers': config.num_workers,
        'pin_memory': config.num_workers > 0 and config.device == 'cuda',
    }
    train_mixed_loader   = DataLoader(train_mixed_dataset,   shuffle=True,  **dataloader_kwargs) if train_mixed_dataset   else None
    dev_mixed_loader     = DataLoader(dev_mixed_dataset,     shuffle=False, **dataloader_kwargs) if dev_mixed_dataset     else None
    train_parallel_loader = (DataLoader(train_parallel_dataset, shuffle=False, **dataloader_kwargs)
                              if train_parallel_dataset is not None else None)
    # B1 (fallback) and A are sequential cursor providers; B2 (NTP) is a small in-memory dataset
    # consumed sequentially via a cursor. All are passed where a train loader used to be — the phase
    # trainers hand them to _sample_epoch_batches, which delegates to provider.next_loader().
    train_rm_loader      = train_rm_provider
    dev_rm_loader        = DataLoader(dev_rm_dataset,        shuffle=False, **dataloader_kwargs) if dev_rm_dataset        else None
    train_b1_fallback_loader = train_b1_provider
    # ntp_full_epoch: pass max_batches_per_epoch=0 so MemoryCursorProvider iterates the entire
    # NTP train set each B2 epoch (decoupled from B1/A, which keep config.max_batches_per_epoch).
    _ntp_mbpe = 0 if getattr(config, 'ntp_full_epoch', False) else config.max_batches_per_epoch
    train_ntp_loader = (MemoryCursorProvider(train_ntp_dataset, config.batch_size, config.num_workers,
                                             _ntp_mbpe)
                        if train_ntp_dataset is not None else None)

    eval_rng = random.Random(config.seed)

    dev_loader_list = None  # lazily populated below if needed
    # In competence_gap/direct_logprob mode, RM eval uses dev_rm_loader; otherwise dev_mixed_loader
    _active_rm_dev_loader = dev_rm_loader if uses_regression else dev_mixed_loader

    def _get_dev_loader_list():
        nonlocal dev_loader_list
        if dev_loader_list is None:
            if _active_rm_dev_loader is None:
                dev_loader_list = []
            else:
                dev_loader_list = list(_active_rm_dev_loader)
        return dev_loader_list

    fixed_eval_batches = None
    if config.max_eval_batches > 0:
        dll = _get_dev_loader_list()
        max_eval = min(config.max_eval_batches, len(dll))
        fixed_eval_batches = eval_rng.sample(dll, max_eval)
        logger.info(f"Sampled {max_eval} fixed RM eval batches (dev_mixed)")

    fixed_llm_eval_batches = None
    if config.llm_dev_path and config.llm_eval_batches > 0:
        dev_parallel_dataset = ParallelDataset(
            config.llm_dev_path, tokenizer, config.max_length,
            max_samples=config.max_dev_samples, src_lang_key=config.src_lang_key,
            prompt_completion_format=config.prompt_completion_format,
                completion_max_length=config.completion_max_length,
            mixed_lang=config.mixed_lang_alignment,
        )
        dev_parallel_loader = DataLoader(dev_parallel_dataset, shuffle=False, **dataloader_kwargs)
        dev_parallel_list = list(dev_parallel_loader)
        n = min(config.llm_eval_batches, len(dev_parallel_list))
        fixed_llm_eval_batches = eval_rng.sample(dev_parallel_list, n)
        logger.info(f"Sampled {n} fixed LLM eval batches (dev_parallel)")

    fixed_generation_samples = None
    if train_parallel_dataset is not None and len(train_parallel_dataset) > 0:
        gen_eval_rng = random.Random(config.seed + 1)
        sample_indices = gen_eval_rng.sample(
            range(len(train_parallel_dataset)), min(5, len(train_parallel_dataset))
        )
        fixed_generation_samples = [train_parallel_dataset[i] for i in sample_indices]
        logger.info(f"Sampled {len(fixed_generation_samples)} fixed samples for generation logging")

    return (
        train_mixed_loader, train_parallel_loader, dev_mixed_loader,
        fixed_eval_batches, fixed_generation_samples,
        fixed_llm_eval_batches,
        train_rm_loader, dev_rm_loader,
        train_b1_fallback_loader,
        train_ntp_loader,
    )


def _handle_resume(args, config, output_dir, model, reward_models, optimizers, logger):
    """Handle checkpoint resumption (skip_initial_A, --resume, --resume_from).

    Returns (global_step, best_val_metric, patience_counter,
             start_epoch_initial_A, start_epoch_alternation, best_checkpoints).
    """
    global_step = 0
    # Mode-aware default: reward_target_corr is bounded in [-1, 1], so a stale 0 would wrongly
    # reject a legitimately negative-but-improving early-epoch correlation. -inf/+inf is
    # unconditionally correct regardless of which metric/direction is active.
    _default_best_val_metric = (
        float('-inf') if _metric_mode(config, config.early_stopping_metric) == 'max' else float('inf')
    )
    best_val_metric = _default_best_val_metric
    patience_counter = 0
    start_epoch_initial_A = 0
    start_epoch_alternation = 0
    best_checkpoints = []

    def _load_best_ckpts():
        registry_path = output_dir / "best_checkpoints.json"
        if registry_path.exists():
            with open(registry_path) as f:
                return json.load(f)
        return []

    if config.skip_initial_A:
        logger.info("=" * 80)
        logger.info("skip_initial_A is True: Loading checkpoint and skipping Phase A (Initial)")
        logger.info("=" * 80)
        checkpoint_dir = find_best_phase_a_checkpoint(output_dir, logger)
        if checkpoint_dir and checkpoint_dir.exists():
            training_state = load_checkpoint(
                checkpoint_dir, model, reward_models, optimizers, config.device, logger
            )
            global_step = training_state.get('global_step', 0)
            best_val_metric = training_state.get('best_val_metric', _default_best_val_metric)
            patience_counter = training_state.get('patience_counter', 0)
            best_checkpoints = _load_best_ckpts()
            start_epoch_initial_A = config.max_epoch_initial_A
            logger.info(
                f"Loaded checkpoint from {checkpoint_dir}. "
                f"global_step={global_step}, best_val_metric={best_val_metric}"
            )
        else:
            error_msg = (
                f"skip_initial_A is True but no checkpoint found in {output_dir}!\n"
                f"Please ensure a checkpoint exists from a previous Phase A training, "
                f"or set skip_initial_A=False to train Phase A from scratch."
            )
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)

    elif args.resume or args.resume_from:
        checkpoint_dir = (
            Path(args.resume_from) if args.resume_from
            else find_latest_checkpoint(output_dir, logger)
        )
        if checkpoint_dir and checkpoint_dir.exists():
            training_state = load_checkpoint(
                checkpoint_dir, model, reward_models, optimizers, config.device, logger
            )
            global_step = training_state.get('global_step', 0)
            best_val_metric = training_state.get('best_val_metric', _default_best_val_metric)
            patience_counter = training_state.get('patience_counter', 0)
            resume_epoch = training_state.get('epoch', 0)
            resume_phase = training_state.get('phase', None)
            best_checkpoints = _load_best_ckpts()
            logger.info(
                f"Resuming from epoch {resume_epoch}, phase {resume_phase}, "
                f"global_step {global_step}"
            )
            if resume_phase and 'A_initial' in resume_phase:
                start_epoch_initial_A = resume_epoch + 1
            else:
                start_epoch_initial_A = config.max_epoch_initial_A
                if resume_epoch > 0:
                    start_epoch_alternation = resume_epoch
        else:
            logger.warning("No checkpoint found to resume from. Starting from scratch.")

    else:
        # Wipe Phase A checkpoints; if B/C checkpoints survive, resume from the latest one
        _cleanup_initial_a_checkpoints(output_dir, logger)
        checkpoint_dir = find_latest_checkpoint(output_dir, logger)
        if checkpoint_dir and checkpoint_dir.exists():
            training_state = load_checkpoint(
                checkpoint_dir, model, reward_models, optimizers, config.device, logger
            )
            global_step = training_state.get('global_step', 0)
            best_val_metric = training_state.get('best_val_metric', _default_best_val_metric)
            patience_counter = training_state.get('patience_counter', 0)
            resume_epoch = training_state.get('epoch', 0)
            best_checkpoints = _load_best_ckpts()
            start_epoch_initial_A = config.max_epoch_initial_A
            if resume_epoch > 0:
                start_epoch_alternation = resume_epoch
            logger.info(
                f"Found existing B/C checkpoint; resuming from epoch {resume_epoch}, "
                f"global_step={global_step}"
            )

    return (
        global_step, best_val_metric, patience_counter,
        start_epoch_initial_A, start_epoch_alternation, best_checkpoints,
    )


def _run_phase_a_retrain(
    model, reward_models, train_mixed_loader, rm_optimizer,
    dev_mixed_loader, fixed_eval_batches, config, global_step,
    logger, metrics_tracker, tokenizer, epoch, num_layers, trainable_layers,
    reference_state=None,
):
    """Run the Phase-A RM-retrain sub-loop: config.num_retrain_epochs_A epochs of RM training + eval + viz.

    In SAE-reward mode "retraining the RM" means continuing the SAE's fine-tune against the LLM as
    it now stands -- same four-term objective, fresh data from the held-out half of rm_train_path.
    The eval afterwards is the same evaluate_reward_models call either way; for an SAE its
    reward_target_corr is corr(-distance, source logprob), i.e. the probe's rho with the sign
    flipped by the negation, which is the number to watch across rounds.
    """
    if config.sae_reward_checkpoint and config.num_retrain_epochs_A > 0:
        from .sae_reward import retrain_sae
        logger.info("\n--- Phase A: Continued SAE fine-tune (round %d) ---", epoch)
        train_metrics = retrain_sae(reward_models, model, tokenizer, config,
                                    reference_state, epoch, logger)
        val_metrics = evaluate_reward_models(
            model, reward_models, dev_mixed_loader, config.input_device, logger, fixed_eval_batches,
            config=config,
        )
        return global_step, train_metrics, val_metrics
    if config.num_retrain_epochs_A == 0:
        logger.info("\n--- Phase A: Skipping RM retrain (num_retrain_epochs_A=0) ---")
        train_metrics = {'loss': float('nan')}
        val_metrics = evaluate_reward_models(
            model, reward_models, dev_mixed_loader, config.input_device, logger, fixed_eval_batches,
            config=config,
        )
        _maybe_save_viz(config, metrics_tracker, "A_retrain", epoch, num_layers, trainable_layers, logger)
        return global_step, train_metrics, val_metrics
    logger.info("\n--- Phase A: Retraining Reward Models ---")
    for _ in range(config.num_retrain_epochs_A):
        global_step, _, train_metrics = train_reward_models(
            model, reward_models, train_mixed_loader, rm_optimizer,
            config.input_device, config, global_step, logger, metrics_tracker,
            phase_name="A_retrain", tokenizer=tokenizer, epoch=epoch,
        )
    val_metrics = evaluate_reward_models(
        model, reward_models, dev_mixed_loader, config.input_device, logger, fixed_eval_batches,
        config=config,
    )
    _maybe_save_viz(config, metrics_tracker, "A_retrain", epoch, num_layers, trainable_layers, logger)
    return global_step, train_metrics, val_metrics


def _maybe_save_viz(config, metrics_tracker, phase_name, epoch, num_layers, trainable_layers, logger):
    """Save a phase visualization HTML if viz_log_dir is configured."""
    if not config.viz_log_dir:
        return
    logger.info(f"Generating visualization for Phase {phase_name}...")
    metrics_data, steps = collect_phase_metrics(
        metrics_tracker, phase_name, num_layers, trainable_layers=trainable_layers
    )
    viz_path = Path(config.viz_log_dir) / f"phase_{phase_name}_epoch_{epoch+1}.html"
    generate_html_report(metrics_data, f"{phase_name} (Epoch {epoch+1})", viz_path, num_layers, steps)

