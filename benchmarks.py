"""xstorycloze/mmmlu/custom benchmark dispatch (baseline load + per-epoch scoring) and the
local HTML summary / tuning-grid reporting that consumes that eval data."""

import functools
import json
import logging
import random
from pathlib import Path
from typing import Optional, Tuple

import torch
import wandb
from torch.utils.data import DataLoader, Subset

from .config import TrainingConfig
from .datasets import _pad_with_completion_mask, _tokenize_prompt_completion_batch
from .kl_reference import get_reference_logits
from .logprob_utils import compute_completion_logprob
from .massive_scoring import detect_format, parse_completion, score_dataset

# Fallback max-new-tokens for official MASSIVE generation, used only when the config carries no
# completion_max_length. HF generates until EVERY sequence in the batch has stopped or the cap is
# hit, so this bounds the whole batch, not just the slow member -- which is why it is worth having
# it match the completion budget the data was actually filtered to rather than sitting at a loose
# 128. See TrainingConfig.completion_max_length.
_OFFICIAL_MAX_NEW_TOKENS = 128


def _load_sibling_benchmark_module(relative_path: str, module_name: str):
    """Lazily import a sibling benchmarking script as an in-process module.

    Replaces what were two identical importlib.util boilerplate functions
    (_get_xstorycloze_module/_get_mmmlu_module), differing only in target path.
    """
    import importlib.util
    # Three .parent hops: this file lives in scripts/layer_hidden_state_alignment/,
    # so .parent.parent.parent reaches the repo root (one more hop than when this code
    # lived directly in scripts/train_layerwise.py).
    benchmark_path = Path(__file__).parent.parent.parent / relative_path
    spec = importlib.util.spec_from_file_location(module_name, benchmark_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_xstorycloze_module():
    return _load_sibling_benchmark_module(
        "benchmarking/xstorycloze/scripts/benchmark_xstorycloze.py", "benchmark_xstorycloze")


def _get_mmmlu_module():
    return _load_sibling_benchmark_module(
        "benchmarking/MMMLU/scripts/benchmark_bilingual.py", "benchmark_bilingual")


def _generate_tuning_grid_plot(results_path: Path, out_path: Path, logger: logging.Logger):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("[Tune] matplotlib not available; skipping grid plot.")
        return
    with open(results_path) as f:
        results = json.load(f)
    if not results:
        return
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(max(5 * n, 6), 4), squeeze=False)
    for ax, (param, val_map) in zip(axes[0], results.items()):
        labels = list(val_map.keys())
        metrics = [val_map[k] for k in labels]
        ax.bar(range(len(labels)), metrics)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=8)
        ax.set_title(param, fontsize=9)
        ax.set_ylabel("XSC Accuracy")
        if metrics:
            ax.set_ylim(max(0, min(metrics) - 0.05), min(1.0, max(metrics) + 0.05))
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info(f"[Tune] Grid plot saved to {out_path}")


def _update_local_summary(config: "TrainingConfig", logger: logging.Logger):
    """Write summary.html to config.local_output_dir with key training + xstorycloze data.

    No-op when remote_models_dir is not configured (local_output_dir == output_dir).
    All file reads are wrapped in try/except so missing files silently skip that section.
    """
    if config.local_output_dir == config.output_dir:
        return

    local_dir = Path(config.local_output_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    remote_dir = Path(config.output_dir)

    # --- 1. Training status ---
    training_state: dict = {}
    best_ckpts: list = []
    try:
        registry_path = remote_dir / "best_checkpoints.json"
        if registry_path.exists():
            with open(registry_path) as f:
                best_ckpts = json.load(f)
    except Exception:
        pass
    try:
        latest_file = remote_dir / "latest_checkpoint.txt"
        if latest_file.exists():
            with open(latest_file) as f:
                ckpt_name = f.read().strip()
            state_path = remote_dir / ckpt_name / "training_state.json"
            if state_path.exists():
                with open(state_path) as f:
                    training_state = json.load(f)
    except Exception:
        pass

    # --- 2. XStoryCloze / MMMLU epoch table (only the active benchmark) ---
    xsc_rows: list = []
    mmmlu_rows: list = []
    langs = [config.xstorycloze_lang_1, config.xstorycloze_lang_2]
    lang_names = [config.xstorycloze_lang_1_name, config.xstorycloze_lang_2_name]
    m_langs = [config.mmmlu_lang_1, config.mmmlu_lang_2]
    m_lang_names = [config.mmmlu_lang_1_name, config.mmmlu_lang_2_name]

    def _read_epoch_rows(results_dir: str, row_langs: list) -> list:
        rows: list = []
        try:
            eval_dir = Path(results_dir)
            registry_path = eval_dir / "epoch_registry.json"
            if registry_path.exists():
                with open(registry_path) as f:
                    epoch_registry = json.load(f)
                for entry in epoch_registry:
                    row = {"label": entry.get("label", "?")}
                    cache_paths = entry.get("cache_paths", {})
                    for lang in row_langs:
                        cp = cache_paths.get(lang)
                        if cp and Path(cp).exists():
                            try:
                                with open(cp) as f:
                                    scores = json.load(f)
                                n = len(scores)
                                if n > 0:
                                    correct = sum(1 for s in scores.values() if s.get("is_correct"))
                                    margin_sum = sum(s.get("margin", 0.0) for s in scores.values())
                                    row[f"{lang}_acc"] = correct / n
                                    row[f"{lang}_margin"] = margin_sum / n
                            except Exception:
                                pass
                    rows.append(row)
        except Exception:
            pass
        return rows

    if config.eval_benchmark == "mmmlu":
        mmmlu_rows = _read_epoch_rows(config.mmmlu_results_dir, m_langs)
    else:
        xsc_rows = _read_epoch_rows(config.xstorycloze_results_dir, langs)

    # --- 3. Tuning results ---
    tuning_results: dict = {}
    try:
        tr_path = remote_dir / "tuning_results.json"
        if tr_path.exists():
            with open(tr_path) as f:
                tuning_results = json.load(f)
    except Exception:
        pass

    # --- 4. Build HTML ---
    meta_html_path = Path(
        config.mmmlu_results_dir if config.eval_benchmark == "mmmlu" else config.xstorycloze_results_dir
    ) / "meta.html"

    parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        "<style>",
        "body{font-family:sans-serif;margin:2em;color:#222}",
        "h1{color:#333}h2{color:#555;border-bottom:1px solid #ccc;padding-bottom:4px}",
        "table{border-collapse:collapse;margin-bottom:1.5em}",
        "th,td{border:1px solid #ccc;padding:6px 12px;text-align:left}",
        "th{background:#f0f0f0}tr:nth-child(even){background:#fafafa}",
        "a{color:#0066cc}",
        "</style></head><body>",
        f"<h1>Training Summary: {config.save_name}</h1>",
        f"<p><b>Remote storage:</b> <code>{config.output_dir}</code></p>",
    ]

    # Training status table
    parts.append("<h2>Training Status</h2><table>")
    parts.append("<tr><th>Field</th><th>Value</th></tr>")
    status_fields = [
        ("Phase", training_state.get("phase", "—")),
        ("Epoch", training_state.get("epoch", "—")),
        ("Global step", training_state.get("global_step", "—")),
        ("Best val metric", f"{training_state['best_val_metric']:.4f}" if "best_val_metric" in training_state else "—"),
    ]
    for k, v in status_fields:
        parts.append(f"<tr><td>{k}</td><td>{v}</td></tr>")
    parts.append("</table>")

    # Best checkpoints table
    if best_ckpts:
        parts.append("<h2>Best Checkpoints (top-3 by val metric)</h2><table>")
        parts.append("<tr><th>Val metric</th><th>Checkpoint</th></tr>")
        for metric, name in best_ckpts:
            parts.append(f"<tr><td>{metric:.4f}</td><td><code>{name}</code></td></tr>")
        parts.append("</table>")

    # XStoryCloze / MMMLU epoch table (only the active benchmark)
    def _render_eval_table(heading: str, rows: list, row_langs: list, row_lang_names: list):
        if rows:
            parts.append(f"<h2>{heading}</h2>")
            if meta_html_path.exists():
                parts.append(
                    f"<p><a href='file://{meta_html_path}'>Full interactive report (meta.html)</a></p>"
                )
            parts.append("<table><tr><th>Epoch</th>")
            for name in row_lang_names:
                parts.append(f"<th>{name} Accuracy</th><th>{name} Margin</th>")
            parts.append("</tr>")
            for row in rows:
                parts.append(f"<tr><td>{row['label']}</td>")
                for lang in row_langs:
                    acc = row.get(f"{lang}_acc")
                    margin = row.get(f"{lang}_margin")
                    parts.append(f"<td>{'—' if acc is None else f'{acc:.4f}'}</td>")
                    parts.append(f"<td>{'—' if margin is None else f'{margin:.4f}'}</td>")
                parts.append("</tr>")
            parts.append("</table>")
        elif meta_html_path.exists():
            parts.append(f"<h2>{heading}</h2>")
            parts.append(
                f"<p><a href='file://{meta_html_path}'>Full interactive report (meta.html)</a></p>"
            )

    if config.eval_benchmark == "mmmlu":
        _render_eval_table("MMMLU Results", mmmlu_rows, m_langs, m_lang_names)
    else:
        _render_eval_table("XStoryCloze Results", xsc_rows, langs, lang_names)

    # Tuning results table
    if tuning_results:
        parts.append("<h2>Hyperparameter Tuning Results</h2>")
        for param, val_map in tuning_results.items():
            parts.append(f"<h3>{param}</h3><table>")
            parts.append("<tr><th>Value</th><th>XSC Accuracy</th></tr>")
            for run_id, xsc in sorted(val_map.items(), key=lambda x: -x[1] if isinstance(x[1], float) else 0):
                xsc_str = f"{xsc:.4f}" if isinstance(xsc, float) else str(xsc)
                parts.append(f"<tr><td>{run_id}</td><td>{xsc_str}</td></tr>")
            parts.append("</table>")

    parts.append("</body></html>")

    summary_path = local_dir / "summary.html"
    try:
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write("".join(parts))
        logger.info(f"[Summary] Updated {summary_path}")
    except Exception as e:
        logger.warning(f"[Summary] Failed to write {summary_path}: {e}")






def run_xstorycloze_baseline(
    config: "TrainingConfig",
    xsc_dir: Path,
    device: str,
    logger: logging.Logger,
    model: Optional[torch.nn.Module] = None,
    tokenizer=None,
) -> dict:
    """Load or run xstorycloze on the baseline model. Returns {"scores": {lang: {sid: score}}, "pairs": [...]}."""
    import gc
    bm = _get_xstorycloze_module()

    langs = [config.xstorycloze_lang_1, config.xstorycloze_lang_2]
    baseline_name = config.xstorycloze_baseline_model_name
    cache_paths = {lang: str(xsc_dir / f"{baseline_name}_{lang}_cache.json") for lang in langs}

    cache_dir = config.xstorycloze_cache_dir or str(xsc_dir / "dataset_cache")
    examples_by_lang = {lang: bm.load_dataset_for_lang(lang, cache_dir) for lang in langs}
    pairs = bm.match_stories(examples_by_lang)
    if config.xstorycloze_count > 0:
        pairs = pairs[:config.xstorycloze_count]

    if all(Path(cache_paths[lang]).exists() for lang in langs):
        logger.info(f"[XSC] Found existing baseline results for '{baseline_name}', loading.")
        scores = {}
        for lang in langs:
            with open(cache_paths[lang]) as f:
                scores[lang] = json.load(f)
        return {"scores": scores, "pairs": pairs}

    logger.info(
        f"[XSC] Baseline results not found for '{baseline_name}'. "
        f"Evaluating baseline model '{config.xstorycloze_baseline_model}'..."
    )
    # Reuse the already-loaded policy model with LoRA adapters disabled instead of loading a
    # wholly separate model, when it's the exact same checkpoint — avoids a second full model
    # resident on GPU (same trick the KL reference already uses for this case).
    reuse_policy_model = (
        model is not None and tokenizer is not None and config.use_lora
        and config.xstorycloze_baseline_model == config.model_name
    )
    scores = {}
    if reuse_policy_model:
        logger.info("[XSC] Reusing policy model (adapters disabled) as baseline — same checkpoint, avoids a second model load.")
        with model.disable_adapter():
            for lang in langs:
                scores[lang] = bm.run_model_on_pairs(
                    model, tokenizer, pairs, lang, cache_paths[lang],
                    torch.device(device), f"{baseline_name}/{lang}"
                )
    else:
        baseline_model, baseline_tokenizer = bm.load_model_and_tokenizer(
            config.xstorycloze_baseline_model, torch.device(device), baseline_name
        )
        for lang in langs:
            scores[lang] = bm.run_model_on_pairs(
                baseline_model, baseline_tokenizer, pairs, lang, cache_paths[lang],
                torch.device(device), f"{baseline_name}/{lang}"
            )
        del baseline_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    logger.info(f"[XSC] Baseline evaluation complete. Results in {xsc_dir}")
    return {"scores": scores, "pairs": pairs}


def run_xstorycloze_epoch(
    model: torch.nn.Module,
    tokenizer,
    epoch_label: str,
    xsc_dir: Path,
    config: "TrainingConfig",
    baseline_data: dict,
    all_epoch_data: list,
    device: str,
    logger: logging.Logger,
) -> Tuple[list, float]:
    """Evaluate current model on xstorycloze, write HTML. Returns (all_epoch_data, accuracy)."""
    bm = _get_xstorycloze_module()

    langs = [config.xstorycloze_lang_1, config.xstorycloze_lang_2]
    pairs = baseline_data["pairs"]
    cache_paths = {lang: str(xsc_dir / f"epoch_{epoch_label}_{lang}_cache.json") for lang in langs}

    logger.info(
        f"[XSC] Epoch {epoch_label}: evaluating {len(pairs)} stories on {'/'.join(langs)}."
    )
    model.eval()
    scores_b = {}
    for lang in langs:
        scores_b[lang] = bm.run_model_on_pairs(
            model, tokenizer, pairs, lang, cache_paths[lang],
            torch.device(device), f"epoch_{epoch_label}/{lang}"
        )
    model.train()

    # Build results in the format write_html expects
    scores_a = baseline_data["scores"]
    results = []
    for pair in pairs:
        sid = pair["story_id"]
        results.append({
            "story_id": sid,
            "correct_ending": pair[langs[0]]["answer_right_ending"],
            "ctx": {
                lang: {
                    "s1": pair[lang]["input_sentence_1"], "s2": pair[lang]["input_sentence_2"],
                    "s3": pair[lang]["input_sentence_3"], "s4": pair[lang]["input_sentence_4"],
                    "q1": pair[lang]["sentence_quiz1"],   "q2": pair[lang]["sentence_quiz2"],
                }
                for lang in langs
            },
            "a": {lang: scores_a[lang][sid]["margin"] for lang in langs},
            "correct_a": {lang: scores_a[lang][sid]["is_correct"] for lang in langs},
            "b": {lang: scores_b[lang][sid]["margin"] for lang in langs},
            "correct_b": {lang: scores_b[lang][sid]["is_correct"] for lang in langs},
        })

    html_path = str(xsc_dir / f"epoch_{epoch_label}.html")
    bm.write_html(
        results, langs,
        config.xstorycloze_baseline_model_name, f"Epoch {epoch_label}",
        len(results), html_path,
    )

    n = len(results)
    # Use lang_2 (target language) only for the stopping metric
    accuracy = (
        sum(1 for r in results if r["correct_b"][langs[-1]]) / n
        if n > 0 else 0.0
    )

    entry_label = f"Epoch {epoch_label}"
    if not any(e["label"] == entry_label for e in all_epoch_data):
        all_epoch_data.append({"label": entry_label, "cache_paths": cache_paths})

    registry_path = xsc_dir / "epoch_registry.json"
    with open(registry_path, "w") as f:
        json.dump(all_epoch_data, f, indent=2)

    # Lazily write baseline.html (model B = model A = baseline, for meta.html display)
    baseline_html_path = xsc_dir / "baseline.html"
    if not baseline_html_path.exists():
        baseline_results = [
            {**r, "b": r["a"], "correct_b": r["correct_a"]}
            for r in results
        ]
        bm.write_html(
            baseline_results, langs,
            config.xstorycloze_baseline_model_name,
            config.xstorycloze_baseline_model_name,
            len(baseline_results), str(baseline_html_path),
        )

    # Regenerate meta.html with baseline + all epochs so far
    epoch_html_paths = [
        ("Baseline", str(baseline_html_path)),
        *[(e["label"], str(xsc_dir / f"epoch_{e['label'].split()[-1]}.html"))
          for e in all_epoch_data],
    ]
    bm.write_meta_html(epoch_html_paths, str(xsc_dir / "meta.html"))

    logger.info(f"[XSC] Epoch {epoch_label}: accuracy={accuracy:.4f}. HTML: {html_path}")
    _update_local_summary(config, logger)
    return all_epoch_data, accuracy


def _load_official_records(path: str):
    with open(path) as f:
        return [json.loads(line) for line in f]


# Fixed seed for the capped-eval subset, so every epoch (and every run) scores the IDENTICAL
# examples per language — per-epoch curves and cross-run comparisons stay apples-to-apples.
_EVAL_SAMPLE_SEED = 0


def _eval_bs(config) -> int:
    """Batch size for eval passes: config.eval_batch_size, falling back to the training batch_size.

    Kept as one helper so every eval path (generation and logprob) moves together — a run whose
    generation batched at 64 while its logprob batched at 4 would be confusing to reason about.
    """
    return getattr(config, "eval_batch_size", 0) or config.batch_size


def _fixed_eval_indices(n: int, cap: int) -> list:
    """Deterministic sorted subset of size min(cap, n) — same result every call (fixed seed),
    so a capped eval always scores the same examples. cap<=0 or cap>=n means 'use all'."""
    if cap <= 0 or cap >= n:
        return list(range(n))
    return sorted(random.Random(_EVAL_SAMPLE_SEED).sample(range(n), cap))


@torch.no_grad()
def _run_official_massive_eval(model, tokenizer, records, device, batch_size, logger,
                              max_examples=0, max_new_tokens: int = 0):
    """Greedy-generate the completion for each eval prompt, parse it, and score the official
    MASSIVE metrics (intent acc / micro slot F1 / EMA). Reads one language per line (no language
    selection). Returns a metrics dict, or None if the records don't carry slot spans. Restores
    model train-mode and tokenizer padding on exit."""
    if not records or 'annot_utt' not in records[0]:
        return None
    if max_examples and 0 < max_examples < len(records):
        records = [records[i] for i in _fixed_eval_indices(len(records), max_examples)]
    fmt = detect_format(records[0].get('completion', ''))
    prompts = [r['prompt'] for r in records]
    golds = [(parse_completion(r['completion'], fmt)[0], r['annot_utt']) for r in records]

    was_training = model.training
    prev_side = tokenizer.padding_side
    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    preds = []
    try:
        for start in range(0, len(prompts), batch_size):
            enc = tokenizer(prompts[start:start + batch_size], return_tensors="pt",
                            padding=True).to(device)
            gen = model.generate(
                **enc, max_new_tokens=(max_new_tokens or _OFFICIAL_MAX_NEW_TOKENS), do_sample=False,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                # Completion is one line; the SFT target now ends in EOS so generation stops there,
                # with a newline stop_strings backstop (per-sequence, catches '}\n'-style tokens).
                stop_strings=["\n"], tokenizer=tokenizer,
            )
            for row in gen[:, enc["input_ids"].shape[1]:]:
                text = tokenizer.decode(row, skip_special_tokens=True).split("\n", 1)[0]
                preds.append(parse_completion(text, fmt))
    finally:
        tokenizer.padding_side = prev_side
        if was_training:
            model.train()
    return score_dataset(golds, preds)


@torch.no_grad()
def _run_hellaswag_eval(model, tokenizer, records, device, batch_size, logger,
                        max_examples=0, max_new_tokens: int = 0, max_length: int = 1024):
    """Length-normalized logprob accuracy over HellaSwag-style multiple-choice records.

    An item is correct iff its gold 'completion' scores strictly above every entry in
    'wrong_completions', where the score is mean log p(candidate | prompt). No generation happens,
    so max_new_tokens is accepted only to keep the signature interchangeable with
    _run_official_massive_eval at the dispatch sites.

    Returns a metrics dict, or None if the records don't carry wrong_completions (the mirror of the
    MASSIVE scorer's 'annot_utt' guard, so pointing the wrong task at a directory fails soft).
    Restores model train-mode on exit.
    """
    if not records or 'wrong_completions' not in records[0]:
        return None
    if max_examples and 0 < max_examples < len(records):
        records = [records[i] for i in _fixed_eval_indices(len(records), max_examples)]

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    # Gold first, so the correct answer is always index 0 of each item's candidate block.
    prompts, cands, n_cand = [], [], []
    for r in records:
        options = [r['completion']] + list(r['wrong_completions'])
        n_cand.append(len(options))
        prompts.extend([r['prompt']] * len(options))
        cands.extend(options)
    if len(set(n_cand)) != 1:
        raise ValueError(f"hellaswag eval expects a fixed candidate count per item, got {set(n_cand)}")
    k_cand = n_cand[0]

    tokenized = _tokenize_prompt_completion_batch(
        tokenizer, prompts, cands, max_length, append_eos=False)

    # Drop an item if ANY candidate overflows max_length: a truncated candidate gets an arbitrary
    # length-normalized score, which would silently corrupt the comparison rather than skip it.
    keep, n_dropped = [], 0
    for i in range(len(records)):
        block = tokenized[i * k_cand:(i + 1) * k_cand]
        if any(exceeds for _, _, exceeds in block):
            n_dropped += 1
        else:
            keep.append(i)
    if not keep:
        logger.warning(f"[HellaSwag] all {len(records)} items exceeded max_length={max_length}")
        return {'accuracy': float('nan'), 'n': 0, 'n_dropped': n_dropped}

    flat = [tokenized[i * k_cand + j] for i in keep for j in range(k_cand)]

    was_training = model.training
    model.eval()
    scores = []
    try:
        # Batch over candidates, padding to the batch max rather than max_length -- NTPTextDataset's
        # fixed 1024 padding would be a ~7x waste here at a ~150-token mean.
        for start in range(0, len(flat), batch_size):
            chunk = flat[start:start + batch_size]
            width = max(len(ids) for ids, _, _ in chunk)
            padded = [_pad_with_completion_mask(ids, k, width, pad_id) for ids, k, _ in chunk]
            input_ids = torch.stack([p[0] for p in padded]).to(device)
            attention_mask = torch.stack([p[1] for p in padded]).to(device)
            completion_mask = torch.stack([p[2] for p in padded]).to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
            scores.extend(compute_completion_logprob(
                logits, input_ids, completion_mask, length_normalize=True).tolist())
            del logits
    finally:
        if was_training:
            model.train()

    n_correct = sum(
        1 for i in range(len(keep))
        if max(range(k_cand), key=lambda j: scores[i * k_cand + j]) == 0
    )
    n = len(keep)
    return {'accuracy': 100.0 * n_correct / n, 'n': n, 'n_dropped': n_dropped}


def _mean_completion_logprob(model, dataset, config, device, cap: int = 0) -> float:
    """Mean per-example completion logprob of the *current* model over an NTPTextDataset.
    cap>0 restricts to a fixed deterministic subset of `cap` examples (same every epoch, and —
    when the dataset and the official records are index-aligned — the same examples as the F1 eval)."""
    if cap and 0 < cap < len(dataset):
        dataset = Subset(dataset, _fixed_eval_indices(len(dataset), cap))
    loader = DataLoader(dataset, batch_size=_eval_bs(config), shuffle=False)
    model.eval()
    lps = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch['de_input_ids'].to(device)
            attention_mask = batch['de_attention_mask'].to(device)
            completion_mask = batch['de_completion_mask'].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
            lps.extend(compute_completion_logprob(logits, input_ids, completion_mask).tolist())
            del logits
    model.train()
    return sum(lps) / len(lps) if lps else float('nan')


def _run_custom_eval_multilang(
    model, tokenizer, epoch_label, custom_dir, config, baseline_data, all_epoch_data,
    device, logger, run_official,
) -> Tuple[list, float]:
    """Directory (per-language) custom eval. For each language file: current-model completion
    logprob + official MASSIVE F1. Logs per-language scores and their macro-average. The
    selection metric (higher = better) is the macro slot F1 over the held-out DEV language set
    (baseline_data["dev_files"], from the config.llm_ntp_dev_path directory) — a validation split
    disjoint from the reported test set — so checkpoint selection / early stopping key off dev F1,
    not the test set. Falls back to the test macro logprob when no dev files are given or
    run_official is False."""
    custom_datasets = baseline_data["custom_datasets"]           # {lang_label: NTPTextDataset}
    official_by_lang = baseline_data.setdefault("official_records_by_lang", {})

    # Which task scorer runs alongside the logprob, and which of its keys is the headline metric.
    # _task_extra are the additional keys worth logging per language for that task.
    _hs = getattr(config, "custom_eval_task", "massive") == "hellaswag"
    # partial rather than a bare reference: the hellaswag scorer needs config.max_length (it decides
    # which items are too long to score), and the MASSIVE one has no such parameter.
    task_eval = (functools.partial(_run_hellaswag_eval, max_length=config.max_length)
                 if _hs else _run_official_massive_eval)
    task_key = "accuracy" if _hs else "slot_f1"
    task_extra = ("n_dropped",) if _hs else ("intent_acc", "exact_match")

    per_lang = {}
    for lang in sorted(custom_datasets):
        ds = custom_datasets[lang]
        entry = {"logprob": _mean_completion_logprob(model, ds, config, device,
                                                     cap=config.custom_official_eval_count)}
        if run_official:
            recs = official_by_lang.get(lang)
            if recs is None:
                recs = official_by_lang[lang] = _load_official_records(ds.filepath)
            off = task_eval(
                model, tokenizer, recs, device, _eval_bs(config), logger,
                max_examples=config.custom_official_eval_count,
                max_new_tokens=getattr(config, "completion_max_length", 0),
            )
            if off is not None:
                entry[task_key] = off[task_key]
                entry.update({k: off[k] for k in task_extra if k in off})
        per_lang[lang] = entry
        msg = f"[CustomEval] Epoch {epoch_label} [{lang}]: logprob={entry['logprob']:.4f}"
        if task_key in entry:
            msg += f" {task_key}={entry[task_key]:.2f}"
            msg += "".join(f" {k}={entry[k]:g}" if isinstance(entry[k], int)
                           else f" {k}={entry[k]:.2f}" for k in task_extra if k in entry)
        logger.info(msg)

    def _macro(key):
        vals = [e[key] for e in per_lang.values() if key in e]
        return (sum(vals) / len(vals)) if vals else None

    agg_logprob = _macro("logprob")
    agg_task = _macro(task_key)

    # Held-out DEV language set (llm_ntp_dev_path directory) → macro task metric = the selection
    # metric (all modes). Scored per language exactly like the test set: a fixed
    # custom_official_dev_count-example subset per file (seed-0 _fixed_eval_indices inside the
    # scorer), macro-averaged. Skipped when run_official=False (standalone logprob-only callers)
    # or no dev files given → falls back to the test macro logprob.
    dev_files = baseline_data.get("dev_files") or {}
    dev_per_lang = {}
    if run_official and dev_files:
        dev_official_by_lang = baseline_data.setdefault("dev_official_records_by_lang", {})
        for lang in sorted(dev_files):
            recs = dev_official_by_lang.get(lang)
            if recs is None:
                recs = dev_official_by_lang[lang] = _load_official_records(dev_files[lang])
            off = task_eval(
                model, tokenizer, recs, device, _eval_bs(config), logger,
                max_examples=config.custom_official_dev_count,
                max_new_tokens=getattr(config, "completion_max_length", 0))
            if off is not None:
                dev_per_lang[lang] = off[task_key]
                logger.info(f"[CustomEval] Epoch {epoch_label} DEV [{lang}]: {task_key}={off[task_key]:.2f}")
    dev_macro = (sum(dev_per_lang.values()) / len(dev_per_lang)) if dev_per_lang else None

    # Selection metric: the macro dev task metric (the objective) when a dev set is given, else the
    # test macro logprob. Both are higher-is-better.
    sel_metric = dev_macro if dev_macro is not None else agg_logprob

    # wandb/registry keys for the dev macro: kept exactly as before for MASSIVE so existing
    # dashboards and epoch_registry.json files stay readable; hellaswag gets its own names.
    # dev_macro_key is mirrored in _get_epoch_eval_metric_key -- change both together.
    dev_macro_key = "dev_macro_acc" if _hs else "dev_macro_f1"
    dev_per_lang_key = "dev_per_lang_acc" if _hs else "dev_per_lang_f1"

    agg_msg = f"[CustomEval] Epoch {epoch_label} AGG (macro over {len(per_lang)} langs): logprob={agg_logprob:.4f}"
    if agg_task is not None:
        agg_msg += f" {task_key}={agg_task:.2f}"
    if dev_macro is not None:
        agg_msg += f" | {dev_macro_key}={dev_macro:.2f} (selection, {len(dev_per_lang)} langs)"
    logger.info(agg_msg)

    if config.wandb_project:
        log_dict = {}
        for lang, e in per_lang.items():
            log_dict[f"custom_eval/{lang}/logprob"] = e["logprob"]
            for k in (task_key,) + task_extra:
                if k in e:
                    log_dict[f"custom_eval/{lang}/{k}"] = e[k]
        log_dict["custom_eval/agg_logprob"] = agg_logprob
        if agg_task is not None:
            log_dict[f"custom_eval/agg_{task_key}"] = agg_task
            for k in task_extra:
                v = _macro(k)
                if v is not None:
                    log_dict[f"custom_eval/agg_{k}"] = v
        for lang, v in dev_per_lang.items():
            log_dict[f"custom_eval/dev/{lang}/{task_key}"] = v
        if dev_macro is not None:
            log_dict[f"custom_eval/{dev_macro_key}"] = dev_macro
        wandb.log(log_dict)

    entry_label = f"Epoch {epoch_label}"
    if not any(e["label"] == entry_label for e in all_epoch_data):
        all_epoch_data.append({
            "label": entry_label, "per_lang": per_lang,
            "agg_logprob": agg_logprob, f"agg_{task_key}": agg_task,
            dev_macro_key: dev_macro, dev_per_lang_key: dev_per_lang,
        })
    with open(custom_dir / "epoch_registry.json", "w") as f:
        json.dump(all_epoch_data, f, indent=2)

    return all_epoch_data, sel_metric


def run_custom_eval_epoch(
    model: torch.nn.Module,
    tokenizer,
    epoch_label: str,
    custom_dir: Path,
    config: "TrainingConfig",
    baseline_data: dict,
    all_epoch_data: list,
    device: str,
    logger: logging.Logger,
    run_official: bool = True,
) -> Tuple[list, float]:
    """Mean completion logprob (current model) over custom_test_path (every line),
    against the KL reference model (baseline_data["reference_state"]) as baseline — no
    separate baseline-model load. No HTML report; logs to wandb and returns the current
    model's logprob as the metric (higher = better), matching xsc_metric's role for
    checkpoint selection / early stopping in the other two benchmarks.

    Directory (per-language) mode: when baseline_data carries "custom_datasets", delegate to
    _run_custom_eval_multilang (per-language + macro-aggregate logprob/F1, returns dev logprob).
    The block below is the legacy single-file path (used by eval_custom_checkpoint.py).
    """
    if "custom_datasets" in baseline_data:
        return _run_custom_eval_multilang(
            model, tokenizer, epoch_label, custom_dir, config,
            baseline_data, all_epoch_data, device, logger, run_official)

    dataset = baseline_data["custom_dataset"]
    loader = DataLoader(dataset, batch_size=_eval_bs(config), shuffle=False)

    model.eval()
    cur_logprobs, ref_logprobs = [], []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch['de_input_ids'].to(device)
            attention_mask = batch['de_attention_mask'].to(device)
            completion_mask = batch['de_completion_mask'].to(device)

            cur_logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
            cur_logprobs.extend(compute_completion_logprob(cur_logits, input_ids, completion_mask).tolist())
            del cur_logits

            ref_logits = get_reference_logits(model, input_ids, attention_mask, baseline_data["reference_state"],
                                               compute_device=config.compute_device)
            ref_logprobs.extend(compute_completion_logprob(ref_logits, input_ids, completion_mask).tolist())
            del ref_logits
    model.train()

    logprob = sum(cur_logprobs) / len(cur_logprobs)
    baseline_logprob = sum(ref_logprobs) / len(ref_logprobs)
    delta = logprob - baseline_logprob

    logger.info(
        f"[CustomEval] Epoch {epoch_label}: logprob={logprob:.4f} "
        f"baseline={baseline_logprob:.4f} delta={delta:+.4f}"
    )

    # Official MASSIVE eval (generate + score) alongside logprob, when the eval data carries slot
    # spans. Reported/logged only; early stopping and checkpoint selection stay on logprob (below).
    # Skipped by standalone logprob-only callers (eval_custom_checkpoint.py) via run_official=False.
    official = None
    _hs = getattr(config, "custom_eval_task", "massive") == "hellaswag"
    if run_official:
        records = baseline_data.get("official_records")
        if records is None:
            records = baseline_data["official_records"] = _load_official_records(config.custom_test_path)
        official = (functools.partial(_run_hellaswag_eval, max_length=config.max_length)
                    if _hs else _run_official_massive_eval)(
            model, tokenizer, records, device, _eval_bs(config), logger,
            max_examples=config.custom_official_eval_count,
            max_new_tokens=getattr(config, "completion_max_length", 0),
        )
    if official is not None:
        if _hs:
            logger.info(
                f"[HellaSwagEval] Epoch {epoch_label}: accuracy={official['accuracy']:.2f} "
                f"(n={official['n']}, dropped={official['n_dropped']})"
            )
        else:
            logger.info(
                f"[OfficialEval] Epoch {epoch_label}: slot_f1={official['slot_f1']:.2f} "
                f"intent_acc={official['intent_acc']:.2f} ema={official['exact_match']:.2f} "
                f"(n={official['n']})"
            )

    if config.wandb_project:
        log_dict = {
            'custom_eval/logprob': logprob,
            'custom_eval/baseline_logprob': baseline_logprob,
            'custom_eval/delta': delta,
        }
        if official is not None:
            log_dict.update({'custom_eval/accuracy': official['accuracy']} if _hs else {
                'custom_eval/slot_f1': official['slot_f1'],
                'custom_eval/intent_acc': official['intent_acc'],
                'custom_eval/exact_match': official['exact_match'],
                'custom_eval/slot_precision': official['slot_precision'],
                'custom_eval/slot_recall': official['slot_recall'],
            })
        wandb.log(log_dict)

    entry_label = f"Epoch {epoch_label}"
    if not any(e["label"] == entry_label for e in all_epoch_data):
        entry = {"label": entry_label, "logprob": logprob, "baseline_logprob": baseline_logprob}
        if official is not None:
            entry["official"] = official
        all_epoch_data.append(entry)
    registry_path = custom_dir / "epoch_registry.json"
    with open(registry_path, "w") as f:
        json.dump(all_epoch_data, f, indent=2)

    return all_epoch_data, logprob


def _get_epoch_eval_fn(config: "TrainingConfig"):
    """Dispatch to the right per-epoch eval function for config.eval_benchmark."""
    if config.eval_benchmark == "mmmlu":
        return run_mmmlu_epoch
    if config.eval_benchmark == "custom":
        return run_custom_eval_epoch
    return run_xstorycloze_epoch


def _get_epoch_eval_metric_key(config: "TrainingConfig") -> str:
    if config.eval_benchmark == "mmmlu":
        return 'mmmlu/accuracy'
    if config.eval_benchmark == "custom":
        # Mirrors the sel_metric priority in _run_custom_eval_multilang: the dev macro task metric
        # when a dev set (llm_ntp_dev_path) is configured, else the test macro logprob fallback.
        # The task metric name must match dev_macro_key there -- change both together.
        if not config.llm_ntp_dev_path:
            return 'custom_eval/agg_logprob'
        return ('custom_eval/dev_macro_acc'
                if getattr(config, "custom_eval_task", "massive") == "hellaswag"
                else 'custom_eval/dev_macro_f1')
    return 'xstorycloze/accuracy'




def run_mmmlu_baseline(
    config: "TrainingConfig",
    mmmlu_dir: Path,
    device: str,
    logger: logging.Logger,
    model: Optional[torch.nn.Module] = None,
    tokenizer=None,
) -> dict:
    """Load or run MMMLU/MMLU on the baseline model. Returns {"scores": {lang: {key: score}}, "pairs": [...]}."""
    import gc
    bm = _get_mmmlu_module()

    langs = [config.mmmlu_lang_1, config.mmmlu_lang_2]
    baseline_name = config.xstorycloze_baseline_model_name
    cache_paths = {l: str(mmmlu_dir / f"{baseline_name}_{l}_cache.json") for l in langs}

    cache_dir = config.mmmlu_cache_dir or str(mmmlu_dir / "dataset_cache")
    examples_by_lang = {l: bm.load_dataset_for_lang(l, cache_dir) for l in langs}
    pairs = bm.match_questions(examples_by_lang, langs)
    if config.mmmlu_count > 0:
        pairs = pairs[:config.mmmlu_count]

    if all(Path(cache_paths[l]).exists() for l in langs):
        logger.info(f"[MMMLU] Found existing baseline results for '{baseline_name}', loading.")
        scores = {l: json.load(open(cache_paths[l])) for l in langs}
        return {"scores": scores, "pairs": pairs}

    logger.info(
        f"[MMMLU] Baseline results not found for '{baseline_name}'. "
        f"Evaluating baseline model '{config.xstorycloze_baseline_model}'..."
    )
    # Reuse the already-loaded policy model with LoRA adapters disabled instead of loading a
    # wholly separate model, when it's the exact same checkpoint (same trick the KL reference
    # already uses for this case).
    reuse_policy_model = (
        model is not None and tokenizer is not None and config.use_lora
        and config.xstorycloze_baseline_model == config.model_name
    )
    scores = {}
    if reuse_policy_model:
        logger.info("[MMMLU] Reusing policy model (adapters disabled) as baseline — same checkpoint, avoids a second model load.")
        with model.disable_adapter():
            for l in langs:
                scores[l] = bm.run_model_on_pairs(
                    model, tokenizer, pairs, l, cache_paths[l],
                    torch.device(device), f"{baseline_name}/{l}"
                )
    else:
        baseline_model, baseline_tokenizer = bm.load_model_and_tokenizer(
            config.xstorycloze_baseline_model, torch.device(device), baseline_name
        )
        for l in langs:
            scores[l] = bm.run_model_on_pairs(
                baseline_model, baseline_tokenizer, pairs, l, cache_paths[l],
                torch.device(device), f"{baseline_name}/{l}"
            )
        del baseline_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    logger.info(f"[MMMLU] Baseline evaluation complete. Results in {mmmlu_dir}")
    return {"scores": scores, "pairs": pairs}


def run_mmmlu_epoch(
    model: torch.nn.Module,
    tokenizer,
    epoch_label: str,
    mmmlu_dir: Path,
    config: "TrainingConfig",
    baseline_data: dict,
    all_epoch_data: list,
    device: str,
    logger: logging.Logger,
) -> Tuple[list, float]:
    """Evaluate current model on MMMLU/MMLU, write HTML. Returns (all_epoch_data, accuracy)."""
    bm = _get_mmmlu_module()

    langs = [config.mmmlu_lang_1, config.mmmlu_lang_2]
    pairs = baseline_data["pairs"]
    cache_paths = {l: str(mmmlu_dir / f"epoch_{epoch_label}_{l}_cache.json") for l in langs}

    logger.info(
        f"[MMMLU] Epoch {epoch_label}: evaluating {len(pairs)} questions on {'/'.join(langs)}."
    )
    model.eval()
    scores_b = {}
    for l in langs:
        scores_b[l] = bm.run_model_on_pairs(
            model, tokenizer, pairs, l, cache_paths[l],
            torch.device(device), f"epoch_{epoch_label}/{l}"
        )
    model.train()

    scores_a = baseline_data["scores"]
    results = []
    for pair in pairs:
        key = pair["key"]
        results.append({
            "key": key,
            "subject": pair["subject"],
            "correct_answer": pair["correct_answer"],
            "questions": pair["langs"],
            "a": {l: scores_a[l][key]["margin"] for l in langs},
            "correct_a": {l: scores_a[l][key]["is_correct"] for l in langs},
            "b": {l: scores_b[l][key]["margin"] for l in langs},
            "correct_b": {l: scores_b[l][key]["is_correct"] for l in langs},
        })

    html_path = str(mmmlu_dir / f"epoch_{epoch_label}.html")
    bm.write_html(
        results, langs,
        config.xstorycloze_baseline_model_name, f"Epoch {epoch_label}",
        len(results), html_path,
    )

    n = len(results)
    # Use lang_2 (target language) only for the stopping metric
    accuracy = (
        sum(1 for r in results if r["correct_b"][langs[-1]]) / n
        if n > 0 else 0.0
    )

    entry_label = f"Epoch {epoch_label}"
    if not any(e["label"] == entry_label for e in all_epoch_data):
        all_epoch_data.append({"label": entry_label, "cache_paths": cache_paths})

    registry_path = mmmlu_dir / "epoch_registry.json"
    with open(registry_path, "w") as f:
        json.dump(all_epoch_data, f, indent=2)

    # Lazily write baseline.html (model B = model A = baseline, for meta.html display)
    baseline_html_path = mmmlu_dir / "baseline.html"
    if not baseline_html_path.exists():
        baseline_results = [
            {**r, "b": r["a"], "correct_b": r["correct_a"]}
            for r in results
        ]
        bm.write_html(
            baseline_results, langs,
            config.xstorycloze_baseline_model_name,
            config.xstorycloze_baseline_model_name,
            len(baseline_results), str(baseline_html_path),
        )

    # Regenerate meta.html with baseline + all epochs so far
    epoch_html_paths = [
        ("Baseline", str(baseline_html_path)),
        *[(e["label"], str(mmmlu_dir / f"epoch_{e['label'].split()[-1]}.html"))
          for e in all_epoch_data],
    ]
    bm.write_meta_html(epoch_html_paths, str(mmmlu_dir / "meta.html"))

    logger.info(f"[MMMLU] Epoch {epoch_label}: accuracy={accuracy:.4f}. HTML: {html_path}")
    _update_local_summary(config, logger)
    return all_epoch_data, accuracy


def _validate_eval_language(config: "TrainingConfig") -> None:
    """Raise ValueError if the configured target language isn't supported by the
    selected eval benchmark. Must run before any model/dataset loading."""
    if config.eval_benchmark == "xstorycloze":
        bm = _get_xstorycloze_module()
        for lang in (config.xstorycloze_lang_1, config.xstorycloze_lang_2):
            if lang not in bm.SUPPORTED_LANGS:
                raise ValueError(
                    f"xstorycloze language {lang!r} not supported. Supported: {sorted(bm.SUPPORTED_LANGS)}"
                )
    elif config.eval_benchmark == "mmmlu":
        bm = _get_mmmlu_module()
        for lang in (config.mmmlu_lang_1, config.mmmlu_lang_2):
            if lang not in bm.ALL_SUPPORTED_LANGS:
                raise ValueError(
                    f"mmmlu language {lang!r} not supported. Supported: {sorted(bm.ALL_SUPPORTED_LANGS)}"
                )
    elif config.eval_benchmark == "custom":
        if not config.custom_test_path:
            raise ValueError("eval_benchmark='custom' requires custom_test_path to be set.")
    else:
        raise ValueError(f"Unknown eval_benchmark {config.eval_benchmark!r}. Must be 'xstorycloze', 'mmmlu', or 'custom'.")


