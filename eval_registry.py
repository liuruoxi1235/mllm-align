"""Reads on-disk XSC/MMMLU eval-history registries (epoch_registry.json / score-cache files) —
a different "registry" concept than the RM-weight registry in orchestration.py. Also owns
early-stopping metric-direction resolution."""

import json
from pathlib import Path
from typing import Optional, Tuple

from dataclasses import asdict

from .config import RM_METRIC_REGISTRY, TrainingConfig


def _read_best_xsc_from_dir(xsc_dir: Path) -> Optional[float]:
    """Read the best (max) XSC/MMMLU accuracy across every epoch in a run's
    epoch_registry.json, computed from each epoch's cache_paths (same method as
    _read_last_xsc_from_dir, just maxed over every entry instead of only the last).

    Fixed: the previous implementation read {lang}_accuracy/accuracy keys that no writer
    of epoch_registry.json ever populates (entries only ever carry label/cache_paths), so
    it always returned None regardless of what was actually on disk.
    """
    registry_path = xsc_dir / "epoch_registry.json"
    if not registry_path.exists():
        return None
    with open(registry_path) as f:
        entries = json.load(f)
    if not entries:
        return None
    accuracies = []
    for entry in entries:
        cache_paths = entry.get("cache_paths", {})
        if not cache_paths:
            continue
        total_correct, total = 0, 0
        complete = True
        for cache_path in cache_paths.values():
            p = Path(cache_path)
            if not p.exists():
                complete = False
                break
            with open(p) as f:
                scores = json.load(f)
            total_correct += sum(1 for v in scores.values() if v.get("is_correct"))
            total += len(scores)
        if complete and total > 0:
            accuracies.append(total_correct / total)
    return max(accuracies) if accuracies else None


def _read_last_xsc_from_dir(xsc_dir: Path, lang: Optional[str] = None) -> Optional[float]:
    """Compute accuracy from cache files of the last epoch in epoch_registry.json.

    If lang is given, computes accuracy for that language only; otherwise combines all languages.
    """
    registry_path = xsc_dir / "epoch_registry.json"
    if not registry_path.exists():
        return None
    with open(registry_path) as f:
        entries = json.load(f)
    if not entries:
        return None
    cache_paths = entries[-1].get("cache_paths", {})
    if not cache_paths:
        return None
    if lang is not None:
        cache_path_str = cache_paths.get(lang)
        if cache_path_str is None:
            return None
        paths_to_read = [cache_path_str]
    else:
        paths_to_read = list(cache_paths.values())
    total_correct, total = 0, 0
    for cache_path in paths_to_read:
        p = Path(cache_path)
        if not p.exists():
            return None
        with open(p) as f:
            scores = json.load(f)
        total_correct += sum(1 for v in scores.values() if v.get("is_correct"))
        total += len(scores)
    return total_correct / total if total > 0 else None


def _read_last_epoch_num(xsc_dir: Path) -> Optional[int]:
    """Return the 1-indexed epoch number of the last entry in epoch_registry.json."""
    registry_path = xsc_dir / "epoch_registry.json"
    if not registry_path.exists():
        return None
    with open(registry_path) as f:
        entries = json.load(f)
    if not entries:
        return None
    try:
        return int(entries[-1]["label"].split()[-1])
    except (KeyError, ValueError, IndexError):
        return None


def _compute_baseline_xsc_accuracy(baseline_xsc_data: Optional[dict], lang: str, key_field: str = "story_id") -> float:
    """Return the baseline model's accuracy for the target language.

    key_field is "story_id" for xstorycloze pairs, "key" for MMMLU pairs (Part C0).
    """
    if not baseline_xsc_data:
        return float('inf')
    scores_a = baseline_xsc_data.get("scores", {})
    pairs = baseline_xsc_data.get("pairs", [])
    if not pairs or lang not in scores_a:
        return float('inf')
    total = sum(
        1 for pair in pairs
        if scores_a[lang].get(pair[key_field], {}).get("is_correct", False)
    )
    return total / len(pairs)


def _find_completed_llm_run(llm_base_dir: Path,
                             tune_config: "TrainingConfig") -> Optional[Tuple[str, Optional[float]]]:
    """Check llm/*/config.json for a completed run matching tune_config (ignoring path-derived fields).
    Returns (run_id, xsc_metric) if found, else None."""
    if not llm_base_dir.exists():
        return None
    target = asdict(tune_config)
    for skip_key in ("tune_params", "output_dir", "viz_log_dir", "xstorycloze_results_dir", "mmmlu_results_dir", "device"):
        target.pop(skip_key, None)
    for config_json in sorted(llm_base_dir.glob("*/config.json")):
        run_dir = config_json.parent
        if not (run_dir / "latest_checkpoint.txt").exists():
            continue
        with open(config_json) as f:
            saved = json.load(f)
        for skip_key in ("tune_params", "output_dir", "viz_log_dir", "xstorycloze_results_dir", "mmmlu_results_dir", "device"):
            saved.pop(skip_key, None)
        if saved == target:
            results_subdir = "mmmlu_results" if saved.get("eval_benchmark", "xstorycloze") == "mmmlu" else "xstorycloze_results"
            xsc_metric = _read_best_xsc_from_dir(run_dir / results_subdir)
            return (run_dir.name, xsc_metric)
    return None


def _metric_mode(config, metric_name: str) -> str:
    """Resolve whether higher ("max") or lower ("min") is better for an early-stopping metric.

    Prefers the RM_METRIC_REGISTRY entry for the active rm_loss_type (single source of
    truth); falls back to a name-based heuristic ("loss" in the name => lower is better)
    for anything not covered by the registry (e.g. a metric name set manually).
    """
    registry_entry = RM_METRIC_REGISTRY.get(getattr(config, 'rm_loss_type', 'bce'))
    bare_name = metric_name.replace('val_', '')
    if registry_entry is not None and registry_entry['metric'] == bare_name:
        return registry_entry['mode']
    return 'min' if 'loss' in bare_name else 'max'


def _is_improvement(current: float, best: float, min_delta: float, mode: str) -> bool:
    """Direction-aware improvement check — replaces raw '>' comparisons that silently
    assume higher-is-better (wrong for loss-like metrics, and the root cause of Phase A
    early stopping being meaningless when pointed at a mode's non-computed metric)."""
    return current > best + min_delta if mode == 'max' else current < best - min_delta
