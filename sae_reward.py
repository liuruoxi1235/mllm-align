"""The fine-tuned SAE as the alignment reward model, replacing CrossAttentionRM.

README_sae.md's thesis, wired in: "the alignment reward becomes the distance between the SAE codes
of a parallel pair, weighted during SAE fine-tuning by how competent the model already is on that
pair... when Phase A is redesigned it becomes SAE fine-tuning."

Two halves:

  reward   SAERewardModel returns -||(pool(f_en) - pool(f_src)) * mask|| as a [B,1] "reward", so
           Phase B1's existing `rm_loss = -reward.mean()` minimizes exactly the code distance the
           SAE was fine-tuned to make track competence. LayerwiseSAERewards mirrors
           LayerwiseRewardModels' surface, so no call site in training_loops.py changes.

  retrain  retrain_sae() turns Phase A into continued SAE fine-tuning against the *current* LLM,
           reusing sae_finetune.sae_train_step for the objective. It reads the SECOND HALF of
           rm_train_path, which is disjoint from the SAE's initial training pool by construction
           (see JsonlCursorReader's start_frac), and weights pairs by competence measured under the
           frozen KL reference -- not the live policy, whose improvement would otherwise reweight
           its own reward.

The competence weighting lives entirely in the SAE's training, never at reward time: by the point a
reward is read, the SAE has already internalized which differences are language artifacts.
"""

import copy
import json
import logging
import os
import random
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .datasets import JsonlCursorReader, _detect_x_lang
from .kl_reference import get_reference_logits
from .sae_adapters import load_finetuned_sae
from .sae_config import SAEFinetuneConfig, SAEProbeConfig
from .sae_finetune import (_content_mask, _pool_codes, _tok, _wkey, compute_competence,
                           rank_normalize, sae_train_step)

logger = logging.getLogger(__name__)


# =========================================================================================
# Reward
# =========================================================================================
class SAERewardModel(nn.Module):
    """reward = -coeff * ||(pool(f_en) - pool(f_src)) * feature_mask||, shaped [B,1].

    Drop-in for CrossAttentionRM.forward's signature. Negated because Phase B1 maximizes reward
    (`rm_loss = -reward.mean()`) while alignment means *shrinking* the distance.

    The distance is the same quantity sae_finetune optimizes and evaluate() correlates against
    competence -- plain Euclidean over the masked code difference, unnormalized. Keeping it
    identical is what lets the probe's rho carry over to the reward.
    """

    def __init__(self, sae, feature_mask: torch.Tensor, pooling: str = "mean", coeff: float = 1.0):
        super().__init__()
        self.sae = sae                                  # frozen; registered so .parameters() works
        self.register_buffer("feature_mask", feature_mask, persistent=False)
        self.pooling = pooling
        self.coeff = float(coeff)

    def forward(self, de_hidden: torch.Tensor, en_hidden: torch.Tensor,
                de_mask: Optional[torch.Tensor] = None, en_mask: Optional[torch.Tensor] = None,
                collect_diagnostics: bool = False) -> torch.Tensor:
        v_src = self._code(de_hidden, de_mask)
        v_en = self._code(en_hidden, en_mask)
        d = ((v_en - v_src) * self.feature_mask).norm(dim=-1)
        return (-self.coeff * d).unsqueeze(-1)

    def _code(self, h: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        """[B,S,d_model] -> [B,d_sae], encode-then-pool over content tokens."""
        m = torch.ones(h.shape[:2], device=h.device) if mask is None else _content_mask(mask)
        # RMPairDataset pads to a FIXED config.max_length (1024), and the code tensor is
        # [B,S,d_sae] -- at d_sae=65536 that is ~1GB per side in fp32 for content that is
        # typically under 100 tokens. Cropping to the batch's true extent is load-bearing, not an
        # optimization. +1 covers both mask conventions (attention mask, or completion mask with
        # BOS already zeroed); trailing pad positions are zero-weighted by m anyway.
        L = min(h.size(1), int(m.sum(1).max().item()) + 1)
        # encode EVERY token, then pool the codes. Pooling first would hand the SAE an averaged
        # hidden state, which is off-distribution: it was trained on per-token activations.
        f = self.sae.encode(h[:, :L].float())
        return _pool_codes(f, m[:, :L], self.pooling)


class LayerwiseSAERewards(nn.Module):
    """Container matching LayerwiseRewardModels' surface, so training_loops.py needs no branch.

    Also the run-scoped home for the retrain's state (anchor SAE, data cursor, competence cache) --
    it is the one object threaded through every phase.
    """

    def __init__(self, layer_indices: List[int], rm: SAERewardModel, sae_cfg: Dict):
        super().__init__()
        self.layer_indices = sorted(layer_indices)
        self.reward_models = nn.ModuleList([rm])
        self.num_layers = len(self.layer_indices)
        self.sae_cfg = sae_cfg                  # the SAEFinetuneConfig dict the checkpoint carries
        self.sae_init = None                    # anchor, built lazily at the first retrain
        self.retrain_reader = None              # second-half cursor over rm_train_path
        self.competence_raw: Dict[str, float] = {}

    def get_rm(self, layer_idx: int) -> SAERewardModel:
        if layer_idx not in self.layer_indices:
            raise KeyError(f"no SAE reward for layer {layer_idx}; have {self.layer_indices}")
        return self.reward_models[0]

    def get_layer_indices(self) -> List[int]:
        return list(self.layer_indices)

    def forward(self, de_hiddens: Dict[int, torch.Tensor], en_hiddens: Dict[int, torch.Tensor],
                de_masks: Dict[int, torch.Tensor] = None, en_masks: Dict[int, torch.Tensor] = None,
                collect_diagnostics: bool = False) -> Dict[int, torch.Tensor]:
        de_masks = de_masks or {}
        en_masks = en_masks or {}
        return {i: self.get_rm(i)(de_hiddens[i], en_hiddens[i],
                                  de_masks.get(i), en_masks.get(i))
                for i in self.layer_indices}


def build_feature_mask(sae_cfg: Dict, d_sae: int, device: str) -> torch.Tensor:
    """[d_sae] 0/1 mask, zeroing the language-specific dims. Read from the checkpoint's own config.

    Deriving it from the checkpoint rather than from the alignment config is deliberate: two
    fine-tune configs in this repo write to the same output_dir with *different* feature_mask_json,
    so the only trustworthy statement about which mask a given sae_finetuned.pt was trained under is
    the one the file itself carries.
    """
    mask = torch.ones(d_sae, device=device)
    if sae_cfg.get("mask_mode") != "agnostic":
        return mask
    path = sae_cfg.get("feature_mask_json", "")
    if not path or not os.path.exists(path):
        raise FileNotFoundError(
            f"the SAE checkpoint was trained with mask_mode='agnostic' but its feature_mask_json "
            f"{path!r} is missing -- the reward cannot reproduce the space the SAE was fine-tuned in.")
    lab = json.load(open(path))
    for rec in lab["language_specific"]:
        mask[rec["index"]] = 0.0
    logger.info("SAE reward: masking %d language-specific features (%d of %d remain)",
                len(lab["language_specific"]), int(mask.sum()), d_sae)
    return mask


def build_sae_rewards(config, logger_=None) -> LayerwiseSAERewards:
    """Load the fine-tuned SAE and wrap it as the layerwise reward model."""
    log = logger_ or logger
    sae = load_finetuned_sae(config.sae_reward_checkpoint, config.compute_device)
    sae_cfg = dict(getattr(sae, "finetune_config", {}) or {})
    if config.sae_reward_leak_eps > 0:
        # load_finetuned_sae forces 0 (the leak is a no-op under no_grad). Here the reward IS
        # differentiated into the LLM, and JumpReLU's gradient to x is exactly 0 below threshold --
        # with L0 ~ 89 of 65536 the policy only hears from features that already fire. The leak
        # reopens the rest at the cost of a gradient the forward pass does not reflect.
        sae.pre_act_leak_eps = float(config.sae_reward_leak_eps)
        log.info("SAE reward: pre_act_leak_eps=%g (gradient reaches below-threshold features)",
                 sae.pre_act_leak_eps)

    layer = int(sae_cfg.get("layer", -1))
    if layer < 0:
        raise ValueError(f"{config.sae_reward_checkpoint} carries no 'layer' in its embedded config")
    if list(config.train_layers or []) != [layer]:
        raise ValueError(
            f"SAE reward is for layer {layer}, but train_layers={config.train_layers}. The reward "
            f"reads hidden states at train_layers, so they must be exactly [{layer}].")

    mask = build_feature_mask(sae_cfg, sae.d_sae, config.compute_device)
    rm = SAERewardModel(sae, mask, sae_cfg.get("pooling", "mean"), config.sae_reward_coeff)
    rm.to(config.compute_device)
    for p in rm.parameters():
        p.requires_grad_(False)
    log.info("SAE reward: %s L%d, d_sae=%d, pooling=%s, mask_mode=%s, coeff=%g",
             sae_cfg.get("sae_key"), layer, sae.d_sae, rm.pooling,
             sae_cfg.get("mask_mode"), rm.coeff)
    return LayerwiseSAERewards([layer], rm, sae_cfg)


# =========================================================================================
# Phase A: continued SAE fine-tuning
# =========================================================================================
def load_retrain_config(config, sae_cfg: Dict) -> SAEFinetuneConfig:
    """Parse config.sae_retrain_config and strip the fields that do not apply in-run.

    15 of SAEFinetuneConfig's 47 fields are inert here, for four different reasons:

      the alignment run owns it   model_name (retraining is against the CURRENT LLM -- the whole
                                  point), device, use_bf16_base_model, output_dir, sanity_check
      we resume, not initialize   sae_backend, threshold_init, threshold_init_target_l0
                                  (a fine-tuned checkpoint already carries a threshold), and
                                  jumprelu_bandwidth, which comes off the checkpoint -- so it is
                                  checked for agreement below rather than silently applied
      the data comes from         data_root, train_split, dev_split, max_train_pairs_per_lang
      elsewhere                   (rm_train_path's held-out half), and probe_records, whose
                                  dev_parallel rows can never overlap a train_rm slab
      there is no in-loop eval    max_dev_pairs_per_lang, fvu_sample_per_lang, eval_every -- the
                                  round's dev read is evaluate_reward_models, on rm_dev_path

    Everything else applies: the whole objective and optimizer block, plus max_length, seed,
    competence_mode and the probe fields (languages is load-bearing -- it decides which languages
    have few-shot exemplars available for competence scoring).

    Note dead_feature_window is inert in the STANDALONE fine-tune too: the dead-feature EMA is
    hardcoded (0.99 decay, <1e-3 cutoff). Pre-existing, flagged rather than changed.
    """
    cfg = SAEFinetuneConfig.from_json(config.sae_retrain_config)
    cfg.model_name = ""
    cfg.device = config.compute_device
    cfg.use_bf16_base_model = config.use_bf16_base_model
    cfg.output_dir = os.path.join(config.output_dir, "sae_retrain")
    cfg.probe_records = ""      # cleared so "ignored" is enforced here, not an accident downstream

    # The reward and the thing being retrained must stay the same object in the same space.
    for key in ("layer", "mask_mode", "feature_mask_json", "pooling", "jumprelu_bandwidth"):
        want, got = sae_cfg.get(key), getattr(cfg, key)
        if want is not None and want != got:
            raise ValueError(
                f"sae_retrain_config {key}={got!r} disagrees with the reward checkpoint's {want!r}. "
                f"Retraining under a different {key} would silently redefine the reward at round 1.")
    return cfg


def _pairs_from_records(records: List[Dict], tokenizer, max_length: int) -> List[Tuple[str, str, str]]:
    """Mixed-language jsonl records -> (lang, en, tgt) triples, dropping over-cap pairs.

    Raw text, not RMPairDataset tensors: the SAE tokenizes each side separately and pads to the
    batch max, while RMPairDataset hands back fixed-1024-padded tensors built for a different
    consumer. Over-cap pairs are DROPPED rather than truncated for the same reason load_pairs drops
    them -- the two sides clip at different points, so the align term would compare two halves of
    different sentences.
    """
    out = []
    for d in records:
        if int(d.get("label", 1)) != 1 or "en" not in d:
            continue
        try:
            lang = _detect_x_lang(d, False)
        except Exception:
            continue
        en, tg = str(d["en"]).strip(), str(d[lang]).strip()
        if en and tg:
            out.append((lang, en, tg))
    if not out or max_length <= 0:
        return out
    cap = max_length - 1                       # BOS is prepended at encode time
    flat = [t for tri in out for t in (tri[1], tri[2])]
    lens = [len(x) for x in tokenizer(flat, add_special_tokens=False)["input_ids"]]
    keep = [t for i, t in enumerate(out) if lens[2 * i] <= cap and lens[2 * i + 1] <= cap]
    if len(keep) < len(out):
        logger.info("SAE retrain: dropped %d/%d pairs over the %d-token cap",
                    len(out) - len(keep), len(out), cap)
    return keep


def _competence_weights(reward_models, model, tokenizer, cfg: SAEFinetuneConfig,
                        items: List[Tuple[str, str, str]], reference_state: Dict,
                        compute_device) -> Dict[str, float]:
    """Rank-normalized competence weights for a fresh slab, scored under the FROZEN reference.

    Two reasons it is not the live policy. The writeup's rule -- "computed once with the frozen
    model... recomputing during training would make the SAE's supervision target move underneath
    it" -- and the feedback loop: the policy is being trained on this very reward, so letting its
    own improvement reweight the reward closes a circle with nothing anchoring it.

    Ranks are taken over the union of every score seen so far (seeded from the fine-tune's own
    competence_cache.json), so a slab's weights sit on the original global scale rather than being
    re-spread uniformly over whatever 32k pairs this round happened to draw.
    """
    probe_cfg = SAEProbeConfig(arms=[{"sae_key": cfg.sae_key, "layer": cfg.layer}],
                               languages=cfg.languages, max_length=cfg.max_length,
                               exemplars_path=cfg.exemplars_path,
                               probe_instruction=cfg.probe_instruction,
                               n_exemplars=cfg.n_exemplars)

    def ref_logits(ids, att):
        return get_reference_logits(model, ids, att, reference_state, compute_device=compute_device)

    missing = [it for it in items if _wkey(it[0], it[2]) not in reward_models.competence_raw]
    if missing:
        logger.info("SAE retrain: scoring %d new pairs under the frozen reference policy", len(missing))
        reward_models.competence_raw.update(
            compute_competence(model, tokenizer, cfg, missing, probe_cfg, logits_fn=ref_logits))
    return rank_normalize(reward_models.competence_raw)


def retrain_sae(reward_models: LayerwiseSAERewards, model, tokenizer, config,
                reference_state: Dict, round_idx: int, logger_) -> Dict[str, float]:
    """Phase A, SAE mode: continue fine-tuning the reward SAE against the current LLM.

    Returns the last metrics dict (shaped like train_reward_models' so the caller can log it).
    """
    from .hidden_states import HiddenStateExtractor

    cfg = load_retrain_config(config, reward_models.sae_cfg)
    layer = reward_models.get_layer_indices()[0]
    rm = reward_models.get_rm(layer)
    sae = rm.sae

    # Anchor: one frozen copy of the SAE as it was at run start. Built lazily so a no-retrain run
    # never pays the 2.1GB -- round 0 is the first call, so this IS the run-start state.
    if reward_models.sae_init is None:
        reward_models.sae_init = copy.deepcopy(sae).eval()
        for p in reward_models.sae_init.parameters():
            p.requires_grad_(False)
        cache = os.path.join(os.path.dirname(config.sae_reward_checkpoint), "competence_cache.json")
        if os.path.exists(cache):
            reward_models.competence_raw = json.load(open(cache))
            logger_.info("SAE retrain: seeded %d competence scores from %s",
                         len(reward_models.competence_raw), cache)
    if reward_models.retrain_reader is None:
        reward_models.retrain_reader = JsonlCursorReader(
            config.rm_train_path, start_frac=config.sae_retrain_start_frac)
        logger_.info("SAE retrain: cursor over %s from byte fraction %.2f (holdout from the SAE's "
                     "initial pool)", config.rm_train_path, config.sae_retrain_start_frac)

    n_steps = max(1, config.num_retrain_epochs_A) * cfg.num_steps
    records = reward_models.retrain_reader.read(n_steps * cfg.batch_pairs)
    items = _pairs_from_records(records, tokenizer, cfg.max_length)
    if not items:
        raise ValueError(f"SAE retrain round {round_idx}: no usable pairs in {len(records)} records")
    # Shuffle at the pair level, as PairedBatcher does. rm_train_path is written by
    # shuffle_multilang's block-binning, i.e. 1000 consecutive records of one language at a time --
    # read in file order at batch_pairs=16 that is ~62 straight single-language batches.
    random.Random(cfg.seed + round_idx).shuffle(items)
    weights = _competence_weights(reward_models, model, tokenizer, cfg, items,
                                  reference_state, config.compute_device)

    prev_mode = model.training
    model.eval()
    extractor = HiddenStateExtractor(model, layer_indices=[layer],
                                     compute_device=config.compute_device)
    extractor.register_hooks()
    sae.train()
    for p in sae.parameters():
        p.requires_grad_(True)
    sae.pre_act_leak_eps = float(cfg.pre_act_leak_eps)

    opt = torch.optim.Adam(sae.parameters(), lr=cfg.lr,
                           betas=(cfg.adam_beta1, cfg.adam_beta2), eps=cfg.adam_eps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, cfg.warmup_steps)))
    fired = torch.zeros(sae.d_sae, device=config.compute_device)

    mt: Dict[str, float] = {}
    n_steps = min(n_steps, len(items) // cfg.batch_pairs)
    logger_.info("SAE retrain round %d: %d steps x %d pairs over %d fresh records",
                 round_idx, n_steps, cfg.batch_pairs, len(items))
    for step in range(n_steps):
        chunk = items[step * cfg.batch_pairs:(step + 1) * cfg.batch_pairs]
        langs = [c[0] for c in chunk]
        en_texts = [c[1] for c in chunk]
        tg_texts = [c[2] for c in chunk]
        w = torch.tensor([weights.get(_wkey(l, t), 1.0) for l, t in zip(langs, tg_texts)],
                         device=config.compute_device, dtype=torch.float32)
        with torch.no_grad():                       # the LLM is frozen during Phase A
            ids_e, att_e = _tok(tokenizer, en_texts, cfg)
            h_en = extractor.extract(ids_e, att_e)[0].float()
            ids_t, att_t = _tok(tokenizer, tg_texts, cfg)
            h_tg = extractor.extract(ids_t, att_t)[0].float()
        m_en, m_tg = _content_mask(att_e), _content_mask(att_t)
        mt = sae_train_step(sae, reward_models.sae_init, h_en, h_tg, m_en, m_tg, w,
                            cfg, rm.feature_mask, fired, opt, sched)
        if step % cfg.log_every == 0:
            logger_.info("SAE retrain %4d | loss %.4f | recon %.4f | L0 %.1f | L1 %.4f | "
                         "align %.4f | anchor %.4f", step, mt["loss"], mt["recon"], mt["l0"],
                         mt["l1"], mt["align"], mt["anchor"])

    extractor.clear()
    sae.eval()
    for p in sae.parameters():
        p.requires_grad_(False)
    sae.pre_act_leak_eps = float(config.sae_reward_leak_eps)   # back to the reward-time convention
    if prev_mode:
        model.train()

    out_dir = os.path.join(cfg.output_dir, f"round_{round_idx}")
    os.makedirs(out_dir, exist_ok=True)
    torch.save({"state_dict": sae.state_dict(), "config": cfg.__dict__,
                "input_scale": sae.input_scale, "sub_b_dec": sae.sub_b_dec,
                "bandwidth": sae.bandwidth}, os.path.join(out_dir, "sae_finetuned.pt"))
    json.dump({"round": round_idx, "steps": n_steps, **mt},
              open(os.path.join(out_dir, "finetune_history.json"), "w"), indent=2)
    logger_.info("SAE retrain round %d done -> %s", round_idx, out_dir)
    return {"loss": mt.get("loss", float("nan")), **mt}


def latest_retrain_checkpoint(config) -> Optional[str]:
    """Newest {output_dir}/sae_retrain/round_*/sae_finetuned.pt, for --resume."""
    root = os.path.join(config.output_dir, "sae_retrain")
    if not os.path.isdir(root):
        return None
    rounds = []
    for name in os.listdir(root):
        if name.startswith("round_") and name[6:].isdigit():
            p = os.path.join(root, name, "sae_finetuned.pt")
            if os.path.exists(p):
                rounds.append((int(name[6:]), p))
    return max(rounds)[1] if rounds else None
