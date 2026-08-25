"""Fine-tune a JumpReLU SAE with the four-term competence-weighted alignment objective.

    L = L_recon + lambda_s * L0 + lambda_a * mean_i[w_i * d_i] + lambda_e * mean_i[||v_en - v_en(init)||^2]

  L_recon   the SAE must still rebuild the hidden state it decomposed. This is what makes a fully
            collapsed solution impossible: identical codes for every pair would mean identical
            reconstructions of two genuinely different hidden states.
  L0        the sparsity term, kept because the alignment term has a direct incentive to make
            codes DENSER -- more active features means more support overlap means a smaller
            distance, without anything actually aligning. Watch L0 during training: if it climbs
            as lambda_a rises, the alignment term is buying its gain with density.
  align     pull the two languages' pooled codes together, weighted by how competent the model
            already is on that pair. w=1 (competent) => any residual difference is a language
            artifact, remove it. w=0 (incompetent) => the difference is real deficiency, leave it.
  anchor    hold the English code where it started, so the alignment term cannot be minimized by
            dragging English toward the target instead of the reverse.

Loading is case-by-case across the three supported SAEs (different state-dict layouts, input
normalization, dtypes); the objective above is uniform and independent of how each was pretrained.

    cd /home/rliu79/mllm-align/scripts
    python -m layer_hidden_state_alignment.sae_finetune --config ../configs/sae_finetune_l19.json
"""

import argparse
import copy
import json
import logging
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .hidden_states import HiddenStateExtractor
from .logprob_utils import compute_completion_logprob
from .model_utils import resolve_base_model, tokenizer_source
from .sae_adapters import load_sae
from .sae_config import SAEFinetuneConfig, TATOEBA_DIRS, validate_model_sae_compatibility
from .sae_probe import _batch_tensors, build_probe_prompt

logger = logging.getLogger(__name__)


# =========================================================================================
# Data
# =========================================================================================
def load_pairs(root: str, lang: str, split: str, limit: int, seed: int,
               tokenizer=None, max_length: int = 0) -> List[Tuple[str, str]]:
    path = os.path.join(root, TATOEBA_DIRS[lang], "processed", f"{split}.jsonl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{lang}: {path}")
    out = []
    with open(path) as f:
        for line in f:
            if len(out) >= limit * 4:          # read a little extra, then subsample
                break
            d = json.loads(line)
            if int(d.get("label", 1)) != 1 or lang not in d or "en" not in d:
                continue
            en, tg = d["en"].strip(), d[lang].strip()
            if en and tg:
                out.append((en, tg))

    # Drop pairs that would be truncated rather than truncating them. The two sides are tokenized
    # in separate calls, so an over-cap pair gets clipped at different points in each language --
    # the align term would then compare two halves of different sentences -- while its competence
    # weight is scored on the FULL English text under probe_max_length. Dropping keeps the pair,
    # the weight and the code referring to the same string.
    if tokenizer is not None and max_length > 0:
        cap = max_length - 1                   # BOS is prepended at encode time
        flat = [t for p in out for t in p]
        lens = [len(x) for x in tokenizer(flat, add_special_tokens=False)["input_ids"]]
        keep = [p for i, p in enumerate(out) if lens[2 * i] <= cap and lens[2 * i + 1] <= cap]
        if len(keep) < len(out):
            logger.info("%s/%s: dropped %d/%d pairs over the %d-token cap",
                        lang, split, len(out) - len(keep), len(out), cap)
        out = keep

    rng = random.Random(seed)
    if len(out) > limit:
        out = [out[i] for i in sorted(rng.sample(range(len(out)), limit))]
    return out


class PairedBatcher:
    """Yields language-balanced batches of parallel pairs, shuffled at the PAIR level.

    Every stock SAE activation store flattens (B,S,D) -> (B*S,D) and shuffles the token axis,
    which destroys exactly the pairing the alignment term needs. Hence this.
    """

    def __init__(self, pairs_by_lang: Dict[str, List[Tuple[str, str]]], batch_pairs: int, seed: int):
        self.items = [(l, en, tg) for l, ps in pairs_by_lang.items() for en, tg in ps]
        self.bs = batch_pairs
        self.rng = random.Random(seed)
        self.rng.shuffle(self.items)
        self.i = 0

    def next(self):
        if self.i + self.bs > len(self.items):
            self.rng.shuffle(self.items)
            self.i = 0
        chunk = self.items[self.i:self.i + self.bs]
        self.i += self.bs
        return [c[0] for c in chunk], [c[1] for c in chunk], [c[2] for c in chunk]


# =========================================================================================
# Competence weights
# =========================================================================================
def _wkey(lang: str, tgt: str) -> str:
    return f"{lang}\x00{tgt}"


@torch.no_grad()
def compute_competence(model, tokenizer, cfg: SAEFinetuneConfig,
                       items: List[Tuple[str, str, str]], probe_cfg,
                       logits_fn=None) -> Dict[str, float]:
    """Score every training pair with the translation probe: log P(en | translate-prompt(tgt))
    against log P(en). Computed ONCE with the frozen model and cached -- recomputing during
    training would make the SAE's supervision target move underneath it.

    logits_fn(ids, att) -> logits overrides the forward pass; the in-run Phase-A retrain
    (sae_reward.py) passes the frozen KL reference's, so weights stay on one fixed scale even
    though the policy is moving.
    """
    out: Dict[str, float] = {}
    bs = max(1, cfg.batch_pairs)
    for s in range(0, len(items), bs):
        chunk = items[s:s + bs]
        langs = [c[0] for c in chunk]
        en = [c[1] for c in chunk]
        tg = [c[2] for c in chunk]
        prompts = [build_probe_prompt(tokenizer, probe_cfg, t, True, l) for l, t in zip(langs, tg)]

        ll_cond = _score(model, tokenizer, prompts, en, cfg, logits_fn)
        # LL_ref = log P(en) is only used by the gap score; logprob mode uses LL_cond alone, so the
        # unconditional forward is skipped there rather than computed and discarded.
        ll_ref = _score(model, tokenizer, [""] * len(en), en, cfg, logits_fn) \
            if cfg.competence_mode == "gap" else None
        for j in range(len(chunk)):
            cond = float(ll_cond[j])
            if cfg.competence_mode == "gap":
                ref = float(ll_ref[j])
                s_ = (ref - cond) / ref if ref != 0 else 0.0
            else:
                s_ = cond / max(1.0, float(_ntok(tokenizer, en[j])))
            out[_wkey(langs[j], tg[j])] = s_
        if (s // bs) % 25 == 0:
            logger.info("competence: %d/%d pairs scored", s, len(items))
    return out


def _ntok(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


@torch.no_grad()
def _score(model, tokenizer, prompts: List[str], completions: List[str],
           cfg: SAEFinetuneConfig, logits_fn=None) -> torch.Tensor:
    """Summed log P(completion | prompt) over completion tokens only.

    Uses the probe's packer so the completion is never truncated and long few-shot prompts are
    trimmed from the left instead -- truncating the completion silently yields a log-probability
    of 0, which reads as a perfect translation.

    logits_fn(ids, att) -> logits substitutes a different policy for the forward pass (used to
    score under a frozen reference); None means the passed model's own forward.
    """
    ids, att, comp = _batch_tensors(tokenizer, prompts, completions,
                                    cfg.probe_max_length, cfg.device)
    if logits_fn is None:
        out = model(input_ids=ids, attention_mask=att, use_cache=False)
        logits = out.logits
    else:
        out, logits = None, logits_fn(ids, att)
    ll = compute_completion_logprob(logits, ids, comp, length_normalize=False)
    del out, logits
    return ll.float().cpu()


def rank_normalize(scores: Dict[str, float]) -> Dict[str, float]:
    """Global rank -> [0,1]. Higher = the model handles that pair better."""
    keys = list(scores)
    if not keys:
        return {}
    order = sorted(range(len(keys)), key=lambda i: scores[keys[i]])
    w = {}
    n = len(keys)
    for rank, i in enumerate(order):
        w[keys[i]] = (rank + 0.5) / n
    return w


# =========================================================================================
# Encoding helpers
# =========================================================================================
def _tok(tokenizer, texts: List[str], cfg: SAEFinetuneConfig):
    """Pad to the batch max, not cfg.max_length -- tatoeba sentences are short and the SAE code
    tensor is [B, S, d_sae], so padding to a fixed 256 would waste most of the memory budget."""
    enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True,
                    max_length=cfg.max_length)
    return enc["input_ids"].to(cfg.device), enc["attention_mask"].to(cfg.device)


def _content_mask(att: torch.Tensor) -> torch.Tensor:
    """attention mask minus BOS (position 0 attends to nothing and is identical across languages)."""
    m = att.clone().float()
    m[:, 0] = 0.0
    return m


@torch.no_grad()
def estimate_h_bar(extractor, tokenizer, cfg: SAEFinetuneConfig,
                   pairs_by_lang: Dict[str, List[Tuple[str, str]]]) -> torch.Tensor:
    """Mean layer-l hidden state over content tokens of a multilingual sample -- the FVU baseline.

    Estimated once and held fixed. It must not be a per-batch mean: evaluate() walks one language
    at a time, so a batch mean would be a language-specific baseline and the FVU numbers would not
    be comparable across languages or against published figures.
    """
    texts = []
    for lang, ps in pairs_by_lang.items():
        for en, tg in ps[:cfg.fvu_sample_per_lang]:
            texts += [en, tg]
    total, n = None, 0.0
    for s in range(0, len(texts), max(1, cfg.batch_pairs)):
        ids, att = _tok(tokenizer, texts[s:s + max(1, cfg.batch_pairs)], cfg)
        h = extractor.extract(ids, att)[0].float()
        m = _content_mask(att)
        acc = (h * m.unsqueeze(-1)).sum(dim=(0, 1))
        total = acc if total is None else total + acc
        n += float(m.sum())
    return (total / max(n, 1.0)).detach()


def _pool_codes(f: torch.Tensor, m: torch.Tensor, mode: str) -> torch.Tensor:
    """[B,S,d_sae] -> [B,d_sae]."""
    if mode == "mean":
        return (f * m.unsqueeze(-1)).sum(1) / m.sum(1).clamp(min=1).unsqueeze(-1)
    last = m.sum(dim=1).long().clamp(min=1)          # index of the final content token
    return f[torch.arange(f.size(0), device=f.device), last]


# =========================================================================================
# Training
# =========================================================================================
def sae_train_step(sae, sae_init, h_en, h_tg, m_en, m_tg, w, cfg: SAEFinetuneConfig,
                   mask, fired, opt, sched) -> Dict[str, float]:
    """One optimizer step of the four-term objective, given already-extracted hidden states.

    Split out of train()'s loop so the Phase-A retrain inside the alignment run (sae_retrain.py)
    optimizes the SAE with exactly this objective rather than a re-typed copy of it. Everything
    upstream -- which model produced h_*, where the pairs came from, how w was computed -- is the
    caller's business; everything downstream of the hidden states is here.

    h_en/h_tg are [B,S,d_model] float32, m_en/m_tg the BOS-excluded content masks, w the [B]
    competence weights. `fired` is an EMA buffer mutated in place (dead-feature tracking).
    Returns plain floats, so the caller holds no reference into the autograd graph.
    """
    # one encode per side, reused for BOTH the token-level recon and the pooled align term
    xhat_e, xn_e, a_e, f_e = sae(h_en)
    xhat_t, xn_t, a_t, f_t = sae(h_tg)

    def recon(xn, xh, m):
        per_tok = (xn - xh).pow(2).sum(-1)                 # sum over d_model
        return (per_tok * m).sum() / m.sum().clamp(min=1)
    L_recon = recon(xn_e, xhat_e, m_en) + recon(xn_t, xhat_t, m_tg)

    def l0_of(a, m):
        return (sae.l0(a) * m).sum() / m.sum().clamp(min=1)
    L0 = l0_of(a_e, m_en) + l0_of(a_t, m_tg)

    # L1-on-activations: unlike L0 (threshold-only gradient), this reaches W_enc. Computed only
    # when active so the default-off case pays nothing. L0 stays computed as the density diagnostic.
    def l1_of(f, m):
        return (sae.l1(f) * m).sum() / m.sum().clamp(min=1)
    L1 = (l1_of(f_e, m_en) + l1_of(f_t, m_tg)) if cfg.lambda_l1 else f_e.new_tensor(0.0)

    v_en = _pool_codes(f_e, m_en, cfg.pooling)
    v_tg = _pool_codes(f_t, m_tg, cfg.pooling)
    d = ((v_en - v_tg) * mask).norm(dim=-1)
    L_align = (w * d).mean()

    with torch.no_grad():
        f_en0 = sae_init.encode(h_en)
        v_en0 = _pool_codes(f_en0, m_en, cfg.pooling)
    L_anchor = (v_en - v_en0).pow(2).sum(-1).mean()

    loss = L_recon + cfg.lambda_sparsity * L0 + cfg.lambda_l1 * L1 \
        + cfg.lambda_align * L_align + cfg.lambda_anchor * L_anchor

    if cfg.pre_act_dead_loss_coeff > 0:
        with torch.no_grad():
            fired_now = ((f_e != 0).any(dim=(0, 1)) | (f_t != 0).any(dim=(0, 1))).float()
            fired.mul_(0.99).add_(fired_now)
        dead = (fired < 1e-3).float()
        loss = loss + cfg.pre_act_dead_loss_coeff * sae.dead_pre_act_loss(
            a_t.reshape(-1, sae.d_sae), dead)

    opt.zero_grad(set_to_none=True)
    loss.backward()
    if cfg.unit_norm_decoder:
        sae.remove_gradient_parallel_to_decoder_()
    torch.nn.utils.clip_grad_norm_(sae.parameters(), cfg.max_grad_norm)
    opt.step()
    sched.step()
    sae.clamp_threshold_()                                 # replaces log-parameterization
    if cfg.unit_norm_decoder:
        sae.set_decoder_norm_to_unit_norm_()

    return {"loss": float(loss), "recon": float(L_recon), "l0": float(L0),
            "l1": float(L1), "align": float(L_align), "anchor": float(L_anchor)}


def train(cfg: SAEFinetuneConfig):
    os.makedirs(cfg.output_dir, exist_ok=True)
    model_name = cfg.resolved_model()

    base_id, adapter_path = resolve_base_model(model_name)
    validate_model_sae_compatibility(cfg.sae_key, model_name, base_id, adapter_path)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source(base_id, adapter_path))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    dtype = torch.bfloat16 if cfg.use_bf16_base_model else torch.float32
    model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=dtype).to(cfg.device)
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    adapter = load_sae(cfg.sae_key, cfg.layer, cfg.sae_backend, cfg.device)
    extractor = HiddenStateExtractor(model, layer_indices=[cfg.layer])
    extractor.register_hooks()

    # -- data ---------------------------------------------------------------------------
    train_pairs = {l: load_pairs(cfg.data_root, l, cfg.train_split,
                                 cfg.max_train_pairs_per_lang, cfg.seed,
                                 tokenizer, cfg.max_length) for l in cfg.languages}
    dev_pairs = {l: load_pairs(cfg.data_root, l, cfg.dev_split,
                               cfg.max_dev_pairs_per_lang, cfg.seed + 1,
                               tokenizer, cfg.max_length) for l in cfg.languages}
    logger.info("train pairs: %d   dev pairs: %d",
                sum(map(len, train_pairs.values())), sum(map(len, dev_pairs.values())))

    h_bar = estimate_h_bar(extractor, tokenizer, cfg, dev_pairs)
    logger.info("FVU baseline from %d sentences across %d languages (||h_bar||=%.2f)",
                2 * cfg.fvu_sample_per_lang * len(cfg.languages), len(cfg.languages),
                float(h_bar.norm()))

    # -- competence weights (compute once, cache) ---------------------------------------
    from .sae_config import SAEProbeConfig
    probe_cfg = SAEProbeConfig(arms=[{"sae_key": cfg.sae_key, "layer": cfg.layer}],
                               languages=cfg.languages, max_length=cfg.max_length,
                               exemplars_path=cfg.exemplars_path,
                               probe_instruction=cfg.probe_instruction,
                               n_exemplars=cfg.n_exemplars)
    cache_path = os.path.join(cfg.output_dir, "competence_cache.json")
    scores: Dict[str, float] = {}
    if os.path.exists(cache_path):
        scores = json.load(open(cache_path))
        logger.info("loaded %d cached competence scores", len(scores))
    if cfg.probe_records and os.path.exists(cfg.probe_records):
        key = "s_gap" if cfg.competence_mode == "gap" else "s_logprob"
        with open(cfg.probe_records) as f:
            for line in f:
                r = json.loads(line)
                scores.setdefault(_wkey(r["lang"], r["tgt_text"]), r[key])
        logger.info("seeded competence from %s -> %d scores", cfg.probe_records, len(scores))

    items = [(l, en, tg) for l, ps in train_pairs.items() for en, tg in ps]
    # DEV pairs must be scored too, or evaluate()'s rho(d, competence) gate -- one of the three
    # things this run is judged on -- silently has nothing to correlate and returns nan.
    dev_items = [(l, en, tg) for l, ps in dev_pairs.items() for en, tg in ps]
    train_keys = {_wkey(i[0], i[2]) for i in items}
    missing = [it for it in items + dev_items if _wkey(it[0], it[2]) not in scores]
    if missing:
        n_tr = sum(1 for it in missing if _wkey(it[0], it[2]) in train_keys)
        logger.info("scoring %d pairs with the translation probe (%d train, %d dev) ...",
                    len(missing), n_tr, len(missing) - n_tr)
        scores.update(compute_competence(model, tokenizer, cfg, missing, probe_cfg))
        json.dump(scores, open(cache_path, "w"))
        logger.info("wrote %s", cache_path)
    # weights are only ever applied to TRAINING pairs; rank-normalize over those alone so the
    # dev scores cannot shift the training weight distribution
    weights = rank_normalize({k: scores[k] for k in (_wkey(i[0], i[2]) for i in items) if k in scores})

    # -- SAE ----------------------------------------------------------------------------
    calib = None
    if adapter.w.threshold is None:
        # Goodfire ships no threshold; calibrate one from real activations before training.
        logger.info("no threshold in checkpoint -- calibrating from activations")
        cal_texts = [tg for _, _, tg in items[:64]] or ["hello"]
        ids, att = _tok(tokenizer, cal_texts, cfg)
        with torch.no_grad():
            h = extractor.extract(ids, att)[0].float()
            calib = adapter.pre_acts(h[_content_mask(att) > 0])

    sae = adapter.to_trainable(
        bandwidth=cfg.jumprelu_bandwidth, pre_act_leak_eps=cfg.pre_act_leak_eps,
        threshold_init=cfg.threshold_init, calibration_pre_acts=calib,
        target_l0=cfg.threshold_init_target_l0).to(cfg.device)
    sae_init = copy.deepcopy(sae).eval()
    for p in sae_init.parameters():
        p.requires_grad_(False)

    mask = torch.ones(sae.d_sae, device=cfg.device)
    if cfg.mask_mode == "agnostic":
        lab = json.load(open(cfg.feature_mask_json))
        for rec in lab["language_specific"]:
            mask[rec["index"]] = 0.0
        logger.info("masking %d language-specific features (%d remain)",
                    len(lab["language_specific"]), int(mask.sum()))

    opt = torch.optim.Adam(sae.parameters(), lr=cfg.lr,
                           betas=(cfg.adam_beta1, cfg.adam_beta2), eps=cfg.adam_eps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, cfg.warmup_steps)))

    batcher = PairedBatcher(train_pairs, cfg.batch_pairs, cfg.seed)
    fired = torch.zeros(sae.d_sae, device=cfg.device)
    history = []

    for step in range(cfg.num_steps):
        langs, en_texts, tg_texts = batcher.next()
        w = torch.tensor([weights.get(_wkey(l, t), 1.0) for l, t in zip(langs, tg_texts)],
                         device=cfg.device, dtype=torch.float32)

        with torch.no_grad():                                  # the LLM is frozen throughout
            ids_e, att_e = _tok(tokenizer, en_texts, cfg)
            h_en = extractor.extract(ids_e, att_e)[0].float()
            ids_t, att_t = _tok(tokenizer, tg_texts, cfg)
            h_tg = extractor.extract(ids_t, att_t)[0].float()
        m_en, m_tg = _content_mask(att_e), _content_mask(att_t)

        mt = sae_train_step(sae, sae_init, h_en, h_tg, m_en, m_tg, w, cfg, mask, fired, opt, sched)

        if step % cfg.log_every == 0:
            logger.info("step %4d | loss %.4f | recon %.4f | L0 %.1f | L1 %.4f | align %.4f | anchor %.4f",
                        step, mt["loss"], mt["recon"], mt["l0"], mt["l1"], mt["align"], mt["anchor"])
        if cfg.eval_every and (step + 1) % cfg.eval_every == 0:
            m = evaluate(sae, model, extractor, tokenizer, cfg, dev_pairs, scores, mask, h_bar)
            m["step"] = step + 1
            history.append(m)
            logger.info("EVAL step %d | FVU %.4f | L0 %.1f | L1 %.4f | rho(d,competence) %+.3f",
                        step + 1, m["fvu"], m["l0"], m["l1"], m["rho"])

    extractor.clear()
    out = os.path.join(cfg.output_dir, "sae_finetuned.pt")
    torch.save({"state_dict": sae.state_dict(), "config": cfg.__dict__,
                "input_scale": sae.input_scale, "sub_b_dec": sae.sub_b_dec,
                "bandwidth": sae.bandwidth}, out)
    json.dump(history, open(os.path.join(cfg.output_dir, "finetune_history.json"), "w"), indent=2)
    logger.info("wrote %s", out)


@torch.no_grad()
def evaluate(sae, model, extractor, tokenizer, cfg, dev_pairs, scores, mask, h_bar) -> dict:
    """The three gates: reconstruction stays good, L0 does not climb, and the distance still
    tracks competence. A rising L0 with a falling align loss is the density shortcut."""
    sae.eval()
    fvus, l0s, l1s, ds, cs = [], [], [], [], []
    for lang, ps in dev_pairs.items():
        for s in range(0, len(ps), cfg.batch_pairs):
            chunk = ps[s:s + cfg.batch_pairs]
            ids_e, att_e = _tok(tokenizer, [c[0] for c in chunk], cfg)
            ids_t, att_t = _tok(tokenizer, [c[1] for c in chunk], cfg)
            h_en = extractor.extract(ids_e, att_e)[0].float()
            h_tg = extractor.extract(ids_t, att_t)[0].float()
            m_en, m_tg = _content_mask(att_e), _content_mask(att_t)
            xhat, xn, a, f = sae(h_tg)
            # ||h - h_hat||^2 / ||h - h_bar||^2 against the fixed population mean over TOKENS. Not
            # xn.mean(-1) -- that is one token's DC offset across d_model, and residual streams
            # share a large common component, so it inflates the denominator and understates the
            # error by well over an order of magnitude.
            num = (xn - xhat).pow(2).sum(-1)
            hb = (h_bar * sae.input_scale).view(1, 1, -1)     # xn is in the SAE's normalized space
            den = (xn - hb).pow(2).sum(-1).clamp(min=1e-9)
            fvus.append(float(((num / den) * m_tg).sum() / m_tg.sum().clamp(min=1)))
            l0s.append(float((sae.l0(a) * m_tg).sum() / m_tg.sum().clamp(min=1)))
            l1s.append(float((sae.l1(f) * m_tg).sum() / m_tg.sum().clamp(min=1)))
            v_en = _pool_codes(sae.encode(h_en), m_en, cfg.pooling)
            v_tg = _pool_codes(f, m_tg, cfg.pooling)
            dd = ((v_en - v_tg) * mask).norm(dim=-1).cpu().numpy()
            for j, c in enumerate(chunk):
                k = _wkey(lang, c[1])
                if k in scores:
                    ds.append(float(dd[j])); cs.append(scores[k])
    sae.train()
    rho = float("nan")
    if len(ds) >= 3:
        rx = np.argsort(np.argsort(np.array(ds))).astype(float)
        ry = np.argsort(np.argsort(np.array(cs))).astype(float)
        if rx.std() > 0 and ry.std() > 0:
            rho = float(np.corrcoef(rx, ry)[0, 1])
    return {"fvu": float(np.mean(fvus)), "l0": float(np.mean(l0s)),
            "l1": float(np.mean(l1s)), "rho": rho, "n_dev": len(ds)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s - %(levelname)s - %(message)s")
    cfg = SAEFinetuneConfig.from_json(args.config)
    logger.info("fine-tuning %s L%d on %s", cfg.sae_key, cfg.layer, cfg.resolved_model())
    train(cfg)


if __name__ == "__main__":
    main()
