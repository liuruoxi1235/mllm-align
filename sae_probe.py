"""Falsification probe: does SAE code distance track translation competence?

For each parallel pair (en_text, tgt_text) this measures three distances and two competence
scores, then reports Spearman rho between them. If rho is ~0, or is no better than the distance
between raw hidden states, the whole SAE-as-reward idea is dead and costs one day to find out.

Competence comes from a TRANSLATION PROBE. The data is flat parallel pairs with no completion
field, so a sentence's own log-probability is all that is directly available -- and that measures
how common the string is, not whether its representation is any good. Instead the target sentence
is put in a translation prompt and the model is scored on the ground-truth English parallel:

    LL_cond = log P(en_text | translate-prompt(tgt_text))
    LL_ref  = log P(en_text)                                # the same string, unconditioned

    logprob mode : s = LL_cond / n_en_tokens
    gap mode     : s = (LL_ref - LL_cond) / LL_ref          # relative information gain

The gap is pointwise mutual information in disguise: LL_cond - LL_ref = log[P(en|tgt)/P(en)],
i.e. how much the source actually contributed, with a natural zero at "told the model nothing".
Because both terms score the SAME English string, no length or tokenizer normalization is needed.

Run order matters: the masked distance needs the feature labels, so one set of forward passes is
cached, then features are labelled, then all three distances are computed and rendered.

    cd /home/rliu79/mllm-align/scripts
    python -m layer_hidden_state_alignment.sae_probe --config ../configs/sae_probe_l19.json
"""

import argparse
import json
import logging
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .hidden_states import HiddenStateExtractor, _mean_pool_excl_bos
from .logprob_utils import compute_completion_logprob
from .model_utils import resolve_base_model, tokenizer_source
from .sae_adapters import load_sae, load_finetuned_sae
from .sae_config import SAEProbeConfig, TATOEBA_DIRS, SAEArm, validate_model_sae_compatibility
from . import sae_report

logger = logging.getLogger(__name__)


# =========================================================================================
# Data
# =========================================================================================
def load_pairs(cfg: SAEProbeConfig, lang: str) -> List[Tuple[str, str]]:
    """Seeded subset of (en_text, tgt_text) for one language."""
    path = os.path.join(cfg.data_root, TATOEBA_DIRS[lang], "processed", f"{cfg.split}.jsonl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{lang}: {path}")
    recs = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if int(d.get("label", 1)) != 1:
                continue
            if lang not in d or "en" not in d:
                continue
            en, tgt = d["en"].strip(), d[lang].strip()
            if en and tgt:
                recs.append((en, tgt))
    rng = random.Random(cfg.seed)
    if len(recs) > cfg.n_records:
        recs = [recs[i] for i in sorted(rng.sample(range(len(recs)), cfg.n_records))]
    return recs


def build_probe_prompt(tokenizer, cfg: SAEProbeConfig, src_text: str, use_chat_template: bool,
                       lang: str) -> str:
    """Few-shot translation prompt for one target language.

    The exemplars are in `lang` (translation FROM lang INTO English), so the demonstration matches
    the task the probe is actually measuring for that language. The five source sentences carry the
    same English meaning in every language, and are curated rather than drawn from the evaluated
    data, so they cannot leak an evaluated record.
    """
    ex = [tuple(p) for p in cfg.exemplars_by_lang[lang][: cfg.n_exemplars]]
    if use_chat_template and getattr(tokenizer, "chat_template", None):
        msgs = [{"role": "system", "content": cfg.probe_instruction}]
        for s, t in ex:
            msgs.append({"role": "user", "content": s})
            msgs.append({"role": "assistant", "content": t})
        msgs.append({"role": "user", "content": src_text})
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    lines = [cfg.probe_instruction, ""]
    for s, t in ex:
        lines += [f"Text: {s}", f"English: {t}", ""]
    lines += [f"Text: {src_text}", "English:"]
    return "\n".join(lines)


# =========================================================================================
# Forward helpers
# =========================================================================================
_trunc_warned = {"n": 0}


def _batch_tensors(tokenizer, prompts: List[str], completions: List[str],
                   cap: int, device: str):
    """Tokenize prompt+completion pairs, padding to the BATCH max rather than a fixed cap.

    Two things this must not do, both of which silently corrupt the score:

    * Truncate the completion. The completion is the span being scored; losing it yields an
      all-zero completion mask and a log-probability of exactly 0, which looks like a perfect
      translation. The few-shot probe prompt is ~150 tokens, so a naive shared cap does exactly
      that. When the pair does not fit, the PROMPT is trimmed from the left instead -- the
      leading exemplars are expendable, the query and the completion are not.
    * Pad every batch to `cap`. Tatoeba sentences are short and the SAE code tensor is
      [B, S, d_sae], so padding to a fixed 256 would waste most of the memory budget.
    """
    pad_id = tokenizer.pad_token_id or 0
    rows = []
    for p, c in zip(prompts, completions):
        p_ids = tokenizer(p, add_special_tokens=True)["input_ids"] if p else \
            [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
        c_ids = tokenizer(c, add_special_tokens=False)["input_ids"]
        if len(c_ids) > cap - 1:                       # pathological single sentence
            c_ids = c_ids[: cap - 1]
        if len(p_ids) + len(c_ids) > cap:              # trim the prompt, keep its tail
            keep = cap - len(c_ids)
            p_ids = p_ids[len(p_ids) - keep:]
            _trunc_warned["n"] += 1
        rows.append((p_ids, c_ids))

    n = max(len(p) + len(c) for p, c in rows)
    ids = torch.full((len(rows), n), pad_id, dtype=torch.long)
    att = torch.zeros_like(ids)
    comp = torch.zeros_like(ids)
    for i, (p, c) in enumerate(rows):
        seq = p + c
        ids[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        att[i, :len(seq)] = 1
        comp[i, len(p):len(seq)] = 1                   # scored span = the completion only
    if (comp.sum(dim=1) == 0).any():
        raise RuntimeError("empty completion span after packing -- the score would be a "
                           "meaningless 0; check max_length against the probe prompt length")
    return ids.to(device), att.to(device), comp.to(device)


def _pool(h: torch.Tensor, attention_mask: torch.Tensor, mode: str) -> torch.Tensor:
    """[B,S,D] -> [B,D]. BOS is always excluded: it sits at position 0, attends to nothing, and is
    therefore identical across languages."""
    if mode == "mean":
        return _mean_pool_excl_bos(h, attention_mask)
    last = attention_mask.sum(dim=1).long() - 1          # right padding -> last valid index
    last = last.clamp(min=1)                             # never BOS
    return h[torch.arange(h.size(0), device=h.device), last].float()


@torch.no_grad()
def estimate_h_bar(model, extractor, tokenizer, cfg: SAEProbeConfig,
                   texts: List[str], device: str) -> torch.Tensor:
    """Mean layer-l hidden state over content tokens of a multilingual sample -- the FVU baseline.

    Estimated once per arm and held fixed, so every language's FVU is measured against the same
    population mean and the numbers are comparable across languages (and to published figures).
    """
    total = None
    n = 0.0
    for s in range(0, len(texts), cfg.batch_size):
        chunk = texts[s:s + cfg.batch_size]
        ids, att, _ = _batch_tensors(tokenizer, [""] * len(chunk), chunk, cfg.max_length, device)
        h = extractor.extract(ids, att)[0].float()
        cm = att.clone().float()
        cm[:, 0] = 0.0
        acc = (h * cm.unsqueeze(-1)).sum(dim=(0, 1))
        total = acc if total is None else total + acc
        n += float(cm.sum())
    return (total / max(n, 1.0)).detach()


@torch.no_grad()
def _encode_side(model, extractor, tokenizer, texts: List[str], cfg: SAEProbeConfig,
                 sae, device: str, want_logprob: bool, h_bar: torch.Tensor):
    """One forward over bare `texts`. Returns (pooled_hidden, sparse codes, l0, fvu, logprob, ntok).

    The unconditioned log-probability and the pooled hidden state come from the SAME pass -- for
    the English side that is both LL_ref and v_EN, so nothing is computed twice.
    """
    ids, att, comp = _batch_tensors(tokenizer, [""] * len(texts), texts, cfg.max_length, device)
    hiddens, outputs = extractor.extract(ids, att, return_outputs=True)
    h = hiddens[0].float()                              # [B, S, d_model]

    # encode-then-pool: encode EVERY token, then pool the codes. Pooling first and encoding the
    # averaged hidden state would feed the SAE an off-distribution input (it was trained on
    # per-token activations); for mean pooling the two are not the same.
    codes_tok = sae.encode(h)                           # [B, S, d_sae]
    recon = sae.decode(codes_tok)                       # [B, S, d_model]
    v = _pool(codes_tok, att, cfg.pooling)             # [B, d_sae]  pooled sparse code
    pooled_h = _pool(h, att, cfg.pooling)              # [B, d_model] raw-distance baseline

    cm = att.clone().float()
    cm[:, 0] = 0.0                                      # content tokens only (exclude BOS)

    # Fraction of variance unexplained: ||h - h_hat||^2 / ||h - h_bar||^2, where h_bar is the mean
    # over TOKENS -- the baseline a trivial "always predict the average activation" model would
    # use. Two things this must not be: the mean over the d_model dimensions of a single token
    # (that is the token's DC offset, not the dataset's variance, and since residual streams share
    # a large common component it makes the denominator far too big and understates the error);
    # or a per-BATCH mean (this loop runs one language at a time, so that baseline would be
    # language-specific and FVU would not be comparable across languages). h_bar is therefore
    # estimated once per arm over a multilingual sample and passed in fixed.
    num = ((h - recon).pow(2).sum(dim=-1) * cm).sum(dim=1)
    den = ((h - h_bar.view(1, 1, -1)).pow(2).sum(dim=-1) * cm).sum(dim=1).clamp(min=1e-9)
    fvu = num / den
    l0 = (v != 0).sum(dim=-1).float()

    ll = ntok = None
    if want_logprob:
        ll = compute_completion_logprob(outputs.logits, ids, comp, length_normalize=False)
        ntok = comp[:, 1:].sum(dim=-1).float()
    del outputs, codes_tok, recon
    return pooled_h.float().cpu(), v.float().cpu(), l0.cpu(), fvu.cpu(), \
        (None if ll is None else ll.float().cpu()), (None if ntok is None else ntok.cpu())


@torch.no_grad()
def _score_conditional(model, tokenizer, prompts: List[str], completions: List[str],
                       cfg: SAEProbeConfig, device: str) -> torch.Tensor:
    """log P(completion | prompt), summed over completion tokens (not length-normalized)."""
    ids, att, comp = _batch_tensors(tokenizer, prompts, completions, cfg.probe_max_length, device)
    out = model(input_ids=ids, attention_mask=att, use_cache=False)
    ll = compute_completion_logprob(out.logits, ids, comp, length_normalize=False)
    del out
    return ll.float().cpu()


def _to_sparse(codes: torch.Tensor) -> List[Tuple[np.ndarray, np.ndarray]]:
    """[B, d_sae] dense -> per-row (int32 indices, float32 values). Pooled codes have an L0 in the
    hundreds against a d_sae in the tens of thousands, so this is ~30x smaller than dense."""
    out = []
    for row in codes:
        idx = torch.nonzero(row, as_tuple=False).flatten()
        out.append((idx.numpy().astype(np.int32), row[idx].numpy().astype(np.float32)))
    return out


def _densify(sp: Tuple[np.ndarray, np.ndarray], d_sae: int) -> np.ndarray:
    v = np.zeros(d_sae, dtype=np.float32)
    v[sp[0]] = sp[1]
    return v


# =========================================================================================
# MASSIVE (prompt-completion) mode
# =========================================================================================
def load_massive(cfg: SAEProbeConfig):
    """Load MASSIVE records and pair every language to English by `id`.

    MASSIVE is fully parallel by id, so one seeded id subset is drawn from the ids common to
    English and every language, and used for all of them -- this lets English be encoded once and
    keeps the eval a true parallel comparison. Returns (en_by_id, per_lang, ids):
      en_by_id : id -> {utt, completion, annot_utt}
      per_lang : lang -> [ {id, lang, utt, prompt, completion, annot_utt}, ... ] over the ids
      ids      : the sampled id list (shared across languages)
    """
    def read(path):
        out = {}
        with open(path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    out[r["id"]] = r
        return out

    en_all = read(cfg.massive_en_file)
    lang_all = {l: read(p) for l, p in cfg.massive_files.items()}

    common = set(en_all)
    for recs in lang_all.values():
        common &= set(recs)
    ids = sorted(common)
    rng = random.Random(cfg.seed)
    if len(ids) > cfg.n_records:
        ids = [ids[i] for i in sorted(rng.sample(range(len(ids)), cfg.n_records))]

    en_by_id = {i: {"utt": en_all[i]["utt"], "completion": en_all[i]["completion"],
                    "annot_utt": en_all[i]["annot_utt"]} for i in ids}
    per_lang = {l: [{"id": i, "lang": l, "utt": recs[i]["utt"], "prompt": recs[i]["prompt"],
                     "completion": recs[i]["completion"], "annot_utt": recs[i]["annot_utt"]}
                    for i in ids]
                for l, recs in lang_all.items()}
    return en_by_id, per_lang, ids


@torch.no_grad()
def _generate(model, tokenizer, prompts: List[str], cfg: SAEProbeConfig, device: str) -> List[str]:
    """Greedy MASSIVE completions. Left-pads for correct batched generation, then restores the
    right padding the encode/score paths rely on. Same recipe as eval_massive_official."""
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    out: List[str] = []
    try:
        for s in range(0, len(prompts), cfg.massive_gen_batch_size):
            batch = prompts[s:s + cfg.massive_gen_batch_size]
            enc = tokenizer(batch, return_tensors="pt", padding=True).to(device)
            gen = model.generate(
                **enc, max_new_tokens=cfg.massive_max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                stop_strings=["\n"], tokenizer=tokenizer)
            new = gen[:, enc["input_ids"].shape[1]:]
            for row in new:
                text = tokenizer.decode(row, skip_special_tokens=True)
                out.append(text.split("\n", 1)[0].strip())     # completion is single-line
    finally:
        tokenizer.padding_side = prev_side
    return out


@torch.no_grad()
def _forward_massive(cfg: SAEProbeConfig, arm: SAEArm, label: str,
                     tokenizer, model, sae, extractor) -> dict:
    """MASSIVE forward pass. Encodes the bare `utt` (target vs English, by id); y-axis is the
    in-language completion logprob / English completion length; also generates each completion so
    the report can plot per-language slot F1 against distance-to-English.

    Produces the same bundle shape as the tatoeba path (rows / sp_en / sp_tgt / h_en / h_tgt), so
    feature labelling, distances, the rho table and the heatmaps are all reused unchanged.
    """
    en_by_id, per_lang, ids = load_massive(cfg)
    logger.info("[%s] MASSIVE: %d shared ids across %d languages", label, len(ids), len(per_lang))

    rows: List[dict] = []
    sp_en: List[Tuple[np.ndarray, np.ndarray]] = []
    sp_tgt: List[Tuple[np.ndarray, np.ndarray]] = []
    h_en_all: List[np.ndarray] = []
    h_tgt_all: List[np.ndarray] = []

    try:
        # FVU baseline: one fixed population mean per arm, over a multilingual sample of bare utts.
        sample: List[str] = []
        per = max(1, cfg.fvu_sample_per_lang)
        for l in cfg.languages:
            for r in per_lang[l][:per]:
                sample.extend((r["utt"], en_by_id[r["id"]]["utt"]))
        h_bar = estimate_h_bar(model, extractor, tokenizer, cfg, sample, cfg.device)
        logger.info("[%s] FVU baseline from %d sentences (||h_bar||=%.2f)",
                    label, len(sample), float(h_bar.norm()))

        # Encode English utterances ONCE (shared across every language).
        en_cache: Dict[str, dict] = {}
        for s in range(0, len(ids), cfg.batch_size):
            chunk = ids[s:s + cfg.batch_size]
            h_en, c_en, l0_en, fvu_en, _, _ = _encode_side(
                model, extractor, tokenizer, [en_by_id[i]["utt"] for i in chunk], cfg, sae,
                cfg.device, want_logprob=False, h_bar=h_bar)
            sp = _to_sparse(c_en)
            hnp = h_en.numpy()
            for j, i in enumerate(chunk):
                n_c = len(tokenizer(en_by_id[i]["completion"], add_special_tokens=False)["input_ids"])
                en_cache[i] = {"sp": sp[j], "h": hnp[j], "l0": float(l0_en[j]),
                               "fvu": float(fvu_en[j]), "ntok": n_c}

        for l in cfg.languages:
            recs = per_lang[l]
            logger.info("[%s] %s: %d records", label, l, len(recs))
            for s in range(0, len(recs), cfg.batch_size):
                chunk = recs[s:s + cfg.batch_size]
                h_tg, c_tg, l0_tg, fvu_tg, _, _ = _encode_side(
                    model, extractor, tokenizer, [r["utt"] for r in chunk], cfg, sae,
                    cfg.device, want_logprob=False, h_bar=h_bar)
                # in-language completion logprob (teacher-forced) + a greedy generation for F1
                ll = _score_conditional(model, tokenizer, [r["prompt"] for r in chunk],
                                        [r["completion"] for r in chunk], cfg, cfg.device)
                gens = _generate(model, tokenizer, [r["prompt"] for r in chunk], cfg, cfg.device)

                sp_tg = _to_sparse(c_tg)
                h_tg_np = h_tg.numpy()
                for j, r in enumerate(chunk):
                    en = en_cache[r["id"]]
                    n_en = float(en["ntok"]) or 1.0
                    sp_en.append(en["sp"]); sp_tgt.append(sp_tg[j])
                    h_en_all.append(en["h"]); h_tgt_all.append(h_tg_np[j])
                    rows.append({
                        "arm": label, "lang": l, "id": r["id"],
                        "en_text": en_by_id[r["id"]]["utt"], "tgt_text": r["utt"],
                        "LL_cond": float(ll[j]), "n_tok_en": n_en,
                        "s_logprob": float(ll[j]) / n_en,      # in-language completion logprob / EN len
                        "l0_en": en["l0"], "l0_tgt": float(l0_tg[j]),
                        "fvu_en": en["fvu"], "fvu_tgt": float(fvu_tg[j]),
                        "gen_pred": gens[j], "annot_utt": r["annot_utt"],
                    })
    finally:
        extractor.clear()
        if cfg.device == "cuda":
            torch.cuda.empty_cache()

    if _trunc_warned["n"]:
        logger.warning("[%s] %d prompts were trimmed from the left to fit probe_max_length=%d "
                       "(completions were never truncated)", label, _trunc_warned["n"],
                       cfg.probe_max_length)
        _trunc_warned["n"] = 0

    return {
        "label": label, "arm": arm, "d_sae": sae.d_sae, "d_model": sae.d_model,
        "rows": rows, "sp_en": sp_en, "sp_tgt": sp_tgt,
        "h_en": np.stack(h_en_all, axis=0), "h_tgt": np.stack(h_tgt_all, axis=0),
    }


# =========================================================================================
# Stage 1 -- forward passes
# =========================================================================================
def run_arm_forward(cfg: SAEProbeConfig, arm: SAEArm) -> dict:
    """Load the arm's model + SAE, run every record, and cache what stages 2 and 3 need."""
    model_name = arm.resolved_model()
    label = arm.resolved_label()
    logger.info("=== arm %s : model=%s layer=%d ===", label, model_name, arm.layer)

    base_id, adapter_path = resolve_base_model(model_name)
    validate_model_sae_compatibility(arm.sae_key, model_name, base_id, adapter_path)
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

    sae = (load_finetuned_sae(arm.sae_checkpoint, cfg.device) if arm.sae_checkpoint
           else load_sae(arm.sae_key, arm.layer, cfg.sae_backend, cfg.device))
    extractor = HiddenStateExtractor(model, layer_indices=[arm.layer])
    extractor.register_hooks()

    if cfg.is_massive:
        return _forward_massive(cfg, arm, label, tokenizer, model, sae, extractor)

    rows: List[dict] = []
    sp_en: List[Tuple[np.ndarray, np.ndarray]] = []
    sp_tgt: List[Tuple[np.ndarray, np.ndarray]] = []
    h_en_all: List[np.ndarray] = []
    h_tgt_all: List[np.ndarray] = []

    # FVU baseline: one fixed population mean per arm, from a balanced multilingual sample of both
    # sides. Estimated before the main loop so every language is scored against the same baseline.
    sample: List[str] = []
    per_lang = max(1, cfg.fvu_sample_per_lang)
    for lang in cfg.languages:
        for en, tg in load_pairs(cfg, lang)[:per_lang]:
            sample.extend((en, tg))
    h_bar = estimate_h_bar(model, extractor, tokenizer, cfg, sample, cfg.device)
    logger.info("[%s] FVU baseline from %d sampled sentences across %d languages (||h_bar||=%.2f)",
                label, len(sample), len(cfg.languages), float(h_bar.norm()))

    try:
        for lang in cfg.languages:
            pairs = load_pairs(cfg, lang)
            logger.info("[%s] %s: %d records", label, lang, len(pairs))
            for s in range(0, len(pairs), cfg.batch_size):
                chunk = pairs[s:s + cfg.batch_size]
                en_texts = [p[0] for p in chunk]
                tgt_texts = [p[1] for p in chunk]

                # pass A: English alone -> v_EN and LL_ref (one forward, both uses)
                h_en, c_en, l0_en, fvu_en, ll_ref, ntok_en = _encode_side(
                    model, extractor, tokenizer, en_texts, cfg, sae, cfg.device,
                    want_logprob=True, h_bar=h_bar)
                # pass B: target alone -> v_tgt
                h_tg, c_tg, l0_tg, fvu_tg, _, _ = _encode_side(
                    model, extractor, tokenizer, tgt_texts, cfg, sae, cfg.device,
                    want_logprob=False, h_bar=h_bar)
                # pass C: the translation probe
                prompts = [build_probe_prompt(tokenizer, cfg, t, arm.use_chat_template, lang)
                           for t in tgt_texts]
                ll_cond = _score_conditional(model, tokenizer, prompts, en_texts, cfg, cfg.device)

                sp_en.extend(_to_sparse(c_en))
                sp_tgt.extend(_to_sparse(c_tg))
                h_en_all.append(h_en.numpy())
                h_tgt_all.append(h_tg.numpy())

                for j in range(len(chunk)):
                    n_en = float(ntok_en[j].item()) or 1.0
                    ref, cond = float(ll_ref[j]), float(ll_cond[j])
                    rows.append({
                        "arm": label, "lang": lang,
                        "en_text": en_texts[j], "tgt_text": tgt_texts[j],
                        "LL_cond": cond, "LL_ref": ref, "n_tok_en": n_en,
                        "s_logprob": cond / n_en,
                        # relative information gain; ref < 0 so the sign works out to
                        # +1 = source made the translation certain, 0 = source added nothing
                        "s_gap": (ref - cond) / ref if ref != 0 else 0.0,
                        "l0_en": float(l0_en[j]), "l0_tgt": float(l0_tg[j]),
                        "fvu_en": float(fvu_en[j]), "fvu_tgt": float(fvu_tg[j]),
                    })
    finally:
        extractor.clear()

    if _trunc_warned["n"]:
        logger.warning("[%s] %d probe prompts were trimmed from the left to fit "
                       "probe_max_length=%d (completions were never truncated)",
                       label, _trunc_warned["n"], cfg.probe_max_length)
        _trunc_warned["n"] = 0

    del model
    if cfg.device == "cuda":
        torch.cuda.empty_cache()

    return {
        "label": label, "arm": arm, "d_sae": sae.d_sae, "d_model": sae.d_model,
        "rows": rows, "sp_en": sp_en, "sp_tgt": sp_tgt,
        "h_en": np.concatenate(h_en_all, axis=0), "h_tgt": np.concatenate(h_tgt_all, axis=0),
    }


# =========================================================================================
# Stage 2 -- per-feature statistics and labelling
# =========================================================================================
def feature_statistics(bundle: dict, cfg: SAEProbeConfig) -> dict:
    """The four heatmap quantities plus the per-language means that nu is built from.

    Statistics are restricted to HIGH-COMPETENCE records: the premise is that a bad target
    representation makes features differ, so computing "differs across languages" over all
    records would conflate genuine language identity with the deficiency we are trying to detect.
    """
    d_sae = bundle["d_sae"]
    rows = bundle["rows"]
    key = "s_gap" if cfg.competence_mode == "gap" else "s_logprob"
    scores = np.array([r[key] for r in rows], dtype=np.float64)
    cut = np.quantile(scores, cfg.competence_quantile) if len(scores) else 0.0
    keep = scores >= cut
    logger.info("feature stats on %d/%d records (competence >= %.4f quantile %.2f)",
                int(keep.sum()), len(rows), cut, cfg.competence_quantile)

    sum_en = np.zeros(d_sae, dtype=np.float64)
    sum_tgt = np.zeros(d_sae, dtype=np.float64)
    sum_abs_diff = np.zeros(d_sae, dtype=np.float64)   # (c): |a_en - a_tgt|, so signs don't cancel
    sum_sgn_diff = np.zeros(d_sae, dtype=np.float64)   # signed, for the effect-size consistency only
    sumsq_diff = np.zeros(d_sae, dtype=np.float64)
    per_lang_sum: Dict[str, np.ndarray] = {}
    per_lang_n: Dict[str, int] = {}
    n_keep = 0

    for i, r in enumerate(rows):
        if not keep[i]:
            continue
        e = _densify(bundle["sp_en"][i], d_sae)
        t = _densify(bundle["sp_tgt"][i], d_sae)
        d = e - t                                   # per-pair difference (abs FIRST, then averaged)
        sum_en += e; sum_tgt += t
        sum_abs_diff += np.abs(d); sum_sgn_diff += d; sumsq_diff += d * d
        lang = r["lang"]
        if lang not in per_lang_sum:
            per_lang_sum[lang] = np.zeros(d_sae, dtype=np.float64)
            per_lang_n[lang] = 0
        per_lang_sum[lang] += t
        per_lang_n[lang] += 1
        n_keep += 1

    n = max(n_keep, 1)
    mean_en = sum_en / n                                   # (a)
    mean_both = (sum_en + sum_tgt) / (2 * n)               # (b)
    mean_diff = sum_abs_diff / n                           # (c) = mean over pairs of |a_en - a_tgt|
    b_minus_c = mean_both - mean_diff                      # (d) = (b) - (c), still signed
    # effect size uses the SIGNED difference: mean directional gap over its own std -- a
    # consistency measure that (c)'s absolute value would wash out.
    sgn_mean = sum_sgn_diff / n
    var_diff = np.maximum(sumsq_diff / n - sgn_mean ** 2, 0.0)
    effect = sgn_mean / np.sqrt(var_diff + 1e-12)

    mu = {l: per_lang_sum[l] / max(per_lang_n[l], 1) for l in per_lang_sum}
    return {
        "mean_en": mean_en, "mean_both": mean_both, "mean_diff": mean_diff,
        "b_minus_c": b_minus_c, "effect": effect, "mu": mu, "keep": keep, "n_keep": n_keep,
    }


def _nu_from_mu(mu: Dict[str, np.ndarray], d_sae: int) -> Tuple[np.ndarray, List[str]]:
    """nu(s,L) = mu(s,L) - mean over the OTHER languages, then max over L (per the design)."""
    langs = sorted(mu)
    if len(langs) < 2:
        return np.zeros(d_sae), [langs[0] if langs else ""] * d_sae
    M = np.stack([mu[l] for l in langs], axis=0)           # [L, d_sae]
    total = M.sum(axis=0)
    others = (total[None, :] - M) / (len(langs) - 1)
    nu = M - others
    arg = nu.argmax(axis=0)
    return nu.max(axis=0), [langs[a] for a in arg]


def _en_null(bundle: dict, stats: dict, cfg: SAEProbeConfig) -> np.ndarray:
    """Null distribution of the statistic under NO language difference.

    English records are split into two disjoint halves and the same difference-of-means is taken
    between them. Whatever separation shows up here is non-linguistic (topic, length, sampling
    noise), so it is the right yardstick for deciding which nu values actually mean something.
    """
    d_sae = bundle["d_sae"]
    idx = [i for i in range(len(bundle["rows"])) if stats["keep"][i]]
    rng = random.Random(cfg.seed)
    rng.shuffle(idx)
    half = len(idx) // 2
    if half == 0:
        return np.zeros(d_sae)
    a = np.zeros(d_sae, dtype=np.float64)
    b = np.zeros(d_sae, dtype=np.float64)
    for i in idx[:half]:
        a += _densify(bundle["sp_en"][i], d_sae)
    for i in idx[half:2 * half]:
        b += _densify(bundle["sp_en"][i], d_sae)
    return np.abs(a / half - b / half)


def _bh_fdr(pvals: np.ndarray, q: float) -> np.ndarray:
    """Benjamini-Hochberg. Returns a boolean mask of rejected (i.e. significant) hypotheses."""
    n = len(pvals)
    order = np.argsort(pvals)
    thresh = q * (np.arange(1, n + 1) / n)
    passed = pvals[order] <= thresh
    out = np.zeros(n, dtype=bool)
    if passed.any():
        cutoff = np.max(np.nonzero(passed)[0])
        out[order[:cutoff + 1]] = True
    return out


def label_features(bundle: dict, stats: dict, cfg: SAEProbeConfig) -> dict:
    """Rank every feature by nu (descending) and split it into two lists.

    A feature is language-specific only if it clears BOTH the nu cut and the EN-vs-EN null at the
    configured FDR. The published statistics use a bare top-k rank cutoff, which is fine for an
    interpretability figure and not fine for masking a subspace we then train against.
    """
    d_sae = bundle["d_sae"]
    nu, nu_lang = _nu_from_mu(stats["mu"], d_sae)
    null = _en_null(bundle, stats, cfg)

    # empirical p-value: how often does the no-language-difference null reach this nu?
    null_sorted = np.sort(null)
    pvals = 1.0 - np.searchsorted(null_sorted, nu, side="left") / max(len(null_sorted), 1)
    sig = _bh_fdr(np.clip(pvals, 1e-12, 1.0), cfg.en_null_fdr_q)

    cut = cfg.nu_threshold if cfg.nu_threshold is not None else float(
        np.percentile(nu, cfg.nu_percentile))
    is_specific = (nu >= cut) & sig

    order = np.argsort(-nu)                      # descending nu, preserved within each list
    spec, agno = [], []
    for i in order:
        rec = {
            "index": int(i),
            "nu_max": round(float(nu[i]), 6),
            "nu_lang": nu_lang[i],
            "mean_diff": round(float(stats["mean_diff"][i]), 6),
            "effect_size": round(float(stats["effect"][i]), 6),
            "mean_en": round(float(stats["mean_en"][i]), 6),
        }
        (spec if is_specific[i] else agno).append(rec)

    logger.info("labelled %d language-specific / %d language-agnostic (nu cut %.5f, FDR q=%.3f)",
                len(spec), len(agno), cut, cfg.en_null_fdr_q)
    return {
        "meta": {
            "arm": bundle["label"], "layer": bundle["arm"].layer, "sae_key": bundle["arm"].sae_key,
            "d_sae": d_sae, "n_records": len(bundle["rows"]), "n_records_used": stats["n_keep"],
            "competence_mode": cfg.competence_mode,
            "thresholds": {
                "nu_cut": round(cut, 6),
                "nu_percentile": cfg.nu_percentile,
                "nu_threshold": cfg.nu_threshold,
                "competence_quantile": cfg.competence_quantile,
                "en_null_fdr_q": cfg.en_null_fdr_q,
            },
        },
        "language_specific": spec,
        "language_agnostic": agno,
    }


# =========================================================================================
# Stage 3 -- distances
# =========================================================================================
def compute_distances(bundle: dict, labels: dict) -> None:
    """Fill d_sae_all / d_sae_masked / d_raw into the bundle's rows, in place.

    The masked distance drops the language-specific dims, so comparing its rho against the
    all-dims rho is a direct read on whether the language-agnostic-subspace variant has any life
    in it -- available here, before any fine-tuning.
    """
    d_sae = bundle["d_sae"]
    mask = np.ones(d_sae, dtype=np.float32)
    for rec in labels["language_specific"]:
        mask[rec["index"]] = 0.0

    h_en, h_tgt = bundle["h_en"], bundle["h_tgt"]
    for i, r in enumerate(bundle["rows"]):
        e = _densify(bundle["sp_en"][i], d_sae)
        t = _densify(bundle["sp_tgt"][i], d_sae)
        diff = e - t
        r["d_sae_all"] = float(np.linalg.norm(diff))
        r["d_sae_masked"] = float(np.linalg.norm(diff * mask))
        r["d_raw"] = float(np.linalg.norm(h_en[i] - h_tgt[i]))


# =========================================================================================
# Main
# =========================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s - %(levelname)s - %(message)s")

    cfg = SAEProbeConfig.from_json(args.config)
    os.makedirs(cfg.output_dir, exist_ok=True)
    logger.info("output_dir=%s  arms=%d  languages=%d  n_records=%d",
                cfg.output_dir, len(cfg.arms), len(cfg.languages), cfg.n_records)

    all_rows: List[dict] = []
    arm_payloads: List[dict] = []

    for arm in cfg.arms:
        bundle = run_arm_forward(cfg, arm)                 # stage 1
        stats = feature_statistics(bundle, cfg)            # stage 2
        labels = label_features(bundle, stats, cfg)

        lab_path = os.path.join(cfg.output_dir, f"feature_labels_{bundle['label']}.json")
        with open(lab_path, "w") as f:
            json.dump(labels, f, indent=2)
        logger.info("wrote %s", lab_path)

        compute_distances(bundle, labels)                  # stage 3
        all_rows.extend(bundle["rows"])
        arm_payloads.append(sae_report.build_arm_payload(bundle, stats, labels, cfg))

    rec_path = os.path.join(cfg.output_dir, "probe_records.jsonl")
    with open(rec_path, "w") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    logger.info("wrote %s (%d rows)", rec_path, len(all_rows))

    html_path = os.path.join(cfg.output_dir, "probe_report.html")
    sae_report.render(arm_payloads, cfg, html_path)
    logger.info("wrote %s", html_path)


if __name__ == "__main__":
    main()
