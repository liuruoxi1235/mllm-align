"""Official-style MASSIVE slot-filling scoring for generative models.

Reproduces the MASSIVE (FitzGerald et al., 2023) metrics without a dependency on the
`massive` / `seqeval` packages:

  * intent accuracy   — fraction of utterances with the exact right intent
  * micro slot F1     — span-level (type + token-span both exact), pooled over the whole set.
                        This is the headline number papers report. Same algorithm as seqeval's
                        default (strict IOB2 micro-F1).
  * exact-match (EMA) — intent right AND every slot right, per utterance.

A model here *generates* a JSON string ({"intent": ..., "slots": [{type: value}]}). We parse it,
align each predicted value back to a verbatim token span in the utterance, and compare span sets
against the gold spans derived from MASSIVE's `annot_utt`. A value that can't be parsed or can't be
aligned is scored as wrong (a false positive / format failure), never skipped — matching how the
official generative evaluations treat malformed output.

Run `python massive_scoring.py` to execute a small self-test.
"""

import json
import re
from typing import Dict, List, Optional, Tuple

# [type : value] spans inside an annot_utt, e.g. "wake me at [time : five am]".
_SLOT_RE = re.compile(r'\[([A-Za-z_]+)\s*:\s*([^\]]+)\]')

Entity = Tuple[str, Optional[int], Optional[int]]  # (slot_type, start, end)  end exclusive


def annot_utt_to_tokens_tags(annot_utt: str) -> Tuple[List[str], List[str]]:
    """Whitespace-tokenize a MASSIVE annot_utt into (tokens, IOB2 tags). This is the official
    tokenization: the utterance is the annot_utt with the bracket markup removed."""
    tokens: List[str] = []
    tags: List[str] = []
    pos = 0
    for m in _SLOT_RE.finditer(annot_utt):
        for tok in annot_utt[pos:m.start()].split():
            tokens.append(tok)
            tags.append('O')
        slot_type = m.group(1)
        for j, tok in enumerate(m.group(2).split()):
            tokens.append(tok)
            tags.append(('B-' if j == 0 else 'I-') + slot_type)
        pos = m.end()
    for tok in annot_utt[pos:].split():
        tokens.append(tok)
        tags.append('O')
    return tokens, tags


def extract_entities(tags: List[str]) -> List[Entity]:
    """Extract (type, start, end) spans from a well-formed IOB2 tag sequence."""
    ents: List[Entity] = []
    i, n = 0, len(tags)
    while i < n:
        tag = tags[i]
        if tag.startswith('B-'):
            etype = tag[2:]
            start = i
            i += 1
            while i < n and tags[i] == 'I-' + etype:
                i += 1
            ents.append((etype, start, i))
        else:
            i += 1
    return ents


def detect_format(completion: str) -> str:
    """Return the completion format ('json' or 'paper'), inferred from a gold completion (which
    we control): our JSON objects start with '{'; the paper's slot string does not."""
    return 'json' if completion and completion.lstrip().startswith('{') else 'paper'


def _parse_slot_string(text: str) -> Tuple[Optional[str], List[Tuple[str, str]]]:
    """Parse the paper's 'type: value; type: value' / 'None' completion (slots only, no intent).
    Mirrors dannigt/mid-align's eval_massive.py: split on '; ', each part on ': ' requiring
    exactly two fields. Returns (None, [(type, value), ...])."""
    text = text.strip()
    if not text or text.lower() == 'none':
        return None, []
    slots: List[Tuple[str, str]] = []
    for part in text.split('; '):
        kv = part.split(': ')
        if len(kv) == 2:
            k, v = kv[0].strip(), kv[1].strip()
            if k and v:
                slots.append((k, v))
    return None, slots


def parse_completion(text: str, fmt: str = 'json') -> Tuple[Optional[str], List[Tuple[str, str]]]:
    """Parse a generated/gold completion into (intent, [(slot_type, value), ...]).

    fmt='paper' parses the 'type: value; ...'/'None' slot string (no intent). fmt='json' (default)
    parses our {"intent":..., "slots":[{type: value}]} object, robust to trailing generation via
    the first balanced {...}. On any failure returns (None, []) so the utterance is scored as wrong
    rather than skipped."""
    if not text:
        return None, []
    if fmt == 'paper':
        return _parse_slot_string(text)
    obj = _first_json_object(text)
    if obj is None:
        return None, []
    intent = obj.get('intent') if isinstance(obj.get('intent'), str) else None
    slots: List[Tuple[str, str]] = []
    raw_slots = obj.get('slots')
    if isinstance(raw_slots, list):
        for item in raw_slots:
            if isinstance(item, dict):
                for k, v in item.items():
                    if isinstance(k, str) and isinstance(v, str):
                        slots.append((k, v))
    return intent, slots


def _first_json_object(text: str) -> Optional[dict]:
    start = text.find('{')
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == '\\':
                    esc = True
                elif c == '"':
                    in_str = False
            else:
                if c == '"':
                    in_str = True
                elif c == '{':
                    depth += 1
                elif c == '}':
                    depth -= 1
                    if depth == 0:
                        try:
                            obj = json.loads(text[start:i + 1])
                            return obj if isinstance(obj, dict) else None
                        except json.JSONDecodeError:
                            break
        start = text.find('{', start + 1)
    return None


def _find_span(tokens_lower: List[str], value_tokens: List[str], used: List[bool]) -> Optional[Tuple[int, int]]:
    L = len(value_tokens)
    if L == 0:
        return None
    for i in range(len(tokens_lower) - L + 1):
        if any(used[i:i + L]):
            continue
        if tokens_lower[i:i + L] == value_tokens:
            return i, i + L
    return None


def align_pred_entities(tokens: List[str], pred_slots: List[Tuple[str, str]]) -> List[Entity]:
    """Align each predicted (type, value) to a verbatim token span in the utterance. Matching is
    case-insensitive and greedy (each utterance token used at most once, to handle repeats). A value
    that isn't found yields (type, None, None) — an unalignable prediction that can never be a TP."""
    tl = [t.lower() for t in tokens]
    used = [False] * len(tokens)
    ents: List[Entity] = []
    for stype, value in pred_slots:
        vt = value.lower().split()
        span = _find_span(tl, vt, used)
        if span is None:
            ents.append((stype, None, None))
        else:
            s, e = span
            for k in range(s, e):
                used[k] = True
            ents.append((stype, s, e))
    return ents


def _count_match(gold: List[Entity], pred: List[Entity]) -> Tuple[int, int, int]:
    pool = list(gold)
    tp = 0
    for pe in pred:
        if pe[1] is None:  # unalignable prediction
            continue
        if pe in pool:
            pool.remove(pe)
            tp += 1
    return tp, len(pred) - tp, len(gold) - tp  # tp, fp, fn


def score_dataset(golds: List[Tuple[Optional[str], str]],
                  preds: List[Tuple[Optional[str], List[Tuple[str, str]]]]) -> Dict:
    """Score a whole dataset.

    golds: list of (gold_intent, gold_annot_utt) — annot_utt gives the official tokens + gold spans.
    preds: list of (pred_intent, pred_slots)     — parsed from the model's generation.
    Returns a metrics dict (percentages in [0,100] for the headline fields)."""
    if len(golds) != len(preds):
        raise ValueError(f"golds/preds length mismatch: {len(golds)} vs {len(preds)}")
    TP = FP = FN = 0
    intent_correct = 0
    exact = 0
    n = len(golds)
    for (g_intent, annot_utt), (p_intent, p_slots) in zip(golds, preds):
        tokens, tags = annot_utt_to_tokens_tags(annot_utt)
        gold_ents = extract_entities(tags)
        pred_ents = align_pred_entities(tokens, p_slots)
        tp, fp, fn = _count_match(gold_ents, pred_ents)
        TP += tp; FP += fp; FN += fn
        i_ok = (p_intent == g_intent)
        intent_correct += int(i_ok)
        exact += int(i_ok and fp == 0 and fn == 0)
    prec = TP / (TP + FP) if TP + FP else 0.0
    rec = TP / (TP + FN) if TP + FN else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {
        'n': n,
        'tp': TP, 'fp': FP, 'fn': FN,
        'slot_precision': 100 * prec,
        'slot_recall': 100 * rec,
        'slot_f1': 100 * f1,
        'intent_acc': 100 * intent_correct / n if n else 0.0,
        'exact_match': 100 * exact / n if n else 0.0,
    }


def _self_test():
    golds = [
        ('play_radio', 'start [app_name : pandora]'),
        ('iot_hue_lightchange', 'change the [house_place : bedroom] lights to [color_type : green]'),
        ('takeaway_order', 'order a [food_type : pizza] with [ingredient : sausage] from [business_name : domino\'s]'),
    ]
    preds = [
        ('play_radio', [('app_name', 'pandora')]),
        ('iot_hue_lightchange', [('house_place', 'bedroom'), ('color_type', 'blue')]),
        ('takeaway_query', [('food_type', 'pizza'), ('business_name', "domino's")]),
    ]
    m = score_dataset(golds, preds)
    assert (m['tp'], m['fp'], m['fn']) == (4, 1, 2), m
    assert abs(m['slot_f1'] - 72.7273) < 1e-3, m
    assert abs(m['intent_acc'] - 66.6667) < 1e-3, m
    assert abs(m['exact_match'] - 33.3333) < 1e-3, m
    # parse robustness
    assert parse_completion('{"intent": "play_radio", "slots": [{"app_name": "pandora"}]} extra') \
        == ('play_radio', [('app_name', 'pandora')])
    assert parse_completion('not json at all') == (None, [])
    # paper format
    assert parse_completion('time: nine am; date: friday', fmt='paper') \
        == (None, [('time', 'nine am'), ('date', 'friday')])
    assert parse_completion('None', fmt='paper') == (None, [])
    assert detect_format('{"intent": "x", "slots": []}') == 'json'
    assert detect_format('time: nine am; date: friday') == 'paper'
    print("massive_scoring self-test OK:", {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()})


if __name__ == '__main__':
    _self_test()
