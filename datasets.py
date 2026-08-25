"""JSONL parsing, tokenization helpers, and torch.utils.data.Dataset subclasses for
layerwise multilingual-alignment training data."""

import json
import logging
import os
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset


def _read_jsonl(path: str, max_samples: int = 0) -> List[Dict]:
    """Read a JSONL file, optionally capping at max_samples records."""
    records = []
    with open(path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if max_samples > 0 and i >= max_samples:
                break
            records.append(json.loads(line))
    return records


class JsonlCursorReader:
    """Read a JSONL file sequentially in slabs from a persistent cursor, without ever loading the
    whole file. Used for the huge B1/A training files so repeated runs consume the exact same
    records in the exact same order (no shuffle, no random.sample) and startup is instant.

    The cursor is (line_no, byte_offset); `read(n)` returns the next n non-blank records, wrapping
    back to the start of the file at EOF. state()/load_state() persist the cursor across resume.

    start_frac > 0 begins (and wraps back to) a byte fraction of the way in, so a consumer can be
    confined to a tail of the file that another consumer never touched. The SAE retrain uses
    start_frac=0.5 on rm_train_path: the mixed file is the first 225,900 lines of each language
    interleaved, while the SAE's initial fine-tune only ever read each language's first 80,000, and
    every language has passed 84,000 by the midpoint -- so the tail is disjoint by construction.
    """

    def __init__(self, filepath: str, line_no: int = 0, byte_offset: int = 0,
                 start_frac: float = 0.0):
        self.filepath = filepath
        self.start_offset = 0
        if start_frac > 0.0:
            # Land mid-line, then drop the partial remainder so the first record is whole.
            with open(filepath, 'r', encoding='utf-8') as f:
                f.seek(int(start_frac * os.path.getsize(filepath)))
                f.readline()
                self.start_offset = f.tell()
        self.line_no = line_no
        self.byte_offset = byte_offset or self.start_offset
        self._f = None

    def _ensure_open(self):
        if self._f is None:
            self._f = open(self.filepath, 'r', encoding='utf-8')
            self._f.seek(self.byte_offset)

    def read(self, n: int) -> List[Dict]:
        self._ensure_open()
        out: List[Dict] = []
        wraps = 0
        while len(out) < n:
            line = self._f.readline()
            if not line:                      # EOF -> wrap to the start (start_offset, not 0)
                self._f.seek(self.start_offset)
                self.line_no = 0
                self.byte_offset = self.start_offset
                wraps += 1
                if wraps > 1:                 # empty / all-blank file: stop rather than spin
                    break
                continue
            self.line_no += 1
            self.byte_offset = self._f.tell()
            line = line.strip()
            if line:
                out.append(json.loads(line))
        return out

    def state(self) -> Dict:
        return {'line_no': self.line_no, 'byte_offset': self.byte_offset}

    def load_state(self, s: Dict):
        self.line_no = int(s.get('line_no', 0))
        self.byte_offset = int(s.get('byte_offset', 0))
        if self._f is not None:
            self._f.seek(self.byte_offset)


class FileCursorProvider:
    """Per-epoch DataLoader over the next sequential slab of a huge JSONL file. `next_loader()`
    reads `max_batches_per_epoch * batch_size` records from the cursor, builds a small Dataset via
    `build_dataset(records)`, and returns (loader, num_batches). shuffle is always off."""

    def __init__(self, reader: JsonlCursorReader, build_dataset: Callable[[List[Dict]], Dataset],
                 batch_size: int, num_workers: int, max_batches_per_epoch: int):
        self.reader = reader
        self.build_dataset = build_dataset
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.n_records = max(1, max_batches_per_epoch) * batch_size

    def next_loader(self) -> Tuple[DataLoader, int]:
        records = self.reader.read(self.n_records)
        dataset = self.build_dataset(records)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False,
                            num_workers=self.num_workers)
        return loader, len(loader)

    def state(self) -> Dict:
        return self.reader.state()

    def load_state(self, s: Dict):
        self.reader.load_state(s)


class MemoryCursorProvider:
    """Per-epoch DataLoader over the next sequential slice of a small in-memory Dataset, wrapping
    around at the end. Used for B2 (NTP, ~11.5k records) — small enough to keep fully loaded, but
    still consumed sequentially from a persistent cursor for run-to-run comparability."""

    def __init__(self, dataset: Dataset, batch_size: int, num_workers: int, max_batches_per_epoch: int):
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_workers = num_workers
        cap = max_batches_per_epoch * batch_size if max_batches_per_epoch > 0 else len(dataset)
        self.n = min(cap, len(dataset))
        self.cursor = 0

    def next_loader(self) -> Tuple[DataLoader, int]:
        L = len(self.dataset)
        indices = [(self.cursor + i) % L for i in range(self.n)]
        self.cursor = (self.cursor + self.n) % L
        loader = DataLoader(Subset(self.dataset, indices), batch_size=self.batch_size,
                            shuffle=False, num_workers=self.num_workers)
        return loader, len(loader)

    def state(self) -> Dict:
        return {'cursor': self.cursor}

    def load_state(self, s: Dict):
        self.cursor = int(s.get('cursor', 0))


def _extract_src_en_text(data: Dict, lang_keys: List[str], prompt_completion_format: bool) -> Optional[str]:
    """Returns the src-side text, or None if no matching lang key is found.

    prompt_completion_format=True: looks for f"{lang}_prompt"/f"{lang}_completion" for the
    first matching lang in lang_keys and joins them with "\\n".
    prompt_completion_format=False: looks for a flat data[lang] field (first match wins).
    """
    if prompt_completion_format:
        for lang in lang_keys:
            if f"{lang}_prompt" in data and f"{lang}_completion" in data:
                return data[f"{lang}_prompt"] + "\n" + data[f"{lang}_completion"]
        return None
    return next((data[k] for k in lang_keys if k in data), None)


def _extract_en_text(data: Dict, prompt_completion_format: bool) -> str:
    if prompt_completion_format:
        return data["en_prompt"] + "\n" + data["en_completion"]
    return data["en"]


def _detect_langs_in_record(data: Dict, prompt_completion_format: bool) -> List[str]:
    """Language codes present in a JSONL record, inferred from field naming — not assumed to be
    src_lang_key/"en". Used by _detect_x_lang for the mixed-language alignment (EN-X) data."""
    if prompt_completion_format:
        return sorted({
            key[:-len("_prompt")] for key in data
            if key.endswith("_prompt") and f"{key[:-len('_prompt')]}_completion" in data
        })
    return sorted(k for k in data if k != "label")


def _extract_prompt_completion(data: Dict, prompt_completion_format: bool) -> Tuple[str, str]:
    """Returns (prompt_text, completion_text) for a single-language record — no language
    selection, since the file is one language per line. prompt_completion_format=True reads
    the 'prompt'/'completion' fields; False treats the flat 'text' field as the whole
    completion with an empty prompt (matches _pad_with_completion_mask's whole-sequence
    convention)."""
    if prompt_completion_format:
        return data["prompt"], data["completion"]
    return "", data["text"]


def _detect_x_lang(data: Dict, prompt_completion_format: bool) -> str:
    """The single non-English language code in a mixed EN-X record (mixed-language mode).

    Raises if the record does not carry exactly one non-English language, so a malformed
    mixed file fails loudly instead of silently mis-picking a side."""
    langs = [l for l in _detect_langs_in_record(data, prompt_completion_format) if l != "en"]
    if len(langs) != 1:
        raise ValueError(
            f"mixed-language mode expects exactly one non-English language per record; "
            f"got {langs} in keys {sorted(data)}"
        )
    return langs[0]




# Chunk size for batched dataset tokenization: bounds peak memory of a single batched
# tokenizer() call and gives a natural point to log progress on multi-million-record files
# (a plain per-record loop over e.g. 13M lines can silently run for hours with no output).
_TOKENIZE_CHUNK_SIZE = 20_000


def _tokenize_prompt_completion_batch(
    tokenizer, prompt_texts: List[str], completion_texts: List[str], max_length: int,
    append_eos: bool = False, completion_max_length: int = 0,
) -> List[Tuple[torch.Tensor, int, bool]]:
    """Batched version of _tokenize_prompt_completion: two tokenizer calls total (all
    prompts, all completions) instead of 2*N individual calls — HF fast tokenizers are
    Rust-backed with internal batch parallelism, so this is faster than calling
    _tokenize_prompt_completion in a Python loop. Returns one (ids, k, exceeds_max_length)
    triple per input, in the same order.

    Tokenizes each side with a cap of max_length+1 (one token beyond the real limit) rather
    than max_length: this is enough to tell whether the untruncated prompt or completion
    alone was longer than max_length (len(ids) == max_length+1), while still being cheap —
    no need to tokenize arbitrarily long strings in full just to measure them.
    exceeds_max_length is True when the prompt alone, the completion alone, or their
    combined length exceeds max_length, i.e. when the record would need real truncation to
    fit — callers use this to drop such records entirely instead of silently truncating them.
    completion_max_length (>0) adds a second, tighter bound on the completion by itself, and
    feeds the same flag: an over-long completion is dropped, not clipped, because a clipped
    target ends mid-utterance and teaches the model to stop there. It is measured AFTER the
    optional EOS, so it bounds exactly what the model must emit — the same budget the eval
    generation cap enforces.
    `ids`/`k` are still capped at max_length as before (used when exceeds_max_length is False).
    No return_tensors='pt': prompt/completion lengths still vary per record after capping,
    so a padded tensor isn't meaningful yet — padding happens lazily at __getitem__ time.
    """
    cap = max_length + 1
    prompt_batch = tokenizer(prompt_texts, add_special_tokens=True, truncation=True, max_length=cap)['input_ids']
    completion_batch = tokenizer(completion_texts, add_special_tokens=False, truncation=True, max_length=cap)['input_ids']
    # append_eos: append the tokenizer's EOS to each completion so the target ends with a
    # stop token and the model learns to halt (SFT). Kept opt-in — the RM datasets that also
    # call this must NOT change their completion logprob by adding an EOS.
    eos_id = tokenizer.eos_token_id if append_eos else None
    results = []
    for p_ids, c_ids in zip(prompt_batch, completion_batch):
        if eos_id is not None:
            c_ids = c_ids + [eos_id]
        exceeds = (len(p_ids) > max_length or len(c_ids) > max_length
                   or len(p_ids) + len(c_ids) > max_length
                   or (completion_max_length > 0 and len(c_ids) > completion_max_length))
        p_ids, c_ids = p_ids[:max_length], c_ids[:max_length]
        ids = torch.cat([torch.tensor(p_ids, dtype=torch.long), torch.tensor(c_ids, dtype=torch.long)])[:max_length]
        results.append((ids, len(p_ids) - 1, exceeds))
    return results


def _tokenize_batch(tokenizer, texts: List[str], max_length: int) -> List[torch.Tensor]:
    """Batched tokenization for flat (no prompt/completion split) text — one tokenizer
    call for the whole list instead of one call per record. Truncates to max_length at
    the tokenizer level (cheaper than tokenizing the full string and slicing after) but
    does not pad (variable-length ids, matching the rest of this file's convention of
    padding lazily at __getitem__ time rather than caching padded tensors)."""
    ids_batch = tokenizer(texts, add_special_tokens=True, truncation=True, max_length=max_length)['input_ids']
    return [torch.tensor(ids, dtype=torch.long) for ids in ids_batch]


def _pad_with_completion_mask(ids: torch.Tensor, k: int, max_length: int, pad_id: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad ids to max_length; build attention_mask and completion_mask (1 for positions k+1..seq_len-1)."""
    seq_len = len(ids)
    pad_len = max_length - seq_len
    input_ids = F.pad(ids, (0, pad_len), value=pad_id)
    attention_mask = torch.cat([
        torch.ones(seq_len, dtype=torch.long),
        torch.zeros(pad_len, dtype=torch.long),
    ])
    completion_mask = torch.zeros(max_length, dtype=torch.long)
    completion_mask[k + 1:seq_len] = 1
    return input_ids, attention_mask, completion_mask




class ContrastiveDataset(Dataset):
    """Dataset for RM training with parallel/non-parallel pairs."""

    def __init__(self, filepath: str, tokenizer, max_length: int = 256, max_samples: int = 0,
                 src_lang_key: str = "de", lang_keys: Optional[List[str]] = None,
                 prompt_completion_format: bool = False):
        self.filepath = filepath
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []
        logger = logging.getLogger(__name__)
        _lang_keys = lang_keys or [src_lang_key]

        # First pass: extract text fields without tokenizing yet — tokenization
        # happens below in batched chunks (was: one tokenizer() call per record per
        # __getitem__ access, i.e. every epoch — now: batched once, upfront).
        filtered = []
        for i, data in enumerate(_read_jsonl(filepath, max_samples)):
            src_text = _extract_src_en_text(data, _lang_keys, prompt_completion_format)
            if src_text is None:
                raise KeyError(f"None of {_lang_keys} found in record {i} of {filepath}")
            filtered.append((src_text, _extract_en_text(data, prompt_completion_format), int(data['label'])))

        total = len(filtered)
        for chunk_start in range(0, total, _TOKENIZE_CHUNK_SIZE):
            chunk = filtered[chunk_start:chunk_start + _TOKENIZE_CHUNK_SIZE]
            de_batch = _tokenize_batch(tokenizer, [c[0] for c in chunk], max_length)
            en_batch = _tokenize_batch(tokenizer, [c[1] for c in chunk], max_length)
            for de_ids, en_ids, (_, _en_text, label) in zip(de_batch, en_batch, chunk):
                self.examples.append({'de_ids': de_ids, 'en_ids': en_ids, 'label': label})

            if total > _TOKENIZE_CHUNK_SIZE:
                logger.info(f'ContrastiveDataset: tokenized {min(chunk_start + len(chunk), total)}/{total} records')

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict:
        example = self.examples[idx]

        # de_ids/en_ids were already tokenized (batched) in __init__ — just pad here.
        pad_id = self.tokenizer.pad_token_id or 0
        de_input_ids, de_attention_mask, _ = _pad_with_completion_mask(
            example['de_ids'], 0, self.max_length, pad_id)
        en_input_ids, en_attention_mask, _ = _pad_with_completion_mask(
            example['en_ids'], 0, self.max_length, pad_id)

        return {
            'de_input_ids': de_input_ids,
            'de_attention_mask': de_attention_mask,
            'en_input_ids': en_input_ids,
            'en_attention_mask': en_attention_mask,
            'label': torch.tensor(example['label'], dtype=torch.long)
        }


class ParallelDataset(Dataset):
    """Dataset for transformer training with parallel pairs only.

    Filters to label==1 records, so it can be pointed at a mixed file
    (positive + negative pairs) and still only yield the parallel ones.

    When prompt_completion_format=True, prompt and completion are tokenized
    separately and concatenated (see _tokenize_prompt_completion), so a
    de_completion_mask/en_completion_mask marking the completion span can be
    produced without subword-merge corruption at the boundary.
    """

    def __init__(self, filepath: str, tokenizer, max_length: int = 256, max_samples: int = 0,
                 src_lang_key: str = "de", prompt_completion_format: bool = False,
                 mixed_lang: bool = False, completion_max_length: int = 0):
        self.filepath = filepath
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.prompt_completion_format = prompt_completion_format
        self.examples = []
        logger = logging.getLogger(__name__)

        # Per-record src-side key resolver: fixed src_lang_key normally, detected X in mixed mode.
        def _src_lang(data):
            return _detect_x_lang(data, prompt_completion_format) if mixed_lang else src_lang_key

        n_dropped = 0
        # First pass: filter by label and validate/extract text fields, without
        # tokenizing yet — tokenization happens below in batched chunks.
        filtered = []
        for data in _read_jsonl(filepath, max_samples):
            label = int(data['label']) if 'label' in data else 1
            if label != 1:
                continue
            if prompt_completion_format:
                src_prompt_key, src_comp_key = f"{_src_lang(data)}_prompt", f"{_src_lang(data)}_completion"
                if src_prompt_key not in data or src_comp_key not in data or \
                   'en_prompt' not in data or 'en_completion' not in data:
                    raise KeyError(
                        f"prompt_completion_format=True but record missing one of "
                        f"{src_prompt_key}/{src_comp_key}/en_prompt/en_completion in {filepath}"
                    )
                filtered.append((data[src_prompt_key], data[src_comp_key], data['en_prompt'], data['en_completion'], label))
            else:
                de_text = _extract_src_en_text(data, [_src_lang(data)], prompt_completion_format)
                if de_text is None:
                    raise KeyError(f"{_src_lang(data)} not found in record of {filepath}")
                filtered.append((de_text, _extract_en_text(data, prompt_completion_format), label))

        total = len(filtered)
        for chunk_start in range(0, total, _TOKENIZE_CHUNK_SIZE):
            chunk = filtered[chunk_start:chunk_start + _TOKENIZE_CHUNK_SIZE]

            if prompt_completion_format:
                de_results = _tokenize_prompt_completion_batch(
                    tokenizer, [c[0] for c in chunk], [c[1] for c in chunk], max_length,
                    completion_max_length=completion_max_length)
                en_results = _tokenize_prompt_completion_batch(
                    tokenizer, [c[2] for c in chunk], [c[3] for c in chunk], max_length,
                    completion_max_length=completion_max_length)
                for (de_ids, de_k, de_exceeds), (en_ids, en_k, en_exceeds), (*_, label) in zip(de_results, en_results, chunk):
                    # Drop records that would need real truncation to fit max_length, and
                    # records where no completion token survives even without truncation.
                    if de_exceeds or en_exceeds or de_k + 2 > len(de_ids) or en_k + 2 > len(en_ids):
                        n_dropped += 1
                        continue
                    self.examples.append({
                        'de_ids': de_ids, 'de_k': de_k,
                        'en_ids': en_ids, 'en_k': en_k,
                        'label': label
                    })
            else:
                de_batch = _tokenize_batch(tokenizer, [c[0] for c in chunk], max_length)
                en_batch = _tokenize_batch(tokenizer, [c[1] for c in chunk], max_length)
                for de_ids, en_ids, (*_, label) in zip(de_batch, en_batch, chunk):
                    self.examples.append({'de_ids': de_ids, 'en_ids': en_ids, 'label': label})

            if total > _TOKENIZE_CHUNK_SIZE:
                logger.info(f'ParallelDataset: tokenized {min(chunk_start + len(chunk), total)}/{total} records')

        if n_dropped:
            logger.warning(
                f'ParallelDataset: dropped {n_dropped} records (exceeds max_length/completion_max_length, or completion fully truncated)'
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict:
        example = self.examples[idx]

        if self.prompt_completion_format:
            pad_id = self.tokenizer.pad_token_id or 0
            de_input_ids, de_attention_mask, de_completion_mask = _pad_with_completion_mask(
                example['de_ids'], example['de_k'], self.max_length, pad_id)
            en_input_ids, en_attention_mask, en_completion_mask = _pad_with_completion_mask(
                example['en_ids'], example['en_k'], self.max_length, pad_id)
            return {
                'de_input_ids': de_input_ids,
                'de_attention_mask': de_attention_mask,
                'de_completion_mask': de_completion_mask,
                'en_input_ids': en_input_ids,
                'en_attention_mask': en_attention_mask,
                'en_completion_mask': en_completion_mask,
                'label': torch.tensor(example['label'], dtype=torch.long)
            }

        # de_ids/en_ids were already tokenized (batched) in __init__ — just pad here.
        # _pad_with_completion_mask's completion_mask return is unused in this branch
        # (this format has no prompt/completion split to mask); the k argument is a
        # don't-care since only attention_mask/input_ids are consumed below.
        pad_id = self.tokenizer.pad_token_id or 0
        de_input_ids, de_attention_mask, _ = _pad_with_completion_mask(
            example['de_ids'], 0, self.max_length, pad_id)
        en_input_ids, en_attention_mask, _ = _pad_with_completion_mask(
            example['en_ids'], 0, self.max_length, pad_id)

        return {
            'de_input_ids': de_input_ids,
            'de_attention_mask': de_attention_mask,
            'en_input_ids': en_input_ids,
            'en_attention_mask': en_attention_mask,
            'label': torch.tensor(example['label'], dtype=torch.long)
        }


class NTPTextDataset(Dataset):
    """Single-language text dataset for Phase B2 NTP training and custom-eval logprob
    scoring. The file is one language per line (no src/en pairing, no language selection):
    every record is used regardless of its language. Each completion is tokenized with an
    appended EOS so the SFT target ends with a stop token.

    Always produces a completion_mask (positions after the prompt), even when
    prompt_completion_format=False: in that case _extract_prompt_completion returns an empty
    prompt, so the mask ends up covering the whole non-BOS sequence — equivalent to no
    masking at all for NTP loss purposes (BOS is never a shifted-label position), so
    downstream code (train_phase_b2_ntp) can treat 'de_completion_mask' presence uniformly
    without caring which format produced it.
    """

    def __init__(self, filepath: str, tokenizer, max_length: int,
                 prompt_completion_format: bool, max_samples: int = 0,
                 completion_max_length: int = 0):
        self.filepath = filepath
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.prompt_completion_format = prompt_completion_format
        self.examples = []
        logger = logging.getLogger(__name__)

        n_dropped = 0
        records = _read_jsonl(filepath, max_samples)
        filtered = [d for d in records if (int(d['label']) if 'label' in d else 1) == 1]
        total = len(filtered)
        for chunk_start in range(0, total, _TOKENIZE_CHUNK_SIZE):
            chunk = filtered[chunk_start:chunk_start + _TOKENIZE_CHUNK_SIZE]
            prompt_completion_pairs = [_extract_prompt_completion(d, prompt_completion_format) for d in chunk]
            results = _tokenize_prompt_completion_batch(
                tokenizer, [p for p, c in prompt_completion_pairs], [c for p, c in prompt_completion_pairs],
                max_length, append_eos=True, completion_max_length=completion_max_length)
            for ids, k, exceeds in results:
                if exceeds or k + 2 > len(ids):
                    n_dropped += 1
                    continue
                self.examples.append({'ids': ids, 'k': k})

            if total > _TOKENIZE_CHUNK_SIZE:
                logger.info(f'NTPTextDataset: tokenized {min(chunk_start + len(chunk), total)}/{total} records')

        if n_dropped:
            logger.warning(
                f'NTPTextDataset: dropped {n_dropped} records (exceeds max_length/completion_max_length, or completion fully truncated)'
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict:
        example = self.examples[idx]
        pad_id = self.tokenizer.pad_token_id or 0
        input_ids, attention_mask, completion_mask = _pad_with_completion_mask(
            example['ids'], example['k'], self.max_length, pad_id)
        return {
            'de_input_ids': input_ids,
            'de_attention_mask': attention_mask,
            'de_completion_mask': completion_mask,
        }


class RMPairDataset(Dataset):
    """Dataset for RM training in competence_gap/direct_logprob mode.

    Two modes, selected by prompt_completion_format:

    - False (default): each parallel sentence pair generates exactly one training
      record. There is no prompt/completion split in the data, so the entire
      sequence (all tokens except BOS) is treated as the "completion" span for
      both the RM's own pooling and the regression target's logprob.
      Data schema: {src_lang_key: "full sentence", "en": "full sentence", "label": 1}

    - True: each record generates exactly one training example, using the
      record's own prompt/completion boundary.
      Data schema: {f"{src_lang_key}_prompt", f"{src_lang_key}_completion",
                    "en_prompt", "en_completion", "label": 1}

    In both modes only label==1 records are used. The split is stored as a
    completion_mask at load time; no text pre-splitting happens at data
    generation time.
    """

    def __init__(self, filepath: Optional[str] = None, tokenizer=None, max_length: int = 256,
                 max_samples: int = 0, src_lang_key: str = "zh",
                 prompt_completion_format: bool = False,
                 records: Optional[List[Dict]] = None, mixed_lang: bool = False,
                 completion_max_length: int = 0):
        # records: build from an in-memory list of record dicts instead of reading filepath —
        # used by the per-epoch cursor slab loader (FileCursorProvider) to avoid re-loading the
        # whole (multi-million-line) file. The label/key-validation + tokenization path below is
        # shared by both sources.
        # mixed_lang: the src side's language varies per record (EN-X mixed files); resolve it
        # per record via _detect_x_lang instead of using the fixed src_lang_key.
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.src_lang_key = src_lang_key
        logger = logging.getLogger(__name__)

        # Per-record src-side key resolver: fixed src_lang_key normally, detected X in mixed mode.
        def _src_lang(data):
            return _detect_x_lang(data, prompt_completion_format) if mixed_lang else src_lang_key

        # Tokenize every sentence once and store as tensors
        self.sentences: List[Tuple[torch.Tensor, torch.Tensor]] = []
        # index[i] = (sentence_idx, k_src, k_en) — split point per language.
        # prompt_completion_format=False always sets k_src=k_en=0 (whole sequence
        # is "completion"); prompt_completion_format=True computes each language's
        # split independently from its own prompt/completion boundary.
        self.index: List[Tuple[int, int, int]] = []

        n_dropped = 0
        n_label_skipped = 0

        # First pass: filter by label and (for prompt_completion_format) validate keys,
        # without tokenizing yet — tokenization happens below in batched chunks.
        filtered = []
        source = records if records is not None else _read_jsonl(filepath, max_samples)
        for data in source:
            if data.get('label', 1) != 1:
                n_label_skipped += 1
                continue
            if prompt_completion_format:
                sp_key, sc_key = f"{_src_lang(data)}_prompt", f"{_src_lang(data)}_completion"
                if sp_key not in data or sc_key not in data or \
                   'en_prompt' not in data or 'en_completion' not in data:
                    raise KeyError(
                        f"prompt_completion_format=True but record missing one of "
                        f"{sp_key}/{sc_key}/en_prompt/en_completion in {filepath}"
                    )
            filtered.append(data)

        total = len(filtered)
        for chunk_start in range(0, total, _TOKENIZE_CHUNK_SIZE):
            chunk = filtered[chunk_start:chunk_start + _TOKENIZE_CHUNK_SIZE]

            if prompt_completion_format:
                src_results = _tokenize_prompt_completion_batch(
                    tokenizer, [d[f"{_src_lang(d)}_prompt"] for d in chunk],
                    [d[f"{_src_lang(d)}_completion"] for d in chunk], max_length,
                    completion_max_length=completion_max_length)
                en_results = _tokenize_prompt_completion_batch(
                    tokenizer, [d['en_prompt'] for d in chunk], [d['en_completion'] for d in chunk],
                    max_length, completion_max_length=completion_max_length)

                for (src_ids, k_src, src_exceeds), (en_ids, k_en, en_exceeds) in zip(src_results, en_results):
                    # Drop records that would need real truncation to fit max_length, and
                    # records where no completion token survives even without truncation.
                    if src_exceeds or en_exceeds or k_src + 2 > len(src_ids) or k_en + 2 > len(en_ids):
                        n_dropped += 1
                        continue
                    sent_idx = len(self.sentences)
                    self.sentences.append((src_ids, en_ids))
                    self.index.append((sent_idx, k_src, k_en))
            else:
                src_batch = _tokenize_batch(tokenizer, [d[_src_lang(d)] for d in chunk], max_length)
                en_batch = _tokenize_batch(tokenizer, [d['en'] for d in chunk], max_length)

                for src_ids, en_ids in zip(src_batch, en_batch):
                    # Need at least one real (non-BOS) token on each side — otherwise
                    # the whole-sequence completion_mask would be all-zero and
                    # compute_completion_logprob would silently return a fake 0.0.
                    if len(src_ids) < 2 or len(en_ids) < 2:
                        n_dropped += 1
                        continue

                    sent_idx = len(self.sentences)
                    self.sentences.append((src_ids, en_ids))
                    # k=0: the entire sequence (except BOS) is the "completion" span.
                    self.index.append((sent_idx, 0, 0))

            if total > _TOKENIZE_CHUNK_SIZE:
                logger.info(f'RMPairDataset: tokenized {min(chunk_start + len(chunk), total)}/{total} records')

        if n_label_skipped:
            logging.getLogger(__name__).info(
                f'RMPairDataset: skipped {n_label_skipped} sentences with label != 1'
            )
        if n_dropped:
            drop_reason = ('exceeds max_length, or completion fully truncated' if prompt_completion_format
                            else 'fewer than 1 real token on some side')
            logging.getLogger(__name__).warning(
                f'RMPairDataset: dropped {n_dropped} sentences ({drop_reason})'
            )
        logging.getLogger(__name__).info(
            f'RMPairDataset: {len(self.sentences)} sentences → {len(self.index)} records'
        )

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Dict:
        sent_idx, k_src, k_en = self.index[idx]
        src_ids, en_ids = self.sentences[sent_idx]

        def _make_tensors(ids: torch.Tensor, k: int) -> Dict[str, torch.Tensor]:
            seq_len = len(ids)
            pad_len = self.max_length - seq_len
            pad_id  = self.tokenizer.pad_token_id or 0
            input_ids      = F.pad(ids, (0, pad_len), value=pad_id)
            attention_mask = torch.cat([
                torch.ones(seq_len, dtype=torch.long),
                torch.zeros(pad_len, dtype=torch.long),
            ])
            # Completion: positions k+1 .. seq_len-1 (1 or more tokens)
            completion_mask = torch.zeros(self.max_length, dtype=torch.long)
            completion_mask[k + 1:seq_len] = 1
            return {
                'input_ids':       input_ids,
                'attention_mask':  attention_mask,
                'completion_mask': completion_mask,
            }

        src_enc = _make_tensors(src_ids, k_src)
        en_enc  = _make_tensors(en_ids, k_en)

        return {
            'src_input_ids':       src_enc['input_ids'],
            'src_attention_mask':  src_enc['attention_mask'],
            'src_completion_mask': src_enc['completion_mask'],
            'en_input_ids':        en_enc['input_ids'],
            'en_attention_mask':   en_enc['attention_mask'],
            'en_completion_mask':  en_enc['completion_mask'],
        }


