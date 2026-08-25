"""Config dataclasses and the SAE registry for the SAE probe / SAE fine-tuning modes.

Two configs live here:

  SAEProbeConfig     -- the falsification probe (sae_probe.py): does SAE code distance track
                        translation competence, and does masking language-specific features help?
  SAEFinetuneConfig  -- the four-term SAE fine-tune (sae_finetune.py).

Both follow the `from_json` pattern used by scripts/steering/common.py: unknown keys in the JSON
are ignored rather than raising, so a config can carry notes//comments fields without breaking.

The SAE registry (SAE_REGISTRY) is deliberately a hardcoded table of the three SAEs we support.
All are loaded through sae-lens (there is no fallback loader); adding a fourth SAE means adding a
row here with its sae-lens release/sae_id and dimensions.
"""

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

logger = logging.getLogger(__name__)


# =========================================================================================
# Language table
# =========================================================================================
# data/tatoeba/<dirname>/processed/*.jsonl, whose records are {"en": ..., "<code>": ..., "label": 1}
TATOEBA_DIRS: Dict[str, str] = {
    "af": "afrikaans-english",   "ar": "arabic-english",     "az": "azerbaijani-english",
    "cy": "welsh-english",       "de": "german-english",     "el": "greek-english",
    "es": "spanish-english",     "fr": "french-english",     "hi": "hindi-english",
    "is": "icelandic-english",   "it": "italian-english",    "ja": "japanese-english",
    "jv": "javanese-english",    "ru": "russian-english",    "sw": "swahili-english",
    "th": "thai-english",        "tl": "tagalog-english",    "tr": "turkish-english",
    "ur": "urdu-english",        "zh": "chinese-english",
}

# The 19 languages of data/tatoeba/mixed_19langs (== all of TATOEBA_DIRS except Italian).
EVAL_LANGS: List[str] = sorted(set(TATOEBA_DIRS) - {"it"})

# Per-language few-shot exemplars for the translation probe. When probing language L, the probe
# demonstrates translation FROM L into English, so the exemplars must themselves be in L. The
# five source sentences carry the same English meaning in every language (curated, not drawn from
# the evaluated data, so they cannot leak), letting the probe be a faithful instrument for each
# language. Shipped as configs/probe_exemplars.json and loaded by SAEProbeConfig.
DEFAULT_EXEMPLARS_PATH = "/home/rliu79/mllm-align/configs/probe_exemplars.json"


def load_exemplars_by_lang(path: str) -> Dict[str, List[List[str]]]:
    """Read probe_exemplars.json -> {lang: [[src_in_lang, english], ...]}.

    File schema: {"english": [5 sentences], "by_lang": {lang: [5 sentences in that language]}}.
    The English side is stored once and zipped with each language's translations here.
    """
    with open(path) as f:
        raw = json.load(f)
    english = raw["english"]
    by = raw["by_lang"]
    out: Dict[str, List[List[str]]] = {}
    for lang, srcs in by.items():
        if len(srcs) != len(english):
            raise ValueError(f"exemplars for {lang}: {len(srcs)} sentences, expected {len(english)}")
        out[lang] = [[srcs[i], english[i]] for i in range(len(english))]
    return out


# =========================================================================================
# SAE registry
# =========================================================================================
# Every SAE is loaded through sae-lens (see sae_adapters.py); each entry only needs the sae-lens
# release + sae_id, the native model, the layers it publishes, and its dimensions. Input
# normalization (Goodfire "none", Llama Scope "expected_average_only_in", andyrdt "none" +
# b_dec-subtraction) is read from the loaded SAE's own config, not declared here.
SAE_REGISTRY: Dict[str, dict] = {
    "goodfire_l19": {                                     # Goodfire/Llama-3.1-8B-Instruct-SAE-l19
        "saelens_release": "goodfire-llama-3.1-8b-instruct",
        "saelens_sae_id": lambda layer: "layer_19",
        "native_model": "meta-llama/Llama-3.1-8B-Instruct",
        "supported_layers": [19],
        "d_model": 4096,
        "d_sae": 65536,
        "pretrain_activation": "relu",       # ReLU + L1; the advertised L0=91 is an AVERAGE
    },
    "llamascope_r_8x": {                                  # fnlp/Llama3_1-8B-Base-LXR-8x (BASE model)
        "saelens_release": "llama_scope_lxr_8x",
        "saelens_sae_id": lambda layer: f"l{layer}r_8x",
        "native_model": "meta-llama/Llama-3.1-8B",       # BASE, not Instruct
        "supported_layers": list(range(32)),
        "d_model": 4096,
        "d_sae": 32768,
        "pretrain_activation": "jumprelu",   # trained TopK K=50, released as JumpReLU
    },
    "andyrdt": {                                          # andyrdt/saes-llama-3.1-8b-instruct
        "saelens_release": "llama-3.1-8b-instruct-andyrdt",
        # only trainer_1 (k=64) is registered in sae-lens
        "saelens_sae_id": lambda layer: f"resid_post_layer_{layer}_trainer_1",
        "native_model": "meta-llama/Llama-3.1-8B-Instruct",
        "supported_layers": [3, 7, 11, 15, 19, 23, 27],
        "d_model": 4096,
        "d_sae": 131072,
        "pretrain_activation": "batchtopk",
    },
}


def validate_layer(sae_key: str, layer: int) -> None:
    """Raise if the SAE does not publish a checkpoint for this layer.

    Every SAE here covers a different (and mostly disjoint) set of layers, and a silently wrong
    layer produces plausible-looking but meaningless numbers -- so this is a hard error rather
    than a fallback to the nearest available layer.
    """
    if sae_key not in SAE_REGISTRY:
        raise ValueError(f"unknown sae_key {sae_key!r}; known: {sorted(SAE_REGISTRY)}")
    supported = SAE_REGISTRY[sae_key]["supported_layers"]
    if layer not in supported:
        shown = supported if len(supported) <= 12 else f"{supported[:6]}...{supported[-2:]}"
        raise ValueError(f"{sae_key} supports layers {shown}, got {layer}")


def validate_model_sae_compatibility(sae_key: str, model_name: str,
                                     base_id: str, adapter_path: Optional[str]) -> None:
    """Hard-error when the LLM's base does not match the SAE's native model.

    The SAE was trained on activations from its native model, so running it on a different base
    silently produces off-distribution codes. For a LoRA adapter the base is declared in
    adapter_config.json, so a mismatch is decidable and refused; an HF repo id is compared
    directly. A local full-model directory carries no base lineage (config.json does not record
    Base-vs-Instruct), so it cannot be checked and is allowed with a warning instead.

      base_id, adapter_path come from model_utils.resolve_base_model(model_name).
    """
    native = SAE_REGISTRY[sae_key]["native_model"]
    if not model_name:                         # "" -> registry native, always compatible
        return
    if adapter_path is not None:               # LoRA adapter: base declared in adapter_config
        if base_id != native:
            raise ValueError(
                f"{sae_key} expects base model {native!r}, but the LoRA adapter at {adapter_path!r} "
                f"was trained on {base_id!r}. Refusing to run (base/SAE mismatch).")
        return
    if os.path.isdir(model_name):              # local full model: lineage not introspectable
        if base_id != native:
            logger.warning("%s native model is %s; cannot verify the lineage of local model %s -- "
                           "proceeding (no base metadata to check).", sae_key, native, model_name)
        return
    if base_id != native:                      # HF repo id: decidable
        raise ValueError(
            f"{sae_key} expects base model {native!r}, but model_name is {base_id!r}. "
            f"Refusing to run (base/SAE mismatch).")


# =========================================================================================
# Probe config
# =========================================================================================
@dataclass
class SAEArm:
    """One (SAE, layer, LLM) combination to evaluate.

    model_name defaults to the SAE's native model. Overriding it runs a *cross* arm -- e.g.
    Llama Scope (trained on Llama-3.1-8B base) evaluated on the Instruct model -- which is how
    the base->instruct distribution shift gets isolated from SAE quality.
    """
    sae_key: str
    layer: int
    model_name: str = ""          # "" -> registry's native_model
    use_chat_template: bool = True
    label: str = ""               # "" -> auto: "<sae_key>@L<layer>@<model basename>"
    sae_checkpoint: str = ""       # "" -> pretrained SAE via sae_key; else a finetuned sae_finetuned.pt

    def resolved_model(self) -> str:
        return self.model_name or SAE_REGISTRY[self.sae_key]["native_model"]

    def resolved_label(self) -> str:
        if self.label:
            return self.label
        return f"{self.sae_key}@L{self.layer}@{self.resolved_model().split('/')[-1]}"


@dataclass
class SAEProbeConfig:
    # --- arms ---
    arms: List[dict] = field(default_factory=list)   # dicts -> SAEArm in __post_init__
    sae_backend: str = "sae_lens"                    # "sae_lens" | "raw"

    # --- data ---
    data_root: str = "/home/rliu79/mllm-align/data/tatoeba"
    split: str = "dev_parallel"                      # dev_parallel | eval_parallel | dev_rm | eval_rm
    languages: List[str] = field(default_factory=lambda: list(EVAL_LANGS))
    n_records: int = 200                             # per language
    seed: int = 0
    max_length: int = 256          # cap for a bare sentence (the two encoding passes)
    # Cap for the translation-probe pass, which carries the few-shot prompt (~150 tokens) PLUS
    # the English completion. It must comfortably exceed max_length or the prompt gets trimmed.
    probe_max_length: int = 1024

    # --- probe ---
    # Per-language few-shot exemplars: when probing language L, the demonstrations are L->English.
    # Loaded from this file into self.exemplars_by_lang in __post_init__.
    exemplars_path: str = DEFAULT_EXEMPLARS_PATH
    probe_instruction: str = "Translate the following text to English."
    n_exemplars: int = 5

    # --- encoding ---
    pooling: str = "mean"                            # "mean" | "last"
    batch_size: int = 8
    # Sentences per language used to estimate the fixed FVU baseline (mean hidden state over
    # tokens). Both sides of each pair are used, so the sample is 2x this per language.
    fvu_sample_per_lang: int = 16
    use_bf16_base_model: bool = True
    device: str = "cuda"

    # --- feature labelling (part 1.5) ---
    competence_mode: str = "gap"                     # "gap" | "logprob"  (which score drives w / plots)
    competence_quantile: float = 0.5                 # nu computed on the top (1-q) most competent records
    nu_percentile: float = 99.0                      # features above this nu percentile are candidates
    nu_threshold: Optional[float] = None             # absolute cut; overrides nu_percentile when set
    en_null_fdr_q: float = 0.05                      # FDR level against the EN-vs-EN null

    # --- io ---
    output_dir: str = ""
    sanity_check: bool = False                       # 2 languages x 16 records, for an end-to-end smoke test

    # --- MASSIVE (prompt-completion) mode ---
    # Set massive_dir to consume MASSIVE NLU records ({id, lang, prompt, completion, utt, annot_utt})
    # instead of tatoeba pairs. The y-axis becomes the in-language completion logprob (normalized by
    # the English completion length); target languages are discovered from massive_dir; English is
    # read from massive_en_file (defaulted from massive_dir); the report gains per-language F1 plots.
    massive_dir: str = ""
    massive_en_file: str = ""                         # "" -> derived from massive_dir in __post_init__
    massive_max_new_tokens: int = 128
    massive_gen_batch_size: int = 16

    def __post_init__(self):
        self.arms = [a if isinstance(a, SAEArm) else SAEArm(**a) for a in self.arms]
        for arm in self.arms:
            validate_layer(arm.sae_key, arm.layer)
        if self.pooling not in ("mean", "last"):
            raise ValueError(f"pooling must be 'mean' or 'last', got {self.pooling!r}")
        if self.competence_mode not in ("gap", "logprob"):
            raise ValueError(f"competence_mode must be 'gap' or 'logprob', got {self.competence_mode!r}")

        if self.is_massive:
            self._init_massive()                     # discovers languages, forces logprob, no exemplars
            if not torch.cuda.is_available():
                self.device = "cpu"
            return

        unknown = [l for l in self.languages if l not in TATOEBA_DIRS]
        if unknown:
            raise ValueError(f"unknown language codes {unknown}; known: {sorted(TATOEBA_DIRS)}")
        if self.sanity_check:
            self.languages = self.languages[:2]
            self.n_records = min(self.n_records, 16)
        if not torch.cuda.is_available():
            self.device = "cpu"
        # per-language exemplars: every evaluated language must have at least n_exemplars of them
        self.exemplars_by_lang = load_exemplars_by_lang(self.exemplars_path)
        for l in self.languages:
            have = len(self.exemplars_by_lang.get(l, []))
            if have < self.n_exemplars:
                raise ValueError(f"{self.exemplars_path}: language {l!r} has {have} exemplars, "
                                 f"need n_exemplars={self.n_exemplars}")

    @property
    def is_massive(self) -> bool:
        return bool(self.massive_dir)

    def _init_massive(self) -> None:
        """MASSIVE mode setup: discover target languages from the data dir, resolve the English
        file, force logprob competence, and skip the tatoeba exemplar/language machinery.

        Languages are the 2-letter `lang` field of each file in massive_dir (en-US/all excluded).
        English is read from the sibling train_langs group (same split subdir) unless overridden.
        """
        import glob
        self.competence_mode = "logprob"             # no translation probe -> no s_gap analog
        if not self.massive_en_file:
            self.massive_en_file = os.path.join(
                self.massive_dir.replace("test_langs", "train_langs"), "en-US.jsonl")
        files = sorted(f for f in glob.glob(os.path.join(self.massive_dir, "*.jsonl"))
                       if os.path.basename(f) not in ("en-US.jsonl", "all.jsonl"))
        self.massive_files: Dict[str, str] = {}
        for f in files:
            with open(f) as fh:
                first = fh.readline()
            if first.strip():
                self.massive_files[json.loads(first)["lang"]] = f
        if not self.massive_files:
            raise FileNotFoundError(f"no MASSIVE language files found in {self.massive_dir!r}")
        if not os.path.exists(self.massive_en_file):
            raise FileNotFoundError(f"MASSIVE English file not found: {self.massive_en_file!r}")
        self.languages = list(self.massive_files)
        self.exemplars_by_lang = {}
        if self.sanity_check:
            self.languages = self.languages[:2]
            self.massive_files = {l: self.massive_files[l] for l in self.languages}
            self.n_records = min(self.n_records, 16)

    @classmethod
    def from_json(cls, path: str) -> "SAEProbeConfig":
        with open(path) as f:
            raw = json.load(f)
        known = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        cfg = cls(**known)
        if not cfg.output_dir:
            cfg.output_dir = os.path.join(os.path.dirname(os.path.abspath(path)), "sae_probe_out")
        return cfg


# =========================================================================================
# Fine-tune config
# =========================================================================================
@dataclass
class SAEFinetuneConfig:
    # --- what to fine-tune ---
    sae_key: str = "goodfire_l19"
    layer: int = 19
    model_name: str = ""                             # "" -> registry native_model
    sae_backend: str = "sae_lens"

    # --- data ---
    data_root: str = "/home/rliu79/mllm-align/data/tatoeba"
    train_split: str = "train_rm"
    dev_split: str = "dev_rm"
    languages: List[str] = field(default_factory=lambda: list(EVAL_LANGS))
    max_train_pairs_per_lang: int = 20000
    max_dev_pairs_per_lang: int = 64
    # Sentences per language used to estimate the fixed FVU baseline (mean hidden state over
    # tokens). Both sides of each pair are used, so the sample is 2x this per language.
    fvu_sample_per_lang: int = 16
    # Cap for a bare sentence (what the SAE encodes). Pairs longer than this are DROPPED by
    # load_pairs, not truncated, so raising it keeps more data rather than lengthening sequences.
    max_length: int = 512
    probe_max_length: int = 1024   # cap for the competence probe (few-shot prompt + completion)
    seed: int = 0

    # --- competence weights (produced by sae_probe.py) ---
    probe_records: str = ""                          # probe_records.jsonl; "" -> uniform w=1
    competence_mode: str = "gap"                     # must match how the probe was run
    # translation probe for scoring any train/dev pair not covered by probe_records
    exemplars_path: str = DEFAULT_EXEMPLARS_PATH
    probe_instruction: str = "Translate the following text to English."
    n_exemplars: int = 5

    # --- feature mask (produced by sae_probe.py part 1.5) ---
    feature_mask_json: str = ""
    mask_mode: str = "all"                           # "all" | "agnostic"

    # --- objective ---
    lambda_sparsity: float = 1e-3                    # lambda_s  * L0
    lambda_l1: float = 0.0                           # lambda_l1 * L1 (decoder-norm-weighted, on activations); 0 = off
    lambda_align: float = 1.0                        # lambda_a  * mean(w * d)
    lambda_anchor: float = 1.0                       # lambda_e  * mean(||v_en - v_en_init||^2)
    pooling: str = "mean"                            # "mean" | "last"  (for the align/anchor terms)

    # JumpReLU. NOTE both of these live in the SAE's *normalized* input space:
    # DeepMind's eps=1e-3 assumes E[||x||^2]=1; under Llama Scope's ||x||=sqrt(4096) the
    # equivalent is ~0.05. Wrong scale => the threshold never moves and L0 never comes down.
    jumprelu_bandwidth: float = 0.05
    threshold_init: float = 0.05                     # only used when the checkpoint has no threshold
    threshold_init_target_l0: int = 64               # quantile of observed pre-acts used for that init

    # optional extras
    pre_act_leak_eps: float = 0.0                    # 0 = off; straight-through leak on PRE-ReLU acts
    pre_act_dead_loss_coeff: float = 0.0             # JumpReLU analogue of AuxK (3e-6 is Anthropic's)
    dead_feature_window: int = 1_000_000             # tokens without firing before a feature is "dead"

    # --- optimization ---
    lr: float = 7e-6                                 # ~10x below the 7e-5 pretraining lr (this is a finetune)
    adam_beta1: float = 0.0                          # low beta1 is the JumpReLU convention
    adam_beta2: float = 0.999
    adam_eps: float = 1e-8
    max_grad_norm: float = 1.0
    batch_pairs: int = 8                             # parallel pairs per step
    num_steps: int = 2000
    warmup_steps: int = 100
    unit_norm_decoder: bool = False                  # only if the source checkpoint had unit-norm decoders

    # --- runtime ---
    use_bf16_base_model: bool = True
    device: str = "cuda"
    eval_every: int = 200
    log_every: int = 20
    output_dir: str = ""
    sanity_check: bool = False

    def __post_init__(self):
        validate_layer(self.sae_key, self.layer)
        if self.pooling not in ("mean", "last"):
            raise ValueError(f"pooling must be 'mean' or 'last', got {self.pooling!r}")
        if self.mask_mode not in ("all", "agnostic"):
            raise ValueError(f"mask_mode must be 'all' or 'agnostic', got {self.mask_mode!r}")
        if self.mask_mode == "agnostic":
            if not self.feature_mask_json:
                raise ValueError("mask_mode='agnostic' requires feature_mask_json")
            # Checked here rather than where the mask is built: that happens AFTER the competence
            # probe has scored every training pair, so a wrong path costs hours before it surfaces.
            # Chained runs (probe -> fine-tune in one job) make that the likely failure, since the
            # labels file is an artifact of the preceding step.
            if not os.path.exists(self.feature_mask_json):
                raise FileNotFoundError(
                    f"feature_mask_json not found: {self.feature_mask_json!r} -- it is produced by "
                    f"sae_probe.py as feature_labels_<arm label>.json in the probe's output_dir.")
        unknown = [l for l in self.languages if l not in TATOEBA_DIRS]
        if unknown:
            raise ValueError(f"unknown language codes {unknown}; known: {sorted(TATOEBA_DIRS)}")
        if self.sanity_check:
            self.languages = self.languages[:2]
            self.max_train_pairs_per_lang = min(self.max_train_pairs_per_lang, 32)
            self.num_steps = min(self.num_steps, 4)
            self.eval_every = min(self.eval_every, 2)
        if not torch.cuda.is_available():
            self.device = "cpu"

    def resolved_model(self) -> str:
        return self.model_name or SAE_REGISTRY[self.sae_key]["native_model"]

    @classmethod
    def from_json(cls, path: str) -> "SAEFinetuneConfig":
        with open(path) as f:
            raw = json.load(f)
        known = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        cfg = cls(**known)
        if not cfg.output_dir:
            cfg.output_dir = os.path.join(os.path.dirname(os.path.abspath(path)), "sae_finetune_out")
        return cfg
