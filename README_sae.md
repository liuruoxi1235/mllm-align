# SAE probe and SAE fine-tuning

Replacing the CrossAttentionRM with a sparse autoencoder: the alignment reward becomes the
distance between the SAE codes of a parallel pair, weighted during SAE fine-tuning by how
competent the model already is on that pair. These modules live here (rather than in their own
package) because when Phase A is redesigned it becomes SAE fine-tuning and will call them.

| module | role |
|---|---|
| `sae_config.py` | `SAEProbeConfig` / `SAEFinetuneConfig` + the hardcoded SAE registry |
| `sae_adapters.py` | loads the three SAEs through sae-lens (required, no fallback); probe encode/decode delegate to it |
| `jumprelu.py` | JumpReLU/Step straight-through estimators + `TrainableJumpReLUSAE` |
| `sae_probe.py` | the falsification probe and the feature-labelling output |
| `sae_report.py` | self-contained HTML report (no CDN, no plotting library) |
| `sae_finetune.py` | the four-term competence-weighted fine-tune |

## Run

```bash
source /home/rliu79/miniconda/etc/profile.d/conda.sh
conda activate mllm-align
module load cuda/12.4
cd /home/rliu79/mllm-align/scripts

python -m layer_hidden_state_alignment.sae_probe    --config ../configs/sae_probe_l19.json
python -m layer_hidden_state_alignment.sae_finetune --config ../configs/sae_finetune_l19.json
```

Set `"sanity_check": true` first (2 languages, 16 records) to confirm end-to-end before the
full run. There is no CUDA on the login node, so both go through SLURM.

## The competence probe

The data is flat parallel pairs with no completion field. A sentence's own log-probability
measures how *common* the string is, not whether its representation is any good, so competence
comes from a translation probe instead:

```
LL_cond = log P(en_text | few-shot translate prompt(tgt_text))
LL_ref  = log P(en_text)                       # the same string, unconditioned

logprob mode : s = LL_cond / n_en_tokens
gap mode     : s = (LL_ref - LL_cond) / LL_ref
```

The gap is pointwise mutual information: `LL_cond - LL_ref = log[P(en|tgt)/P(en)]` — how much
the source actually contributed, with a natural zero at "told the model nothing". Both terms
score the **same** English string, so no length or tokenizer normalization is needed and scores
are comparable across source languages.

Few-shot exemplars are **Italian→English**. Italian has a tatoeba directory but is not one of
the 19 evaluated languages, so exemplars can never leak into an evaluated language.

## The three SAEs

All support layer 19, all `hook_resid_post`, all 0-indexed. `config.layer` is a plain field and
an unsupported layer is a hard error, not a fallback.

| key | native model | layers | d_sae | pretrained as | input convention | threshold in ckpt |
|---|---|---|---|---|---|---|
| `goodfire_l19` | **Instruct** | 19 only | 65536 | ReLU+L1 (L0≈91 *avg*) | none | **no** |
| `llamascope_r_8x` | **Base** | 0–31 | 32768 | TopK K=50 → shipped JumpReLU | `x·√4096/avg_norm` | scalar |
| `andyrdt` | **Instruct** | 3,7,11,15,19,23,27 | 131072 | BatchTopK (k=64) | subtract `b_dec` | yes, vector |

Loading is case-by-case; the fine-tuning objective is uniform and independent of how each was
pretrained. Normalization is applied at **runtime**, never folded into `W_enc` — folding requires
rescaling the threshold by the same factor, and forgetting that is the standard way to end up
with silently wrong sparsity.

Goodfire ships no threshold, so JumpReLU's is **initialized** from a target-L0 quantile of
observed pre-activations. That is parameter initialization, like adding a head to a pretrained
encoder — not a change to what the SAE does.

## The fine-tuning objective

```
L = L_recon + λ_s·L0 + λ_a·mean_i[w_i·d_i] + λ_e·mean_i[‖v_en − v_en(init)‖²]
```

- **L_recon** makes full collapse impossible: identical codes for every pair would mean identical
  reconstructions of two genuinely different hidden states.
- **L0** is load-bearing, not boilerplate. The alignment term has a direct incentive to make codes
  *denser* — more active features means more support overlap means a smaller distance, without
  anything actually aligning. **If L0 climbs as `λ_a` rises, lower `λ_a`.**
- **align** pulls the two languages' pooled codes together, weighted by competence. `w=1` ⇒ the
  residual difference is a language artifact, remove it; `w=0` ⇒ it is real deficiency, leave it.
  Weights are computed once with the frozen model and cached; recomputing during training would
  make the supervision target move underneath the SAE.
- **anchor** holds the English code where it started, so the align term cannot be minimized by
  dragging English toward the target instead of the reverse.

Two optional, flag-gated extras:

- `pre_act_leak_eps` — straight-through leak `f = f_hard + ε·(a − a.detach())` on the **pre-ReLU**
  activation. Forward is bit-identical and L0 unchanged; the backward pass gains a small gradient
  on every coordinate. It must ride on pre-ReLU `a`: ReLU and the threshold are two nested gates,
  and a leak on `relu(a)` is still blind for a feature below zero (verified both ways).
- `pre_act_dead_loss_coeff` — the JumpReLU analogue of AuxK for dead latents. AuxK itself
  reconstructs the residual from dead latents and is a TopK construct that does not transfer.

### Scale warning

`jumprelu_bandwidth` and `threshold_init` live in the SAE's **normalized** input space.
DeepMind's ε=1e-3 assumes E[‖x‖²]=1; under Llama Scope's ‖x‖=√4096 the equivalent is ~64×
larger (~0.05). Too small a bandwidth means the kernel window never covers a pre-activation, the
threshold gradient is identically zero, and L0 never moves.

The threshold is parameterized **raw** with a clamp to ≥0, not as `exp(log_threshold)`. Adam
moves a parameter by at most ~lr per step, so a log parameterization barely shifts a small init
within a fine-tune's budget.

## Outputs

`sae_probe.py` → `probe_records.jsonl` (also the competence cache the fine-tune reuses),
`feature_labels_<arm>.json`, `probe_report.html`.
`sae_finetune.py` → `sae_finetuned.pt`, `finetune_history.json`, `competence_cache.json`.

The report carries six scatters — {SAE distance all dims, SAE distance language-agnostic dims,
raw hidden distance} × {logprob, gap} — a per-language Spearman ρ table, and four feature
heatmaps. **The masked-vs-all ρ column is the free read on whether restricting the reward to the
language-agnostic subspace helps, measured before any fine-tuning.**

Pass/fail for the probe: ρ(SAE distance, competence) meaningfully > 0 **and ≥ ρ(raw, competence)**.
If the SAE is no better than raw hidden states, the whole-code variant is dead on arrival.

## Attribution

- JumpReLU STE and the rectangle kernel: Rajamanoharan et al., *Jumping Ahead*, arXiv 2407.14435,
  and DeepMind's reference Colab. Three corrections applied — ReLU the pre-activations first
  (Appendix J); feed `Step` the pre-activations rather than the post-JumpReLU magnitudes
  (otherwise the lower half of the kernel window is lost); sum the threshold gradient over every
  leading dimension.
- AuxK / dead-latent handling: Gao et al., *Scaling and evaluating sparse autoencoders*, arXiv 2406.04093.
- Llama Scope normalization (`S_in = √D / E‖x‖`): arXiv 2410.20526 §3.3.3.
- Residual-stream hook convention reuses this package's `HiddenStateExtractor`; the config
  `from_json` pattern and the no-CDN HTML convention follow `scripts/steering/`.
