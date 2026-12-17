# Closure experiments (E1–E4, O1)

Experiments added to close the paper, on top of the main protocol (`docs/setup_main.md`). The rules were: no hyper-parameter tuning for
the new arms, no use of the test set for any choice, every result reported. Code: the same training scripts as the main runs; analysis
in `analysis/e1_stochastic_swap.py`, `o1_output_mix.py`, `e2_pre_finetuning.py`, `closure_tables.py`, `memory_table.py`.

## Preliminary checks

- **Re-evaluation.** The six dense starting checkpoints (ViT, BERT, 3 seeds) re-evaluated with the training code give exactly the logged
  test accuracy.
- **Reruns.** One VCON run per model was rerun from its config (seed 0): ViT SVD-LLM v2 85 % and BERT FLAP 90 % are identical at every
  evaluation point (validation, test, FLOPs). Qwen FLAP 70 % (checked on the earlier 400-step protocol) is not bit-identical (no deterministic algorithms are forced): per point,
  |Δ validation loss| ≤ 0.006 and |Δ test perplexity| ≤ 0.21 (final 31.72 vs 31.78); since the validation losses at steps 250 and 300
  are almost equal, the selected step moved from 300 to 250 and the selected test value from 30.58 to 30.89 (at step 300: 30.56 vs 30.58).
  Qwen values therefore carry a run-to-run noise of a few tenths of perplexity, independent of the seed.
- **Code facts.** The binary-quantisation scale is trainable (`bin_scale`, an `nn.Parameter` in AdamW with weight decay). VCON wraps every
  compressed `nn.Linear` (not whole MHA/MLP blocks). After `Q` the original branch is no longer executed but stays allocated until the
  end of training (for the Qwen constant-lr runs it is never released). At β = 1 the compressed branch is not in the graph, so it gets no
  gradient and AdamW skips it (no weight decay at t = 0); embeddings, norms and head are always trained, so no optimizer step is skipped.

## E1 — stochastic swapping

**Arm `stochastic_swap`** (inspired by BERT-of-Theseus, not a reproduction of it). For every VCON unit *i* (a linear layer, as in VCON)
and optimisation step *t*: z ~ Bernoulli(α_t), α_t = min(t/Q, 1); z = 0 runs only the frozen original branch, z = 1 only the compressed
one. One draw per unit per step, shared by the whole batch and all accumulated micro-batches, from a dedicated generator (seed + 0x5A4B)
that leaves data order and augmentation unchanged. Unselected units get `grad = None`. From Q on all units are compressed. Evaluations
always use the fully compressed network; only steps with t ≥ Q are candidates for the best-validation selection. Everything else
(compression, calibration, dense model, hyper-parameters) is identical to the reference VCON runs; configs in `configs/closure/e1_stochastic_swap/`.

**Checks before launch** (`tests/run_selftests.sh`): all z = 0 reproduces the dense model and all z = 1 the compressed one (max |Δ logits| = 0);
the realised fraction of z = 1 follows α_t; the original branch is never run after Q; unselected units get no gradient; for Qwen the
additive FLOPs model matches `FlopCounterMode` exactly.

**FLOPs** are counted on the executed branches with the figure convention (structural savings of FLAP applied per step to the executed
branches). **Time** is the mean time per step per interval type, with intervals over 1.5 × the median discarded (none was).

Test value at the best-validation step, mean ± sample std over 3 seeds (Qwen: perplexity, lower is better):

| | ViT, SVD-LLM v2 85 % | BERT, FLAP 90 % | Qwen, FLAP 70 % |
|---|---|---|---|
| std | 78.55 ± 0.04 | 82.45 ± 0.31 | 32.04 ± 0.04 |
| VCON | 79.91 ± 0.09 | 83.17 ± 0.22 | 31.48 ± 0.16 |
| stochastic_swap | 79.27 ± 0.16 | 82.99 ± 0.49 | 31.18 ± 0.17 |
| swap − VCON, seeds 0 / 1 / 2 | −0.60 / −0.46 / −0.86 | −0.20 / +0.31 / −0.64 | −0.24 / −0.45 / −0.23 |
| swap − std, seeds 0 / 1 / 2 | +0.79 / +0.81 / +0.56 | 0.00 / +1.04 / +0.59 | −0.93 / −0.97 / −0.69 |
| training FLOPs swap / VCON / std (10¹⁶) | 2.16 / 2.75 / 1.79 | 1.31 / 2.38 / 0.91 | 3.50 / 4.04 / 3.23 |
| time per step in the transition, swap / VCON (s) | 0.039 / 0.078 | 0.038 / 0.067 | 0.248 / 0.362 |

On ViT the swap lies between std and VCON on every seed; on Qwen it is slightly better than VCON on every seed (by 0.2–0.5 perplexity
points, close to the run-to-run noise). On BERT swap − VCON changes sign across seeds: no winner. With 3 seeds no significance test is presented. The draws were per linear
layer, as VCON; a per-block (MHA/MLP) variant was not tested.

## E2 — before fine-tuning

`results/tables/table_dense_compressed.tex`, `results/derived/compression_baselines.csv`. Values logged by the std runs right after
compression (calibration, FLAP bias compensation and scale initialisation included), same evaluation and split; Qwen values are
deterministic. An independent recompression at seed 0 (`scripts/model_sizes.py`) gives the same value for all 24 model × method pairs.
Dense: ViT 91.58 ± 0.03, BERT 91.36 ± 0.22, Qwen 13.03. At the levels of the main table almost every compressed model is at chance level
before fine-tuning (ViT 0.9–4.3 %, BERT 49–51 %, Qwen perplexity 588–4.4·10⁶); Wanda at 0.70 is the only clear exception (ViT 15.7 %, Qwen 503).

## E3 — peak training memory

Table `tab:memory-size` of the paper: `configs/memory/` → `results/runs/memory_bf16.csv` → `analysis/memory_table.py` →
`results/tables/memory.tex`. Short dedicated runs with FLAP (ViT 80 %, BERT 90 %, Qwen 70 %), seed 0, 12 training steps (6 of them in
the transition for VCON), evaluation excluded; the value is `torch.cuda.max_memory_allocated` over the training steps (`TRAINPEAK` in the
log). The frozen original layers of VCON and the KD teacher are stored in bf16 (`orig_bf16: true`; the output of the blended model does
not change, since autocast already ran them in bf16), and for Qwen the loss is computed in chunks of 1 024 tokens (`ce_chunk`,
`kd_chunk`), to avoid full-precision copies of the logits over the 151 936-token vocabulary.

| GB | std | KD | KD+act | VCON | VCON+KD |
|---|---|---|---|---|---|
| ViT-S/16 | 5.28 | 5.51 | 5.99 | 5.34 | 5.55 |
| BERT | 4.27 | 4.51 | 4.93 | 4.43 | 4.67 |
| Qwen2.5-0.5B | 31.75 | 34.99 | 36.01 | 32.42 | 35.65 |

VCON costs 0.06, 0.16 and 0.67 GB over std, mostly the frozen weights of the original layers; KD costs 0.23, 0.24 and 3.24 GB, on Qwen
mostly the teacher logits over the vocabulary. An earlier set of probes (original layers in fp32, unchunked loss) is superseded.

## E4 — parameters and sizes

`scripts/model_sizes.py` → `results/runs/model_sizes.csv` (not in the paper). Total parameters; non-zero (pruning) or effective (LRD factors, live rows and
columns of structured pruning) parameters; theoretical weight size with 16-bit floats, binary weights at 1 bit plus 16-bit per-channel
scales, sparse indices excluded. Computed before the BERT rank correction (`docs/setup_main.md` §4): the BERT LRD / SVD-LLM v2 rows
use the old ranks.

## O1 — output mixing (optional)

**Arm `output_mix`.** Two separate networks: the frozen dense starting model (in train mode, like the original branch of VCON) and the
compressed model, compressed exactly as in the std arm. y_t = (1 − α_t)·y_orig + α_t·y_comp, α_t = min(t/Q, 1), task loss on y_t;
logits mixed in fp32. Only the needed networks run: at t = 0 only the dense one (no gradient, the optimizer step changes nothing), from
Q on only the compressed one, and the dense network is released from the GPU. Same configs, Q, schedule, seeds and selection as E1
(`configs/closure/o1_output_mix/`). FLOPs = fwd+bwd of the compressed network (std convention) + forward of the dense one.

Checks before launch (`tests/run_selftests.sh`): α = 0 gives the dense logits and α = 1 the compressed ones exactly, intermediate α the
exact mixture; each network runs only when needed; every compressed parameter and no dense parameter receives a gradient.

Test value at the best-validation step, mean ± sample std over 3 seeds (`results/derived/o1_output_mix_*.csv`):

| | ViT, SVD-LLM v2 85 % | BERT, FLAP 90 % | Qwen, FLAP 70 % |
|---|---|---|---|
| std | 78.55 ± 0.04 | 82.45 ± 0.31 | 32.04 ± 0.04 |
| VCON | 79.91 ± 0.09 | 83.17 ± 0.22 | 31.48 ± 0.16 |
| stochastic_swap | 79.27 ± 0.16 | 82.99 ± 0.49 | 31.18 ± 0.17 |
| output_mix | 77.40 ± 0.19 | 80.85 ± 0.32 | 34.75 ± 0.25 |
| output_mix − VCON, seeds 0 / 1 / 2 | −2.80 / −2.32 / −2.40 | −1.92 / −2.76 / −2.27 | +3.15 / +3.36 / +3.29 |
| output_mix − std, seeds 0 / 1 / 2 | −1.41 / −1.05 / −0.98 | −1.72 / −2.03 / −1.04 | +2.46 / +2.83 / +2.83 |
| training FLOPs output_mix / std (10¹⁶) | 2.32 / 1.79 | 1.21 / 0.91 | 3.57 / 3.23 |
| time per step in the transition / after Q (s) | 0.058 / 0.048 | 0.053 / 0.041 | 0.374 / 0.279 |

On ViT and BERT output mixing is worse than std on every seed (by 1–2 points), hence also worse than VCON and stochastic swapping;
on Qwen it is worse than std by 2.5–2.8 perplexity points on every seed, hence also worse than VCON. In the seed-0 runs the compressed
network evaluated alone stays below std for the whole training, not only during the transition (ViT at step 4400: 70.2 vs 74.3;
final 77.5 vs 78.6). In these settings, blending only the outputs of two networks did not reproduce the gains of blending every layer.
