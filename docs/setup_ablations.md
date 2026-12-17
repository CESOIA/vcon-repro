# Experimental setup — ablations

All ablations start from the main protocol described in `docs/setup_main.md` and change **a single factor**.

**Config generation:** each ablation config is a copy of the config of the main run with the same cell, arm and seed, with only that factor changed. The configs are in `configs/ablations/<n>_<name>/`.

**Reference rows:** the main-protocol configurations shown in the figures (std, VCON, lr ×1, Q ×1, linear β, constant lr + EMA, table level) are the main runs themselves, read-only. They were not rerun.

**Separation from the main table:** ablation runs carry an `abl` key in their config (for example `abl: Q0.5`), which becomes the suffix of the arm name ("VCON [Q0.5]"). They are excluded from the main table and analyzed separately:
- `analysis/ablation_bestval.py <n>` → `results/derived/ablation_<n>_bestval.csv`;
- tables from `analysis/paper_tables.py` → `results/tables/ablation_{A,B,C,D}.tex`;
- figures from `analysis/ablation_figures.py` → `results/figures/ablation_fig{A,B,C,D}.pdf` and `results/figures/pgfplots_ablation/`.

The exceptions are std+ramp (ablation 1), identified by `lr_ramp_epochs` / `lr_ramp_steps`, and gradual (ablation 8), identified by `gradual`.

## Cells

| Cell | ViT | BERT | Qwen | Ablations |
|---|---|---|---|---|
| **weak** (where VCON gains least) | SVD-LLM v2 0.85 | FLAP 0.90 | FLAP 0.70 | 1, 2, 4, 7 |
| **Wanda** | Wanda 0.85 | Wanda 0.90 | Wanda 0.85 | 6, 8, and 3 (with varying level) |

**Selection principle:** attack the weakest points of the design space, i.e. the cells where VCON gains least.

## Selection and aggregation

The rules are the same as for the main table: test value at the evaluation point with the best validation (maximum accuracy for ViT/BERT, minimum validation loss for Qwen), EMA weights where EMA is used, first point on ties, then mean ± std (n−1) over the 3 seeds.

Exceptions:
- **VCON:** only points with β = 0 are candidates, as in the main table.
- **gradual (ablation 8):** only points at the final mask are candidates (density ≤ minimum density + 1e-4), the analogue of β = 0.
- **Qwen OneCycle (ablation 6):** with no intermediate evaluations, the final value is used (§6).
- **OneCycle runs of ViT/BERT:** they have no EMA, so evaluations use the current weights.

All ablations have 3 seeds (0, 1, 2) for every configuration.

## Ablation 1 — Potential warmup effect of VCON (figA)

**Question:** is the VCON gain just an implicit warm-up of length Q? With θ frozen, the gradient on φ is scaled by (1−β_t).

**New arm `std+ramp`:** std with the lr multiplied by a linear ramp of length Q, on top of the normal warm-up:

lr_t = lr · max( min(1, (t+1)/W) · min(1, (t+1)/R), 1e-6/lr ),  with R = Q

| | ViT | BERT | Qwen |
|---|---|---|---|
| Ramp | `lr_ramp_epochs: 12` = 4 500 steps | `lr_ramp_epochs: 1.8` = 5 778 steps | `lr_ramp_steps: 180` |

- **What stays the same:** the rest of the main protocol (peak lr, EMA, T, evaluation).
- **Runs:** A37 (ViT, BERT) and `x3_v18` (Qwen), 3 cells × 3 seeds = **9 runs**.
- **Reference rows:** the main std and VCON runs of the weak cell ("no ramp").
- **Limitation to state:** with AdamW, scaling the gradient is not equivalent to scaling the lr. The control answers "is it just a warm-up of length Q?".

## Ablation 2 — Sensitivity to Q (figA)

VCON arm only. The blending length Q is varied with T fixed:

| Q | ViT | BERT | Qwen |
|---|---|---|---|
| ×0.25 | 3 epochs = 1 125 steps | 0.45 epochs = 1 444 steps | 45 steps |
| ×0.5 | 6 epochs = 2 250 steps | 0.9 epochs = 2 889 steps | 90 steps |
| ×1 (main) | 12 epochs = 4 500 steps | 1.8 epochs = 5 778 steps | 180 steps |
| ×2 | 24 epochs = 9 000 steps | 3.6 epochs = 11 556 steps | 360 steps |

- **Configuration:** keys `q_epochs` (ViT/BERT) and `q_steps` (Qwen); `abl: Q0.25 | Q0.5 | Q2`.
- **Runs:** A38 and `x3_v19`, 3 values × 3 cells × 3 seeds = **27 runs**.
- **×1 row:** the main VCON run.

## Ablation 7 — Scheduling of β (figA)

VCON arm only. Q as in the main protocol; the shape of β_t changes for t < Q (β = 0 from Q onwards):

| Shape | β_t (x = t/Q) | Key |
|---|---|---|
| linear (main) | 1 − x | — |
| cosine | 0.5 · (1 + cos(πx)) | `beta_shape: cos` |
| 4 steps | 1 − (⌊4x⌋ + 0.5)/4 → 0.875, 0.625, 0.375, 0.125 | `beta_shape: step4` |
| 2 steps | 1 − (⌊2x⌋ + 0.5)/2 → 0.75, 0.25 | `beta_shape: step2` |

- **Steps:** each step takes the value of the linear ramp at the centre of its segment.
- **Runs:** A39 and `x3_v20`, 3 shapes × 3 cells × 3 seeds = **27 runs**.
- **Limitation to state:** even with steps, VCON mixes the dense and compressed outputs. It does not remove weights permanently the way a true iterative method does (ablation 8 covers that comparison).

## Ablation 4 — Learning rate value (figB)

All 5 arms (std, KD, KD+hid, VCON, VCON+KD), with the lr multiplied by 0.5 and by 2. The warm-up starting point (1e-6) and the warm-up length are unchanged.

| lr | ViT | BERT | Qwen |
|---|---|---|---|
| ×0.5 | 5e-5 | 1e-5 | 2.5e-5 |
| ×1 (main) | 1e-4 | 2e-5 | 5e-5 |
| ×2 | 2e-4 | 4e-5 | 1e-4 |

- **Configuration:** `abl: lr0.5x | lr2x`.
- **Runs:** A42 (ViT, BERT) and `x3_v23` (Qwen), 2 values × 5 arms × 3 cells × 3 seeds = **90 runs**.
- **×1 row:** the 5 main arms.
- **Rationale:** KD and KD+hid use the lr chosen for std. The ablation allows each arm to be compared at its best lr (fairness criterion: a different lr is acceptable if the conclusion holds across all seeds).
- **In figB:** in the std/VCON subplot and in the KD+hid / KD+VCON subplot. Plain KD was measured but is not in the figure.

## Ablation 6 — Scheduling of learning rate (figC)

**What changes:** the scheduler of the main protocol (constant lr + EMA) is replaced by **OneCycle without EMA**. This also serves as the EMA control: there is no separate EMA ablation.

**Arms and runs:** all 5 arms, on the Wanda cells (`abl: onecycle`), **45 runs** in total.
- A27: BERT std and VCON (6 runs);
- A40: BERT KD, KD+hid, VCON+KD (9 runs);
- A44: ViT, all 5 arms (15 runs);
- `x3_v10`: Qwen std and VCON (6 runs);
- `x3_v21`: Qwen KD, KD+hid, VCON+KD (9 runs).

**OneCycle details** (`torch.optim.lr_scheduler.OneCycleLR`): cosine annealing, `final_div_factor` 1e4, and `cycle_momentum` enabled, so AdamW's β1 cycles between 0.85 and 0.95.

| | ViT (A44) | BERT (A27, A40) | Qwen (`x3_v10`, `x3_v21`) |
|---|---|---|---|
| Peak lr | 1e-4 | 2e-5 | 5e-5 |
| Initial lr | 1e-6 | 1e-6 | 1e-6 |
| `pct_start` | 1/60 (1 epoch) | 0.025 (0.3 epochs) | 0.05 (60 steps) |
| T | 22 500 | 38 520 | 1 200 |
| EMA | no | no | no |
| Q (VCON) | 12 epochs = 4 500 steps | 1.8 epochs = 5 778 steps | qt 0.15 × 1 200 = 180 steps |
| Validation | 2 000 training examples | 2 000 training examples | none: training uses the whole WikiText-2 train split (2 518 525 tokens) |
| Evaluations | every 200 steps | every 400 steps | at the end only |

Everything else (batch size, weight decay, mixup, clipping, KD, compression) is identical to the main protocol.

- **Reference rows:** the 5 main arms of the Wanda cell ("constant + EMA").
- **In figC:** in the std/VCON subplot and in the KD+hid / KD+VCON subplot. Plain KD was measured but is not in the figure.
- **Caveat for Qwen:** the value is the final one, not best-val. In addition, the Qwen OneCycle runs also train on the 131 072 tokens that serve as validation in the other runs.

## Ablation 8 — Comparison with iterative pruning (figC)

**New arm `gradual`:** gradual Wanda with a fixed mask (`gradual: linear`, `vcon/gradual.py`), on the Wanda cells. It is the direct control of VCON with the same final mask.

**Procedure:**
1. **Score computation:** the Wanda scores |W|·√(E[x²]) are computed once on the dense model, with the same formula and the same calibration as the framework. They fix the removal order within each row and the final mask, which is identical to that of one-shot Wanda and of VCON.
   - This is checked at the start of the run.
   - Exact ties at the boundary are resolved as in one-shot: in Qwen this concerns about 10 elements out of about 360M.
2. **Gradual pruning:** training starts from the dense model. At step t each row prunes the fraction s(t) = level · (1 − β_t) of its lowest-scoring weights, with β_t the same linear schedule and the same Q as VCON. From Q onwards s = level, i.e. the final mask.
3. **Removed weights:** they stay at zero (`weight_mask` + `reapply_masks`). The EMA copies are masked too; otherwise, at evaluation, weights that had just been removed would decay only slowly.
4. **Evaluations:** they record the density (`density` in `intervals.csv`). Selection considers only points at the final mask.

| | ViT | BERT | Qwen |
|---|---|---|---|
| Q | 4 500 steps | 5 778 steps | 180 steps |

- **Cost:** the same as std. Wanda's FLOPs are counted as dense.
- **Runs:** A43 (ViT, BERT) and `x3_v24` (Qwen), 3 cells × 3 seeds = **9 runs**.
- **Reference rows:** the main std and VCON runs of the Wanda cell.
- **Nature of the comparison:** this is not an adapted method from the literature, but the gradual counterpart of the same compression.

## Ablation 3 — Compression level (figD)

Wanda at different levels, std and VCON arms, everything else as in the main protocol (Q included). The grid is shared: 0.70, 0.80, 0.85, 0.90, 0.95.

| | ViT | BERT | Qwen |
|---|---|---|---|
| New levels (A41 / `x3_v22`) | 0.70, 0.80, 0.90, 0.95 | 0.70, 0.80, 0.85, 0.95 | 0.70, 0.80, 0.90, 0.95 |
| Table level (main runs) | 0.85 | 0.90 | 0.85 |

- **Configuration:** `abl: lvl0.70 | …`.
- **Runs:** A41 (ViT, BERT, 48 runs) and `x3_v22` (Qwen, 24 runs), i.e. 4 levels × 2 arms × 3 models × 3 seeds = **72 runs**.

## Ablations not run (decisions)

- **5 — gradual baseline** (gradual magnitude pruning à la Zhu & Gupta, decreasing rank): excluded. The comparison with iterative compression is covered by ablation 8.
- **Total budget** (T ×0.5/1/2/4): not run. Where the curve levels off is already visible from the equal-cost curves; on WikiText-2, longer training makes Qwen overfit the domain.
- **Iterative methods from the literature as baselines:** excluded. The baselines are std and KD; iterative methods are only cited.
- **Discarded:** random 0/1 gate (later run as the closure experiment E1, `docs/closure_experiments.md`), trainable θ, per-block granularity, low-data regime, KD weights, calibration.

## Run summary

| Ablation | Atoms | Runs |
|---|---|---|
| 1 Potential warmup effect of VCON | A37, `x3_v18` | 9 |
| 2 Sensitivity to Q | A38, `x3_v19` | 27 |
| 3 Compression level | A41, `x3_v22` | 72 |
| 4 Learning rate value | A42, `x3_v23` | 90 |
| 6 Scheduling of learning rate | A27, A40, A44, `x3_v10`, `x3_v21` | 45 |
| 7 Scheduling of β | A39, `x3_v20` | 27 |
| 8 Comparison with iterative pruning | A43, `x3_v24` | 9 |
| **Total** | | **279** |
