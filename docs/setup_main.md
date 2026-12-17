# Experimental setup — main comparison (no ablations)

This file describes the setup of the runs in the main results table: `analysis/main_table.py` → `results/tables/table_main_bestval.tex` and `results/derived/bestval_points.csv`.

- **Number of runs:** 360, i.e. 3 models × 8 compression methods × 5 arms × 3 seeds (0, 1, 2).
- **Where the values come from:** every value is taken from the configuration files of the 360 runs (`configs/main/`) and from the code that executes them: `scripts/train.py` + `vcon/engine.py` for ViT and BERT, `scripts/train_lm.py` for Qwen.
- **Ablations excluded:** no ablation run enters this table; their setup is in `docs/setup_ablations.md`.

## 1. Software and hardware

| | |
|---|---|
| GPU | 1× NVIDIA GH200 480GB (97.9 GB), shared: some timings are contended (see §9) |
| Environment | conda `vcon_tests`: Python 3.14, PyTorch 2.10.0+cu126, transformers 5.22.0 |
| Compression framework | `transformer-surgeon`, commit `c89cb14` (the same code for all runs; pinned in `pyproject.toml`) |
| Precision | weights and optimizer in fp32, forward in bf16 autocast (training and evaluation). The Qwen KD teacher is loaded in bf16 |

## 2. Models, tasks and data

| | ViT | BERT | Qwen |
|---|---|---|---|
| Checkpoint | `WinKawaks/vit-small-patch16-224` (ViT-S/16, IN-21k → IN-1k) | `google-bert/bert-base-uncased` | `Qwen/Qwen2.5-0.5B` (base) |
| Task | CIFAR-100, 100-class classification | QNLI (GLUE), binary classification | language modeling on WikiText-2 |
| Head | new, 100 classes (`ignore_mismatched_sizes`) | new, 2 classes | original LM head |
| Train | 50 000 images, the last 2 000 held out for validation → **48 000** | 104 743 pairs, the last 2 000 held out for validation → **102 743** | WikiText-2 train (`EleutherAI/wikitext_document_level`, `wikitext-2-raw-v1`, non-empty pages joined by `\n\n`): 2 518 525 tokens. The last 64×2048 = 131 072 are held out for validation → **2 387 453** |
| Validation | 2 000 training examples (`val_holdout: 2000`) | 2 000 training examples | 64 sequences of 2048 tokens from the tail of the train split |
| Test | CIFAR-100 test (10 000) | GLUE QNLI validation (5 463): the GLUE test set has no labels | WikiText-2 test, 299 085 tokens, non-overlapping 2048-token windows (SVD-LLM/Wanda protocol) |
| Metric | top-1 accuracy (%) | accuracy (%) | perplexity (exp of the mean per-token NLL) |
| Input | 32×32 → random crop with padding 4 + horizontal flip (on GPU, training only) → bilinear resize to 224×224 → normalization (x−0.5)/0.5 | tokenized question/sentence pair, max 128 tokens, padded to 128 | random 2048-token windows |

The validation set is never used for training, not even for the dense starting model of ViT and BERT. The test set is never used for any choice: it is only read at the point selected by validation (§8).

## 3. Starting (dense) model and teacher

- **ViT and BERT:** the dense model is fine-tuned for each seed on the train split without the 2 000 validation examples. Checkpoint: `$VCON_CKPT/<model>_<dataset>_s<seed>_e<base_epochs>_h2000.pt` (configs in `configs/dense/`; trained automatically before the first compressed run of a seed).
  - Recipe: AdamW, OneCycle (§5.2) without EMA, with the same batch size, weight decay and mixup as the compressed run.
  - ViT: 10 epochs, peak lr 1e-4.
  - BERT: 3 epochs, peak lr 2e-5.
  - Every compressed run starts from this checkpoint, which is also the **KD teacher**.
- **Qwen:** runs start from the pretrained `Qwen2.5-0.5B` checkpoint, with no dense fine-tuning. The KD teacher is the same pretrained dense model, in bf16 and used in forward only.

## 4. Compression

**Compressed layers:** only the linear layers of the backbone. Embeddings, patch embedding, classifier and LM head are never compressed.

- ViT: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `mlp.fc1`, `mlp.fc2` (12 blocks).
- BERT: `attention.self` (query, key, value), `attention.output.dense`, `intermediate.dense`, `output.dense` (12 blocks).
- Qwen: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` (24 blocks).

**Application:** compression is applied once at the start of fine-tuning ("soft", with masks or factorization) and then stays fixed. The masks are re-applied after every optimizer step (`manager.reapply_masks()`), so this is equivalent to hard pruning with a fixed mask.

### 4.1 Methods and levels

| Group | Method (name in the paper) | `technique` | ViT | BERT | Qwen | Meaning of the level |
|---|---|---|---|---|---|---|
| uncalibrated | LRD | `lrdp` (ViT/BERT), `lrd` (Qwen), `lrd_method: svd` | 0.85 | 0.90 | 0.70 | fraction of parameters removed per matrix; truncated SVD |
| | unstructured pruning | `magnitude` | 0.85 | 0.90 | 0.85 | per-row (per-neuron) sparsity, score = \|W\| |
| | structured pruning | `structmag` | 0.80 | 0.90 | 0.70 | same structure as FLAP, score = weight norm (no calibration) |
| | binary | `binary`, `quant_method: vanilla` | 1 bit | 1 bit | 1 bit | binary weights |
| calibrated | FLAP | `flap` | 0.80 | 0.90 | 0.70 | fraction of the weights of the "consumer" layers removed |
| | Wanda | `wanda` | 0.85 | 0.90 | 0.85 | per-row sparsity, score \|W\|·‖x‖ (square root of the mean of x² over calibration) |
| | SVD-LLM v2 | `lrdp`/`lrd`, `lrd_method: svd-llm-v2` (default in `scripts/train_lm.py`) | 0.85 | 0.90 | 0.70 | as LRD, with calibrated truncation |
| | GPTQ-w1 | `binary`, `quant_method: gptq` | 1 bit | 1 bit | 1 bit | binary weights with GPTQ initialization |

Details per family:

- **LRD / SVD-LLM v2:** rank computed from the shape of every matrix, r = ⌊(1−level)·out·in / (out+in)⌋, i.e. the same fraction of parameters is removed from every matrix.
  - ViT 0.85: r = 28 for q/k/v/o (384×384), 46 for fc1/fc2.
  - BERT 0.90: r = 38 for q/k/v/attention output, 61 for intermediate.
  - Qwen 0.70: q/o 134, k/v 33, gate/up/down 226.
  - SVD-LLM v2 uses only the calibrated truncation (Algorithm 2 of the paper), not the per-matrix rank allocation (Algorithm 1): ranks are uniform as above.
  - BERT: the criterion `output.dense` matches both `attention.output.dense` (768×768) and the MLP `output.dense` (768×3072); the rank is computed for each matched matrix (r = 38 and 61). An earlier version of the code used the shape of the first match for both; the runs of the paper are the corrected ones (configs `a50_*`).
- **Unstructured pruning (Wanda, magnitude):** per-neuron sparsity, i.e. the same fraction of zeroed weights in every row of the matrix.
- **FLAP / structured:** pruning of the input channels of the consumer layers.
  - Consumers: ViT `mlp.fc2` and `o_proj`; BERT `output.dense` (attention and MLP); Qwen `down_proj` and `o_proj`.
  - Attention heads are pruned in groups of 64 channels (head_dim = 64 in all three models).
  - Global threshold across layers, separate for heads and MLP: `flap_pools: true` for ViT and BERT, always for Qwen.
  - FLAP: score = channel fluctuation from the calibration statistics, with bias compensation (removed channels are replaced by their mean value through a bias; `bias_compensation` defaults to true).
  - structured (`method: magnitude`): score = weight norm, with no calibration data and no bias compensation.
  - Soft cut only: the pruned channels of the producer layers are implicitly dead.
- **Binary / GPTQ-w1:** 1-bit weights with a trainable per-channel scale, trained with QAT (straight-through estimator). Vanilla = uncalibrated initialization; GPTQ = calibrated initialization.
- **Calibration:** applies only to the calibrated methods (FLAP, Wanda, SVD-LLM v2, GPTQ-w1).
  - ViT/BERT: the first 256 training examples (after removing the validation set), without augmentation, in batches of 32.
  - Qwen: 256 random 2048-token windows from the WikiText-2 train split (seed 0).

## 5. Fine-tuning

### 5.1 Hyperparameters shared by all arms (main protocol)

| | ViT | BERT | Qwen |
|---|---|---|---|
| Optimizer | AdamW (β = 0.9, 0.999; eps 1e-8) | AdamW (same) | AdamW (same) |
| lr | 1e-4 | 2e-5 | 5e-5 |
| Weight decay | 0.05 | 0.01 | 0.0 |
| Batch | 128 | 32 | 4 sequences × 2 accumulation steps = 8 × 2048 tokens = 16 384 tokens/step |
| Duration | 60 epochs, 375 steps/epoch → **T = 22 500 steps** | 12 epochs, 3 210 steps/epoch → **T = 38 520 steps** | **T = 1 200 steps** (19.7M tokens, about 8 passes over the train split) |
| Scheduler | linear from 1e-6 to the lr over W = 375 steps (1 epoch), then constant | linear from 1e-6 over W = 963 steps (0.3 epochs), then constant | linear over W = 15 steps (5% of 300), then constant |
| Weight EMA | decay 0.9975 | 0.999 | 0.97 |
| Gradient clipping | no | no | norm 1.0 |
| Mixup | α = 0.2 (Beta(0.2, 0.2) per batch) | no | — |
| Evaluation | every 200 steps and at the last step | every 400 steps and at the last step | every 50 steps and at the last step |
| Seeds | 0, 1, 2 | 0, 1, 2 | 0, 1, 2 |

- **EMA:** the effective decay at step t is min(d, (1+t)/(10+t)). Evaluations during training and the final value use the EMA weights.
- **Seed:** sets the initialization of the new head (ViT/BERT), the dense starting model (ViT/BERT), the batch order and augmentation (ViT/BERT), and the training windows (Qwen).

### 5.2 OneCycle scheduler (only for the dense starting model of ViT/BERT)

- PyTorch `OneCycleLR` with `pct_start` = min(1 epoch / epochs, 0.3) and initial lr 1e-6, with the PyTorch defaults: cosine annealing, `final_div_factor` 1e4, and `cycle_momentum` enabled, which with AdamW cycles β1 between 0.85 and 0.95.
- No compressed run in the main table uses OneCycle.

## 6. Arms

All 5 arms of a cell start from the same dense model, apply the same compression, and share T, lr, scheduler, EMA and batch size.

| Arm | Loss | Notes |
|---|---|---|
| **std** | CE (ViT: CE with mixup) / next-token CE (Qwen) | fine-tuning of the compressed model |
| **KD** | pure KL: τ² · KL(p_teacher ‖ p_student), τ = 1, α = 1 (no CE) | Qwen: per-token KL over the predicted positions |
| **KD+hid** (KD+act in the paper) | KD + 1.0 × normalized MSE of the hidden states | per-block MSE ‖h_s − h_t‖² / ‖h_t‖², averaged over the block outputs (1:1 block correspondence) |
| **VCON** | as std | VCON blending (§7) |
| **VCON+KD** | as KD (pure KL) | VCON + KD |

- **KD with mixup (ViT):** the teacher sees the same mixed input. With α = 1 the labels do not enter the loss.
- **KD cost:** the teacher forward pass is included in the training time and in the FLOPs.

## 7. VCON

**Per-layer blending:** every compressed linear layer of the backbone is replaced by a `VCONBlock` with two copies of the layer:
- `block_a`: the original dense layer, **frozen** (`theta_frozen: true`);
- `block_b`: the compressed copy, which is trained.

The output is β·block_a(x) + (1−β)·block_b(x). At β = 0 only `block_b` is computed.

**β schedule:** linear, β_t = 1 − t/Q for t < Q, then 0.

| Q | ViT | BERT | Qwen |
|---|---|---|---|
| Configuration | `q_epochs: 12` | `q_epochs: 1.8` | `q_steps: 180` |
| Steps | 4 500 | 5 778 | 180 |
| Fraction of T | 20% | 15% | 15% |

The `qt: 0.2` field in the configs has no effect with a constant lr (Q is set in absolute epochs or steps).

- **End of blending:** at the end of training β = 0 and the final model is `block_b` alone, i.e. the compressed model with the same structure as the other arms.
- **Calibration:** done on the original model before the layers are wrapped (`run_calibration` → `init_vcon` → `apply` per scheme).

## 8. Evaluation and selection (best-val)

**Value per run:** the test value at the evaluation point with the best validation value, computed in `analysis/equal_cost.py` → `results/derived/equal_cost_curves.csv`, then `analysis/main_table.py`.

- **Validation criterion:**
  - ViT/BERT: maximum accuracy on the 2 000 validation examples;
  - Qwen: minimum validation loss (mean per-token CE over the 64 validation sequences).
- **Weights evaluated:** the EMA weights.
- **Ties:** the first point wins.
- **VCON:** only points with β = 0 (compressed model) are candidates. Points during blending are excluded.
- **Qwen:** std and VCON reach their best validation loss between step 250 and 750 and then overfit; KD, KD+act and VCON+KD at the last step (1 200), in all 72 runs.
- **ViT and BERT:** the best-val point almost always comes before the last step (it is the final step in 7.5% of the ViT runs and 3.3% of the BERT runs).

**Value per cell:** mean and sample standard deviation (n−1) over the 3 seeds.

**Secondary metrics recorded but not used in the table:**
- the metric before fine-tuning (right after compression);
- for Qwen, perplexity on C4 validation;
- for ViT/BERT, evaluations with the current (non-EMA) weights.

## 9. Cost (equal-cost curves)

- **Training FLOPs:**
  - ViT/BERT: analytic count of matmul and attention (`vcon/cost.py`). Norms, softmax and activations are excluded. The effective dimensions after structured compression are used. With θ frozen, the backward pass of `block_a` counts only the gradient with respect to its input, and at β = 0 `block_a` is not computed.
  - Qwen: PyTorch `FlopCounterMode` on one micro-batch, for β = 0 and β > 0.
  - KD adds the teacher forward pass.
- **Training time:** measured per interval between two evaluations, with evaluation time excluded.
- **Shared GPU:** runs with anomalous timings should be compared with the timings of similar runs.

## 10. Where the runs are

| Cell | ViT | BERT | Qwen |
|---|---|---|---|
| SVD-LLM v2 | `a23`, `a28`, `a29`, `a30` | `a50` | `x3` (KD, KD+act, VCON+KD), `p3x` (std, VCON) |
| Wanda | `a23`, `a28`, `a29`, `a30` | `a23`, `a25`, `a29`, `a30` | `x3` |
| FLAP, structured | `a32` | `a36` | `x3` |
| LRD | `a31` | `a50` | `x3` |
| unstructured, GPTQ-w1 | `a31` | `a31` | `x3` |
| binary | `a31` | `a31` | `x3` (KD, KD+act, VCON+KD), `p3x` (std, VCON) |

The prefix of the run id is its atom (`atom` key). `p3x` runs follow the same protocol as `x3`.

- **Configs:** `configs/main/<model>/<run_id>.yaml` (the atom is in the `atom` key); `configs/index.csv` lists every run with its group.
- **Logs and curves:** `results/runs/<run_id>/` (`intervals.csv`, `curve.json`) and `results/runs/qwen/<run_id>.csv`.
- **Exact list of the 360 runs:** the `run_id` column of `results/derived/bestval_points.csv` (group `main` in `configs/index.csv`).
