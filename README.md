# VCON: Vanishing Contributions

Code, configurations and raw logs to reproduce the experiments of the paper
*Vanishing Contributions: A Unified Framework for Fine-Tuning Compressed Models*.

## The method in short

A compressed network is usually fine-tuned right after compression, starting from a model that can be at chance level.
VCON instead fine-tunes each compressed layer **next to its original version**, and fades the original out.

For every compressed linear layer, with original weight $W$ (frozen) and compressed weight $\hat W(\phi)$ (trainable),
the output during fine-tuning is

$$
y = (1-\alpha_t)\, W x + \alpha_t\, \hat W(\phi)\, x ,
\qquad
\alpha_t = \min\left(\frac{t}{Q},\ 1\right),
$$

where $t$ is the training step and $Q$ is the length of the transition. At $t=0$ the network is the original one; from
$t=Q$ on only the compressed layers are executed, so **the final model is exactly the compressed model**, with no cost at
inference. VCON works with any compression operator (pruning, low-rank decomposition, quantization, calibrated or not).

During the transition, the gradient of each compressed layer is computed inside the blended, almost dense network:

$$
\nabla_{\hat W} \mathcal L = \alpha_t \sum g\, x^\top ,
$$

where $x$ is the input of the layer and $g$ the gradient of the loss with respect to its output, both taken in the blended
network. The paper shows that this is where the gain of VCON comes from: it acts as an implicit calibration of the compressed
layers on the statistics of the original model.

> **Notation in the code.** The code and the configs use $\beta_t = 1-\alpha_t$, the weight of the **original** layer:
> the output is `β·block_a(x) + (1−β)·block_b(x)` (`block_a` original, `block_b` compressed), with β going linearly from 1 to 0.
> The KD variant with activation matching, called **KD+act** in the paper, is called `kd_hidden` / "KD+hid" in the code.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate   # Python >= 3.10 (paper runs: 3.14)
pip install -e .                                    # pinned versions; transformer-surgeon at commit c89cb14
python scripts/prepare_data.py                      # CIFAR-100, QNLI, WikiText-2 -> ./data (about 1.2 GB)
```

Optional environment variables: `VCON_DATA` (datasets, default `./data`), `VCON_CKPT` (dense starting models, default
`./checkpoints`), `VCON_RUNS` (outputs of new runs, default `./runs`), and `HF_HOME` for the Hugging Face cache.

## Run an example

Every run of the paper has its own YAML config in `configs/`. For example:

```bash
# ViT-S/16 on CIFAR-100, magnitude pruning at 85%, VCON
python scripts/train.py --config configs/main/vit_s16/a31_vit_mag85_vcon_s0.yaml

# the same compression with standard fine-tuning (same hyperparameters)
python scripts/train.py --config configs/main/vit_s16/a31_vit_mag85_std_s0.yaml

# Qwen2.5-0.5B on WikiText-2, FLAP at 70%, VCON
python scripts/train_lm.py --config configs/main/qwen2.5-0.5b/x3_v17_flap70_vcon_s0.yaml
```

The main keys of a config are `model`, `dataset`, `technique` (compression method), `ratio` (compression level), `method`
(`oneshot` = fine-tuning without VCON, `vcon`), `kd` (distillation, if present), `q_epochs` (length $Q$ of the transition) and
`seed` (Qwen2.5-0.5B: `steps` = 1 200 and `q_steps` = 180). If the dense starting model of ViT-S/16 or BERT is not in `$VCON_CKPT` yet, the script first fine-tunes it
(10 epochs for ViT, 3 for BERT).

To run a whole group of configs, one after the other:

```bash
python scripts/run_queue.py configs/index.csv --group main      # all the runs of the main table
python scripts/run_queue.py configs/ablations/2_q_sensitivity   # one ablation
python scripts/run_queue.py configs/index.csv --group memory    # short runs for the peak GPU memory
```

The analysis of the mechanism (Sec. V of the paper) has its own runner and sequence of steps: see [`mechanism/README.md`](mechanism/README.md).

## Reproduce tables and figures (no GPU)

The raw logs of every run are in `results/runs/` (mechanism analysis: `mechanism/runs/`). To rebuild all the tables and figures from them:

```bash
cd analysis && ./make_all.sh
```

| Paper | Script | Output |
|---|---|---|
| Table `tab:results` (main results) | `main_table.py` | `results/tables/table_main_bestval.tex` |
| Tables `tab:ablation-A` … `D` | `paper_tables.py` | `results/tables/ablation_{A,B,C,D}.tex` |
| Ablation figures | `ablation_figures.py` | `results/figures/ablation_fig{A,B,C,D}.pdf` |
| Training curves vs FLOPs | `equal_cost.py`, `training_curves.py` | `results/derived/training_curves*.csv`, `results/figures/` |
| Table `tab:memory-size` | `memory_table.py` | `results/tables/memory.tex` |
| Table `tab:mechanism-all` | `mechanism_table.py` | `results/tables/mechanism.tex` |
| Training-time overhead (text of Sec. IV) | `training_time.py` | `results/derived/training_overhead.csv` |
| Models right after compression (text of Sec. IV) | `e2_pre_finetuning.py`, `closure_tables.py` | `results/derived/compression_baselines.csv` |

The values of every table produced here are identical to those of the paper. To analyze your own runs instead:
`VCON_RESULTS_RUNS=$VCON_RUNS ./make_all.sh`.

## Repository layout

| Path | Content |
|---|---|
| `vcon/` | library: model and compression set-up, training loop for all the strategies, FLOPs model, datasets |
| `scripts/` | `train.py` (ViT-S/16, BERT-base), `train_lm.py` (Qwen2.5-0.5B), `run_queue.py`, `prepare_data.py`, `model_sizes.py` |
| `configs/` | the config of every run: `dense/`, `main/` (main table), `ablations/`, `closure/` (stochastic swapping, logits only), `memory/` (peak GPU memory); `index.csv` lists them |
| `results/runs/` | raw logs of every run (evaluation intervals, curves, summaries) |
| `analysis/` | scripts that rebuild `results/derived`, `results/tables`, `results/figures` |
| `mechanism/` | code, configs, logs and statistics of the mechanism analysis (Sec. V) |
| `tests/` | self-tests and `check_reproduction.py` (reruns part of a logged run and compares it with the log) |
| `docs/` | full experimental setup: [main experiments](docs/setup_main.md), [ablations](docs/setup_ablations.md), [blending rules](docs/closure_experiments.md) |

## Reproducibility

- All the runs used one NVIDIA GH200, with bf16 autocast and fp32 weights and optimizer states, including the frozen original layers of
  VCON. The KD teacher is in fp32 for ViT-S/16 and BERT and in bf16 for Qwen2.5-0.5B. The peak-memory runs (`configs/memory/`) store
  both in bf16.
- ViT-S/16 and BERT runs are reproduced bit for bit on the same GPU and software. Qwen2.5-0.5B runs do not force deterministic
  GPU kernels, so a rerun can differ slightly. `tests/check_reproduction.py` uses exact equality for ViT/BERT and a tolerance
  for Qwen:

  ```bash
  python tests/check_reproduction.py configs/main/vit_s16/a23_vit_lrdp85_const_vcon_s0.yaml --steps 1000
  ```

- Every reported value is the test metric at the evaluation step with the best validation metric (for VCON, only steps with
  $t \ge Q$); the test set is never used for any choice.

## Citation

```bibtex
@article{nikiforos2026vcon,
  title  = {Vanishing Contributions: A Unified Framework for Fine-Tuning Compressed Models},
  author = {Nikiforos, Lorenzo and Prono, Luciano and Antoniadis, Charalampos and Pareschi, Fabio and Rovatti, Riccardo and Setti, Gianluca},
  year   = {2026},
  note   = {Under review}
}
```

## License

MIT, see [`LICENSE`](LICENSE). The compression library [transformer-surgeon](https://github.com/CESOIA/transformer-surgeon)
is distributed under its own license.
