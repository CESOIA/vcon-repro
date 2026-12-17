# Mechanism analysis (Sec. V of the paper)

Code, configurations and logs of the experiments of Sec. V, *Why does VCON help?*, and of Table `tab:mechanism-all`. All runs use
ViT-S/16 on CIFAR-100 with uncalibrated LRD at 85% (truncated SVD), the protocol of the main experiments with a shorter schedule
(values read up to step 11 232) and the same $Q$ = 4 500 steps.

The table is rebuilt from the logs, without GPU, by `analysis/mechanism_table.py` (output `results/tables/mechanism.tex`).

## Contents

| Path | Content |
|---|---|
| `code/` | research code of the analysis (comments partly in Italian). `lw_run.py` trains one run from a config; `lw_engine.py` is the training loop of `vcon/engine.py` with the additions below; `lw_mkstate.py` builds hybrid states; `lw_calibov.py` saves the calibrated bases and measures subspace overlap; `lw_actstat.py` measures coverage; `lw_profile.py` logs per-layer errors. `lib/`, `closure_swap.py` and `closure_omix.py` only re-export the `vcon` package. |
| `configs/` | one YAML per run (same keys as `configs/main`, plus the keys below) |
| `runs/<run>/intervals.csv` | evaluation log of every run of the table |
| `results/` | `calibov.csv` (overlap, seed 0) and `actstat.csv` (coverage, seed 0) |

Keys added to the configs of the main experiments:

- `save_steps`: steps at which the weights (and the EMA) are saved, for the hybrids and the statistics;
- `init_from`: list of `[run, step, group]`; the run starts from the saved state of another run, for the given group of parameters
  (`all`, `factors` = compressed layers, `shared` = uncompressed layers), with the EMA weights when saved; the optimizer state is reset;
- `xg_split: {x: blend|broken, g: blend|broken}`: inputs $x$ and output gradients $g$ used to update the compressed layers
  (`blend` = those of the blended network, `broken` = those that the same batch produces in the fully compressed model, $\alpha_t = 1$);
- `train_n`: size of the training subset (first examples after the validation hold-out), for the data-size experiments.

## Rows of the table and runs (seeds 0, 1, 2)

| Row | Runs |
|---|---|
| standard model / VCON's model, accuracy at the end | `lw21_naiveChk_s0`, `lw40_naiveChk_s1r`, `lw40_naiveChk_s2` / `lw_p2_lrdn_vcon_s0`, `lw40_vcon_s1r`, `lw40_vcon_s2r` |
| accuracy at $t=Q$ (step 4 600) | `lw_p2v2_lrdn_std_s0`, `lw40_naiveChk_s1r`, `lw40_naiveChk_s2` / `lw_p2_lrdn_vcon_s0`, `lw40_vcon_s1r`, `lw40_vcon_s2r` |
| compressed layers of VCON + uncompressed layers of std | `lw3_tr_vfac_sshared_s0`, `lw42_tr_vfac_sshared_s1`, `lw42_tr_vfac_sshared_s2` |
| compressed layers of std + uncompressed layers of VCON | `lw3_tr_sfac_vshared_s0`, `lw42_tr_sfac_vshared_s1`, `lw42_tr_sfac_vshared_s2` |
| subspaces of VCON + map of the truncated SVD | `lw19_tr_spanV_mapI_s0`, `lw42_tr_spanV_mapI_s1`, `lw42_tr_spanV_mapI_s2` |
| subspaces of the truncated SVD + map of VCON | `lw19_tr_spanI_mapV_s0`, `lw42_tr_spanI_mapV_s1`, `lw42_tr_spanI_mapV_s2` |
| $x$, $g$ of the blended network / of the compressed model | `lw24_xg_bb_s0`, `lw27_xg_bb_s1`, `lw40_xg_bb_s2` / `lw24_xg_BB_s0`, `lw27_xg_BB_s1`, `lw40_xg_BB_s2` |
| gain of VCON with 23% / 10% of the data | `lw2_d25_{std,vcon}_s{0,1}`, `lw43_d25_{std,vcon}_s2` / `lw2_d11_{std,vcon}_s0`, `lw43_d11_{std,vcon}_s{1,2}` |
| overlap, coverage | `lw_p2v2_lrdn_std_s0`, `lw_p2_lrdn_vcon_s0` |

## Order of the steps (seed 0)

Run from `mechanism/code/`, after the installation of the main README (dense starting models in `$VCON_CKPT`, data in `$VCON_DATA`).
Outputs and saved states go to `$VCON_RUNS/mechanism/`.

```bash
# 1. reference runs that save their states (steps 2 200, 4 600, 6 400, 22 500)
python lw_run.py --config ../configs/lw_p2v2_lrdn_std_s0.yaml
python lw_run.py --config ../configs/lw_p2_lrdn_vcon_s0.yaml
# 2. calibrated bases (SVD-LLM v2) and hybrid states: truncated SVD restarted from scratch (naiveChk), subspace / map hybrids
CALIB_PHASE=save python lw_calibov.py           # -> mechanism/results/calib_bases.pt
MK_SET=4 python lw_mkstate.py                   # -> lw18_mk_naiveChk (and the calibrated variants, not used in the paper)
MK_SET=2 python lw_mkstate.py                   # -> lw18_mk_spanV_mapI, lw18_mk_spanI_mapV
# 3. runs of the table
for c in lw21_naiveChk_s0 lw3_tr_vfac_sshared_s0 lw3_tr_sfac_vshared_s0 lw19_tr_spanV_mapI_s0 lw19_tr_spanI_mapV_s0 \
         lw24_xg_bb_s0 lw24_xg_BB_s0 lw2_d25_std_s0 lw2_d25_vcon_s0 lw2_d11_std_s0 lw2_d11_vcon_s0; do
  python lw_run.py --config ../configs/$c.yaml
done
# 4. statistics
python lw_calibov.py lw_p2v2_lrdn_std_s0 22500 lw_p2_lrdn_vcon_s0 22500        # overlap -> results/calibov.csv
python lw_actstat.py lw_p2v2_lrdn_std_s0:4600:c lw_p2_lrdn_vcon_s0:2200:b       # coverage -> results/actstat.csv
```

Seeds 1 and 2 follow the same steps with `MK_SEED=<seed>` for `lw_calibov.py` and `MK_SET=4 lw_mkstate.py`; the subspace / map hybrids
take their sources from the runs of the same seed:
`MK_VSRC=lw40_vcon_s1r MK_SSRC=lw40_naiveChk_s1r MK_OUTSUF=_s1 MK_SET=2 python lw_mkstate.py` (seed 2: `lw40_vcon_s2r`, `lw40_naiveChk_s2`, `_s2`).

The analysis code was run in the original layout of the project; in this repository it has been checked on import, not re-run.
