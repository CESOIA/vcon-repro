#!/bin/bash
# Regenerate every derived CSV, table and figure from configs/ and results/runs/ (no GPU needed). Run from the repository root.
set -e
cd "$(dirname "$0")"
python collect.py                  # results/derived/all_results.csv
python equal_cost.py               # equal_cost_curves.csv, time_per_step.csv, equal_cost_table.csv
python main_table.py               # results/tables/table_main_bestval.tex, bestval_points.csv
python ablation_bestval.py         # ablation_<n>_bestval.csv
python e1_stochastic_swap.py       # E1: e1_stochastic_swap_*.csv
python o1_output_mix.py            # O1: o1_output_mix_*.csv
python ablation_table.py           # results/tables/ablation_table.tex (with the blending-rule rows of E1)
python ablation_figures.py         # results/figures/ablation_fig{A,B,C,D}.{pdf,png}
python training_curves.py          # training_curves*.csv, figures/training_curves_*.png, pgfplots_curves/
python e2_pre_finetuning.py        # E2: compression_baselines.csv
python e3_memory.py                # E3: memory.csv
python closure_tables.py           # results/tables/table_dense_compressed.tex, table_memory_sizes.tex
