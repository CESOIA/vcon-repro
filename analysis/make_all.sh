#!/bin/bash
# Regenerate every derived CSV, table and figure from configs/ and results/runs/ (no GPU needed). Run from the repository root.
set -e
cd "$(dirname "$0")"
python collect.py                  # results/derived/all_results.csv
python equal_cost.py               # equal_cost_curves.csv, time_per_step.csv, equal_cost_table.csv
python main_table.py               # tab:results -> results/tables/table_main_bestval.tex, bestval_points.csv
python ablation_bestval.py         # ablation_<n>_bestval.csv (inputs of the ablation figures)
python e1_stochastic_swap.py       # stochastic swapping: e1_stochastic_swap_*.csv
python o1_output_mix.py            # logits only: o1_output_mix_*.csv
python paper_tables.py             # tab:ablation-A ... D -> results/tables/ablation_{A,B,C,D}.tex, ablation_groups.csv
python ablation_figures.py         # results/figures/ablation_fig{A,B,C,D}.{pdf,png}
python training_curves.py          # training_curves*.csv, figures/training_curves_*.png, pgfplots_curves/
python e2_pre_finetuning.py        # compression_baselines.csv (models right after compression)
python closure_tables.py           # results/tables/table_dense_compressed.tex
python memory_table.py             # tab:memory-size -> results/tables/memory.tex
python training_time.py            # training-time overhead of every strategy -> results/derived/training_overhead.csv
python mechanism_table.py          # tab:mechanism-all -> results/tables/mechanism.tex
