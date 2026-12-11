#!/usr/bin/env python
"""Closure experiment E3: results/runs/memory_raw.csv (written by scripts/memory_probes.py) -> results/derived/memory.csv with method and arm
names, plus the number of processes on the GPU right before every probe (results/runs/memory_gpu_before.txt; expected 0)."""
import os
import pandas as pd
from common import RUNS, DER
B = pd.read_csv(os.path.join(DER, "bestval_points.csv")).set_index("run_id")
M = pd.read_csv(os.path.join(RUNS, "memory_raw.csv"))
gpu = {}
p = os.path.join(RUNS, "memory_gpu_before.txt")
if os.path.exists(p):
    for line in open(p):
        cfg, tag, *_, n = line.strip().split("|"); gpu[(cfg, tag)] = int(n)
rows = []
for r in M.itertuples():
    rid = r.run_id.removeprefix("probe_")
    if str(r.phase).startswith("smoke"): continue  # smoke tests of the training loop, not measurements
    if rid in B.index:
        meth, arm = B.loc[rid, "method"], B.loc[rid, "arm"]
    else:  # closure arms: e1_* (stochastic_swap) and o1_* (output_mix)
        meth = {"vit": "SVD-LLM v2", "ber": "FLAP", "qwe": "FLAP"}[rid[3:6]]; arm = "stochastic_swap" if rid.startswith("e1_") else "output_mix"
    rows.append(dict(model=r.model, method_name=meth if arm not in ("stochastic_swap", "output_mix") else arm, compression=meth, arm=arm, phase=r.phase,
                     start_step=r.start_step, warm_steps=r.warm, measured_steps=r.measure, max_allocated_gb=r.max_allocated_gb,
                     max_reserved_gb=r.max_reserved_gb, s_per_step=r.s_per_step, beta_last=r.beta_last, source_config_id=rid,
                     gpu_procs_before=gpu.get((rid, r.phase), "")))
out = pd.DataFrame(rows).drop_duplicates(subset=["source_config_id", "phase"], keep="last")
out.to_csv(os.path.join(DER, "memory.csv"), index=False)
print(len(out), "rows; probes with other processes on the GPU:", int((pd.to_numeric(out.gpu_procs_before, errors="coerce") > 0).sum()))
