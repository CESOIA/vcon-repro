#!/usr/bin/env python
"""Training-time overhead of every strategy over standard fine-tuning, for the runs of the main table (results/derived/bestval_points.csv).

Time per step: for every (model, method, arm), mean over the evaluation intervals of all seeds of (interval time / interval steps),
separately for intervals entirely in the transition (beta > 0) and entirely after it (beta = 0). Intervals that mix the two and the first
interval of every run are excluded, and so are intervals slower than 1.5 x the median of their group (other processes on the shared GPU).
Training time of a run: T x t0 for the arms without VCON, Q x t_pos + (T - Q) x t0 for VCON and VCON+KD (T, Q: main protocol).
Overhead = training time / training time of std - 1.
Output: results/derived/training_overhead.csv; prints the range of every arm per model."""
import csv, os, statistics as st
from collections import defaultdict
import pandas as pd
from common import DER, intervals_path

TQ = {"vit_s16": (22500, 4500), "bert_base": (38520, 5778), "qwen2.5-0.5b": (1200, 180)}
ARMS = {"std": "std", "KD (pure)": "KD", "KD+hid": "KD+act", "VCON": "VCON", "VCON+KD (pure)": "VCON+KD"}


def per_step(rid, m):
    pos, zero, prev = [], [], 0.0
    for r in csv.DictReader(open(intervals_path(rid, m))):
        t = float(r["train_time_s"]); dt, prev = t - prev, t
        n, npos = int(r["interval_steps"]), int(r["interval_steps_beta_pos"])
        if n and npos == n: pos.append(dt / n)
        elif n and npos == 0: zero.append(dt / n)
    return pos[1:], zero[1:]  # first interval of each regime: start-up and compilation


def robust_mean(x):
    if not x: return None
    m = st.median(x); return st.mean([y for y in x if y <= 1.5 * m])


P = pd.read_csv(os.path.join(DER, "bestval_points.csv"))
T = {}
for (m, me, arm), g in P.groupby(["model", "method", "arm"]):
    if arm not in ARMS: continue
    pos, zero = [], []
    for rid in g.run_id:
        p, z = per_step(rid, m); pos += p; zero += z
    tp, t0 = robust_mean(pos), robust_mean(zero)
    TT, Q = TQ[m]
    T[(m, me, ARMS[arm])] = (Q * tp + (TT - Q) * t0) if ARMS[arm].startswith("VCON") else TT * t0, tp, t0
rows = []
for (m, me, a), (tot, tp, t0) in sorted(T.items()):
    ref = T[(m, me, "std")][0]
    rows.append(dict(model=m, method=me, arm=a, s_per_step_transition=tp, s_per_step_after=t0, train_time_s=tot, overhead_pct=100 * (tot / ref - 1)))
pd.DataFrame(rows).to_csv(os.path.join(DER, "training_overhead.csv"), index=False)
R = defaultdict(list)
for r in rows:
    if r["arm"] != "std": R[(r["model"], r["arm"])].append(r["overhead_pct"])
for (m, a), v in sorted(R.items()):
    print(f"{m:14s} {a:8s} overhead {min(v):5.1f}% .. {max(v):5.1f}%")
