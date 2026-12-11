#!/usr/bin/env python
"""Training curves of the main arms (std, KD, KD+act, VCON, KD+VCON; KD always pure KL) for every (model, method), from
results/derived/equal_cost_curves.csv. VCON: points with beta = 0 only; FLOPs of the KD arms include the teacher.
Outputs: results/derived/training_curves.csv (mean / std over seeds per step), training_curves_per_seed.csv,
results/figures/pgfplots_curves/<model>__<method>.dat (one row per evaluation step; columns <arm>_pflops, _time, _mean, _std, _lo, _hi)
and results/figures/training_curves_{flops,time}.png (3 x 4 grid: models x pairs uncalibrated/calibrated)."""
import os, re, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import DER, FIG
C = pd.read_csv(os.path.join(DER, "equal_cost_curves.csv"))
slug = lambda s: re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")
TIPO = {"std": "standard", "VCON": "VCON", "KD (pure)": "KD", "KD+hid": "KD+act", "VCON+KD (pure)": "VCON+KD"}
A = pd.read_csv(os.path.join(DER, "all_results.csv"))[["run_id", "level"]]
D = C[C.arm.isin(list(TIPO))].merge(A, on="run_id", how="left")
assert D.level.notna().all()
D["arm"] = D.arm.map(TIPO)
D["metric"] = D.model.map(lambda m: "test_perplexity_wikitext2" if m.startswith("qwen") else "test_accuracy_pct")
D = D.rename(columns={"method": "compression", "level": "compression_level", "tmod": "time_s", "test": "test_value"})
K = ["model", "compression", "compression_level", "arm", "metric"]
D[K + ["seed", "step", "flops", "time_s", "test_value"]].sort_values(K + ["seed", "step"]).round(4).to_csv(os.path.join(DER, "training_curves_per_seed.csv"), index=False)
M = D.groupby(K + ["step"]).agg(n_seeds=("seed", "nunique"), flops=("flops", "mean"), time_s=("time_s", "mean"),
                                 test_mean=("test_value", "mean"), test_std=("test_value", "std")).reset_index()
M.round(4).to_csv(os.path.join(DER, "training_curves.csv"), index=False)
# pgfplots: one .dat file per (model, compression), union of the evaluation steps of all arms, "nan" where an arm has no point
PG = os.path.join(FIG, "pgfplots_curves"); os.makedirs(PG, exist_ok=True)
AK = {"standard": "std", "VCON": "vcon", "KD": "kd", "KD+act": "kdact", "VCON+KD": "vconkd"}
for (m, me), g in M.groupby(["model", "compression"]):
    W = pd.DataFrame({"step": sorted(g.step.unique())})
    for ar, k in AK.items():
        h = g[g.arm == ar].set_index("step")
        W[f"{k}_pflops"] = W.step.map(h.flops / 1e15); W[f"{k}_time"] = W.step.map(h.time_s)
        W[f"{k}_mean"] = W.step.map(h.test_mean); W[f"{k}_std"] = W.step.map(h.test_std)
        W[f"{k}_lo"] = W[f"{k}_mean"] - W[f"{k}_std"]; W[f"{k}_hi"] = W[f"{k}_mean"] + W[f"{k}_std"]
    W.round(4).to_csv(os.path.join(PG, f"{slug(m)}__{slug(me)}.dat"), sep=" ", index=False, na_rep="nan")
# grid figure
MODELS = [("vit_s16", "ViT-S/16", "test accuracy (%)"), ("bert_base", "BERT (QNLI)", "test accuracy (%)"), ("qwen2.5-0.5b", "Qwen2.5-0.5B", "test perplexity")]
PAIRS = [("LRD", "SVD-LLM v2", "LRD / SVD-LLM v2"), ("unstructured (magnitude)", "Wanda", "unstructured / Wanda"),
         ("structured (magnitude)", "FLAP", "structured / FLAP"), ("binary", "GPTQ-w1", "binary / GPTQ-w1")]
COL = {"standard": "#555555", "KD": "#E69F00", "KD+act": "#D55E00", "VCON": "#0072B2", "VCON+KD": "#009E73"}
for X, xc, xl in (("flops", "flops", "FLOPs (incl. teacher)"), ("time", "time_s", "time (s, modelled)")):
    fig, axs = plt.subplots(3, 4, figsize=(20, 11))
    for i, (m, mt, yl) in enumerate(MODELS):
        for j, (u, c, ct) in enumerate(PAIRS):
            ax = axs[i, j]; last = []
            for me, ls in ((u, "-"), (c, "--")):
                for ar, col in COL.items():
                    d = M[(M.model == m) & (M.compression == me) & (M.arm == ar)].sort_values("step")
                    if not len(d): continue
                    s = d.test_std.fillna(0); last.append(d.test_mean.iloc[-1])
                    ax.plot(d[xc], d.test_mean, ls, color=col, lw=1.4)
                    ax.fill_between(d[xc], d.test_mean - s, d.test_mean + s, color=col, alpha=0.15, lw=0)
            ax.set_title(f"{mt} - {ct}", fontsize=10); ax.grid(alpha=0.25)
            if i == 2: ax.set_xlabel(xl)
            if j == 0: ax.set_ylabel(yl)
            if m.startswith("qwen") and last: ax.set_yscale("log"); ax.set_ylim(top=3 * max(last))  # first points after the blend are at ppl ~1000
    h = [Line2D([], [], color=c, lw=2, label=l) for l, c in COL.items()] + [Line2D([], [], color="k", ls="-", label="uncalibrated"), Line2D([], [], color="k", ls="--", label="calibrated")]
    fig.legend(handles=h, loc="lower center", ncol=7, frameon=False); fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = os.path.join(FIG, f"training_curves_{X}.png"); fig.savefig(out, dpi=110); plt.close(fig); print(out)
