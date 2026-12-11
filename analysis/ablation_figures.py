#!/usr/bin/env python
"""Forest plots of the ablations in absolute values, one figure per group of ablations (Figs. 8-10 of the paper and figD):
  A  Potential warm-up effect of VCON + Sensitivity to Q + Blending rule (VCON vs stochastic swapping) + Schedule of alpha   (weak cells)
  B  Learning rate value: std/VCON panel + KD panel (KD+act, KD+VCON)   (weak cells)
  C  Scheduling of learning rate + Comparison with iterative pruning, plus the KD panel for the lr scheduling   (Wanda)
  D  Compression level   (Wanda, one level per row)
Three columns (ViT, BERT, Qwen; model name on top only), every panel has its own x range; method and level as title.
Point = mean over the 3 seeds of the test value at the best validation step, bar = +- std over seeds (results/derived/ablation_<n>_bestval.csv
and e1_stochastic_swap_bestval.csv). Encoding: filled coloured = with VCON, hollow grey = without VCON. Qwen: perplexity, axis not inverted.
Outputs: results/figures/ablation_fig{A,B,C,D}.{pdf,png}; results/figures/pgfplots_ablation/ (files for pgfplots, see README.txt there)."""
import os, glob, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory as blend
from common import DER, FIG
RA = FIG; PG = os.path.join(RA, "pgfplots_ablation")
M = [("vit_s16", "ViT-S/16", "#0072B2", "o", "test accuracy (%)"), ("bert_base", "BERT", "#E69F00", "s", "test accuracy (%)"),
     ("qwen2.5-0.5b", "Qwen2.5-0.5B", "#009E73", "^", "test perplexity\n(lower = better)")]
GREY = "#666666"
PENDING = set()  # ablations still running: rows left empty


def load(n):
    p = os.path.join(DER, "e1_stochastic_swap_bestval.csv" if n == "E1" else f"ablation_{n}_bestval.csv")
    if n in PENDING or not os.path.exists(p): return None
    R = pd.read_csv(p)
    if n == "3": R["arm"] = R.arm + R.level.map(lambda l: f" @{l:.2f}")
    return R.groupby(["model", "arm"]).test.agg(["mean", "std", "count"])


S = {n: load(n) for n in ("1", "2", "3", "4", "6", "7", "8", "E1")}
V, N = True, False  # with / without VCON
WEAK = {"vit_s16": "SVD-LLM v2, 0.85", "bert_base": "FLAP, 0.90", "qwen2.5-0.5b": "FLAP, 0.70"}
WANDA = {"vit_s16": "Wanda, 0.85", "bert_base": "Wanda, 0.90", "qwen2.5-0.5b": "Wanda, 0.85"}
LR = [(r"lr $\times$0.5", " [lr0.5x]"), (r"lr $\times$1", ""), (r"lr $\times$2", " [lr2x]")]
SCH = [("constant\n+ EMA", ""), ("OneCycle,\nno EMA", " [onecycle]")]
KD = [("KD", "KD (pure)", N), ("KD+act", "KD+hid", N), ("VCON+KD", "VCON+KD (pure)", V)]
# figure -> blocks (vertical panels); block: (key, method per model, [groups]);
# group: (title, rows = [(label, [(source ablation, arm, with VCON)])])
FIGS = {
    "A": [("weak", WEAK, [
        ("Potential\nwarmup effect\nof VCON", [("no ramp", [("1", "std", N), ("1", "VCON", V)]), ("lr ramp of\nlength $Q$", [("1", "std+ramp", N)])]),
        ("Sensitivity\nto $Q$", [(r"$Q\times$0.25", [("2", "VCON [Q0.25]", V)]), (r"$Q\times$0.5", [("2", "VCON [Q0.5]", V)]),
                                 (r"$Q\times$1", [("2", "VCON", V)]), (r"$Q\times$2", [("2", "VCON [Q2]", V)])]),
        ("Blending\nrule", [("deterministic\n(VCON)", [("E1", "VCON", V)]), ("stochastic\nswapping", [("E1", "stochastic_swap", V)])]),
        ("Schedule\nof $\\alpha$", [("linear", [("7", "VCON", V)]), ("cosine", [("7", "VCON [cos]", V)]), ("4 steps", [("7", "VCON [step4]", V)]),
                                     ("2 steps", [("7", "VCON [step2]", V)])])])],
    "B": [("lr", WEAK, [("Learning\nrate value", [(l, [("4", "std" + s, N), ("4", "VCON" + s, V)]) for l, s in LR])]),
          # KD arms (plain KD excluded): same structure as the std/VCON panel
          ("lr_kd", WEAK, [("Learning\nrate value", [(l, [("4", "KD+hid" + s, N, "KD+act"), ("4", "VCON+KD (pure)" + s, V, "KD+VCON")]) for l, s in LR])])],
    "C": [("wanda", WANDA, [
        ("Scheduling of\nlearning rate", [(l, [("6", "std" + s, N), ("6", "VCON" + s, V)]) for l, s in SCH]),
        ("Comparison\nwith iterative\npruning", [("gradual,\nfixed mask", [("8", "gradual", N)]), ("VCON", [("8", "VCON", V)])])]),
          # as figB: plain KD excluded, KD+act (without VCON) and KD+VCON (with VCON) on the same row, own legend
          ("wanda_kd", WANDA, [("Scheduling of\nlearning rate", [(l, [("6", "KD+hid" + s, N, "KD+act"), ("6", "VCON+KD (pure)" + s, V, "KD+VCON")]) for l, s in SCH])])],
    "D": [("level", {m: "Wanda, level per row" for m, *_ in M}, [
        ("Compression\nlevel", [(f"{l:.2f}", [("3", f"std @{l:.2f}", N), ("3", f"VCON @{l:.2f}", V)]) for l in (0.70, 0.80, 0.85, 0.90, 0.95)])])],
}
GAP = 0.4
pts, rows, grp, nrows = [], [], [], {}
for fg, blocks in FIGS.items():
    for bk, meth, groups in blocks:
        y = 0.0
        for gi, (title, rr) in enumerate(groups):
            if gi: y += GAP
            y0 = y
            for k, (lab, arms) in enumerate(rr):
                nl = lab.count("\n")
                if k and nl: y += 0.2 * nl  # extra space for two-line labels
                rows.append(dict(block=bk, y=y, label=lab, group=title))
                for n, a, filled, *tag in arms:
                    T = S[n]
                    for m, *_ in M:
                        if T is not None and (m, a) in T.index:
                            pts.append(dict(block=bk, model=m, group=title, label=lab, arm=a, y=y, mean=T.loc[(m, a), "mean"], std=T.loc[(m, a), "std"],
                                            n_seeds=int(T.loc[(m, a), "count"]), filled=int(filled), tag=tag[0] if tag else ""))
                y += 1 + 0.2 * nl
            yl = rows[-1]["y"]; grp.append(dict(block=bk, group=title, ylo=y0, yhi=yl, ymid=(y0 + yl) / 2))
        nrows[bk] = y
P, Rw, Gr = pd.DataFrame(pts), pd.DataFrame(rows), pd.DataFrame(grp)


def xrange(bk, m):
    d = P[(P.block == bk) & (P.model == m)] if len(P) else P
    if not len(d): return None
    lo, hi = (d["mean"] - d["std"].fillna(0)).min(), (d["mean"] + d["std"].fillna(0)).max(); pad = 0.12 * (hi - lo or 1); return lo - pad, hi + pad


def place_legend(ax, labels=("no VCON", "with VCON")):
    """Small legend outside the plots, top left: above the row labels of the ViT panel."""
    H = [Line2D([], [], marker="o", ls="", color=GREY, mfc="white", ms=3, mew=0.8), Line2D([], [], marker="o", ls="", color=GREY, ms=3)]
    ax.legend(H, list(labels), fontsize=5.5, frameon=False, handletextpad=0.1, labelspacing=0.2, handlelength=1.0, borderpad=0,
              loc="lower right", bbox_to_anchor=(-0.03, 1.02), bbox_transform=ax.transAxes)


plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6})
RH = 0.2  # inches per row
ranges = []
for fg, blocks in FIGS.items():
    H = [nrows[bk] for bk, *_ in blocks]
    fig, axs = plt.subplots(len(blocks), 3, figsize=(5.6, RH * sum(H) + 0.42 * len(blocks) + 0.35),
                            gridspec_kw=dict(height_ratios=H, hspace=0.5 / (RH * np.mean(H)) if len(blocks) > 1 else 0, wspace=0.08), squeeze=False)
    for bi, (bk, meth, _) in enumerate(blocks):
        rw, gr = Rw[Rw.block == bk], Gr[Gr.block == bk]
        for ci, (m, name, col, mk, xl) in enumerate(M):
            ax = axs[bi, ci]
            d = P[(P.block == bk) & (P.model == m)] if len(P) else P
            for filled in (0, 1):
                q = d[d.filled == filled] if len(d) else d; c = col if filled else GREY
                if len(q): ax.errorbar(q["mean"], q.y, xerr=q["std"], fmt=mk, color=c, ms=4, lw=0.8, capsize=1.6, mfc=c if filled else "white", mec=c, mew=0.9)
            for h in gr.ylo.iloc[1:]: ax.axhline(h - 0.5 - GAP / 2, color="#cccccc", lw=0.5)
            xr = xrange(bk, m); ylim = (nrows[bk] - 0.4, -0.6)
            if xr: ax.set_xlim(*xr)
            else: ax.set_xticks([]); ax.text(0.5, 0.5, "in progress", transform=ax.transAxes, ha="center", va="center", fontsize=6, style="italic", color="#999999")
            ranges.append(dict(figure=fg, block=bk, model=m, method=meth[m], xmin=xr[0] if xr else np.nan, xmax=xr[1] if xr else np.nan, ymin=-0.6, ymax=ylim[0]))
            ax.set_yticks(rw.y); ax.set_ylim(*ylim); ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", length=2, labelsize=5.5, pad=1.5)
            if ci == 0:
                ax.set_yticklabels(rw.label, fontsize=6, linespacing=0.95)
                tr = blend(ax.transAxes, ax.transData)  # title of the ablation on the left, with a vertical bracket
                for g in gr.itertuples():
                    ax.text(-0.6, g.ymid, g.group, transform=tr, ha="right", va="center", fontsize=6.3, fontweight="bold", linespacing=0.95, clip_on=False)
                    ax.add_line(Line2D([-0.56, -0.56], [g.ylo - 0.35, g.yhi + 0.35], transform=tr, color="#999999", lw=0.6, clip_on=False))
            else: ax.set_yticklabels([])
            ax.set_title(meth[m], fontsize=6.3, style="italic", color="#444444", pad=2.5)
            if bi == 0: ax.annotate(name, (0.5, 1), xycoords="axes fraction", xytext=(0, 12), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")
            if bi == len(blocks) - 1: ax.set_xlabel(xl, fontsize=6.3, linespacing=0.95)
            ax.grid(axis="x", alpha=0.2, lw=0.5)
    place_legend(axs[0, 0])
    for bi, (bk, *_) in enumerate(blocks):  # panels with labelled arms (KD): own legend with the arm names
        t = P[(P.block == bk) & (P.tag != "")] if len(P) else P
        if bi and len(t): place_legend(axs[bi, 0], [t[t.filled == f].tag.iloc[0] for f in (0, 1)])
    for ext in ("pdf", "png"): fig.savefig(os.path.join(RA, f"ablation_fig{fg}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig); print(os.path.join(RA, f"ablation_fig{fg}.pdf"))
# --- pgfplots
os.makedirs(PG, exist_ok=True)
for f in glob.glob(os.path.join(PG, "*")): os.remove(f)
fix = lambda s: s.str.replace(",", ";").str.replace("\n", r" \\ ", regex=False)
for fg, blocks in FIGS.items():
    for bk, *_ in blocks:
        Rw[Rw.block == bk][["y", "label"]].assign(label=lambda x: fix(x.label)).to_csv(os.path.join(PG, f"rows_{bk}.csv"), index=False)
        Gr[Gr.block == bk][["ylo", "yhi", "ymid", "group"]].assign(group=lambda x: fix(x.group)).to_csv(os.path.join(PG, f"groups_{bk}.csv"), index=False)
        for m, *_ in M:
            d = P[(P.block == bk) & (P.model == m)] if len(P) else pd.DataFrame(columns=["y", "mean", "std", "n_seeds", "filled", "arm"])
            for filled, nm in ((1, "vcon"), (0, "novcon")):
                q = d[d.filled == filled][["y", "mean", "std", "n_seeds", "arm"]].copy(); q["arm"] = q.arm.astype(str).str.replace(" ", "_")
                q.round(4).to_csv(os.path.join(PG, f"{bk}_{m}_{nm}.dat"), sep=" ", index=False, na_rep="nan")
pd.DataFrame(ranges).assign(method=lambda x: x.method.str.replace(",", ";")).round(3).to_csv(os.path.join(PG, "axes.csv"), index=False, na_rep="nan")
open(os.path.join(PG, "README.txt"), "w").write(r"""Forest plots of the ablations (analysis/ablation_figures.py): four figures, each a grid of 3 columns (models) x blocks; one pgfplots axis
per (block, model). axes.csv lists figure, block, model.
  figA: weak   = ViT SVD-LLM v2 0.85 / BERT FLAP 0.90 / Qwen FLAP 0.70: warm-up, Q, blending rule (VCON vs stochastic swapping), schedule of alpha
  figB: lr     = same cells, lr value, std and VCON;  lr_kd = same cells, lr value, KD+act (no VCON) and KD+VCON (with VCON)
  figC: wanda  = Wanda 0.85 / 0.90 / 0.85: lr scheduling (std, VCON) and iterative pruning;  wanda_kd = lr scheduling, KD+act (no VCON) and KD+VCON (with VCON)
  figD: level  = Wanda at several levels (compression level)
Every ablation also lists the main-protocol configuration (std, VCON, lr x1, Q x1, linear beta, constant lr + EMA).
Values: test metric at the best validation step, mean and sample std over seeds (n_seeds). Accuracy (%) for ViT/BERT, WikiText-2 perplexity for Qwen.
Ablation runs only: the main results table is generated elsewhere (analysis/main_table.py).

axes.csv                   (col sep=comma) figure, block, model, method (title of the axis; ',' -> ';'), xmin/xmax (suggested x range), ymin/ymax.
rows_<block>.csv           (col sep=comma) y, label (line breaks written as '\\'; use yticklabel style={align=right})). y grows downwards: y dir=reverse.
groups_<block>.csv         (col sep=comma) ylo, yhi, ymid, group: ablation title (or KD arm), to write left of its rows (e.g. a node at
                           (rel axis cs:-0.5, ymid)) with a vertical bracket from ylo-0.35 to yhi+0.35.
<block>_<model>_vcon.dat   (space separated) y mean std n_seeds arm  -> arms with VCON (filled marker, model color)
<block>_<model>_novcon.dat                                         -> arms without VCON (hollow gray marker)
Empty files = ablation still running (rows are already in rows_<block>.csv).

Example (block weak, ViT; take xmin/xmax/ymax from axes.csv):
  \pgfplotstableread[col sep=comma]{rows_weak.csv}\rowsweak
  \begin{axis}[y dir=reverse, ymin=-0.6, ymax=<ymax>, xmin=<xmin>, xmax=<xmax>, title={\textit{SVD-LLM v2, 0.85}},
               ytick=data, yticklabels from table={\rowsweak}{label}, yticklabel style={align=right, font=\tiny},
               xmajorgrids, width=4cm, height=6cm]
    \addplot[draw=none] table[x expr=<xmin>, y=y, col sep=comma] {rows_weak.csv};  % one y tick per row
    \addplot[only marks, mark=*, blue, error bars/.cd, x dir=both, x explicit] table[x=mean, y=y, x error=std] {weak_vit_s16_vcon.dat};
    \addplot[only marks, mark=o, gray, error bars/.cd, x dir=both, x explicit] table[x=mean, y=y, x error=std] {weak_vit_s16_novcon.dat};
  \end{axis}
Small legend ("no VCON", "with VCON") outside the plots, top left (above the row labels of the first ViT axis);
figB lr_kd and figC wanda_kd have their own legend in the same position: hollow gray = KD+act, filled = KD+VCON.
""")
