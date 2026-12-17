#!/usr/bin/env python
"""Ablation tables of the paper (tab:ablation-A ... tab:ablation-D), rebuilt from configs/ and results/runs/.

Every value is the test metric at the evaluation step with the best validation metric (maximum accuracy for ViT-S/16 and BERT, minimum
validation loss for Qwen2.5-0.5B; first step on ties), only at beta = 0 for VCON and its variants, only at the final density for gradual
pruning; mean +- sample std (n-1) over the 3 seeds. The Qwen2.5-0.5B runs with the OneCycle schedule have no intermediate evaluation:
their value is the final test perplexity (results/runs/qwen/runs_qwen.csv).

Runs are grouped by (model, compression method, level, strategy, variant); the variant is derived from the config (learning rate,
schedule, length Q of the transition, shape of alpha, lr ramp, gradual pruning, ...), so that no run is selected by name.
Outputs: results/tables/ablation_{A,B,C,D}.tex, results/derived/ablation_groups.csv (every group, also those not in the paper)."""
import csv, glob, os, statistics as st
from collections import defaultdict
import yaml
from common import CONFIGS, RUNS, DER, TAB

QWEN = "qwen2.5-0.5b"
BASE = {"vit_s16": dict(lr=1e-4, Q=12), "bert_base": dict(lr=2e-5, Q=1.8), QWEN: dict(lr=5e-5, Q=180)}  # main lr, main Q (epochs / steps)


def model(c): return c.get("model") or QWEN


def method_name(c):
    t = c["technique"]
    if t in ("lrd", "lrdp"):  # default LRD initialisation: SVD-LLM v2 for Qwen, truncated SVD for ViT/BERT
        return "SVD-LLM v2" if c.get("lrd_method", "svd-llm-v2" if model(c) == QWEN else "svd") == "svd-llm-v2" else "LRD"
    if t == "binary": return "GPTQ-w1" if c.get("quant_method") == "gptq" else "binary"
    return {"magnitude": "unstructured", "wanda": "Wanda", "structmag": "structured", "flap": "FLAP"}.get(t, t)


def strategy(c):
    kd, m = c.get("kd") or {}, c["method"]
    if kd and float(kd.get("alpha", 1)) < 1: return None  # mixed KD (CE + KL): not in the paper
    hid = bool(kd) and float(kd.get("hidden", 0) or 0) > 0
    if c.get("abl") == "gradual" or c.get("gradual"): return "gradual"
    if m == "oneshot": return "KD+act" if hid else ("KD" if kd else "std")
    if m == "vcon": return ("VCON+KD+act" if hid else "VCON+KD") if kd else "VCON"
    return {"stochastic_swap": "swap", "output_mix": "logits only"}.get(m)


def variant(c):
    m, v = model(c), []
    if float(c["lr"]) != BASE[m]["lr"]: v.append(f"lr x{float(c['lr']) / BASE[m]['lr']:g}")
    if c.get("sched") != "constant": v.append("onecycle")  # no `sched` key = OneCycle (vcon/engine.py, scripts/train_lm.py)
    if c.get("beta_shape", "linear") != "linear": v.append(c["beta_shape"])
    if c.get("lr_ramp_epochs") or c.get("lr_ramp_steps"): v.append("ramp")
    if c["method"] in ("vcon", "stochastic_swap", "output_mix"):
        q = c.get("q_steps") if m == QWEN else c.get("q_epochs")
        if q is not None and float(q) != BASE[m]["Q"]: v.append(f"Q x{float(q) / BASE[m]['Q']:g}")
    return ",".join(v) or "main"


def intervals(rid, m):
    p = os.path.join(RUNS, "qwen", rid + ".csv") if m == QWEN else os.path.join(RUNS, rid, "intervals.csv")
    if not os.path.exists(p): return None
    rows = list(csv.DictReader(open(p)))
    if m == QWEN:
        for r in rows: r["val"], r["test"] = r.pop("val_loss"), r.pop("test_wiki_ppl")
    return rows


FINAL = {r["run_id"]: float(r["wiki_ppl"]) for r in csv.DictReader(open(os.path.join(RUNS, "qwen", "runs_qwen.csv")))}


def value(c):
    rid, m = c["id"], model(c)
    rows = intervals(rid, m)
    if not rows: return FINAL.get(rid)  # Qwen OneCycle: final value
    ok = [r for r in rows if r.get("beta") in (None, "", "None") or float(r["beta"]) == 0]
    if strategy(c) == "gradual" and "density" in rows[0]:
        dmin = min(float(r["density"]) for r in rows); ok = [r for r in ok if float(r["density"]) <= dmin + 1e-4]
    best = ok[0]
    for r in ok:  # strict improvement: first step on ties
        if (float(r["val"]) < float(best["val"])) if m == QWEN else (float(r["val"]) > float(best["val"])): best = r
    return float(best["test"])


G = defaultdict(list)
for f in sorted(glob.glob(os.path.join(CONFIGS, "**", "*.yaml"), recursive=True)):
    c = yaml.safe_load(open(f))
    if not isinstance(c, dict) or "technique" not in c or c.get("method") == "dense": continue
    s = strategy(c)
    if s is None: continue
    v = value(c)
    if v is None: continue
    G[(model(c), method_name(c), round(float(c["ratio"]), 3), s, variant(c))].append((c["seed"], v))

with open(os.path.join(DER, "ablation_groups.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["model", "method", "level", "strategy", "variant", "n", "mean", "std", "seeds"])
    for k in sorted(G):
        x = [v for _, v in sorted(G[k])]
        w.writerow([*k, len(x), round(st.mean(x), 4), round(st.stdev(x), 4) if len(x) > 1 else "", " ".join(str(s) for s, _ in sorted(G[k]))])


def cell(m, me, lev, s, var="main", dag=False):
    x = [v for _, v in G[(m, me, lev, s, var)]]
    assert len(x) == 3, (m, me, lev, s, var, len(x))
    return f"\\vs{{{st.mean(x):.2f}{'$^\\dagger$' if dag else ''}}}{{{st.stdev(x):.2f}}}"


MODELS = ["vit_s16", "bert_base", QWEN]
HEAD = [r"\multicolumn{%d}{c|}{ViT-S/16 \tiny +CIFAR100} & \multicolumn{%d}{c|}{BERT \tiny +QNLI} & \multicolumn{%d}{c}{Qwen2.5-0.5B \tiny +WT2} \\[-2pt]",
        r"\multicolumn{%d}{c|}{\tiny top-1 accuracy$\uparrow$} & \multicolumn{%d}{c|}{\tiny top-1 accuracy$\uparrow$} & \multicolumn{%d}{c}{\tiny perplexity$\downarrow$} \\"]
MAIN = "% Generated by analysis/paper_tables.py: values only, the layout and caption of the paper are in its .tex.\n"


def write(name, colspec, ncol, lead, rows):
    L = [MAIN + r"\begin{tabular}{%s}" % colspec, r"    \toprule", "    " + lead + " & " + HEAD[0] % (ncol, ncol, ncol),
         "    " + lead + " & " + HEAD[1] % (ncol, ncol, ncol)] + ["    " + r for r in rows] + [r"    \bottomrule", r"\end{tabular}", ""]
    open(os.path.join(TAB, name), "w").write("\n".join(L))


# A: ViT SVD-LLM v2 85%, BERT FLAP 90%, Qwen FLAP 70%
A = {"vit_s16": ("SVD-LLM v2", 0.85), "bert_base": ("FLAP", 0.9), QWEN: ("FLAP", 0.7)}
rowsA = [("std", "std", "main"), ("std + lr ramp of length $Q$", "std", "ramp"), ("VCON", "VCON", "main"),
         ("VCON, $Q/4$", "VCON", "Q x0.25"), ("VCON, $Q/2$", "VCON", "Q x0.5"), ("VCON, $Q$", "VCON", "main"), ("VCON, $2Q$", "VCON", "Q x2"),
         ("VCON, linear", "VCON", "main"), ("VCON, cosine", "VCON", "cos"), ("VCON, 4 steps", "VCON", "step4"), ("VCON, 2 steps", "VCON", "step2"),
         ("stochastic swapping", "swap", "main"), ("logits only", "logits only", "main")]
write("ablation_A.tex", "l|r|r|r", 1, "", [f"{lab} & " + " & ".join(cell(m, *A[m], s, v) for m in MODELS) + r" \\" for lab, s, v in rowsA])
# B: learning rate, same compression as A
SB = ["std", "VCON", "KD+act", "VCON+KD"]
write("ablation_B.tex", "l|rrrr|rrrr|rrrr", 4, "",
      [r"learning rate & " + " & ".join(SB * 3) + r" \\"] +
      [f"{lab} & " + " & ".join(cell(m, *A[m], s, v) for m in MODELS for s in SB) + r" \\" for lab, v in (("lr / 2", "lr x0.5"), ("main lr", "main"), (r"lr $\times$ 2", "lr x2"))])
# C: lr schedule and gradual pruning, Wanda 85% (ViT), 90% (BERT), 85% (Qwen)
C = {"vit_s16": ("Wanda", 0.85), "bert_base": ("Wanda", 0.9), QWEN: ("Wanda", 0.85)}
SC = ["std", "VCON", "KD+act", "VCON+KD", "gradual"]
write("ablation_C.tex", "l|rrrrr|rrrrr|rrrrr", 5, "",
      [r"lr schedule & " + " & ".join(SC * 3) + r" \\",
       r"constant + EMA & " + " & ".join(cell(m, *C[m], s) for m in MODELS for s in SC) + r" \\",
       r"OneCycle, no EMA & " + " & ".join((cell(m, *C[m], s, "onecycle") if s != "gradual" else r"\nd") for m in MODELS for s in SC) + r" \\"])
# D: compression level, Wanda; dagger = runs of the main table
LEV = {"vit_s16": 0.85, "bert_base": 0.9, QWEN: 0.85}
write("ablation_D.tex", "c|rr|rr|rr", 2, "",
      [r"level & " + " & ".join(["std", "VCON"] * 3) + r" \\"] +
      [f"{int(l * 100)}\\% & " + " & ".join(cell(m, "Wanda", l, s, dag=(l == LEV[m])) for m in MODELS for s in ("std", "VCON")) + r" \\"
       for l in (0.7, 0.8, 0.85, 0.9, 0.95)])
print("written: results/tables/ablation_{A,B,C,D}.tex, results/derived/ablation_groups.csv")
