#!/usr/bin/env python
"""Best-validation values of the ablations, kept separate from the main table (main_table.py neither reads nor writes anything here).
For every run: test value at the evaluation step with the best validation value (VCON: only points with beta = 0), then mean +- std over
seeds. Reference arms (std, VCON, ...) = main runs of the same cell.
Exceptions: gradual (ablation 8) uses only the points at the final mask; Qwen OneCycle has no intermediate evaluations, so the final
value is used.
Use: ablation_bestval.py [1 2 3 4 6 7 8]  ->  results/derived/ablation_<n>_bestval.csv (one row per run); prints mean +- std."""
import os, sys, pandas as pd
from common import DER
from equal_cost import arm, load


def run(AB, a):
    const = a.scheduler.astype(str).str.contains("const")
    MAIN = ["std", "KD (pure)", "KD+hid", "VCON", "VCON+KD (pure)"]
    weak = [("vit_s16", "SVD-LLM v2"), ("bert_base", "FLAP"), ("qwen2.5-0.5b", "FLAP")]
    if AB == "6":  # OneCycle (no EMA) on the 5 arms, ViT Wanda 0.85, BERT Wanda 0.90, Qwen Wanda 0.85, against the same arms with constant lr
        cells = [("vit_s16", 0.85), ("bert_base", 0.90), ("qwen2.5-0.5b", 0.85)]
        sel = a.atom.isin(["A27", "V10", "A40", "V21", "A44"]) | (const & a.arm.isin(MAIN))
        sel &= (a.method_name == "Wanda") & a[["model", "level"]].apply(lambda r: (r.model, round(r.level, 2)) in cells, axis=1)
    elif AB == "8":  # gradual Wanda with fixed mask against std and VCON, Wanda on all three models
        sel = const & (a.method_name == "Wanda") & a.arm.isin(["std", "VCON", "gradual"]) & (a.atom.isin(["A43", "V24"]) | a.abl.isna())
    elif AB in ("1", "2", "7"):  # weak cells; 1 = std+ramp, 2 = Q x0.25/0.5/2, 7 = shape of beta
        extra = {"1": ["std+ramp"], "2": ["VCON [Q0.25]", "VCON [Q0.5]", "VCON [Q2]"], "7": ["VCON [cos]", "VCON [step4]", "VCON [step2]"]}[AB]
        sel = const & a.arm.isin(["std", "VCON"] + extra) & a[["model", "method_name"]].apply(tuple, axis=1).isin(weak)
    elif AB == "4":  # lr sweep on the weak cells: 5 arms at lr x0.5 and x2 against the same arms at lr x1 (main runs)
        sel = const & (a.arm.isin(MAIN) | a.arm.str.match(r".* \[lr(0\.5|2)x\]$")) & a[["model", "method_name"]].apply(tuple, axis=1).isin(weak)
    elif AB == "3":  # level sweep, Wanda, std and VCON: ablation runs (abl lvl*) plus the main runs at the table level
        sel = const & (a.method_name == "Wanda") & (a.arm.isin(["std", "VCON"]) | a.arm.str.match(r"(std|VCON) \[lvl"))
    else: sys.exit("unknown ablation: " + AB)
    rows = []
    for _, r in a[sel].iterrows():
        d = load(r); base = dict(model=r.model, method=r.method_name, level=r.level, arm=r.arm, seed=r.seed, run_id=r.run_id, final_test=r.final_metric)
        if d is None or not len(d):  # Qwen OneCycle (V10, V21): no intermediate evaluation, final value only
            assert r.atom in ("V10", "V21"), r.run_id
            rows.append(dict(base, best_step=None, last_step=None, val=None, test=r.final_metric, picked="final")); continue
        if "beta" in d: d = d[~(d.beta > 0)]
        if "density" in d and d.density.notna().any():  # gradual: only points at the final mask (analogue of beta = 0)
            d = d[d.density <= d.density.min() + 1e-4]
        d = d.dropna(subset=["val"]); i = d.val.idxmax() if r.higher_is_better else d.val.idxmin()
        rows.append(dict(base, best_step=d.step.loc[i], last_step=d.step.max(), val=d.val.loc[i], test=d.test.loc[i], picked="best-val"))
    R = pd.DataFrame(rows).sort_values(["model", "arm", "seed"])
    if AB == "3": R["arm"] = R.arm.str.replace(r" \[lvl.*\]", "", regex=True)
    R.to_csv(os.path.join(DER, f"ablation_{AB}_bestval.csv"), index=False)
    G = R.groupby(["model", "level", "arm"] if AB == "3" else ["model", "arm"]).agg(mean=("test", "mean"), std=("test", "std"), n=("test", "size"), final=("final_test", "mean")).round(2)
    print(f"--- ablation {AB}"); print(G.to_string())


if __name__ == "__main__":
    a = pd.read_csv(os.path.join(DER, "all_results.csv")); a["arm"] = a.apply(arm, axis=1)
    pd.set_option("display.width", 200)
    for AB in (sys.argv[1:] or ["1", "2", "3", "4", "6", "7", "8"]):
        run(AB, a)
