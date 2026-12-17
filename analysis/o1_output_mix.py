#!/usr/bin/env python
"""Optional closure experiment O1: output_mix against std, VCON and stochastic_swap (references from e1_stochastic_swap_bestval.csv).

Selection: as E1 (best EMA validation among the points with logged beta = 0, i.e. the original network no longer used; first on ties); final too.
FLOPs: counted during the run = fwd+bwd of the compressed network (masks, as std) in the steps with alpha > 0 + forward of the dense
original network in the steps with alpha < 1. Figure convention (equal_cost.py): the full structural saving of FLAP (consumers +
producers/attention, as for std) is removed from the compressed part in every step in which the compressed network runs (all but t = 0).
Time: as E1 (mean time per step per interval type, mixed intervals excluded, > 1.5 x median discarded; modelled = steps x mean).
Outputs: results/derived/o1_output_mix_{bestval,summary,per_seed_diffs,time_per_step}.csv"""
import os, sys
import numpy as np, pandas as pd
from common import RUNS, DER
from e1_stochastic_swap import CELLS, saving_parts, SOGLIA

PRE = {"vit_s16": "o1_vit_lrdp85_const_omix", "bert_base": "o1_bert_flap90p_omix", "qwen2.5-0.5b": "x3_o1_qwen_flap70_omix"}


def main():
    A = pd.read_csv(os.path.join(DER, "all_results.csv"))
    REF = pd.read_csv(os.path.join(DER, "e1_stochastic_swap_bestval.csv"))  # std, VCON (main runs) and stochastic_swap (E1)
    rows, tint = [], []
    for m, c in CELLS.items():
        for s in (0, 1, 2):
            rid = f"{PRE[m]}_s{s}"
            p = os.path.join(RUNS, "qwen", rid + ".csv") if m.startswith("qwen") else os.path.join(RUNS, rid, "intervals.csv")
            if not os.path.exists(p): print("missing", rid); continue
            d = pd.read_csv(p).rename(columns={"val_loss": "val", "test_wiki_ppl": "test"})
            vref = REF[(REF.model == m) & (REF.arm == "VCON") & (REF.seed == s)].iloc[0]
            r = A[A.run_id == vref.run_id].iloc[0].copy()
            sp = saving_parts(r); sav = sp["co"] + sp["cm"] + sp["pa_"] + sp["pm_"]
            d = d.assign(flops_soft=d.flops, flops=[f - sav * max(int(st) - 1, 0) for f, st in zip(d.flops, d.step)])
            di = d.assign(it=d.train_time_s.diff().fillna(d.train_time_s))
            pure = di[(di.interval_steps_beta_pos == 0) | (di.interval_steps_beta_pos == di.interval_steps)]
            for _, i in pure.iterrows():
                tint.append(dict(model=m, seed=s, kind="pos" if i.interval_steps_beta_pos > 0 else "zero", tps=i.it / i.interval_steps))
            cand = d[~(d.beta > 0)].dropna(subset=["val"])
            i = cand.val.idxmin() if m.startswith("qwen") else cand.val.idxmax()
            rows.append(dict(model=m, method=c["method"], level=c["level"], arm="output_mix", seed=s, run_id=rid, best_step=int(cand.step.loc[i]),
                             last_step=int(d.step.max()), val=cand.val.loc[i], test=cand.test.loc[i], final_test=d.test.iloc[-1],
                             flops_total=d.flops.iloc[-1], flops_soft_total=d.flops_soft.iloc[-1], n_steps_beta_pos=int(d.interval_steps_beta_pos.sum()),
                             train_time_measured_s=d.train_time_s.iloc[-1]))
    R = pd.DataFrame(rows)
    if not len(R): return
    I = pd.DataFrame(tint)
    I["med"] = I.groupby(["model", "kind"]).tps.transform("median"); I["ok"] = I.tps <= SOGLIA * I.med
    TT = I.groupby(["model", "kind"]).apply(lambda g: pd.Series(dict(n_intervals=len(g), n_discarded=int((~g.ok).sum()), time_per_step_s=g[g.ok].tps.mean())), include_groups=False).reset_index()
    for k, row in R.iterrows():
        tp = TT[TT.model == row.model].set_index("kind").time_per_step_s
        R.loc[k, "time_modeled_s"] = row.n_steps_beta_pos * tp.get("pos", np.nan) + (row.last_step - row.n_steps_beta_pos) * tp.get("zero", np.nan)
    TT.to_csv(os.path.join(DER, "o1_output_mix_time_per_step.csv"), index=False)
    R = pd.concat([R, REF[REF.model.isin(R.model.unique())]], ignore_index=True)
    R.to_csv(os.path.join(DER, "o1_output_mix_bestval.csv"), index=False)
    G = R.groupby(["model", "arm"]).agg(n=("test", "size"), test_mean=("test", "mean"), test_std=("test", "std"), final_mean=("final_test", "mean"),
                                         final_std=("final_test", "std"), flops_mean=("flops_total", "mean"), time_mean=("time_modeled_s", "mean")).reset_index()
    G.to_csv(os.path.join(DER, "o1_output_mix_summary.csv"), index=False)
    P = R.pivot_table(index=["model", "seed"], columns="arm", values="test")
    for a in ("VCON", "std", "stochastic_swap"):
        if a in P: P[f"omix-{a}"] = P["output_mix"] - P[a]
    P.reset_index().to_csv(os.path.join(DER, "o1_output_mix_per_seed_diffs.csv"), index=False)
    pd.set_option("display.width", 250)
    print(G.round(3).to_string()); print(P.round(3).to_string()); print(TT.round(4).to_string())


if __name__ == "__main__":
    main()
