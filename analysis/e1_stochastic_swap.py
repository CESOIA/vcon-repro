#!/usr/bin/env python
"""Closure experiment E1: stochastic_swap against std and VCON (main runs of the weak cells).

Selection: as ablation_bestval.py (test at the step with the best validation, EMA weights, only points with the fully compressed model:
for the swap the points with alpha = 1 at the step before the evaluation, i.e. logged beta = 0; first point on ties). Final value too.
FLOPs: convention of equal_cost.py (counted FLOPs minus the analytic structural saving of FLAP/structured). For the swap the saving is
applied step by step to the executed branches only: consumers (o_proj / attention.output, fc2 / down) in proportion to the consumer units
with z = 1; producers and attention only in the layers where all units of the part (attention or MLP) have z = 1. The draws are
rebuilt exactly from the dedicated generator (seed + offset) and checked against the counts logged during the run.
Time: mean time per step per interval type (transition / after Q), mixed intervals excluded, intervals > 1.5 x median discarded
(as equal_cost.py); modelled time = steps x mean time of the type.
Outputs: results/derived/e1_stochastic_swap_{bestval,summary,per_seed_diffs,time_per_step}.csv"""
import json, os, sys
import numpy as np, pandas as pd, torch
from common import REPO, RUNS, DER
sys.path.insert(0, REPO)
import equal_cost as AEC
from vcon.swap import SWAP_SEED_OFFSET

CELLS = {  # model: method, level, swap run-id prefix, units per layer, attention / MLP unit indices, consumer indices, layers
    "vit_s16": dict(method="SVD-LLM v2", level=0.85, pre="e1_vit_lrdp85_const_swap", per=6, attn=[0, 1, 2, 3], mlp=[4, 5], co=3, cm=5, L=12),
    "bert_base": dict(method="FLAP", level=0.90, pre="e1_bert_flap90p_swap", per=6, attn=[0, 1, 2, 3], mlp=[4, 5], co=3, cm=5, L=12),
    "qwen2.5-0.5b": dict(method="FLAP", level=0.70, pre="x3_e1_qwen_flap70_swap", per=7, attn=[0, 1, 2, 3], mlp=[4, 5, 6], co=3, cm=6, L=24),
}
SOGLIA = AEC.SOGLIA


def load_swap(m, s):
    c = CELLS[m]; rid = f"{c['pre']}_s{s}"
    if m.startswith("qwen"):
        d = pd.read_csv(os.path.join(RUNS, "qwen", rid + ".csv")).rename(columns={"val_loss": "val", "test_wiki_ppl": "test"})
        hist = json.load(open(os.path.join(RUNS, "qwen", rid + "_swap_history.json")))
    else:
        d = pd.read_csv(os.path.join(RUNS, rid, "intervals.csv"))
        hist = json.load(open(os.path.join(RUNS, rid, "curve.json")))["cost"]["swap_history"]
    return rid, d, hist


def replay(m, seed, Q, hist):
    """z for steps 0..Q-1 from the dedicated generator (same sequence as SwapController.draw), checked against the logged counts."""
    c = CELLS[m]; n = c["per"] * c["L"]
    g = torch.Generator(device="cpu").manual_seed(int(seed) + SWAP_SEED_OFFSET)
    Z = np.stack([(torch.rand(n, generator=g) < t / Q).numpy() for t in range(Q)])
    rec = np.array([h[2] for h in hist[:Q]])
    assert (Z.sum(1) == rec).all(), "replayed draws differ from the logged counts"
    return Z.reshape(Q, c["L"], c["per"])


def saving_parts(r):
    """Saving per step (fwd+bwd) of equal_cost.py split by part: attention/MLP consumers, attention producers + attention, MLP producers."""
    if r.method_name not in AEC.STRUCT: return dict(co=0.0, cm=0.0, pa_=0.0, pm_=0.0)
    g = AEC.SG[r.model]; pa, pm = AEC._struct_frac(r); tok = AEC.tokens_per_step(r)
    kv = AEC.KV_PRUNED[(r.model, r.method_name, round(float(r.level), 4))] if g["kv"] else 0.0
    att = 12 * (tok // g["seq"]) * g["seq"] ** 2 * 64 * int(r.level * g["L"] * g["H"] + 1e-9)
    out = dict(co=6 * tok * g["L"] * g["o"] * pa, cm=6 * tok * g["L"] * g["f2"] * pm,
               pa_=6 * tok * g["L"] * (g["qkv"] * pa + g["kv"] * kv) + att, pm_=6 * tok * g["L"] * g["f1"] * pm)
    assert abs(out["co"] + out["cm"] - AEC.saving_per_step(r)) < 1e-3 * max(1, AEC.saving_per_step(r))
    assert abs(out["pa_"] + out["pm_"] - AEC.saving_beta0_per_step(r)) < 1e-3 * max(1, AEC.saving_beta0_per_step(r))
    return out


def main():
    A = pd.read_csv(os.path.join(DER, "all_results.csv"))
    ref_bv = pd.read_csv(os.path.join(DER, "ablation_1_bestval.csv"))  # main std and VCON runs of the weak cells (best-val and final)
    EC = pd.read_csv(os.path.join(DER, "equal_cost_curves.csv"))
    TPS = pd.read_csv(os.path.join(DER, "time_per_step.csv"))
    rows, tint = [], []
    for m, c in CELLS.items():
        for s in (0, 1, 2):
            try:
                rid, d, hist = load_swap(m, s)
            except FileNotFoundError:
                print("missing", m, s); continue
            # row of the reference VCON run (same hyper-parameters) for the fields used by the FLOPs correction
            vref = ref_bv[(ref_bv.model == m) & (ref_bv.arm == "VCON") & (ref_bv.seed == s)].iloc[0]
            r = A[A.run_id == vref.run_id].iloc[0].copy()
            T = int(d.step.max()); Q = int(len([h for h in hist if h[1] < 1.0]))
            Z = replay(m, s, Q, hist)
            sp = saving_parts(r)
            fo = Z[:, :, c["co"]].mean(1); fm = Z[:, :, c["cm"]].mean(1)
            la = Z[:, :, c["attn"]].all(2).mean(1); lm = Z[:, :, c["mlp"]].all(2).mean(1)
            sav_t = sp["co"] * fo + sp["cm"] * fm + sp["pa_"] * la + sp["pm_"] * lm      # transition steps
            sav_after = sp["co"] + sp["cm"] + sp["pa_"] + sp["pm_"]                        # steps after Q
            cum = lambda st: float(sav_t[:min(st, Q)].sum() + max(st - Q, 0) * sav_after)
            d = d.assign(flops_soft=d.flops, flops=[f - cum(int(st)) for f, st in zip(d.flops, d.step)])
            # time per step per type
            di = d.assign(it=d.train_time_s.diff().fillna(d.train_time_s))
            pure = di[(di.interval_steps_beta_pos == 0) | (di.interval_steps_beta_pos == di.interval_steps)]
            for _, i in pure.iterrows():
                tint.append(dict(model=m, seed=s, kind="pos" if i.interval_steps_beta_pos > 0 else "zero", tps=i.it / i.interval_steps))
            cand = d[~(d.beta > 0)].dropna(subset=["val"])
            hib = m != "qwen2.5-0.5b"
            i = cand.val.idxmax() if hib else cand.val.idxmin()
            rows.append(dict(model=m, method=c["method"], level=c["level"], arm="stochastic_swap", seed=s, run_id=rid, best_step=int(cand.step.loc[i]),
                             last_step=T, val=cand.val.loc[i], test=cand.test.loc[i], final_test=d.test.iloc[-1], flops_total=d.flops.iloc[-1],
                             flops_soft_total=d.flops_soft.iloc[-1], Q=Q, frac_z1_transition=float(Z.mean()),
                             n_steps_beta_pos=int(d.interval_steps_beta_pos.sum())))
        for arm_ in ("std", "VCON"):
            for _, q in ref_bv[(ref_bv.model == m) & (ref_bv.arm == arm_)].iterrows():
                e = EC[(EC.run_id == q.run_id)].sort_values("step")
                rows.append(dict(model=m, method=c["method"], level=c["level"], arm=arm_, seed=int(q.seed), run_id=q.run_id, best_step=int(q.best_step),
                                 last_step=int(q.last_step), val=q.val, test=q.test, final_test=e.test.iloc[-1], flops_total=e.flops.iloc[-1],
                                 flops_soft_total=e.flops_soft.iloc[-1], time_modeled_s=e.tmod.iloc[-1]))
    R = pd.DataFrame(rows)
    I = pd.DataFrame(tint)
    if len(I):
        I["med"] = I.groupby(["model", "kind"]).tps.transform("median"); I["ok"] = I.tps <= SOGLIA * I.med
        TT = I.groupby(["model", "kind"]).apply(lambda g: pd.Series(dict(n_intervals=len(g), n_discarded=int((~g.ok).sum()), time_per_step_s=g[g.ok].tps.mean())), include_groups=False).reset_index()
        for k, row in R[R.arm == "stochastic_swap"].iterrows():
            tp = TT[(TT.model == row.model)].set_index("kind").time_per_step_s
            R.loc[k, "time_modeled_s"] = row.n_steps_beta_pos * tp.get("pos", np.nan) + (row.last_step - row.n_steps_beta_pos) * tp.get("zero", np.nan)
        TT.to_csv(os.path.join(DER, "e1_stochastic_swap_time_per_step.csv"), index=False)
        ref_t = TPS[TPS.apply(lambda t: (t.model, t.method) in {(m, c["method"]) for m, c in CELLS.items()} and t.arm in ("std", "VCON"), axis=1)]
        ref_t.to_csv(os.path.join(DER, "e1_stochastic_swap_time_per_step_reference.csv"), index=False)
    R.to_csv(os.path.join(DER, "e1_stochastic_swap_bestval.csv"), index=False)
    # summary and per-seed differences
    G = R.groupby(["model", "arm"]).agg(n=("test", "size"), test_mean=("test", "mean"), test_std=("test", "std"), final_mean=("final_test", "mean"),
                                         final_std=("final_test", "std"), flops_mean=("flops_total", "mean"), time_mean=("time_modeled_s", "mean")).reset_index()
    G.to_csv(os.path.join(DER, "e1_stochastic_swap_summary.csv"), index=False)
    P = R.pivot_table(index=["model", "seed"], columns="arm", values="test")
    if "stochastic_swap" in P:
        P["swap-VCON"] = P["stochastic_swap"] - P["VCON"]; P["swap-std"] = P["stochastic_swap"] - P["std"]
    P.reset_index().to_csv(os.path.join(DER, "e1_stochastic_swap_per_seed_diffs.csv"), index=False)
    pd.set_option("display.width", 220)
    print(G.round(3).to_string()); print(P.round(3).to_string())


if __name__ == "__main__":
    main()
