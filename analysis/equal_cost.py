#!/usr/bin/env python
"""Training curves with theoretical FLOPs and modelled time for every run (results/derived/equal_cost_curves.csv), time per step
(time_per_step.csv) and the equal-cost comparison between arms (equal_cost_table.csv).

Equal cost: reference cost = total cost of the std arm (same model, method, seed); every arm is read at the last evaluated point with
cost <= budget x reference (VCON: only points with beta = 0, the delivered model is compressed only there). Three costs: theoretical
FLOPs, time, steps.

THEORETICAL FLOPs. The implementation counter counts zeroed weights as dense (soft cut). Here the cost of every compressed layer is
multiplied by the fraction of non-zero weights:
  unstructured / Wanda: linear layers of the blocks x (1 - sparsity);
  structured / FLAP: removing a head or an MLP neuron makes the column of the consumer (o_proj / attention.output, fc2 / down_proj),
  the rows of the producers (q/k/v, fc1 / gate / up) and, for heads, QK^T and AV inert. Exact cut fractions per pool (heads, neurons):
  floor(level x N) / N. Consumers: saving at every step. Producers, k/v (Qwen GQA: only kv groups entirely removed, measured on the
  masks) and attention: only in steps with beta = 0 (or in all steps for arms without VCON): VCON is per layer, during the blend the
  removed heads and neurons are still alive in the dense branch.
  LRD / SVD-LLM v2: already the two factorised matmuls; binary / GPTQ-w1: dense (1-bit weights, but activations and accumulations stay
  in floating point). KD teacher: dense.
  FLOPs = counted FLOPs - steps x saving per step, saving = 6 x tokens per step x sum(i*o of the affected layers) x fraction.
TIME. For every (model, method, arm) and interval type (VCON: beta > 0 and beta = 0; others: beta = 0 only) mean time per step of the
  measured intervals over all seeds, excluding transition intervals (mixed beta > 0 / beta = 0) and those > SOGLIA x the group median
  (external load on the shared GPU). Cumulative time = training intervals x mean time per type."""
import os, numpy as np, pandas as pd
from common import DER, intervals_path
GRID = [0.5, 1.0, 1.5, 2.0, 3.0]; SOGLIA = 1.5
# sum of (in*out) of the affected layers: all linear layers of the compressed blocks / consumers only; tokens per sample
IO = {"vit_s16": dict(all=12 * (4 * 384**2 + 2 * 384 * 1536), cons=12 * (384**2 + 384 * 1536), tok=197),
      "bert_base": dict(all=12 * (4 * 768**2 + 2 * 768 * 3072), cons=12 * (768**2 + 768 * 3072), tok=128),
      "qwen2.5-0.5b": dict(all=24 * (2 * 896**2 + 2 * 896 * 128 + 3 * 896 * 4864), cons=24 * (896**2 + 896 * 4864), tok=2048)}
UNSTR, STRUCT = ("Wanda", "unstructured (magnitude)"), ("FLAP", "structured (magnitude)")
# structured / FLAP per layer: (layers, heads, MLP neurons, io attention consumer, io MLP consumer, io attention producers q[/k/v], io k+v (GQA),
# io MLP producers, tokens per sequence)
SG = {"vit_s16": dict(L=12, H=6, M=1536, o=384**2, f2=384 * 1536, qkv=3 * 384**2, kv=0, f1=384 * 1536, seq=197),
      "bert_base": dict(L=12, H=12, M=3072, o=768**2, f2=768 * 3072, qkv=3 * 768**2, kv=0, f1=768 * 3072, seq=128),
      "qwen2.5-0.5b": dict(L=24, H=14, M=4864, o=896**2, f2=896 * 4864, qkv=896**2, kv=2 * 128 * 896, f1=2 * 896 * 4864, seq=2048)}
KV_PRUNED = {("qwen2.5-0.5b", "FLAP", 0.7): 2 / 48, ("qwen2.5-0.5b", "structured (magnitude)", 0.7): 0.0}  # kv groups entirely removed (measured on the masks)


def arm(r):
    ab = r.get("abl")
    if ab == "gradual": return "gradual"  # ablation 8: gradual Wanda with fixed mask
    if isinstance(ab, str) and ab: return f"{_arm(r)} [{ab}]"  # ablation run (config key abl): separate arm
    return _arm(r)


def _arm(r):
    m = str(r.method)
    if m == "VCON+KD": return "VCON+KD (pure)" if r.kd_alpha >= 1 else "VCON+KD"
    if m == "standard+KD":
        if r.kd_hidden == r.kd_hidden and r.kd_hidden > 0: return "KD+hid (mixed)" if r.kd_alpha < 1 else "KD+hid"  # KD+hid = KD+act in the paper
        return "KD" if r.kd_alpha < 1 else "KD (pure)"
    if m == "oneshot" and any(r.get(k) == r.get(k) and r.get(k) for k in ("lr_ramp_epochs", "lr_ramp_steps")): return "std+ramp"  # implicit warm-up ablation
    return {"oneshot": "std", "vcon": "VCON"}.get(m, m)


def load(r):
    p = intervals_path(r.run_id, r.model)
    if not os.path.exists(p): return None
    d = pd.read_csv(p)
    return d.rename(columns={"val_loss": "val", "test_wiki_ppl": "test"}) if str(r.model).startswith("qwen") else d


def tokens_per_step(r):
    t = IO[r.model]["tok"]
    return r.micro_bs * r.accum * t if r.model.startswith("qwen") else r.batch_size * t


def _struct_frac(r):
    g = SG[r.model]; nh, nm = g["L"] * g["H"], g["L"] * g["M"]
    return int(r.level * nh + 1e-9) / nh, int(r.level * nm + 1e-9) / nm


def saving_per_step(r):
    """Saving per step valid in all steps (also during the VCON blend)."""
    f = IO[r.model]
    if r.method_name in UNSTR: return 6 * tokens_per_step(r) * f["all"] * r.level
    if r.method_name in STRUCT:
        g = SG[r.model]; pa, pm = _struct_frac(r)
        return 6 * tokens_per_step(r) * g["L"] * (g["o"] * pa + g["f2"] * pm)
    return 0.0


def saving_beta0_per_step(r):
    """structured / FLAP: additional saving of producers and attention, only in steps with the compressed model (beta = 0 or arm without VCON)."""
    if r.method_name not in STRUCT: return 0.0
    g = SG[r.model]; pa, pm = _struct_frac(r)
    kv = KV_PRUNED[(r.model, r.method_name, round(float(r.level), 4))] if g["kv"] else 0.0
    lin = 6 * tokens_per_step(r) * g["L"] * (g["qkv"] * pa + g["kv"] * kv + g["f1"] * pm)
    att = 12 * (tokens_per_step(r) // g["seq"]) * g["seq"] ** 2 * 64 * int(r.level * g["L"] * g["H"] + 1e-9)  # QK^T and AV of the removed heads, fwd+bwd
    return lin + att


def main():
    a = pd.read_csv(os.path.join(DER, "all_results.csv"))
    a = a[a.scheduler.astype(str).str.contains("const") & ~a.method.isin(["stochastic_swap", "output_mix"])].copy()  # closure arms: analysis/closure/
    a["arm"] = a.apply(arm, axis=1)
    runs = []
    for _, r in a.iterrows():
        d = load(r)
        if d is None or len(d) < 3: continue
        runs.append(dict(r=r, d=d))
    # mean time per interval (per step) for (model, method, arm, type), discarding anomalous intervals
    rows = []
    for x in runs:
        # differences of the cumulative time (interval_time_s of the ViT/BERT logs is shifted with respect to the evaluation intervals)
        r, d = x["r"], x["d"].assign(interval_time_s=lambda q: q.train_time_s.diff().fillna(q.train_time_s))
        pure = d[(d.interval_steps_beta_pos == 0) | (d.interval_steps_beta_pos == d.interval_steps)]
        for _, i in pure.iterrows():
            rows.append(dict(model=r.model, method=r.method_name, arm=r.arm, kind="pos" if i.interval_steps_beta_pos > 0 else "zero", run_id=r.run_id, tps=i.interval_time_s / i.interval_steps))
    I = pd.DataFrame(rows)
    I["med"] = I.groupby(["model", "method", "arm", "kind"]).tps.transform("median")
    I["ok"] = I.tps <= SOGLIA * I.med
    T = I.groupby(["model", "method", "arm", "kind"]).apply(lambda g: pd.Series(dict(n_intervals=len(g), n_discarded=int((~g.ok).sum()), time_per_step_s=g[g.ok].tps.mean(),
                                                                                  median_s=g.med.iloc[0])), include_groups=False).reset_index()
    T.round(5).to_csv(os.path.join(DER, "time_per_step.csv"), index=False)
    tau = {(t.model, t.method, t.arm, t.kind): t.time_per_step_s for t in T.itertuples()}
    # dense reference: counted cost per step of the Wanda std arm (dense in the implementation counter)
    fps = lambda d: d.flops.iloc[-1] / d.step.iloc[-1]
    dense = {x["r"].model: fps(x["d"]) for x in runs if x["r"].method_name == "Wanda" and x["r"].arm == "std" and x["r"].seed == 0}
    old = {}
    for x in runs:
        r = x["r"]
        if r.arm == "std" and r.method_name in STRUCT and r.seed == 0 and r.model in dense:
            s = dense[r.model] - fps(x["d"]); old[(r.model, r.method_name)] = s if s > 0.005 * dense[r.model] else 0.0  # saving already counted (zero rows)
    curves = []
    for x in runs:
        r, d = x["r"], x["d"]
        n_pos = d.interval_steps_beta_pos; n0 = d.interval_steps - n_pos
        t = np.cumsum(n_pos * tau.get((r.model, r.method_name, r.arm, "pos"), 0.0) + n0 * tau.get((r.model, r.method_name, r.arm, "zero"), np.nan))
        sv = saving_per_step(r) - old.get((r.model, r.method_name), 0.0)
        n0c = np.cumsum(n0)  # compressed-model steps up to every point
        d = d.assign(flops_soft=d.flops, flops=d.flops - d.step * sv - n0c * saving_beta0_per_step(r), tmod=t)
        if "beta" in d: d = d[~(d.beta > 0)]
        if r.arm == "gradual": d = d[d.density <= d.density.min() + 1e-4]  # ablation 8: only points at the final mask (analogue of beta = 0)
        c = d[["step", "flops", "flops_soft", "tmod", "val", "test"]].copy()
        for kk in ("model", "method_name", "arm", "seed", "run_id"): c[kk] = r[kk]
        c["higher"] = bool(r.higher_is_better); curves.append(c)
    C = pd.concat(curves).rename(columns={"method_name": "method"})
    ref = C[C.arm == "std"].groupby(["model", "method", "seed"]).agg(F=("flops", "max"), T=("tmod", "max"), S=("step", "max"))
    rows = []
    for (m, me, ar, s), c in C.groupby(["model", "method", "arm", "seed"]):
        if (m, me, s) not in ref.index: continue
        for cost, col, col_ref in (("flops", "flops", "F"), ("time", "tmod", "T"), ("steps", "step", "S")):
            for b in GRID:
                ok = c[c[col] <= b * ref.loc[(m, me, s), col_ref] + 1e-9]
                rows.append(dict(model=m, method=me, arm=ar, seed=s, cost=cost, budget=b, test=ok.test.iloc[-1] if len(ok) else np.nan, first_eval_over=bool(len(ok) == 0)))
    R = pd.DataFrame(rows)
    G = R.groupby(["model", "method", "cost", "budget", "arm"]).test.agg(["mean", "std", "count"]).reset_index()
    G.round(3).to_csv(os.path.join(DER, "equal_cost_table.csv"), index=False)
    C.round(4).to_csv(os.path.join(DER, "equal_cost_curves.csv"), index=False)
    print(f"{len(runs)} runs; discarded intervals: {int((~I.ok).sum())}/{len(I)}")
    print("relative saving of theoretical FLOPs (std, seed 0):")
    q = C[(C.arm == "std") & (C.seed == 0)].groupby(["model", "method"]).apply(lambda g: 1 - g.flops.max() / g.flops_soft.max(), include_groups=False)
    print(q.round(3).to_string())


if __name__ == "__main__":
    main()
