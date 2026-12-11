#!/usr/bin/env python
"""Collect every run of results/runs/ into results/derived/all_results.csv (one row per run): final metric, metric after compression,
cost (time, memory, FLOPs) and the training parameters read from its config.
ViT/BERT: results/runs/runs_vitbert.csv + <run>/curve.json; Qwen: results/runs/qwen/runs_qwen.csv."""
import glob, json, os
import pandas as pd
import yaml
from common import CONFIGS, RUNS, DER


def load_configs():
    cf = {}
    for f in sorted(glob.glob(os.path.join(CONFIGS, "**", "*.yaml"), recursive=True)):
        c = yaml.safe_load(open(f))
        assert c["id"] not in cf, c["id"]
        cf[c["id"]] = c
    return cf


CFG_COLS = ["batch_size", "micro_bs", "accum", "seq_len", "base_epochs", "base_lr", "wd", "lr_warmup_start", "warmup_epochs", "warmup",
            "warmup_steps", "mixup", "train_data", "calib_data", "n_calib", "lrd_method", "quant_method", "sched", "ema", "val_holdout",
            "q_epochs", "q_steps", "lr_ramp_epochs", "lr_ramp_steps", "abl", "beta_shape", "eval_every", "plateau", "vcon_granularity", "log_theory"]

NAMES = {  # technique -> (family, default initialisation method, calibrated by default, meaning of the level)
    "lrd": ("low-rank decomposition (LRD)", "truncated SVD", False, "ViT/BERT: rank; Qwen: fraction of parameters removed"),
    "lrdp": ("low-rank decomposition (LRD)", "truncated SVD", False, "fraction of parameters removed (uniform rank per matrix)"),
    "wanda": ("unstructured pruning", "Wanda", True, "sparsity per neuron"),
    "flap": ("calibrated structured pruning (MLP + heads)", "FLAP", True, "fraction of weights of the consumer layers (down_proj/fc2 and o_proj), soft cut"),
    "magnitude": ("unstructured pruning", "magnitude per neuron", False, "sparsity per neuron"),
    "structmag": ("structured pruning (MLP + heads)", "weight norm, global cut (FLAP structure, no calibration)", False, "fraction of weights of the consumer layers (down_proj/fc2 and o_proj), soft cut"),
    "binary": ("weight binarization", "vanilla binarization (scale = mean |w| per channel)", False, "1 = all layers binarized"),
}


def kd_cols(c, method):
    """KD: the config has a kd block; the method becomes 'standard+KD' or 'VCON+KD'."""
    k = c.get("kd") if isinstance(c, dict) else None
    if not k: return method, dict(kd_alpha=None, kd_tau=None, kd_hidden=None)
    return ("VCON+KD" if method == "vcon" else "standard+KD"), dict(kd_alpha=k.get("alpha", 1.0), kd_tau=k.get("tau", 1.0), kd_hidden=k.get("hidden", 0))


def describe(tech, lrd_method, quant_method, qwen):
    fam, init, cal, meaning = NAMES.get(tech, (tech, tech, False, ""))
    if tech in ("lrd", "lrdp"):
        m = lrd_method if isinstance(lrd_method, str) else ("svd-llm-v2" if (qwen or tech == "lrdp") else "svd")
        init, cal = ("SVD-LLM v2" if m == "svd-llm-v2" else "truncated SVD"), m == "svd-llm-v2"
    if tech == "binary" and quant_method == "gptq":
        init, cal = "GPTQ binarization", True
    return fam, init, "yes" if cal else "no", meaning


def vitbert_rows(cf):
    d = pd.read_csv(os.path.join(RUNS, "runs_vitbert.csv")).drop_duplicates("run_id", keep="last")
    rows = []
    for _, r in d.iterrows():
        c = cf.get(r.run_id, {})
        post = test_raw = None
        cj = os.path.join(RUNS, r.run_id, "curve.json")
        if os.path.exists(cj):
            j = json.load(open(cj)); post = j.get("acc_after_compression"); test_raw = j.get("test_raw")
        fam, init, cal, meaning = describe(r.technique, c.get("lrd_method"), c.get("quant_method"), False)
        dense = {"bert_base": 91.41, "vit_s16": 91.59}.get(r.model)  # dense model trained without the validation examples, seed 0
        rows.append(dict(protocol="ViT/BERT", atom=r.atom, run_id=r.run_id, model=r.model, dataset=r.dataset,
                         technique=r.technique, family=fam, init_method=init, calibrated=cal, level=r.ratio, level_meaning=meaning,
                         method=kd_cols(c, r.method)[0], **kd_cols(c, r.method)[1], seed=r.seed, dense_reference=dense, post_compression=post, final_metric=r.metric,
                         metric_name=r.metric_name, higher_is_better=True, final_metric_current_weights=test_raw,
                         epochs=r.epochs, total_steps=r.total_steps, lr=r.lr, qt=r.qt, theta_frozen=r.theta_frozen,
                         train_time_s=r.train_time_s, peak_mem_gb=r.peak_mem_gb, train_flops=r.train_flops,
                         **{k: c.get(k) for k in CFG_COLS}))
    return rows


def qwen_rows(cf):
    d = pd.read_csv(os.path.join(RUNS, "qwen", "runs_qwen.csv")).drop_duplicates("run_id", keep="last")
    rows = []
    for _, r in d.iterrows():
        c = cf.get(r.run_id, {})
        fam, init, cal, meaning = describe(r.technique, c.get("lrd_method"), c.get("quant_method"), True)
        if r.technique == "lrd": meaning = "fraction of parameters removed (uniform rank per matrix)"
        rows.append(dict(protocol="Qwen", atom=r.atom, run_id=r.run_id, model=r.model, dataset="wikitext2 (test)",
                         technique=r.technique, family=fam, init_method=init, calibrated=cal, level=r.ratio, level_meaning=meaning,
                         method=kd_cols(c, r.method)[0], **kd_cols(c, r.method)[1], seed=r.seed, dense_reference=13.02, post_compression=r.wiki_ppl_pre,
                         final_metric=r.wiki_ppl, metric_name="wiki_ppl", higher_is_better=False,
                         total_steps=r.steps, lr=r.lr, qt=r.qt, c4_ppl_pre=r.c4_ppl_pre, c4_ppl=r.c4_ppl,
                         train_time_s=r.train_time_s, peak_mem_gb=r.peak_mem_gb, train_flops=r.train_flops,
                         **{k: c.get(k) for k in CFG_COLS}))
    return rows


def mname(x):
    """Method name used in the paper: uncalibrated = structured, unstructured, LRD, binary; calibrated = FLAP, Wanda, SVD-LLM v2, GPTQ-w1."""
    if x.technique == "flap": return "FLAP"
    if x.technique == "wanda": return "Wanda"
    if x.technique == "magnitude": return "unstructured (magnitude)"
    if x.technique == "structmag": return "structured (magnitude)"
    if x.technique in ("lrd", "lrdp"): return "SVD-LLM v2" if x.init_method == "SVD-LLM v2" else "LRD"
    if x.technique == "binary": return "GPTQ-w1" if x.init_method == "GPTQ binarization" else "binary"
    return x.technique


def note(x):
    if x.method in ("standard+KD", "VCON+KD"): return ("VCON" if x.method == "VCON+KD" else "standard") + " + knowledge distillation (teacher = dense; teacher forward included in time and FLOPs)" + ("; logits + hidden states" if pd.notna(x.kd_hidden) and x.kd_hidden else "; logits only")
    if x.atom in ("A27", "V10", "A40", "V21", "A44"): return "scheduler ablation: OneCycle without EMA (same Q and dense model as the main protocol)"
    if isinstance(x.get("abl"), str) and x.get("abl"): return f"ablation {x.abl}"
    if pd.notna(x.get("lr_ramp_epochs")) or pd.notna(x.get("lr_ramp_steps")): return "ablation: standard with lr ramp of length Q (implicit warm-up control)"
    if str(x.atom).startswith("P0.1-baseline"): return "fine-tuned dense starting model"
    if x.method in ("stochastic_swap", "output_mix"): return f"closure experiment: {x.method}"
    return None


def main():
    cf = load_configs()
    df = pd.DataFrame(vitbert_rows(cf) + qwen_rows(cf))
    df["method_name"] = df.apply(mname, axis=1)
    df["calibration"] = df.calibrated.map({"yes": "calibrated", "no": "uncalibrated"})
    df["scheduler"] = df.apply(lambda x: x["sched"] if isinstance(x["sched"], str) and x["sched"] == "constant" else None, axis=1)
    df.loc[df["scheduler"].isna(), "scheduler"] = "onecycle"
    df.loc[(df["scheduler"] == "constant") & df["ema"].notna(), "scheduler"] = "constant+EMA"
    # in VCON runs the accuracy "after compression" is measured at beta = 1 (dense model): the value of the matching std run is used
    key = ["model", "dataset", "technique", "level", "seed", "init_method"]
    std = df[df.method == "oneshot"].drop_duplicates(key).set_index(key).post_compression
    df["post_compression_source"] = "measured"
    for i, x in df[df.method.isin(["vcon", "VCON+KD", "stochastic_swap"]) & (df.protocol == "ViT/BERT")].iterrows():
        k = tuple(x[c] for c in key)
        v = std.get(k) if k in std.index else None
        df.at[i, "post_compression"] = v
        df.at[i, "post_compression_source"] = "from the matching standard run" if v is not None and pd.notna(v) else "N/A"
    df["gap_from_dense"] = df.apply(lambda x: (x.dense_reference - x.final_metric) if x.higher_is_better and pd.notna(x.dense_reference) else (x.final_metric / x.dense_reference if pd.notna(x.dense_reference) and not x.higher_is_better else None), axis=1)
    df["gap_meaning"] = df.higher_is_better.map({True: "accuracy points lost relative to the dense model", False: "perplexity ratio relative to the dense model"})
    df["note"] = df.apply(note, axis=1)
    lead = ["protocol", "atom", "run_id", "model", "dataset", "technique", "method_name", "calibration", "family", "init_method", "calibrated", "level", "level_meaning",
            "method", "kd_alpha", "kd_tau", "kd_hidden", "seed", "dense_reference", "post_compression", "post_compression_source", "final_metric", "final_metric_current_weights", "metric_name", "higher_is_better",
            "gap_from_dense", "gap_meaning", "scheduler", "epochs", "total_steps", "batch_size", "micro_bs", "accum", "seq_len", "lr", "base_lr",
            "base_epochs", "wd", "lr_warmup_start", "warmup_epochs", "warmup", "warmup_steps", "mixup", "ema", "val_holdout", "qt", "q_epochs", "q_steps",
            "lr_ramp_epochs", "lr_ramp_steps", "abl", "beta_shape", "theta_frozen", "vcon_granularity", "train_data", "calib_data", "n_calib", "lrd_method", "quant_method", "train_time_s", "peak_mem_gb",
            "train_flops", "c4_ppl_pre", "c4_ppl", "note"]
    df = df[[c for c in lead if c in df.columns]]
    df = df.sort_values(["model", "dataset", "technique", "level", "method", "seed", "run_id"], kind="stable")
    for c in ["epochs", "total_steps", "batch_size", "micro_bs", "accum", "seq_len", "base_epochs", "warmup_steps", "val_holdout", "q_steps", "n_calib", "seed"]:
        if c in df: df[c] = pd.to_numeric(df[c], errors="coerce").round().astype("Int64")
    for c in ["post_compression", "final_metric", "final_metric_current_weights", "gap_from_dense", "train_time_s", "peak_mem_gb", "c4_ppl_pre", "c4_ppl",
              "level", "dense_reference"]:
        if c in df: df[c] = pd.to_numeric(df[c], errors="coerce").round(4)
    df.to_csv(os.path.join(DER, "all_results.csv"), index=False)
    print(df.shape); print(df.groupby(["protocol", "model", "method"]).size().to_string())


if __name__ == "__main__":
    main()
