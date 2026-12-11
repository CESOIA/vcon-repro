#!/usr/bin/env python
"""Closure experiment E2: test metric of the dense model and of the compressed models right after compression, before any fine-tuning step
(calibration, FLAP bias compensation and scale initialisation included).
Source: the values logged by the main runs themselves, with the same evaluation function and test split (ViT/BERT: curve.json ->
acc_after_compression of the std runs; Qwen: wiki_ppl_pre of the std runs). Independent check (recompression + re-evaluation at seed 0):
scripts/model_sizes.py (column test_recomputed). Qwen values are deterministic (pretrained checkpoint, calibration with a fixed seed).
Output: results/derived/compression_baselines.csv"""
import csv, json, os, statistics as st
from common import RUNS, DER

LEVEL = {  # levels of the main table
    ("vit_s16", "LRD"): "0.85", ("vit_s16", "unstructured (magnitude)"): "0.85", ("vit_s16", "structured (magnitude)"): "0.80", ("vit_s16", "binary"): "1 bit",
    ("vit_s16", "FLAP"): "0.80", ("vit_s16", "Wanda"): "0.85", ("vit_s16", "SVD-LLM v2"): "0.85", ("vit_s16", "GPTQ-w1"): "1 bit",
    ("bert_base", "LRD"): "0.90", ("bert_base", "unstructured (magnitude)"): "0.90", ("bert_base", "structured (magnitude)"): "0.90", ("bert_base", "binary"): "1 bit",
    ("bert_base", "FLAP"): "0.90", ("bert_base", "Wanda"): "0.90", ("bert_base", "SVD-LLM v2"): "0.90", ("bert_base", "GPTQ-w1"): "1 bit",
    ("qwen2.5-0.5b", "LRD"): "0.70", ("qwen2.5-0.5b", "unstructured (magnitude)"): "0.85", ("qwen2.5-0.5b", "structured (magnitude)"): "0.70", ("qwen2.5-0.5b", "binary"): "1 bit",
    ("qwen2.5-0.5b", "FLAP"): "0.70", ("qwen2.5-0.5b", "Wanda"): "0.85", ("qwen2.5-0.5b", "SVD-LLM v2"): "0.70", ("qwen2.5-0.5b", "GPTQ-w1"): "1 bit",
}
CAL = {"LRD": "uncalibrated", "unstructured (magnitude)": "uncalibrated", "structured (magnitude)": "uncalibrated", "binary": "uncalibrated",
       "FLAP": "calibrated", "Wanda": "calibrated", "SVD-LLM v2": "calibrated", "GPTQ-w1": "calibrated"}
METRIC = {"vit_s16": "top1_acc_%", "bert_base": "acc_%", "qwen2.5-0.5b": "wikitext2_ppl"}
qwen = {r["run_id"]: r for r in csv.DictReader(open(os.path.join(RUNS, "qwen", "runs_qwen.csv")))}


def pre_ft(model, rid):
    if model == "qwen2.5-0.5b":
        return float(qwen[rid]["wiki_ppl_pre"])
    return float(json.load(open(os.path.join(RUNS, rid, "curve.json")))["acc_after_compression"])


rows = []
# dense models: ViT/BERT = dense starting model of each seed (OneCycle, without the 2000 validation examples); Qwen = pretrained (model_sizes.py)
for m, tag in (("vit_s16", "vit_s16_cifar100"), ("bert_base", "bert_base_qnli")):
    for s in (0, 1, 2):
        e = 10 if m == "vit_s16" else 3
        rid = f"baseline_{tag}_s{s}_e{e}_h2000"
        rows.append(dict(model=m, method="dense", calibration="", level="", seed=s, test=json.load(open(os.path.join(RUNS, rid, "curve.json")))["final"],
                         metric=METRIC[m], source_run=rid, note="dense starting checkpoint (fine-tuned, current weights)"))
# compressed without fine-tuning: std arm of the main table (the compression is identical in all arms)
for r in csv.DictReader(open(os.path.join(DER, "bestval_points.csv"))):
    if r["arm"] != "std": continue
    m = r["model"]
    rows.append(dict(model=m, method=r["method"], calibration=CAL[r["method"]], level=LEVEL[(m, r["method"])], seed=int(r["run_id"][-1]),
                     test=pre_ft(m, r["run_id"]), metric=METRIC[m], source_run=r["run_id"], note="Table I level"))
# Wanda levels of ablation 3 (the table level is already above)
for r in csv.DictReader(open(os.path.join(DER, "ablation_3_bestval.csv"))):
    if r["arm"] != "std": continue
    lv = float(r["level"]); m = r["model"]
    if f"{lv:.2f}" == LEVEL[(m, "Wanda")]: continue
    rows.append(dict(model=m, method="Wanda", calibration="calibrated", level=f"{lv:.2f}", seed=int(r["seed"]), test=pre_ft(m, r["run_id"]),
                     metric=METRIC[m], source_run=r["run_id"], note="ablation 3 level"))
keys = ["model", "method", "calibration", "level", "seed", "test", "metric", "source_run", "note"]
with open(os.path.join(DER, "compression_baselines.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
agg = {}
for r in rows: agg.setdefault((r["model"], r["method"], r["level"]), []).append(r["test"])
for k, v in agg.items():
    det = len(set(round(x, 3) for x in v)) == 1
    print(k, len(v), f"{st.mean(v):.3f}", "deterministic" if det else f"sd {st.stdev(v):.3f}")
