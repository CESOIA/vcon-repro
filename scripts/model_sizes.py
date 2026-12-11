#!/usr/bin/env python
"""Parameters and sizes of the dense and compressed models (closure experiment E4), plus an independent check of the pre-fine-tuning
metrics (E2) at seed 0.

For every model and technique (levels of the main table) the compressed model is rebuilt with the pipeline of the std arm (config of the
std run at seed 0), without fine-tuning. Columns:
  total_params      parameters stored by the model as it comes out of the compression (soft masks: unchanged shapes; LRD: factors)
  nonzero_or_effective_params  non-zero parameters (unstructured pruning) or effective ones (LRD: factors; structured/FLAP: live rows and
                    columns, including the producer rows that only feed removed channels; binary: all weights)
  size_theory_mb    theoretical weight size: 16-bit floats, binary weights 1 bit + 16-bit per-channel scales, unstructured pruning = non-zero
                    values only at 16 bit (indices excluded, reported separately in index_bitmask_mb as a 1-bit mask per element)
  ckpt_mb           real size of torch.save(state_dict) of the compressed model as used in training (fp32, soft masks)
  test_recomputed   test metric of the compressed model without fine-tuning
Masks are applied without changing matrix shapes: the counts do not imply real speed-ups or memory savings.

    python scripts/model_sizes.py [--only vit_s16|bert_base|qwen]   ->  $VCON_RUNS/model_sizes.csv"""
import argparse, csv, json, os, sys, tempfile
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "scripts"))
RUNS = os.environ.get("VCON_RUNS", os.path.join(REPO, "runs"))
import torch, yaml
LEVEL = {"vit_s16": {"LRD": "0.85", "unstructured (magnitude)": "0.85", "structured (magnitude)": "0.80", "binary": "1 bit", "FLAP": "0.80", "Wanda": "0.85", "SVD-LLM v2": "0.85", "GPTQ-w1": "1 bit"},
         "bert_base": {"LRD": "0.90", "unstructured (magnitude)": "0.90", "structured (magnitude)": "0.90", "binary": "1 bit", "FLAP": "0.90", "Wanda": "0.90", "SVD-LLM v2": "0.90", "GPTQ-w1": "1 bit"},
         "qwen2.5-0.5b": {"LRD": "0.70", "unstructured (magnitude)": "0.85", "structured (magnitude)": "0.70", "binary": "1 bit", "FLAP": "0.70", "Wanda": "0.85", "SVD-LLM v2": "0.70", "GPTQ-w1": "1 bit"}}
METHOD = {"lrd": "LRD", "lrdp": "LRD", "magnitude": "unstructured (magnitude)", "structmag": "structured (magnitude)", "binary": "binary",
          "flap": "FLAP", "wanda": "Wanda"}


def method_name(c):
    m = METHOD[c["technique"]]
    if m == "LRD" and (c.get("lrd_method") == "svd-llm-v2" or (c["technique"] == "lrd" and c.get("lrd_method", "svd-llm-v2") == "svd-llm-v2")): return "SVD-LLM v2"
    if m == "binary" and c.get("quant_method") == "gptq": return "GPTQ-w1"
    return m


def std_configs():
    """(model, method) -> config of the std run at seed 0 in the main table."""
    out = {}
    for r in csv.DictReader(open(os.path.join(REPO, "configs", "index.csv"))):
        if r["group"] != "main" or not r["run_id"].endswith("_s0"): continue
        c = yaml.safe_load(open(os.path.join(REPO, r["config"])))
        if c["method"] == "oneshot" and not c.get("kd"):
            out[(r["model"], method_name(c))] = (r["config"], c)
    return out


# ---------------------------------------------------------------- compression (same pipeline as the std runs)
def compress_vitbert(cfg):
    from vcon import data as D
    from vcon.engine import SPECS, build_model, evaluate
    from train import compress, baseline_path, DATA
    data = D.load_qnli(DATA) if cfg["dataset"] == "qnli" else D.load_cifar100(DATA)
    tr, te = data["train"], data["test"]
    n_v = cfg["val_holdout"]; tr = (tr[0][:-n_v], tr[1][:-n_v])
    model = build_model(cfg["model"], cfg["seed"])
    model.load_state_dict(torch.load(baseline_path(cfg)))
    if cfg["method"] != "dense":
        compress(model, SPECS[cfg["model"]]["mgr"](model), cfg, tr, cfg["method"])
    return model, evaluate(model, cfg["model"], te[0].cuda(), te[1].cuda())


def compress_qwen(cfg):
    from transformers import AutoTokenizer
    from transformersurgeon import Qwen2CompressionSchemesManager, Qwen2ForCausalLMCompress
    from transformersurgeon.calibration import wikitext2_loader
    from vcon.ppl import perplexity
    NAME = "Qwen/Qwen2.5-0.5B"; LIN = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
    torch.manual_seed(cfg["seed"])
    tok = AutoTokenizer.from_pretrained(NAME)
    model = Qwen2ForCausalLMCompress.from_pretrained(NAME, torch_dtype=torch.float32).cuda()
    if cfg["method"] != "dense":  # literal copy of the non-VCON branch of scripts/train_lm.py
        mgr = Qwen2CompressionSchemesManager(model)
        if cfg["technique"] in ("flap", "structmag"):
            mgr.set("channel_pruning", "ratio", cfg["ratio"], criteria=["mlp.down_proj", "self_attn.o_proj"])
            mgr.set("channel_pruning", "group_size", 64, criteria="self_attn.o_proj")
            mgr.set("channel_pruning", "rank_group", "attn", criteria="self_attn.o_proj")
            mgr.set("channel_pruning", "rank_group", "mlp", criteria="mlp.down_proj")
            if cfg["technique"] == "structmag":
                mgr.set("channel_pruning", "method", "magnitude", criteria=["mlp.down_proj", "self_attn.o_proj"])
        for c in ([] if cfg["technique"] in ("flap", "flapm", "structmag") else LIN):
            if cfg["technique"] == "lrd":
                w = model.get_submodule(f"model.layers.0.{c}").weight
                mgr.set("lrd", "method", cfg.get("lrd_method", "svd-llm-v2"), criteria=c)
                mgr.set("lrd", "rank", int((1 - cfg["ratio"]) * w.shape[0] * w.shape[1] / (w.shape[0] + w.shape[1])), criteria=c)
            elif cfg["technique"] == "binary":
                mgr.set("quantization", "precision", "binary", criteria=c)
                mgr.set("quantization", "granularity", "per_channel", criteria=c)
                mgr.set("quantization", "qat", True, criteria=c)
                if cfg.get("quant_method"): mgr.set("quantization", "method", cfg["quant_method"], criteria=c)
            else:
                mgr.set("unstructured_pruning", "method", "magnitude" if cfg["technique"] == "magnitude" else "wanda", criteria=c)
                mgr.set("unstructured_pruning", "ratio", cfg["ratio"], criteria=c)
                mgr.set("unstructured_pruning", "granularity", "neuron", criteria=c)
        assert cfg.get("calib_data", "wiki") == "wiki"
        mgr.set_calibration_data(wikitext2_loader(tok, 256, 2048, seed=0))
        mgr.apply(hard=False, criteria=LIN, device="cuda", offload_to_cpu=False, show_progress=False)
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model, perplexity(model, tok)


# ---------------------------------------------------------------- counts
ARCH = {  # MLP (producers, consumer), attention (q, k, v, o), head_dim
    "vit_s16": dict(mlp=(["mlp.fc1"], "mlp.fc2"), attn=("attention.q_proj", "attention.k_proj", "attention.v_proj", "attention.o_proj"), hd=64),
    "bert_base": dict(mlp=(["intermediate.dense"], "output.dense"), attn=("attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense"), hd=64),
    "qwen2.5-0.5b": dict(mlp=(["mlp.gate_proj", "mlp.up_proj"], "mlp.down_proj"), attn=("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"), hd=64),
}


def layer_list(model):
    for n in ("vit.encoder.layer", "vit.layers", "bert.encoder.layer", "model.layers"):
        try:
            return n, model.get_submodule(n)
        except AttributeError:
            continue
    raise RuntimeError


def lin_params(m):
    """Parameters stored by a LinearCompressed as it comes out of the compression (weight, bias, LRD factor, binary scale)."""
    stored = m.weight.numel() + (m.bias.numel() if m.bias is not None else 0)
    if m.linear_V is not None:
        stored += m.linear_V.weight.numel() + (m.linear_V.bias.numel() if m.linear_V.bias is not None else 0)
    if getattr(m, "bin_scale", None) is not None:
        stored += m.bin_scale.numel()
    return stored


def count(model, name, technique):
    """Counts for the whole model and for the compressed layers only."""
    A = ARCH[name]
    lname, layers = layer_list(model)
    comp_names = set()
    tot = sum(p.numel() for p in model.parameters()) + sum(b.numel() for n_, b in model.named_buffers() if n_.endswith("bin_scale"))
    eff_comp = stored_comp = nnz_comp = 0; idx_bits = 0; bin_w = bin_s = 0
    for li, L in enumerate(layers):
        mods = {k: L.get_submodule(k) for k in A["mlp"][0] + [A["mlp"][1]] + list(A["attn"])}
        for k, m in mods.items(): comp_names.add(f"{lname}.{li}.{k}")
        # live channels from the consumers (non-zero columns)
        cons = mods[A["mlp"][1]]; col_alive = (cons.weight.detach().abs().amax(0) > 0) if cons.linear_V is None else torch.ones(cons.in_features, dtype=torch.bool, device=cons.weight.device)
        o = mods[A["attn"][3]]; ocol = (o.weight.detach().abs().amax(0) > 0) if o.linear_V is None else torch.ones(o.in_features, dtype=torch.bool, device=o.weight.device)
        hd = A["hd"]; nh = o.in_features // hd; head_alive = ocol.reshape(nh, hd).any(1)
        q, k, v = (mods[x] for x in A["attn"][:3]); nkv = k.out_features // hd; grp = nh // nkv
        kv_alive = head_alive.reshape(nkv, grp).any(1)
        for key, m in mods.items():
            st = lin_params(m); stored_comp += st
            nz = int((m.weight != 0).sum()) + (int((m.linear_V.weight != 0).sum()) if m.linear_V is not None else 0) + (m.bias.numel() if m.bias is not None else 0)
            nnz_comp += nz
            if technique in ("flap", "structmag"):
                b = m.bias.numel() if m.bias is not None else 0
                if key in A["mlp"][0]:      # MLP producers: only the rows of live channels
                    e = int(col_alive.sum()) * m.in_features + (int(col_alive.sum()) if b else 0)
                elif key == A["mlp"][1]:    # MLP consumer: live columns
                    e = m.out_features * int(col_alive.sum()) + b
                elif key == A["attn"][0]:   # q: live heads
                    e = int(head_alive.sum()) * hd * (m.in_features + (1 if b else 0))
                elif key in A["attn"][1:3]: # k, v: kv heads with at least one live q (GQA)
                    e = int(kv_alive.sum()) * hd * (m.in_features + (1 if b else 0))
                else:                        # o: columns of the live heads
                    e = m.out_features * int(head_alive.sum()) * hd + b
                eff_comp += e
            elif technique in ("magnitude", "wanda"):
                eff_comp += nz; idx_bits += m.weight.numel()
            elif technique == "binary":
                eff_comp += st; bin_w += m.weight.numel(); bin_s += m.bin_scale.numel()
            else:  # dense, LRD/SVD-LLM v2: stored factors
                eff_comp += st
    other = tot - stored_comp
    if technique == "binary":
        bits = (other + (stored_comp - bin_w - bin_s)) * 16 + bin_w * 1 + bin_s * 16
    else:
        bits = (other + eff_comp) * 16
    return dict(total_params=tot, compressed_layers_params_stored=stored_comp, nonzero_or_effective_params=other + eff_comp,
                compressed_layers_effective=eff_comp, uncompressed_params=other, nnz_compressed_layers=nnz_comp,
                size_theory_mb=bits / 8 / 1e6, index_bitmask_mb=idx_bits / 8 / 1e6)


def ckpt_mb(model):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "ckpt.pt"); torch.save(model.state_dict(), p); return os.path.getsize(p) / 1e6


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only"); a = ap.parse_args()
    runs = std_configs(); rows = []
    jobs = [("vit_s16", "dense", None), ("bert_base", "dense", None), ("qwen2.5-0.5b", "dense", None)] + [(m, meth, p) for (m, meth), p in sorted(runs.items())]
    for m, meth, p in jobs:
        if a.only and a.only not in m: continue
        if p:
            cfg = runs[(m, meth)][1]
        else:
            cfg = dict(model=m, method="dense", seed=0, technique="dense", dataset="cifar100" if m == "vit_s16" else "qnli", base_epochs=10 if m == "vit_s16" else 3, val_holdout=2000)
        model, metric = (compress_qwen if m.startswith("qwen") else compress_vitbert)(cfg)
        c = count(model, m, cfg.get("technique", "dense") if meth != "dense" else "dense")
        row = dict(model=m, method=meth, level=LEVEL[m].get(meth, ""), seed=0 if not m.startswith("qwen") else "n/a (deterministic)", source_config=p or "dense",
                   **c, ckpt_mb=ckpt_mb(model), test_recomputed=metric,
                   bits="float 16; binary weights 1 bit + per-channel scale 16 bit" + ("; sparse indices excluded (see index_bitmask_mb)" if cfg.get("technique") in ("magnitude", "wanda") else ""))
        rows.append(row); print(json.dumps(row), flush=True)
        del model; torch.cuda.empty_cache()
    os.makedirs(RUNS, exist_ok=True)
    out = os.path.join(RUNS, "model_sizes.csv" if not a.only else f"model_sizes_{a.only}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
