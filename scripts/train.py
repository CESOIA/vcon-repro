#!/usr/bin/env python
"""Train one ViT-S/16 (CIFAR-100) or BERT-base (QNLI) run from a YAML config.

    python scripts/train.py --config configs/main/vit_s16/a31_vit_mag85_std_s0.yaml
    python scripts/train.py --config <cfg> --probe START WARM MEASURE --probe-tag TAG   # peak-memory probe (no evaluation)
    python scripts/train.py --config <cfg> --selftest                                    # checks of stochastic_swap / output_mix
    python scripts/train.py --config <cfg> --stop-at-step N                              # verification: stop after N steps

method: dense (fine-tunes the dense starting model and saves it), oneshot (std, also KD / KD+act with a `kd` block),
vcon (also VCON+KD), stochastic_swap, output_mix. A compressed run needs the dense checkpoint of its seed: if it is missing it is
trained first (same recipe as configs/dense/).
Outputs: $VCON_RUNS/<id>/{curve.json, intervals.csv, theory.npz} and one row in $VCON_RUNS/runs_vitbert.csv."""
import argparse, csv, json, os, sys
import yaml
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, REPO)
DATA = os.environ.get("VCON_DATA", os.path.join(REPO, "data"))
CKPT = os.environ.get("VCON_CKPT", os.path.join(REPO, "checkpoints"))
RUNS = os.environ.get("VCON_RUNS", os.path.join(REPO, "runs"))
import torch
import torch.nn.functional as F
from vcon import data as D
from vcon.engine import SPECS, build_model, inputs, evaluate, configure, train
from vcon.cost import FlopsModel
from vcon.swap import SwapController

COLS = ["atom", "run_id", "model", "dataset", "technique", "ratio", "method", "seed", "qt", "total_steps",
        "metric", "metric_name", "train_time_s", "peak_mem_gb", "train_flops", "theta_frozen", "epochs", "lr"]


def baseline_path(cfg):
    h = f"_h{cfg['val_holdout']}" if cfg.get("val_holdout") else ""  # dense model trained without the validation examples
    return os.path.join(CKPT, f"{cfg['model']}_{cfg['dataset']}_s{cfg['seed']}_e{cfg['base_epochs']}{h}.pt")


def dense_config(cfg):
    """Config of the dense starting model of a compressed run (OneCycle, no EMA, same batch / wd / mixup, without the validation examples)."""
    hs = f"_h{cfg['val_holdout']}" if cfg.get("val_holdout") else ""
    return dict(cfg, id=f"baseline_{cfg['model']}_{cfg['dataset']}_s{cfg['seed']}_e{cfg['base_epochs']}{hs}", method="dense",
                epochs=cfg["base_epochs"], atom="P0.1-baseline", lr=cfg.get("base_lr", cfg["lr"]), technique="none", ratio=0,
                sched=None, ema=None, eval_steps=None, q_epochs=None, eval_raw=False, kd=None)


def append_row(row):
    os.makedirs(RUNS, exist_ok=True); p = os.path.join(RUNS, "runs_vitbert.csv")
    new = not os.path.exists(p)
    with open(p, "a", newline="") as f:
        w = csv.DictWriter(f, COLS)
        if new: w.writeheader()
        w.writerow(row)


def compress(model, manager, cfg, tr, method):
    """Compression as in the paper runs (calibration on the first n_calib training examples). Returns (criteria, vcon, gradual)."""
    sp = SPECS[cfg["model"]]; crit = sp["targets"]
    vcon = method in ("vcon", "stochastic_swap")
    configure(manager, cfg["model"], cfg["technique"], cfg["ratio"], method, cfg.get("flap_pools", False))
    lm = cfg.get("lrd_method")  # optional: calibrated LRD (svd-llm-v2); default truncated SVD
    qm = cfg.get("quant_method")  # optional: calibrated binarization (gptq); default vanilla
    calibrated = lm not in (None, "svd") or qm == "gptq" or cfg["technique"] in ("flap", "flapm", "wanda", "structmag")
    if lm:
        for c in crit: manager.set("lrd", "method", lm, criteria=c)
    if qm:
        for c in crit: manager.set("quantization", "method", qm, criteria=c)
    gradual = None
    if calibrated:
        from torch.utils.data import DataLoader
        xb = tr[0][:cfg.get("n_calib", 256)].cuda()
        if sp["text"]:
            rows = [{k: v[0].cpu() for k, v in inputs(cfg["model"], xb[i:i + 1]).items()} for i in range(len(xb))]
        else:
            rows = [dict(pixel_values=x) for x in D.preprocess(xb).cpu()]
        manager.set_calibration_data(DataLoader(rows, batch_size=32, shuffle=False))
    if vcon:  # calibrate before wrapping the modules (framework limitation: hooks do not find modules already wrapped by VCON)
        if calibrated: manager.run_calibration(criteria=crit, device="cuda", offload_to_cpu=False, show_progress=False)
        manager.init_vcon(criteria=crit)
        if calibrated:
            for scheme in manager.iter_filtered(criteria=crit): scheme.apply(hard=False)
        else:
            manager.apply(hard=False, criteria=crit)
    elif calibrated:
        if cfg.get("gradual"):  # ablation 8: gradual Wanda with fixed mask
            from vcon.gradual import GradualMask
            gradual = GradualMask(manager, crit)
        manager.apply(hard=False, criteria=crit, device="cuda", offload_to_cpu=False, show_progress=False)
        if gradual is not None: gradual.check()
    else:
        manager.apply(hard=False, criteria=crit)
    if vcon:
        if cfg.get("theta_frozen", True):
            manager.freeze_uncompressed_vcon()
        manager.set_vcon_beta(1.0)
    return crit, vcon, gradual


def run_one(cfg, tr, te, probe=None, selftest=False):
    va = None
    if cfg.get("val_holdout"):  # last n training examples as validation, removed from training (also for the dense starting model)
        n_v = cfg["val_holdout"]; va = (tr[0][-n_v:], tr[1][-n_v:]); tr = (tr[0][:-n_v], tr[1][:-n_v])
    out = os.path.join(RUNS, cfg["id"]); os.makedirs(out, exist_ok=probe is not None or selftest)  # never overwrite a finished run
    model = build_model(cfg["model"], cfg["seed"])
    method = cfg["method"]
    sp = SPECS[cfg["model"]]
    manager = sp["mgr"](model)
    if method != "dense":
        model.load_state_dict(torch.load(baseline_path(cfg)))
    swap = method == "stochastic_swap"
    omix_on = method == "output_mix"  # output_mix: the trained network is compressed exactly as in the std arm
    vcon, gradual, crit = False, None, sp["targets"]
    if method != "dense":
        crit, vcon, gradual = compress(model, manager, cfg, tr, method)
    if selftest:
        return omix_selftest(model, cfg, tr, te) if omix_on else swap_selftest(model, manager, cfg, tr, te, crit)
    base_acc = evaluate(model, cfg["model"], te[0].cuda(), te[1].cuda())
    print(f"[{cfg['id']}] accuracy after compression (before fine-tuning): {base_acc:.2f}")
    # FLOPs model in the final state (beta = 0 for VCON): effective dimensions from block_b
    flops = FlopsModel(model, inputs(cfg["model"], tr[0][:8].cuda()), sp["tokens"], cfg.get("theta_frozen", True),
                       set_beta=manager.set_vcon_beta if vcon else None)
    teacher, tflops = None, 0.0
    if cfg.get("kd"):  # teacher = fine-tuned dense model (same starting checkpoint); cost = forward only (1/3 of fwd+bwd per sample)
        teacher = build_model(cfg["model"], cfg["seed"]); teacher.load_state_dict(torch.load(baseline_path(cfg))); teacher = teacher.cuda().eval()
        for q in teacher.parameters(): q.requires_grad_(False)
        fm_t = FlopsModel(teacher, inputs(cfg["model"], tr[0][:8].cuda()), sp["tokens"], True)
        tflops = fm_t.step_flops_per_sample(None) / 3
    holder, ofl = None, 0.0
    if omix_on:  # original network = dense starting model, frozen, in train mode like the original branch of VCON; cost = forward only
        from vcon.omix import OrigHolder
        o_ = build_model(cfg["model"], cfg["seed"]); o_.load_state_dict(torch.load(baseline_path(cfg))); o_ = o_.cuda().train()
        for q in o_.parameters(): q.requires_grad_(False)
        ofl = FlopsModel(o_, inputs(cfg["model"], tr[0][:8].cuda()), sp["tokens"], True).step_flops_per_sample(None) / 3
        holder = OrigHolder(o_); del o_
    assert not cfg.get("gradual") or gradual is not None, "gradual: one-shot Wanda only"
    curve, cost = train(model, manager, cfg, tr, te, out, flops, vcon, va, teacher, tflops, gradual=gradual, swap=swap, probe=probe, omix=holder, ofl=ofl)
    if holder is not None: holder.release()
    if probe:
        return cost
    del teacher
    if vcon: manager.cancel_vcon(keep_block_b=True)
    final = evaluate(model, cfg["model"], te[0].cuda(), te[1].cuda())
    test_raw = final
    if "test_ema" in cost: final = cost["test_ema"]  # main metric with EMA; current weights in curve.json
    if method == "dense":
        os.makedirs(os.path.dirname(baseline_path(cfg)), exist_ok=True)
        torch.save(model.state_dict(), baseline_path(cfg))
    with open(os.path.join(out, "curve.json"), "w") as f:
        json.dump(dict(cfg=cfg, acc_after_compression=base_acc, curve=curve, final=final, test_raw=test_raw, cost=cost), f, indent=1)
    append_row(dict(atom=cfg.get("atom", ""), run_id=cfg["id"], model=cfg["model"], dataset=cfg["dataset"],
                    technique=cfg.get("technique", "none"), ratio=cfg.get("ratio", 0), method=method, seed=cfg["seed"],
                    qt=cfg.get("q_epochs", "") if (vcon or omix_on) else "", total_steps=cost["steps"], metric=round(final, 3),
                    metric_name="top1_acc", train_time_s=round(cost["train_time_s"], 1), peak_mem_gb=round(cost["peak_mem_gb"], 2),
                    train_flops=f"{cost['train_flops']:.4e}", theta_frozen=cfg.get("theta_frozen", True) if vcon else "",
                    epochs=cfg["epochs"], lr=cfg["lr"]))
    print(f"[{cfg['id']}] FINAL top1={final:.2f}  time={cost['train_time_s']:.0f}s  mem={cost['peak_mem_gb']:.1f}GB  flops={cost['train_flops']:.3e}")
    return final


def _logits(m, x):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        return m(**x).logits.float()


def swap_selftest(model, manager, cfg, tr, te, crit):
    """stochastic_swap checks: z = 0 -> dense model; z = 1 -> independent one-shot compressed model; realised fraction of z = 1 vs alpha_t;
    block_a executed during the transition and never after Q; grad None on unselected block_b."""
    import numpy as np
    res = {}
    sw = SwapController(model, 100, cfg["seed"])
    x = inputs(cfg["model"], te[0][:16].cuda())
    model.eval()
    sw.all_original(); l0 = _logits(model, x)
    dense = build_model(cfg["model"], cfg["seed"]); dense.load_state_dict(torch.load(baseline_path(cfg))); dense.eval()
    res["z0_vs_dense_maxabs"] = (l0 - _logits(dense, x)).abs().max().item(); del dense
    sw.all_compressed(); l1 = _logits(model, x)
    m2 = build_model(cfg["model"], cfg["seed"]); m2.load_state_dict(torch.load(baseline_path(cfg)))
    mg2 = SPECS[cfg["model"]]["mgr"](m2); compress(m2, mg2, cfg, tr, "oneshot")
    m2.eval(); l2 = _logits(m2, x)
    res["z1_vs_compressed_maxabs"] = (l1 - l2).abs().max().item(); res["logit_scale"] = l2.abs().max().item()
    res["z1_vs_compressed_argmax_agree"] = (l1.argmax(-1) == l2.argmax(-1)).float().mean().item(); del m2
    g = SwapController(model, 4500, cfg["seed"]); fr = []
    for t in range(0, 4500):
        z = torch.rand(len(g.blocks), generator=g.gen) < g.alpha(t); fr.append((g.alpha(t), z.float().mean().item()))
    a = np.array(fr); res["frac_vs_alpha_bins"] = [(round(a[k:k+450, 0].mean(), 3), round(a[k:k+450, 1].mean(), 3)) for k in range(0, 4500, 450)]
    calls = {"n": 0}
    hs = [b.block_a.register_forward_hook(lambda *a_: calls.__setitem__("n", calls["n"] + 1)) for b in sw.blocks]
    model.train(); xt = inputs(cfg["model"], tr[0][:8].cuda()); yt = tr[1][:8].cuda()
    def step_(t):
        model.zero_grad(set_to_none=True); z = sw.draw(t)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            F.cross_entropy(model(**xt).logits.float(), yt).backward()
        return z
    calls["n"] = 0; z = step_(50)
    res["transition_blocka_calls"] = calls["n"]; res["transition_n_z0"] = int((~z).sum())
    res["unselected_blockb_grad_none"] = all(all(p_.grad is None for p_ in b.block_b.parameters()) for b, zi in zip(sw.blocks, z.tolist()) if not zi)
    res["selected_blockb_has_grad"] = all(any(p_.grad is not None for p_ in b.block_b.parameters() if p_.requires_grad) for b, zi in zip(sw.blocks, z.tolist()) if zi)
    calls["n"] = 0
    for t in (100, 101, 150): step_(t)
    res["after_Q_blocka_calls"] = calls["n"]
    for h in hs: h.remove()
    res["passed"] = bool(res["z0_vs_dense_maxabs"] == 0 and res["z1_vs_compressed_maxabs"] == 0 and res["after_Q_blocka_calls"] == 0
                         and res["transition_blocka_calls"] == res["transition_n_z0"]
                         and res["unselected_blockb_grad_none"] and res["selected_blockb_has_grad"])
    return res


def omix_selftest(model, cfg, tr, te):
    """output_mix checks: alpha = 0 -> dense; alpha = 1 -> compressed; intermediate alpha -> exact combination; networks executed only
    when needed; gradient only on the compressed network."""
    from vcon.omix import mix_logits
    res = {}
    orig = build_model(cfg["model"], cfg["seed"]); orig.load_state_dict(torch.load(baseline_path(cfg))); orig = orig.cuda().eval()
    for q in orig.parameters(): q.requires_grad_(False)
    dense = build_model(cfg["model"], cfg["seed"]); dense.load_state_dict(torch.load(baseline_path(cfg))); dense = dense.cuda().eval()
    model.eval(); x = inputs(cfg["model"], te[0][:16].cuda())
    calls = {"o": 0, "m": 0}
    h1 = orig.register_forward_hook(lambda *a: calls.__setitem__("o", calls["o"] + 1))
    h2 = model.register_forward_hook(lambda *a: calls.__setitem__("m", calls["m"] + 1))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ld, lc = dense(**x).logits.float(), model(**x).logits.float()
        calls.update(o=0, m=0); l0 = mix_logits(model, orig, x, 0.0); res["alpha0_calls_orig_comp"] = (calls["o"], calls["m"])
        calls.update(o=0, m=0); l1 = mix_logits(model, None, x, 1.0); res["alpha1_calls_orig_comp"] = (calls["o"], calls["m"])
        calls.update(o=0, m=0); lh = mix_logits(model, orig, x, 0.3); res["alpha03_calls_orig_comp"] = (calls["o"], calls["m"])
    res["alpha0_vs_dense_maxabs"] = (l0 - ld).abs().max().item()
    res["alpha1_vs_compressed_maxabs"] = (l1 - lc).abs().max().item()
    res["alpha03_vs_combination_maxabs"] = (lh - (0.7 * ld + 0.3 * lc)).abs().max().item(); res["logit_scale"] = ld.abs().max().item()
    model.train(); orig.train(); xt = inputs(cfg["model"], tr[0][:8].cuda()); yt = tr[1][:8].cuda(); model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        F.cross_entropy(mix_logits(model, orig, xt, 0.3), yt).backward()
    tp = [p for p in model.parameters() if p.requires_grad]
    res["comp_params_with_grad"] = f"{sum(p.grad is not None for p in tp)}/{len(tp)}"
    res["orig_params_grad_none"] = all(p.grad is None and not p.requires_grad for p in orig.parameters())
    h1.remove(); h2.remove()
    res["passed"] = bool(res["alpha0_vs_dense_maxabs"] == 0 and res["alpha1_vs_compressed_maxabs"] == 0 and res["alpha03_vs_combination_maxabs"] < 1e-4
                         and res["alpha0_calls_orig_comp"] == (1, 0) and res["alpha1_calls_orig_comp"] == (0, 1)
                         and all(p.grad is not None for p in tp) and res["orig_params_grad_none"])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--id", help="override run id")
    ap.add_argument("--probe", nargs=3, type=int, metavar=("START", "WARM", "MEASURE"))
    ap.add_argument("--probe-tag", default="")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--stop-at-step", type=int, help="verification: stop after this optimisation step")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.id: cfg["id"] = a.id
    if a.stop_at_step: cfg["stop_at_step"] = a.stop_at_step; cfg["id"] = f"{cfg['id']}_stop{a.stop_at_step}"
    data = D.load_qnli(DATA) if cfg["dataset"] == "qnli" else D.load_cifar100(DATA)
    tr, te = data["train"], data["test"]
    # dense starting model (fine-tuning of the pretrained checkpoint) needed by every compressed run
    if cfg["method"] != "dense" and not os.path.exists(baseline_path(cfg)):
        run_one(dense_config(cfg), tr, te)
    if a.selftest:
        cfg["id"] = "selftest_" + cfg["id"]
        res = run_one(cfg, tr, te, selftest=True)
        print("SELFTEST", json.dumps(res)); json.dump(res, open(os.path.join(RUNS, cfg["id"], "selftest.json"), "w"), indent=1)
        sys.exit(0 if res["passed"] else 1)
    if a.probe:
        cfg["id"] = "probe_" + cfg["id"]; cfg["log_theory"] = False
        res = run_one(cfg, tr, te, probe=dict(start=a.probe[0], warm=a.probe[1], measure=a.probe[2]))
        p = os.path.join(RUNS, "memory_raw.csv"); new = not os.path.exists(p)
        with open(p, "a", newline="") as f:
            w = csv.writer(f)
            if new: w.writerow(["run_id", "model", "technique", "method", "kd", "phase", "start_step", "warm", "measure", "max_allocated_gb", "max_reserved_gb", "s_per_step", "beta_last"])
            w.writerow([cfg["id"], cfg["model"], cfg["technique"], cfg["method"], json.dumps(cfg.get("kd")), a.probe_tag, *a.probe,
                        round(res["max_allocated_gb"], 4), round(res["max_reserved_gb"], 4), round(res["s_per_step"], 5), res["beta_last"]])
        print("PROBE", cfg["id"], a.probe_tag, res)
        return
    run_one(cfg, tr, te)


if __name__ == "__main__":
    main()
