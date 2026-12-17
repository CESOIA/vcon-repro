#!/usr/bin/env python
"""Train one Qwen2.5-0.5B run (WikiText-2 language modelling) from a YAML config.

    python scripts/train_lm.py --config configs/main/qwen2.5-0.5b/x3_v14_mag85_std_s0.yaml
    python scripts/train_lm.py --config <cfg> --probe START WARM MEASURE --probe-tag TAG   # peak-memory probe (no evaluation)
    python scripts/train_lm.py --config <cfg> --selftest                                    # checks of stochastic_swap / output_mix
    python scripts/train_lm.py --config <cfg> --stop-at-step N                              # verification: stop after N steps

method: oneshot (std, KD / KD+act with a `kd` block), vcon (also VCON+KD), stochastic_swap, output_mix.
Data: $VCON_DATA/wiki_train_qwen.pt, c4_train_qwen.pt and c4_val_qwen.pt (scripts/prepare_data.py). Outputs in $VCON_RUNS/qwen/:
<id>.csv (evaluation intervals), <id>_swap_history.json (stochastic_swap) and one row in runs_qwen.csv.
Note: unlike ViT/BERT, these runs are not bit-for-bit deterministic (no deterministic algorithms are forced)."""
import argparse, csv, json, math, os, sys, time, yaml
import torch, torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformersurgeon import Qwen2CompressionSchemesManager, Qwen2ForCausalLMCompress
from transformersurgeon.calibration import wikitext2_loader

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, REPO)
DATA = os.environ.get("VCON_DATA", os.path.join(REPO, "data"))
OUTQ = os.path.join(os.environ.get("VCON_RUNS", os.path.join(REPO, "runs")), "qwen")
from vcon.ppl import perplexity
from vcon.swap import SwapController
from vcon.omix import omix_alpha, mix_logits, OrigHolder
NAME = "Qwen/Qwen2.5-0.5B"
LIN = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]  # backbone only
COLS = ["atom", "run_id", "model", "technique", "ratio", "method", "seed", "qt", "steps", "wiki_ppl_pre", "wiki_ppl", "c4_ppl_pre", "c4_ppl", "train_time_s", "peak_mem_gb", "train_flops", "lr"]


@torch.no_grad()
def beta_at(step, Q, shape="linear"):
    """VCON blend coefficient at `step` (1 = original block, 0 = compressed); see vcon.engine.beta_at."""
    if step >= Q: return 0.0
    x = step / Q
    if shape == "cos": return 0.5 * (1.0 + math.cos(math.pi * x))
    if shape.startswith("step"):
        k = int(shape[4:]); return 1.0 - (math.floor(k * x) + 0.5) / k
    return 1.0 - x


class _ChunkedKL(torch.autograd.Function):
    """KL(teacher||student) on the logits, in chunks of tokens, without fp32 copies of the whole vocabulary (memory measurement, `kd_chunk`).
    Equal to F.kl_div(log_softmax(s/tau), softmax(t/tau), 'batchmean') * tau^2; the gradient (softmax(s/tau) - softmax(t/tau)) * tau / N is
    recomputed in chunks in the backward pass."""
    @staticmethod
    def forward(ctx, s, t, tau, chunk):
        N = s.shape[0]; tot = s.new_zeros((), dtype=torch.float32)
        for i in range(0, N, chunk):
            ls = F.log_softmax(s[i:i + chunk].float() / tau, -1); lt = F.log_softmax(t[i:i + chunk].float() / tau, -1)
            tot += (lt.exp() * (lt - ls)).sum()
        ctx.save_for_backward(s, t); ctx.tau, ctx.chunk = tau, chunk
        return tot / N * tau * tau

    @staticmethod
    def backward(ctx, g):
        s, t = ctx.saved_tensors; tau, chunk = ctx.tau, ctx.chunk; N = s.shape[0]; gs = torch.empty_like(s)
        for i in range(0, N, chunk):
            gs[i:i + chunk] = ((F.softmax(s[i:i + chunk].float() / tau, -1) - F.softmax(t[i:i + chunk].float() / tau, -1)) * (g * tau / N)).to(s.dtype)
        return gs, None, None, None


class _ChunkedCE(torch.autograd.Function):
    """Mean cross-entropy on the logits in chunks of tokens, without fp32 copies of the whole vocabulary (`ce_chunk`)."""
    @staticmethod
    def forward(ctx, s, y, chunk):
        N = s.shape[0]; tot = s.new_zeros((), dtype=torch.float32)
        for i in range(0, N, chunk): tot += F.cross_entropy(s[i:i + chunk].float(), y[i:i + chunk], reduction="sum")
        ctx.save_for_backward(s, y); ctx.chunk = chunk
        return tot / N

    @staticmethod
    def backward(ctx, g):
        s, y = ctx.saved_tensors; N = s.shape[0]; gs = torch.empty_like(s)
        for i in range(0, N, ctx.chunk):
            p = F.softmax(s[i:i + ctx.chunk].float(), -1); yy = y[i:i + ctx.chunk, None]
            p.scatter_add_(1, yy, -torch.ones_like(yy, dtype=p.dtype)); gs[i:i + ctx.chunk] = (p * (g / N)).to(s.dtype)
        return gs, None, None


def c4_ppl(model, seq=2048):
    ids = torch.load(os.path.join(DATA, "c4_val_qwen.pt")).long()
    nll = n = 0
    for i in range(0, len(ids) - seq + 1, seq):
        x = ids[i:i + seq][None].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(input_ids=x).logits
        nll += F.cross_entropy(lg[0, :-1].float(), x[0, 1:], reduction="sum").item(); n += seq - 1
    return math.exp(nll / n)


def wiki_ppl(model, tok):
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return perplexity(model, tok)


def selftest(model, mgr, cfg, tok):
    """stochastic_swap checks (Qwen, FLAP configs): z = 0 -> pretrained dense model; z = 1 -> independent one-shot compressed model;
    fraction of z = 1 vs alpha; block_a never executed after Q; grad None on unselected block_b; additive FLOPs model vs FlopCounterMode."""
    res = {}
    sw = SwapController(model, 60, cfg["seed"])
    x = torch.load(os.path.join(DATA, "wiki_train_qwen.pt")).long()[:2 * 512].reshape(2, 512).cuda()
    def logits(m):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return m(input_ids=x).logits.float()
    model.eval(); sw.all_original(); l0 = logits(model)
    dense = Qwen2ForCausalLMCompress.from_pretrained(NAME, torch_dtype=torch.float32).cuda().eval()
    res["z0_vs_dense_maxabs"] = (l0 - logits(dense)).abs().max().item()
    sw.all_compressed(); l1 = logits(model)
    m2 = dense; mg2 = Qwen2CompressionSchemesManager(m2)
    assert cfg["technique"] == "flap"
    mg2.set("channel_pruning", "ratio", cfg["ratio"], criteria=["mlp.down_proj", "self_attn.o_proj"])
    mg2.set("channel_pruning", "group_size", 64, criteria="self_attn.o_proj")
    mg2.set("channel_pruning", "rank_group", "attn", criteria="self_attn.o_proj")
    mg2.set("channel_pruning", "rank_group", "mlp", criteria="mlp.down_proj")
    mg2.set_calibration_data(wikitext2_loader(tok, 256, 2048, seed=0))
    mg2.apply(hard=False, criteria=LIN, device="cuda", offload_to_cpu=False, show_progress=False)
    l2 = logits(m2.eval())
    res["z1_vs_compressed_maxabs"] = (l1 - l2).abs().max().item(); res["logit_scale"] = l2.abs().max().item()
    res["z1_vs_compressed_argmax_agree"] = (l1.argmax(-1) == l2.argmax(-1)).float().mean().item()
    del m2, dense; torch.cuda.empty_cache()
    g = SwapController(model, 60, cfg["seed"]); fr = [float((torch.rand(len(g.blocks), generator=g.gen) < g.alpha(t)).float().mean()) for t in range(60)]
    res["frac_vs_alpha_bins"] = [(round(sum(g.alpha(t) for t in range(k, k + 10)) / 10, 3), round(sum(fr[k:k + 10]) / 10, 3)) for k in range(0, 60, 10)]
    calls = {"n": 0}
    hs = [b.block_a.register_forward_hook(lambda *a_: calls.__setitem__("n", calls["n"] + 1)) for b in sw.blocks]
    model.train(); xt = x[:1]
    def step_(t, count=False):
        model.zero_grad(set_to_none=True); z = sw.draw(t)
        model.set_attn_implementation("eager")
        with FlopCounterMode(display=False) as fc:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(input_ids=xt).logits
            F.cross_entropy(lg[:, :-1].float().reshape(-1, lg.shape[-1]), xt[:, 1:].reshape(-1)).backward()
        model.set_attn_implementation("sdpa")
        return z, fc.get_total_flops()
    calls["n"] = 0; z, f_rand = step_(30)
    res["transition_blocka_calls"] = calls["n"]; res["transition_n_z0"] = int((~z).sum())
    res["unselected_blockb_grad_none"] = all(all(p_.grad is None for p_ in b.block_b.parameters()) for b, zi in zip(sw.blocks, z.tolist()) if not zi)
    res["selected_blockb_has_grad"] = all(any(p_.grad is not None for p_ in b.block_b.parameters() if p_.requires_grad) for b, zi in zip(sw.blocks, z.tolist()) if zi)
    calls["n"] = 0; _, f_all1 = step_(60); step_(61); step_(100)
    res["after_Q_blocka_calls"] = calls["n"]
    for h in hs: h.remove()
    ntok = xt.numel()
    dfl = torch.tensor([2 * ntok * (2 * sum(p_.numel() for n_, p_ in b.block_a.named_parameters() if n_.endswith('weight'))) - 3 * ntok * (2 * sum(p_.numel() for n_, p_ in b.block_b.named_parameters() if n_.endswith('weight'))) for b in sw.blocks], dtype=torch.float64)
    res["flops_counter_random_z"] = f_rand; res["flops_additive_random_z"] = f_all1 + float(dfl[~z].sum())
    res["flops_rel_err"] = abs(res["flops_additive_random_z"] - f_rand) / f_rand
    print("SELFTEST", json.dumps(res), flush=True); json.dump(res, open(os.path.join(OUTQ, cfg["id"] + "_selftest.json"), "w"), indent=1)


@torch.no_grad()
def omix_selftest_q(model, cfg):
    """output_mix checks (Qwen): alpha = 0 -> pretrained dense model; alpha = 1 -> compressed; intermediate alpha -> exact combination;
    networks executed only when needed; gradient only on the compressed network."""
    res = {}
    x = torch.load(os.path.join(DATA, "wiki_train_qwen.pt")).long()[:2 * 512].reshape(2, 512).cuda(); kw = dict(input_ids=x)
    orig = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.float32).cuda().eval()
    for q_ in orig.parameters(): q_.requires_grad_(False)
    dense = Qwen2ForCausalLMCompress.from_pretrained(NAME, torch_dtype=torch.float32).cuda().eval()
    calls = {"o": 0, "m": 0}
    h1 = orig.register_forward_hook(lambda *a: calls.__setitem__("o", calls["o"] + 1))
    h2 = model.register_forward_hook(lambda *a: calls.__setitem__("m", calls["m"] + 1))
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ld = dense(**kw).logits.float(); del dense; torch.cuda.empty_cache()
        lc = model(**kw).logits.float()
        calls.update(o=0, m=0); l0 = mix_logits(model, orig, kw, 0.0); res["alpha0_calls_orig_comp"] = (calls["o"], calls["m"])
        calls.update(o=0, m=0); l1 = mix_logits(model, None, kw, 1.0); res["alpha1_calls_orig_comp"] = (calls["o"], calls["m"])
        calls.update(o=0, m=0); lh = mix_logits(model, orig, kw, 0.3); res["alpha03_calls_orig_comp"] = (calls["o"], calls["m"])
    res["alpha0_vs_dense_maxabs"] = (l0 - ld).abs().max().item()
    res["alpha1_vs_compressed_maxabs"] = (l1 - lc).abs().max().item()
    res["alpha03_vs_combination_maxabs"] = (lh - (0.7 * ld + 0.3 * lc)).abs().max().item(); res["logit_scale"] = ld.abs().max().item()
    model.train(); orig.train(); model.zero_grad(set_to_none=True); xt = x[:1]
    with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        lg = mix_logits(model, orig, dict(input_ids=xt), 0.3)
        F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), xt[:, 1:].reshape(-1)).backward()
    tp = [p for p in model.parameters() if p.requires_grad]
    res["comp_params_with_grad"] = f"{sum(p.grad is not None for p in tp)}/{len(tp)}"
    res["orig_params_grad_none"] = all(p.grad is None and not p.requires_grad for p in orig.parameters())
    h1.remove(); h2.remove()
    print("SELFTEST", json.dumps(res), flush=True); json.dump(res, open(os.path.join(OUTQ, cfg["id"] + "_selftest.json"), "w"), indent=1)


def main():
    global NAME
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True)
    ap.add_argument("--probe", nargs=3, type=int); ap.add_argument("--probe-tag", default=""); ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--stop-at-step", type=int, help="verification: stop after this optimisation step")
    args = ap.parse_args(); cfg = yaml.safe_load(open(args.config)); probe = args.probe
    if args.stop_at_step: cfg["id"] = f"{cfg['id']}_stop{args.stop_at_step}"
    if probe: cfg["id"] = "probe_" + cfg["id"]
    if args.selftest: cfg["id"] = "selftest_" + cfg["id"]
    os.makedirs(OUTQ, exist_ok=True)
    stoch = cfg["method"] == "stochastic_swap"  # do not call it `swap`: that name is the EMA swap below
    rid, vcon = cfg["id"], cfg["method"] in ("vcon", "stochastic_swap")
    omix_on = cfg["method"] == "output_mix"  # output_mix: the trained network is compressed exactly as in the std arm
    gradual = None
    torch.manual_seed(cfg["seed"]); gen = torch.Generator().manual_seed(cfg["seed"])
    NAME = cfg.get("model", NAME)
    tok = AutoTokenizer.from_pretrained(NAME)
    model = Qwen2ForCausalLMCompress.from_pretrained(NAME, torch_dtype=torch.float32).cuda()
    teacher = None
    if cfg.get("kd"):  # teacher = pretrained dense Qwen (bf16, forward only); its cost is included in FLOPs and time
        teacher = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.bfloat16).cuda().eval()
        for q_ in teacher.parameters(): q_.requires_grad_(False)
    mgr = Qwen2CompressionSchemesManager(model)
    if cfg["technique"] == "flapm":  # FLAP on the MLP only: ratio = fraction of intermediate channels removed (global threshold); soft cut only
        mgr.set("channel_pruning", "ratio", cfg["ratio"], criteria="mlp.down_proj")
    if cfg["technique"] in ("flap", "structmag"):  # FLAP: ratio = fraction of the weights of the consumer layers (MLP and heads), separate thresholds for MLP and attention; soft cut only. structmag: same structure, score = weight norm (uncalibrated)
        mgr.set("channel_pruning", "ratio", cfg["ratio"], criteria=["mlp.down_proj", "self_attn.o_proj"])
        mgr.set("channel_pruning", "group_size", 64, criteria="self_attn.o_proj")  # head_dim = 64 in Qwen2.5-0.5B
        mgr.set("channel_pruning", "rank_group", "attn", criteria="self_attn.o_proj")
        mgr.set("channel_pruning", "rank_group", "mlp", criteria="mlp.down_proj")
        if cfg["technique"] == "structmag":
            mgr.set("channel_pruning", "method", "magnitude", criteria=["mlp.down_proj", "self_attn.o_proj"])
    for c in ([] if cfg["technique"] in ("flap", "flapm", "structmag") else LIN):
        if cfg["technique"] == "lrd":  # ratio = fraction of parameters removed, uniform rank per matrix
            w = model.get_submodule(f"model.layers.0.{c}").weight
            mgr.set("lrd", "method", cfg.get("lrd_method", "svd-llm-v2"), criteria=c)
            mgr.set("lrd", "rank", int((1 - cfg["ratio"]) * w.shape[0] * w.shape[1] / (w.shape[0] + w.shape[1])), criteria=c)
        elif cfg["technique"] == "binary":  # 1-bit weights (QAT with STE), trainable per-channel scale; quant_method vanilla (uncalibrated) or gptq (calibrated)
            mgr.set("quantization", "precision", "binary", criteria=c)
            mgr.set("quantization", "granularity", "per_channel", criteria=c)
            mgr.set("quantization", "qat", True, criteria=c)
            if cfg.get("quant_method"): mgr.set("quantization", "method", cfg["quant_method"], criteria=c)
        else:  # wanda (calibrated) or magnitude (uncalibrated): ratio = sparsity per row
            mgr.set("unstructured_pruning", "method", "magnitude" if cfg["technique"] == "magnitude" else "wanda", criteria=c)
            mgr.set("unstructured_pruning", "ratio", cfg["ratio"], criteria=c)
            mgr.set("unstructured_pruning", "granularity", "neuron", criteria=c)
    cd = cfg.get("calib_data", "wiki")  # default: WikiText-2 train (all paper runs)
    if cd == "c4":  # calibration on C4 (random windows, seed 0); not used in the paper
        from transformersurgeon.calibration.datasets import token_windows_loader
        mgr.set_calibration_data(token_windows_loader(torch.load(os.path.join(DATA, "c4_train_qwen.pt")).long().tolist(), 256, 2048, seed=0))
    else:
        mgr.set_calibration_data(wikitext2_loader(tok, 256, 2048, seed=0))
    if vcon:  # calibrate on the original model (hooks do not find modules already wrapped by VCON): statistics first, then init_vcon, then apply per scheme
        mgr.run_calibration(criteria=LIN, device="cuda", offload_to_cpu=False, show_progress=False)
        mgr.init_vcon(criteria=LIN)
        for scheme in mgr.iter_filtered(criteria=LIN):
            scheme.apply(hard=False)
    else:
        if cfg.get("gradual"):  # ablation 8: gradual Wanda with fixed mask (vcon/gradual.py)
            from vcon.gradual import GradualMask
            assert cfg["technique"] == "wanda"; gradual = GradualMask(mgr, LIN)
        mgr.apply(hard=False, criteria=LIN, device="cuda", offload_to_cpu=False, show_progress=False)
        if gradual is not None: gradual.check()
    if vcon:
        if cfg.get("theta_frozen", True): mgr.freeze_uncompressed_vcon()
        mgr.set_vcon_beta(1.0)
    model.eval()
    if args.selftest:
        return omix_selftest_q(model, cfg) if omix_on else selftest(model, mgr, cfg, tok)
    if vcon: mgr.set_vcon_beta(0.0)  # compressed state (block B) for the evaluation before fine-tuning
    w0, c0 = (wiki_ppl(model, tok), c4_ppl(model)) if not probe else (float("nan"), float("nan"))
    print(f"[{rid}] pre-FT: wiki {w0:.2f} c4 {c0:.2f}", flush=True)

    train_ids = torch.load(os.path.join(DATA, f"{cfg.get('train_data', 'c4')}_train_qwen.pt")).long()
    seq, mb, acc, T = cfg["seq_len"], cfg["micro_bs"], cfg["accum"], cfg["steps"]
    plateau = cfg.get("plateau", False)  # not used in the paper: linear warm-up, lr halved on validation-loss plateaus, early stop
    const = cfg.get("sched") == "constant"  # linear warm-up then constant lr, optional EMA, validation held out from the training stream
    if plateau or const:
        hold = 64 * seq; val_ids = train_ids[-hold:]; train_ids = train_ids[:-hold]
    Q = cfg["q_steps"] if ((plateau or const) and (vcon or omix_on)) else (max(int(round(cfg["qt"] * T)), 1) if (vcon or omix_on) else 0)
    if gradual is not None: gradual.start()  # after the pre-FT evaluation (one-shot), before EMA and optimizer: restart from the dense model
    params = [p for p in model.parameters() if p.requires_grad]
    ema_d = cfg.get("ema"); ema = [p.detach().clone() for p in params] if ema_d else None
    vcurve = []
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg.get("wd", 0.0))
    if plateau:
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=cfg["patience_lr"], threshold=cfg.get("plateau_threshold", 1e-3), threshold_mode="rel", min_lr=1e-7)
        best, bad_stop, W, base_lr = float("inf"), 0, cfg.get("warmup_steps", 100), cfg["lr"]
    elif const:
        Wc = max(int(cfg.get("warmup", 0.05) * cfg.get("warmup_ref", T)), 1)
        R = cfg.get("lr_ramp_steps", 0)  # ablation (implicit warm-up): lr x min(1, t/Q) for the length of the VCON blend, on top of the warm-up
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s_: max(min(1.0, (s_ + 1) / Wc) * (min(1.0, (s_ + 1) / R) if R else 1.0), 1e-6 / cfg["lr"]))
    else:
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=T, pct_start=cfg.get("warmup", 0.05), div_factor=cfg["lr"] / 1e-6)

    def swap():
        for p_, e_ in zip(params, ema):
            t_ = p_.data.clone(); p_.data.copy_(e_); e_.copy_(t_)

    @torch.no_grad()
    def val_loss():
        model.eval(); tot = 0.0; n = 0
        for i in range(0, 64, 4):
            x = torch.stack([val_ids[j * seq:(j + 1) * seq] for j in range(i, i + 4)]).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(input_ids=x).logits
            tot += F.cross_entropy(lg[:, :-1].float().reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction="sum").item(); n += x.shape[0] * (seq - 1)
        model.train(); return tot / n

    def micro():
        st = torch.randint(0, len(train_ids) - seq - 1, (mb,), generator=gen)
        return torch.stack([train_ids[s:s + seq] for s in st.tolist()]).cuda(non_blocking=True)

    def step_flops(beta):  # analytic FLOPs (matmul/attention) of one micro-batch fwd+bwd in state (beta)
        if vcon: mgr.set_vcon_beta(beta)
        model.train(); model.set_attn_implementation("eager")  # the FLOP counter does not handle sdpa with GQA; same maths
        with FlopCounterMode(display=False) as fc:
            x = micro()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(input_ids=x).logits
            F.cross_entropy(lg[:, :-1].float().reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1)).backward()
        model.zero_grad(set_to_none=True); model.set_attn_implementation("sdpa")
        return fc.get_total_flops() * acc
    fl = {0.0: step_flops(0.0), 0.5: step_flops(0.5)} if vcon else {None: step_flops(0.0)}
    sw = None
    if stoch:  # FLOPs per step = all compressed + for every unit on the original branch (2 x fwd of branch a) - (3 x fwd of branch b); checked in the selftest
        sw = SwapController(model, Q, cfg["seed"]); ntok = mb * seq * acc
        dfl = torch.tensor([2 * ntok * (2 * sum(p_.numel() for n_, p_ in b.block_a.named_parameters() if n_.endswith('weight'))) - 3 * ntok * (2 * sum(p_.numel() for n_, p_ in b.block_b.named_parameters() if n_.endswith('weight'))) for b in sw.blocks], dtype=torch.float64)
        n_z1 = n_units = 0
    if teacher is not None:  # teacher forward per step (acc micro-batches), counted like the student
        teacher.set_attn_implementation("eager")
        with FlopCounterMode(display=False) as fc_t, torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            teacher(input_ids=micro())
        teacher.set_attn_implementation("sdpa"); tfl = fc_t.get_total_flops() * acc
        fl = {k_: v_ + tfl for k_, v_ in fl.items()}
        print(f"[{rid}] FLOPs/step with teacher: {fl}", flush=True)
    holder, tfl_o = None, 0.0
    if omix_on:  # output_mix: original network = pretrained Qwen, frozen, fp32; cost = forward only (one extra micro(): same generator state as the VCON runs)
        o_ = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.float32).cuda().train()
        for q_ in o_.parameters(): q_.requires_grad_(False)
        o_.set_attn_implementation("eager")
        with FlopCounterMode(display=False) as fc_o, torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            o_(input_ids=micro())
        o_.set_attn_implementation("sdpa"); tfl_o = fc_o.get_total_flops() * acc
        holder = OrigHolder(o_); del o_
        print(f"[{rid}] FLOPs/step of the original forward: {tfl_o:.4e}", flush=True)
    print(f"[{rid}] FLOPs/step: {fl}", flush=True)
    if vcon: mgr.set_vcon_beta(1.0)

    if cfg.get("orig_bf16"):  # memory measurement: frozen original layers of VCON and KD teacher in bf16 (the main runs keep VCON's in fp32)
        def _chk():
            mgr.set_vcon_beta(0.5); model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): o_ = model(**dict(input_ids=micro()[:1] * 0 + 100)).logits.float().cpu()
            model.train(); return o_
        if vcon:
            o1_ = _chk()
            for m_ in model.modules():
                if type(m_).__name__ == "VCONBlock": m_.block_a.to(torch.bfloat16)
            print(f"[{cfg['id']}] CASTDIFF {(o1_ - _chk()).abs().max().item():.3e}", flush=True); mgr.set_vcon_beta(1.0)
        if teacher is not None: teacher.to(torch.bfloat16)
        torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = t_seg = time.time(); total = 0.0; t_eval = 0.0; t_cum = 0.0; n_pos = 0; last = 0; intervals = []
    done = T
    for step in range(T):
        if plateau and step < W:
            for g in opt.param_groups: g["lr"] = base_lr * (step + 1) / W
        if probe and step < probe[0]: continue  # memory probe: start directly at the requested step
        if stoch:
            zt = sw.draw(step); beta = 1.0 - sw.alpha(step); n_z1 += int(zt.sum()); n_units += len(zt)
        elif omix_on:  # output_mix: logged 'beta' = 1 - alpha_t; from Q on the original network is released
            a_o = omix_alpha(step, Q); beta = 1.0 - a_o
            if a_o >= 1.0: holder.release()
        else:
            beta = beta_at(step, Q, cfg.get("beta_shape", "linear")) if vcon else None  # ablation 7: shape of beta
            if vcon: mgr.set_vcon_beta(beta)
        if gradual is not None: gradual.set_ratio(gradual.ratio * (1.0 - beta_at(step, cfg["q_steps"], cfg.get("beta_shape", "linear"))))
        model.train(); lossv = 0.0
        for _ in range(acc):
            x = micro()
            hid = bool(cfg.get("kd") and cfg["kd"].get("hidden"))  # KD+act: also on the hidden states (weight cfg["kd"]["hidden"]), blocks matched 1:1
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if omix_on:
                    lg = mix_logits(model, holder.m, dict(input_ids=x), a_o)
                else:
                    out = model(input_ids=x, output_hidden_states=True) if hid else model(input_ids=x)
                    lg = out.logits
            kch = cfg.get("kd_chunk") if teacher is not None else None  # memory measurement: KD loss in chunks; with alpha = 1 the CE has weight 0 and is skipped
            if kch and cfg["kd"].get("alpha", 1.0) == 1.0: loss = lg.new_zeros((), dtype=torch.float32)
            elif cfg.get("ce_chunk"): loss = _ChunkedCE.apply(lg[:, :-1].reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), int(cfg["ce_chunk"])) / acc
            else: loss = F.cross_entropy(lg[:, :-1].float().reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1)) / acc
            if teacher is not None:  # logit distillation: alpha*tau^2*KL(teacher||student) + (1-alpha)*CE
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    tout = teacher(input_ids=x, output_hidden_states=True) if hid else teacher(input_ids=x)
                    tg = tout.logits[:, :-1] if kch else tout.logits[:, :-1].float()
                tau, al = cfg["kd"].get("tau", 1.0), cfg["kd"].get("alpha", 1.0)
                if kch:  # a single copy of the teacher logits (ModelOutput also keeps them in its dict)
                    tg = tg.reshape(-1, tg.shape[-1]); ths_ = tout.hidden_states if hid else None; tout = None
                    kl = _ChunkedKL.apply(lg[:, :-1].reshape(-1, lg.shape[-1]), tg, tau, int(kch)) / acc
                else: kl = F.kl_div(F.log_softmax(lg[:, :-1].float().reshape(-1, lg.shape[-1]) / tau, -1), F.softmax(tg.reshape(-1, tg.shape[-1]) / tau, -1), reduction="batchmean") * tau * tau / acc
                loss = al * kl + (1 - al) * loss
                if hid:  # normalised MSE per block: ||h_s - h_t||^2 / ||h_t||^2, averaged over blocks
                    hl = sum(((a_.float() - b_.float()) ** 2).sum() / (b_.float() ** 2).sum().clamp_min(1e-6) for a_, b_ in zip(out.hidden_states[1:], (ths_ if kch else tout.hidden_states)[1:])) / (len(out.hidden_states) - 1) / acc
                    loss = loss + cfg["kd"]["hidden"] * hl
            if not (omix_on and a_o == 0.0): loss.backward()  # output_mix, t = 0: no gradient; opt.step updates nothing (grad None)
            lossv += loss.detach()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        if not plateau: sched.step()
        mgr.reapply_masks()
        if ema is not None:
            d_t = min(ema_d, (1 + step) / (10 + step))
            torch._foreach_mul_(ema, d_t); torch._foreach_add_(ema, [p_.detach() for p_ in params], alpha=1 - d_t)
            if gradual is not None: gradual.mask_ema(params, ema)
        if stoch: total += fl[0.0] + float(dfl[~zt].sum())
        elif omix_on: total += (fl[None] if a_o > 0 else 0.0) + (tfl_o if a_o < 1 else 0.0)
        else: total += fl[None] if not vcon else (fl[0.0] if beta == 0.0 else fl[0.5])
        if probe:
            k_ = step + 1 - probe[0]
            if k_ == probe[1]: torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t_probe = time.time()
            if k_ == probe[1] + probe[2]:
                torch.cuda.synchronize(); sps = (time.time() - t_probe) / probe[2]
                pth = os.path.join(os.path.dirname(OUTQ), "memory_raw.csv"); new_ = not os.path.exists(pth)
                with open(pth, "a", newline="") as f_:
                    w_ = csv.writer(f_)
                    if new_: w_.writerow(["run_id", "model", "technique", "method", "kd", "phase", "start_step", "warm", "measure", "max_allocated_gb", "max_reserved_gb", "s_per_step", "beta_last"])
                    w_.writerow([rid, "qwen2.5-0.5b", cfg["technique"], cfg["method"], json.dumps(cfg.get("kd")), args.probe_tag, *probe,
                                 round(torch.cuda.max_memory_allocated() / 2**30, 4), round(torch.cuda.max_memory_reserved() / 2**30, 4), round(sps, 5), beta])
                print("PROBE", rid, args.probe_tag, torch.cuda.max_memory_allocated() / 2**30, torch.cuda.max_memory_reserved() / 2**30, sps, flush=True)
                return
            continue
        if (step + 1) % 100 == 0:
            print(f"[{rid}] step {step+1}/{T} beta={beta} loss={float(lossv):.3f} {time.time()-t0:.0f}s", flush=True)
        if beta is not None and beta > 0: n_pos += 1
        if const and ((step + 1) % cfg["eval_every"] == 0 or step + 1 == T):  # evaluation time excluded from the training time
            torch.cuda.synchronize(); seg = time.time() - t_seg; t_cum += seg
            print(f"[{rid}] TRAINPEAK {torch.cuda.max_memory_allocated() / 2**30:.2f}", flush=True)  # peak of the training steps only, before validation
            rec = dict(step=step + 1, flops=total, train_time_s=t_cum, interval_time_s=seg, interval_steps=step + 1 - last,
                       interval_steps_beta_pos=n_pos - sum(r_["interval_steps_beta_pos"] for r_ in intervals), beta=beta)
            if gradual is not None: rec["density"] = round(gradual.density(), 5)
            if stoch:  # always evaluated with all units compressed
                rec["alpha"] = 1.0 - beta; rec["frac_z1"] = n_z1 / max(n_units, 1); rec["eval_all_compressed"] = True
                n_z1 = n_units = 0; sw.all_compressed()
            if cfg.get("eval_raw"):
                rec["val_loss_raw"] = val_loss(); rec["test_wiki_ppl_raw"] = wiki_ppl(model, tok)
            if ema is not None: swap()
            rec["val_loss"] = val_loss(); rec["test_wiki_ppl"] = wiki_ppl(model, tok)
            if ema is not None: swap()
            model.train(); intervals.append(rec); last = step + 1
            print(f"[{rid}] step {step+1} beta={beta} val_loss={rec['val_loss']:.4f} test_ppl={rec['test_wiki_ppl']:.2f} t={t_cum:.0f}s" + (f" density={rec['density']}" if gradual is not None else ""), flush=True)
            torch.cuda.synchronize(); t_seg = time.time()
        if args.stop_at_step and step + 1 >= args.stop_at_step:
            done = step + 1; break
        if plateau and (step + 1) % cfg["eval_every"] == 0 and step + 1 >= cfg["q_steps"] + cfg["eval_every"]:  # scheduler and stop start after the blend, at the same step in both arms
            vl = val_loss(); sched.step(vl)
            if vl < best * (1 - cfg.get("plateau_threshold", 1e-3)): best, bad_stop = vl, 0
            else: bad_stop += 1
            print(f"[{rid}] eval step {step+1}: val_loss={vl:.4f} best={best:.4f} bad={bad_stop} lr={opt.param_groups[0]['lr']:.2e}", flush=True)
            if bad_stop >= cfg["patience_stop"]:
                done = step + 1; print(f"[{rid}] early stop at step {done}", flush=True); break
    torch.cuda.synchronize(); t_train = t_cum if const else time.time() - t0 - t_eval
    w_raw = None
    if const and ema is not None:  # EMA model = main model; current weights only as an ablation
        if stoch: sw.all_compressed(); json.dump(sw.history, open(os.path.join(OUTQ, rid + "_swap_history.json"), "w"))
        elif vcon: mgr.set_vcon_beta(0.0)
        model.eval(); w_raw = wiki_ppl(model, tok); swap()
    if const:
        with open(os.path.join(OUTQ, rid + ".csv"), "w", newline="") as f_:
            w_ = csv.DictWriter(f_, fieldnames=list(intervals[0].keys())); w_.writeheader(); w_.writerows(intervals)
    if vcon and not (const and ema is not None): mgr.cancel_vcon(keep_block_b=True)
    model.eval()
    w1, c1 = wiki_ppl(model, tok), c4_ppl(model)
    print(f"[{rid}] FINAL wiki {w1:.2f} c4 {c1:.2f} time={t_train:.0f}s mem={torch.cuda.max_memory_allocated()/2**30:.1f}GB flops={total:.3e}", flush=True)
    path = os.path.join(OUTQ, "runs_qwen.csv"); new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new: w.writerow(COLS)
        w.writerow([cfg.get("atom", "B"), rid, NAME.split("/")[-1].lower(), cfg["technique"], cfg["ratio"], cfg["method"], cfg["seed"], cfg["qt"] if (vcon or omix_on) else "", done,
                    round(w0, 3), round(w1, 3), round(c0, 3), round(c1, 3), round(t_train, 1), round(torch.cuda.max_memory_allocated() / 2**30, 2), f"{total:.4e}", cfg["lr"]])


if __name__ == "__main__":
    main()
