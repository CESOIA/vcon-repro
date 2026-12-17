"""ViT-S/16 (CIFAR-100) and BERT-base (QNLI): models, compression set-up, evaluation and the fine-tuning loop.

Arms (selected by the run script): std ("oneshot"), KD, KD+act (kd.hidden), VCON, VCON+KD, stochastic_swap and output_mix.
Optional modes: memory probe (short run, no evaluation) and the ablation switches read from the config
(beta_shape, lr_ramp_epochs, gradual, sched/onecycle, ema)."""
import math, os, time
import torch
import torch.nn.functional as F
from transformersurgeon import ViTForImageClassificationCompress, BertForSequenceClassificationCompress
from transformersurgeon.models.vit_c import ViTCompressionSchemesManager
from transformersurgeon.models.bert_c import BertCompressionSchemesManager
from . import data as D
from .cost import FlopsModel
from .theory import TheoryLogger
from .swap import SwapController, vitbert_step_flops_swap
from .omix import omix_alpha, mix_logits

# compressed layers: backbone only (no patch embedding / embeddings, no classifier)
SPECS = {
    "vit_s16": dict(hf="WinKawaks/vit-small-patch16-224", cls=ViTForImageClassificationCompress, mgr=ViTCompressionSchemesManager,
                    labels=100, tokens=197, targets=["mlp.fc1", "mlp.fc2", "q_proj", "k_proj", "v_proj", "o_proj"],
                    qkv=("q_proj", "k_proj", "v_proj"), text=False,
                    flap_consumers=["mlp.fc2", "o_proj"], flap_heads="o_proj", flap_mlp=["mlp.fc2"]),
    "bert_base": dict(hf="google-bert/bert-base-uncased", cls=BertForSequenceClassificationCompress, mgr=BertCompressionSchemesManager,
                      labels=2, tokens=128, targets=["attention.self", "attention.output.dense", "intermediate.dense", "output.dense"],
                      qkv=("attention.self.query", "attention.self.key", "attention.self.value"), text=True,
                      flap_consumers=["output.dense"], flap_heads="attention.output.dense", flap_mlp=[f"layer.{i}.output.dense" for i in range(12)]),
}


def build_model(name, seed):
    torch.manual_seed(seed)
    sp = SPECS[name]
    m = sp["cls"].from_pretrained(sp["hf"], num_labels=sp["labels"], ignore_mismatched_sizes=True)
    return m.cuda()


def inputs(name, x, gen=None, train=False):
    """Batch -> model kwargs. Vision: (GPU augmentation if train) + preprocessing; text: x is [B, 3, L]."""
    if SPECS[name]["text"]:
        return dict(input_ids=x[:, 0], attention_mask=x[:, 1], token_type_ids=x[:, 2])
    return dict(pixel_values=D.preprocess(D.augment(x, gen) if train else x))


@torch.no_grad()
def evaluate(model, name, x, y, bs=500):
    model.eval()
    c = 0
    for i in range(0, len(x), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(**inputs(name, x[i:i + bs])).logits
        c += (lg.argmax(-1) == y[i:i + bs]).sum().item()
    return 100.0 * c / len(x)


def configure(manager, name, technique, ratio, method, pools=False):
    """Set the compression schemes of `technique` at level `ratio` on the target layers."""
    if technique == "lrd":  # `ratio` = rank
        for c in SPECS[name]["targets"]:
            manager.set("lrd", "rank", int(ratio), criteria=c)
        return
    if technique == "nm":  # `ratio` = M: keep 1 weight out of M (contiguous groups along the input), fixed magnitude mask
        for c in SPECS[name]["targets"]:
            manager.set("unstructured_pruning", "method", "magnitude", criteria=c)
            manager.set("unstructured_pruning", "granularity", int(ratio), criteria=c)
            manager.set("unstructured_pruning", "ratio", 1.0 - 1.0 / ratio, criteria=c)
        return
    if technique == "lrdp":  # LRD at equal parameter budget: `ratio` = fraction of parameters removed, rank computed from the shape of EACH matrix
        # (in BERT the criterion "output.dense" matches both attention.output.dense 768x768 and the MLP output.dense 768x3072; an earlier version
        # used the shape of the first match for both. The BERT LRD / SVD-LLM v2 runs of the paper (configs a50_*) use the per-matrix rank;
        # in ViT-S/16 every criterion matches matrices of a single shape, so the two versions coincide.)
        for c in SPECS[name]["targets"]:
            for sch in manager.iter_filtered(criteria=c):
                out, inp = sch.get_compression_module().weight.shape
                manager.set("lrd", "rank", max(int((1 - ratio) * out * inp / (out + inp)), 1), criteria=sch.path)
        return
    if technique == "wanda":  # Wanda unstructured pruning, `ratio` = fraction of weights zeroed per neuron
        for c in SPECS[name]["targets"]:
            manager.set("unstructured_pruning", "method", "wanda", criteria=c)
            manager.set("unstructured_pruning", "granularity", "neuron", criteria=c)
            manager.set("unstructured_pruning", "ratio", ratio, criteria=c)
        return
    if technique == "magnitude":  # magnitude unstructured pruning (uncalibrated counterpart of Wanda), `ratio` = sparsity per neuron
        for c in SPECS[name]["targets"]:
            manager.set("unstructured_pruning", "method", "magnitude", criteria=c)
            manager.set("unstructured_pruning", "granularity", "neuron", criteria=c)
            manager.set("unstructured_pruning", "ratio", ratio, criteria=c)
        return
    if technique == "flapm":  # FLAP on the MLP only: `ratio` = fraction of intermediate channels removed (global threshold)
        manager.set("channel_pruning", "ratio", ratio, criteria=SPECS[name]["flap_mlp"])
        return
    if technique in ("flap", "structmag"):  # FLAP (MLP + heads), `ratio` = fraction of the weights of the consumer layers; soft cut only.
        # structmag: same structure, score = weight norm (uncalibrated)
        sp = SPECS[name]
        manager.set("channel_pruning", "ratio", ratio, criteria=sp["flap_consumers"])
        manager.set("channel_pruning", "group_size", 64, criteria=sp["flap_heads"])  # head_dim = 64 in ViT-S/16 and BERT-base
        if technique == "structmag":
            manager.set("channel_pruning", "method", "magnitude", criteria=sp["flap_consumers"])
        if pools:  # separate thresholds for MLP and heads (as in Qwen)
            manager.set("channel_pruning", "rank_group", "attn", criteria=sp["flap_heads"])
            manager.set("channel_pruning", "rank_group", "mlp", criteria=sp["flap_mlp"])
        return
    if technique == "binary":  # 1-bit weights (QAT with STE), trainable per-channel scale; `ratio` unused
        for c in SPECS[name]["targets"]:
            manager.set("quantization", "precision", "binary", criteria=c)
            manager.set("quantization", "granularity", "per_channel", criteria=c)
            manager.set("quantization", "qat", True, criteria=c)
        return
    if technique != "structured":
        raise NotImplementedError(technique)
    # per-block q/k and the residual-stream group (o_proj, fc2, patch embedding) share the mask
    for g, mem in manager.auto_groups().items():
        manager.set("structured_pruning", "share_mask", True, group=g)
        manager.set("structured_pruning", "reduce_op", "add", group=g)
        manager.set("structured_pruning", "method", "magnitude", group=g)
        manager.set("structured_pruning", "ratio", ratio, group=g)
    for c in SPECS[name]["targets"]:
        manager.set("structured_pruning", "method", "magnitude", criteria=c)
        manager.set("structured_pruning", "ratio", ratio, criteria=c)
    for c in SPECS[name]["qkv"]:
        manager.set("structured_pruning", "granularity", 64, criteria=c)  # same fraction per head


def _swap(params, ema):  # swap current and EMA weights (symmetric: calling it twice restores)
    for p, e in zip(params, ema):
        t = p.data.clone(); p.data.copy_(e); e.copy_(t)


def beta_at(step, Q, shape="linear"):
    """VCON blend coefficient at `step` (1 = original block, 0 = compressed). linear: 1 - t/Q (default). cos: 0.5 (1 + cos(pi t/Q)).
    stepK: K steps approximating the linear ramp (value at the centre of each segment: K=2 -> 0.75, 0.25; K=4 -> 0.875, 0.625, 0.375, 0.125).
    0 from Q on. The paper writes the schedule as alpha_t = 1 - beta_t."""
    if step >= Q: return 0.0
    x = step / Q
    if shape == "cos": return 0.5 * (1.0 + math.cos(math.pi * x))
    if shape.startswith("step"):
        k = int(shape[4:]); return 1.0 - (math.floor(k * x) + 0.5) / k
    return 1.0 - x


def train(model, manager, cfg, tr, te, outdir, flops, vcon, va=None, teacher=None, tflops=0.0, gradual=None, swap=False, probe=None, omix=None, ofl=0.0):
    """Fine-tuning loop. Returns (per-epoch curve, cost metrics).
    vcon: VCON blocks are present (VCON, VCON+KD, stochastic_swap). swap: stochastic_swap arm (needs vcon=True).
    omix: OrigHolder with the frozen dense network -> output_mix arm; ofl = forward FLOPs per sample of that network.
    probe: dict(start, warm, measure) -> short run without evaluation for the peak memory: start at step `start`, reset the
    statistics after `warm` steps and measure `measure` steps."""
    dev = "cuda"
    bs, epochs = cfg["batch_size"], cfg["epochs"]
    n = len(tr[0])
    spe = min(n // bs, cfg.get('spe_cap', 10**9)); T = spe * epochs
    # q_epochs: blend window in absolute epochs (constant scheduler)
    Q = (int(round(cfg["q_epochs"] * spe)) if cfg.get("q_epochs") else max(int(round(cfg["qt"] * T)), 1)) if (vcon or omix is not None) else 0
    Qg = 0
    if gradual is not None:  # ablation: gradual Wanda with fixed mask, starting from the dense model and pruning over Q steps (same schedule as beta)
        gradual.start(); Qg = int(round(cfg["q_epochs"] * spe))
    params = [p for p in model.parameters() if p.requires_grad]
    const = cfg.get("sched") == "constant"  # linear warm-up, then constant lr (independent of the run length)
    ema_d = cfg.get("ema")
    ema = [p.detach().clone() for p in params] if ema_d else None
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg.get("wd", 0.05))
    if const:
        W = max(int(cfg.get("warmup_epochs", 1) * spe), 1); f0 = cfg.get("lr_warmup_start", 1e-6) / cfg["lr"]
        # ablation (implicit warm-up): lr x min(1, t/Q) for the length of the VCON blend, on top of the warm-up
        R = int(round(cfg["lr_ramp_epochs"] * spe)) if cfg.get("lr_ramp_epochs") else 0
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s_: max(min(1.0, (s_ + 1) / W) * (min(1.0, (s_ + 1) / R) if R else 1.0), f0))
    else:
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=T,
                                                    pct_start=min(cfg.get("warmup_epochs", 1) / epochs, 0.3),
                                                    div_factor=cfg["lr"] / cfg.get("lr_warmup_start", 1e-6))
    vcurve = []  # (epoch, step, cumulative FLOPs, cumulative training time, beta, current-weights val acc, EMA val acc)
    gen = torch.Generator(device=dev); gen.manual_seed(cfg["seed"])
    th = TheoryLogger(model, params, T)
    th.enabled = cfg.get("log_theory", True)  # False: no hooks on the VCON blocks (no logging overhead in time/memory)
    x_all, y_all = tr[0].to(dev), tr[1].to(dev)
    curve, flops_total, step, t_train = [], 0.0, 0, 0.0
    eval_steps = cfg.get("eval_steps")  # test and validation every N steps (evaluation time excluded from the training time)
    intervals, last_step, n_pos = [], 0, 0
    if eval_steps:
        teG = (te[0].to(dev), te[1].to(dev)); vaG = (va[0].to(dev), va[1].to(dev))
    if cfg.get("orig_bf16"):  # memory measurement (Table of peak GPU memory): frozen original layers of VCON and KD teacher stored in bf16
        def _chk():  # output of the blended model at beta = 0.5, to check that the cast does not change it (autocast already ran them in bf16)
            manager.set_vcon_beta(0.5); model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): o_ = model(**inputs(cfg['model'], x_all[:8])).logits.float().cpu()
            model.train(); return o_
        if vcon:
            o1_ = _chk()
            for m_ in model.modules():
                if type(m_).__name__ == "VCONBlock": m_.block_a.to(torch.bfloat16)
            print(f"[{cfg['id']}] CASTDIFF {(o1_ - _chk()).abs().max().item():.3e}", flush=True); manager.set_vcon_beta(1.0)
        if teacher is not None: teacher.to(torch.bfloat16)
        torch.cuda.empty_cache()
    sw = SwapController(model, Q, cfg['seed']) if swap else None
    n_z1 = n_units = 0  # realised fraction of z = 1 per interval
    if probe:
        step = probe['start']; eval_steps = None; n_probe = 0
    stop_at = cfg.get("stop_at_step")  # verification only: stop after this step (everything before it is unchanged)
    torch.cuda.reset_peak_memory_stats()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=dev, generator=gen)
        torch.cuda.synchronize(); t0 = t_seg = time.time()
        for b in range(spe):
            idx = perm[b * bs:(b + 1) * bs]
            kw = inputs(cfg["model"], x_all[idx], gen, train=True); yb = y_all[idx]
            lam = 1.0
            if cfg.get("mixup", 0) > 0:
                lam = float(torch.distributions.Beta(cfg["mixup"], cfg["mixup"]).sample())
                p2 = torch.randperm(bs, device=dev, generator=gen)
                kw["pixel_values"] = lam * kw["pixel_values"] + (1 - lam) * kw["pixel_values"][p2]; y2 = yb[p2]
            beta = None
            if swap:  # z ~ Bernoulli(alpha_t) per unit; the logged 'beta' is 1 - alpha_t (same convention as VCON)
                zt = sw.draw(step); beta = 1.0 - sw.alpha(step); n_z1 += int(zt.sum()); n_units += len(zt)
            elif omix is not None:  # logged 'beta' = 1 - alpha_t; from Q on the original network is released
                a_o = omix_alpha(step, Q); beta = 1.0 - a_o
                if a_o >= 1.0: omix.release()
            elif vcon:
                beta = beta_at(step, Q, cfg.get("beta_shape", "linear"))
                manager.set_vcon_beta(beta)
            if gradual is not None: gradual.set_ratio(gradual.ratio * (1.0 - beta_at(step, Qg, cfg.get("beta_shape", "linear"))))
            hid = bool(cfg.get("kd") and cfg["kd"].get("hidden"))  # KD+act: also on the hidden states (weight cfg["kd"]["hidden"]), blocks matched 1:1
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if omix is not None:
                    lg = mix_logits(model, omix.m, kw, a_o)
                else:
                    out = model(**kw, output_hidden_states=True) if hid else model(**kw)
                    lg = out.logits
            loss = lam * F.cross_entropy(lg.float(), yb) + ((1 - lam) * F.cross_entropy(lg.float(), y2) if lam < 1 else 0)
            if teacher is not None:  # logit distillation: alpha*tau^2*KL(teacher||student) + (1-alpha)*CE; teacher forward counted in time and FLOPs
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    tout = teacher(**kw, output_hidden_states=True) if hid else teacher(**kw)
                    tg = tout.logits.float()
                tau, al = cfg["kd"].get("tau", 1.0), cfg["kd"].get("alpha", 1.0)
                kl = F.kl_div(F.log_softmax(lg.float() / tau, -1), F.softmax(tg / tau, -1), reduction="batchmean") * tau * tau
                loss = al * kl + (1 - al) * loss
                if hid:  # normalised MSE per block: ||h_s - h_t||^2 / ||h_t||^2, averaged over blocks
                    hl = sum(((a_.float() - b_.float()) ** 2).sum() / (b_.float() ** 2).sum().clamp_min(1e-6) for a_, b_ in zip(out.hidden_states[1:], tout.hidden_states[1:])) / (len(out.hidden_states) - 1)
                    loss = loss + cfg["kd"]["hidden"] * hl
            opt.zero_grad(set_to_none=True)
            if omix is not None and a_o == 0.0:  # output_mix, t = 0: the compressed network is not in the graph -> no gradient, opt.step skipped
                th.loss[th.step] = loss.detach().float(); th.step += 1; sched.step()
            else:
                loss.backward()
                th.after_backward(loss, beta)
                opt.step(); sched.step()
            manager.reapply_masks()
            if ema is not None:
                d_t = min(ema_d, (1 + step) / (10 + step))
                torch._foreach_mul_(ema, d_t); torch._foreach_add_([e for e in ema], [p.detach() for p in params], alpha=1 - d_t)
                if gradual is not None: gradual.mask_ema(params, ema)
            if omix is not None:  # fwd+bwd of the compressed network if alpha > 0, forward of the original network if alpha < 1
                flops_total += bs * ((flops.step_flops_per_sample(None) if a_o > 0 else 0.0) + (ofl if a_o < 1 else 0.0))
            else:
                flops_total += bs * ((vitbert_step_flops_swap(flops, sw.names, zt) if swap else flops.step_flops_per_sample(beta)) + tflops)
            step += 1
            if probe:
                n_probe += 1
                if n_probe == probe['warm']:
                    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t_probe = time.time()
                if n_probe == probe['warm'] + probe['measure']:
                    torch.cuda.synchronize()
                    return None, dict(max_allocated_gb=torch.cuda.max_memory_allocated() / 2**30, max_reserved_gb=torch.cuda.max_memory_reserved() / 2**30,
                                      s_per_step=(time.time() - t_probe) / probe['measure'], beta_last=beta, end_step=step)
                continue
            if beta is not None and beta > 0: n_pos += 1
            if eval_steps and (step % eval_steps == 0 or step == T):
                torch.cuda.synchronize(); seg = time.time() - t_seg; t_train += seg
                print(f"[{cfg['id']}] TRAINPEAK {torch.cuda.max_memory_allocated() / 2**30:.2f}", flush=True)  # peak of the training steps only, before validation
                rec = dict(step=step, epoch=round(step / spe, 4), flops=flops_total, train_time_s=t_train, interval_time_s=seg,
                           interval_steps=step - last_step, interval_steps_beta_pos=n_pos - sum(r_["interval_steps_beta_pos"] for r_ in intervals), beta=beta)
                if gradual is not None: rec["density"] = round(gradual.density(), 5)
                if swap:  # always evaluated with all units compressed (also during the transition)
                    rec["alpha"] = 1.0 - beta; rec["frac_z1"] = n_z1 / max(n_units, 1); rec["eval_all_compressed"] = True
                    n_z1 = n_units = 0; sw.all_compressed()
                if cfg.get("eval_raw"):
                    rec["val_raw"] = evaluate(model, cfg["model"], vaG[0], vaG[1]); rec["test_raw"] = evaluate(model, cfg["model"], teG[0], teG[1])
                if ema is not None: _swap(params, ema)
                rec["val"] = evaluate(model, cfg["model"], vaG[0], vaG[1]); rec["test"] = evaluate(model, cfg["model"], teG[0], teG[1])
                if ema is not None: _swap(params, ema)
                model.train(); intervals.append(rec); last_step = step
                print(f"[{cfg['id']}] step {step} ep {rec['epoch']:.2f} beta={beta} val={rec['val']:.2f} test={rec['test']:.2f} t={t_train:.0f}s", flush=True)
                torch.cuda.synchronize(); t_seg = time.time()
            if stop_at and step >= stop_at:
                break
        torch.cuda.synchronize(); t_train += time.time() - t_seg
        acc = float("nan") if va is not None else evaluate(model, cfg["model"], te[0].to(dev), te[1].to(dev))  # with a held-out validation set the test is not read during training
        if va is not None and not eval_steps:  # held-out validation: current and EMA weights
            vr = evaluate(model, cfg["model"], va[0].to(dev), va[1].to(dev)); ve = None
            if ema is not None:
                _swap(params, ema); ve = evaluate(model, cfg["model"], va[0].to(dev), va[1].to(dev)); _swap(params, ema)
            vcurve.append((ep + 1, step, flops_total, t_train, beta, vr, ve))
            print(f"[{cfg['id']}] val ep {ep+1}: raw={vr:.2f} ema={ve}", flush=True)
        curve.append((ep + 1, step, acc, float(th.loss[step - 1])))
        print(f"[{cfg['id']}] ep {ep+1}/{epochs} step {step} beta={beta} loss={curve[-1][3]:.3f} test_acc={acc:.2f}", flush=True)
        if stop_at and step >= stop_at:
            break
    th.save(os.path.join(outdir, "theory.npz"))
    extra = {}
    if swap: sw.all_compressed(); extra["swap_history"] = sw.history
    elif vcon and (const or ema is not None): manager.set_vcon_beta(0.0)
    if ema is not None:  # final test with the EMA weights (the only test evaluation of the EMA model)
        _swap(params, ema); extra["test_ema"] = evaluate(model, cfg["model"], te[0].to(dev), te[1].to(dev)); _swap(params, ema)
    extra["val_curve"] = vcurve
    if intervals:
        import csv as _csv
        with open(os.path.join(outdir, "intervals.csv"), "w", newline="") as f_:
            w_ = _csv.DictWriter(f_, fieldnames=list(intervals[0].keys())); w_.writeheader(); w_.writerows(intervals)
        extra["intervals"] = intervals
    return curve, dict(train_time_s=t_train, peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30, train_flops=flops_total, steps=T, **extra)
