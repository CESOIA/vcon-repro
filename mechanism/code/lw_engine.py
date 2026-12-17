"""Copia di results_closure/code/closure_engine.py (layerwise): identica tranne l'argomento `prof` di train() (profilo dell'errore per layer, lw_profile.py), che non consuma RNG. Il resto della docstring originale: Copia di phase0/lib/engine.py (results_closure): identica tranne (1) import assoluti, (2) braccio stochastic_swap (E1), (2b) braccio output_mix (O1),
(3) modalita' probe di memoria (E3), (4) frazione di z=1 registrata negli intervalli. L'originale non e' modificato."""
import copy, math, os, time
import torch
import torch.nn.functional as F
from transformersurgeon import ViTForImageClassificationCompress, BertForSequenceClassificationCompress
from transformersurgeon.models.vit_c import ViTCompressionSchemesManager
from transformersurgeon.models.bert_c import BertCompressionSchemesManager
from lib import data as D
from lib.cost import FlopsModel
from lib.theory import TheoryLogger
from closure_swap import SwapController, vitbert_step_flops_swap
from closure_omix import omix_alpha, mix_logits

# solo backbone: niente patch-embed/embeddings, niente classifier
SPECS = {
    "vit_s16": dict(hf="WinKawaks/vit-small-patch16-224", cls=ViTForImageClassificationCompress, mgr=ViTCompressionSchemesManager,
                    labels=100, tokens=197, targets=["mlp.fc1", "mlp.fc2", "q_proj", "k_proj", "v_proj", "o_proj"],
                    qkv=("q_proj", "k_proj", "v_proj"), text=False,
                    flap_consumers=["mlp.fc2", "o_proj"], flap_heads="o_proj", flap_mlp=["mlp.fc2"]),
    "vit_b16": dict(hf="google/vit-base-patch16-224", cls=ViTForImageClassificationCompress, mgr=ViTCompressionSchemesManager,
                    labels=1000, tokens=197, targets=["mlp.fc1", "mlp.fc2", "q_proj", "k_proj", "v_proj", "o_proj"],
                    qkv=("q_proj", "k_proj", "v_proj"), text=False),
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
    """Batch -> kwargs del modello. Visione: (augment su GPU se train) + preprocess; testo: x è [B,3,L]."""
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
    if technique == "lrd":  # `ratio` = rank
        for c in SPECS[name]["targets"]:
            manager.set("lrd", "rank", int(ratio), criteria=c)
        return
    if technique == "nm":  # `ratio` = M: si tiene 1 peso su M (gruppi contigui lungo l'ingresso), maschera per magnitudine fissa
        for c in SPECS[name]["targets"]:
            manager.set("unstructured_pruning", "method", "magnitude", criteria=c)
            manager.set("unstructured_pruning", "granularity", int(ratio), criteria=c)
            manager.set("unstructured_pruning", "ratio", 1.0 - 1.0 / ratio, criteria=c)
        return
    if technique == "lrdp":  # LRD a parità di parametri: `ratio` = frazione di parametri rimossa, rango uniforme per matrice
        if os.environ.get("LRD_RANK_PER_MODULE") == "1":  # correzione 11/12 (come phase0/lib/engine.py): rango sulla forma di OGNI modulo
            for c in SPECS[name]["targets"]:
                for sch in manager.iter_filtered(criteria=c):
                    out, inp = sch.get_compression_module().weight.shape
                    manager.set("lrd", "rank", max(int((1 - ratio) * out * inp / (out + inp)), 1), criteria=sch.path)
            return
        for c in SPECS[name]["targets"]:
            w = next(iter(manager.iter_filtered(criteria=c))).get_compression_module().weight
            out, inp = w.shape
            manager.set("lrd", "rank", max(int((1 - ratio) * out * inp / (out + inp)), 1), criteria=c)
        return
    if technique == "wanda":  # pruning non strutturato Wanda, `ratio` = frazione di pesi azzerata per neurone
        for c in SPECS[name]["targets"]:
            manager.set("unstructured_pruning", "method", "wanda", criteria=c)
            manager.set("unstructured_pruning", "granularity", "neuron", criteria=c)
            manager.set("unstructured_pruning", "ratio", ratio, criteria=c)
        return
    if technique == "magnitude":  # pruning non strutturato per magnitudine (non calibrato), `ratio` = frazione di pesi azzerata per neurone: corrispettivo di Wanda
        for c in SPECS[name]["targets"]:
            manager.set("unstructured_pruning", "method", "magnitude", criteria=c)
            manager.set("unstructured_pruning", "granularity", "neuron", criteria=c)
            manager.set("unstructured_pruning", "ratio", ratio, criteria=c)
        return
    if technique == "flapm":  # FLAP solo MLP: `ratio` = frazione dei canali intermedi potati (soglia globale sui layer)
        manager.set("channel_pruning", "ratio", ratio, criteria=SPECS[name]["flap_mlp"])
        return
    if technique in ("flap", "structmag"):  # FLAP (MLP + teste), `ratio` = frazione dei pesi dei layer consumatori; solo taglio soft. structmag: stessa struttura, punteggio = norma dei pesi (non calibrato)
        sp = SPECS[name]
        manager.set("channel_pruning", "ratio", ratio, criteria=sp["flap_consumers"])
        manager.set("channel_pruning", "group_size", 64, criteria=sp["flap_heads"])  # head_dim = 64 in ViT-S/16 e BERT-base
        if technique == "structmag":
            manager.set("channel_pruning", "method", "magnitude", criteria=sp["flap_consumers"])
        if pools:  # soglie separate per MLP e teste (come in Qwen e negli sweep); di default un solo pool, come nelle run A18-A30
            manager.set("channel_pruning", "rank_group", "attn", criteria=sp["flap_heads"])
            manager.set("channel_pruning", "rank_group", "mlp", criteria=sp["flap_mlp"])
        return
    if technique == "binary":  # pesi a 1 bit (QAT con STE), scala per canale allenabile; `ratio` non usato
        for c in SPECS[name]["targets"]:
            manager.set("quantization", "precision", "binary", criteria=c)
            manager.set("quantization", "granularity", "per_channel", criteria=c)
            manager.set("quantization", "qat", True, criteria=c)
        return
    if technique != "structured":
        raise NotImplementedError(technique)
    # q/k per blocco e il gruppo del residual stream (o_proj, fc2, patch-embed) condividono la maschera
    for g, mem in manager.auto_groups().items():
        manager.set("structured_pruning", "share_mask", True, group=g)
        manager.set("structured_pruning", "reduce_op", "add", group=g)
        manager.set("structured_pruning", "method", "magnitude", group=g)
        manager.set("structured_pruning", "ratio", ratio, group=g)
    for c in SPECS[name]["targets"]:
        manager.set("structured_pruning", "method", "magnitude", criteria=c)
        manager.set("structured_pruning", "ratio", ratio, criteria=c)
    for c in SPECS[name]["qkv"]:
        manager.set("structured_pruning", "granularity", 64, criteria=c)  # stessa frazione per testa


def _swap(params, ema):  # scambia i pesi correnti con quelli EMA (chiamata simmetrica: due volte ripristina)
    for p, e in zip(params, ema):
        t = p.data.clone(); p.data.copy_(e); e.copy_(t)


def beta_at(step, Q, shape="linear"):
    """beta del blend al passo `step` (1 = blocco originale, 0 = compresso). linear: 1 - t/Q (default). cos: 0.5 (1 + cos(pi t/Q)).
    stepK: K gradini che approssimano la rampa lineare (valore al centro di ogni tratto: K=2 -> 0.75, 0.25; K=4 -> 0.875, 0.625, 0.375, 0.125). Da Q in poi 0."""
    if step >= Q: return 0.0
    x = step / Q
    if shape == "cos": return 0.5 * (1.0 + math.cos(math.pi * x))
    if shape.startswith("const"): return float(shape[5:])  # layerwise: beta costante fino a Q, poi 0 (salto brusco)
    if shape.startswith("step"):
        k = int(shape[4:]); return 1.0 - (math.floor(k * x) + 0.5) / k
    return 1.0 - x


def stage_map(model, cfg):
    """layerwise: (blocco VCON, stadio) per ogni VCONBlock. stage_order: 'first' (blocchi 0.. prima), 'last' (11.. prima)."""
    import re
    from transformersurgeon.blocks import VCONBlock
    S, L = int(cfg["vcon_stages"]), 12
    out = []
    for n, m in model.named_modules():
        if isinstance(m, VCONBlock):
            i = int(re.search(r"layers?\.(\d+)\.", n).group(1))
            j = i if cfg.get("stage_order", "first") == "first" else L - 1 - i
            out.append((m, j * S // L))
    assert out
    return out


def stage_betas(stg, step, Q, cfg):
    """beta del blocco nello stadio s: 'abrupt' = 1 prima di sQ/S e 0 dopo; 'linear' = rampa lineare dentro la finestra [sQ/S, (s+1)Q/S)."""
    S = int(cfg["vcon_stages"]); w = Q / S; bmax = 0.0
    for m, s in stg:
        t0 = s * w
        if cfg.get("stage_shape", "abrupt") == "abrupt": b = 1.0 if step < t0 else 0.0
        else: b = min(1.0, max(0.0, 1.0 - (step - t0) / w))
        m.beta = b; bmax = max(bmax, b)
    return bmax


def train(model, manager, cfg, tr, te, outdir, flops, vcon, va=None, teacher=None, tflops=0.0, gradual=None, swap=False, probe=None, omix=None, ofl=0.0, prof=None):
    """swap: braccio stochastic_swap (richiede vcon=True). probe: dict(start, warm, measure) -> run breve senza valutazione per il
    picco di memoria (E3): parte dallo step `start`, azzera le statistiche dopo `warm` step e ne misura `measure`.
    omix: OrigHolder con la rete originale densa congelata -> braccio output_mix (O1); ofl = FLOPs per campione del suo forward."""
    """Loop di fine-tuning. Restituisce (curva di validazione, metriche di costo)."""
    dev = "cuda"
    bs, epochs = cfg["batch_size"], cfg["epochs"]
    stream = not torch.is_tensor(tr[0])  # ImageNet: tr = (ImagenetTrain, None), batch già augmentati (uint8 224) dai worker
    n = tr[0].n if stream else len(tr[0])
    # stream: ogni worker scarta il proprio ultimo batch incompleto -> al più workers*(bs-1) campioni persi per epoch
    spe = min((n - (tr[0].workers * (bs - 1) if stream else 0)) // bs, cfg.get('spe_cap', 10**9)); T = spe * epochs
    Q = (int(round(cfg["q_epochs"] * spe)) if cfg.get("q_epochs") else max(int(round(cfg["qt"] * T)), 1)) if (vcon or omix is not None) else 0  # q_epochs: finestra del blend in epoche assolute (scheduler costante)
    Qg = 0
    if gradual is not None:  # ablation 8: Wanda graduale a maschera fissa, si parte dal denso e si pota in Q passi (stessa schedule di beta)
        gradual.start(); Qg = int(round(cfg["q_epochs"] * spe))
    params = [p for p in model.parameters() if p.requires_grad]
    const = cfg.get("sched") == "constant"  # warmup lineare poi lr costante (indipendente dalla durata)
    ema_d = cfg.get("ema")
    ema = [p.detach().clone() for p in params] if ema_d else None
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg.get("wd", 0.05))
    if const:
        W = max(int(cfg.get("warmup_epochs", 1) * spe), 1); f0 = cfg.get("lr_warmup_start", 1e-6) / cfg["lr"]
        R = int(round(cfg["lr_ramp_epochs"] * spe)) if cfg.get("lr_ramp_epochs") else 0  # ablation warm-up implicito: lr x min(1, t/Q) per la durata del blend di VCON, sopra al warmup
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s_: max(min(1.0, (s_ + 1) / W) * (min(1.0, (s_ + 1) / R) if R else 1.0), f0))
    else:
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=T,
                                                    pct_start=min(cfg.get("warmup_epochs", 1) / epochs, 0.3),
                                                    div_factor=cfg["lr"] / cfg.get("lr_warmup_start", 1e-6))
    vcurve = []  # (epoca, step, FLOPs cumulati, tempo di training cumulato, β, acc validazione corrente, acc validazione EMA)
    gen = torch.Generator(device=dev); gen.manual_seed(cfg["seed"])
    th = TheoryLogger(model, params, T)
    th.enabled = cfg.get("log_theory", True)  # False: niente hook sui blocchi VCON (serve per misurare memoria/tempo senza overhead di logging)
    if not stream:
        x_all, y_all = tr[0].to(dev), tr[1].to(dev)
    curve, flops_total, step, t_train = [], 0.0, 0, 0.0
    eval_steps = cfg.get("eval_steps")  # valutazione di test e validazione ogni N passi (tempo di valutazione escluso dal tempo di training)
    intervals, last_step, n_pos = [], 0, 0
    if eval_steps:
        teG = (te[0].to(dev), te[1].to(dev)); vaG = (va[0].to(dev), va[1].to(dev))
    sw = SwapController(model, Q, cfg['seed']) if swap else None
    if sw is not None and cfg.get('swap_const') is not None:  # layerwise: probabilita' costante di ramo compresso fino a Q, poi 1
        sw.alpha = lambda s_, c_=float(cfg['swap_const']), Q_=Q: c_ if s_ < Q_ else 1.0
    stg = stage_map(model, cfg) if (vcon and cfg.get("vcon_stages")) else None
    cmp_ = None
    if vcon and cfg.get("compat"):
        cmp_ = dict(lam=float(cfg["compat"].get("lam", 1.0)), until=int(cfg["compat"].get("until") or 10**9), main=float(cfg["compat"].get("main", 1.0)))
        cmp_map = stage_map(model, dict(vcon_stages=12)); cmp_gen = torch.Generator().manual_seed(int(cfg["seed"]) + 777)
    xg = None; xg_cap = {"on": True}; xg_blocks = []
    if vcon and cfg.get("xg_split"):  # incrocio x/g (vedi dopo loss.backward)
        xg = dict(x=cfg["xg_split"]["x"], g=cfg["xg_split"]["g"])
        xg_blocks = [m_ for m_ in model.modules() if type(m_).__name__ == "VCONBlock"]
        def _xg_hook(mod, inp, out):
            if not (xg_cap.get("on") and mod.training and torch.is_grad_enabled()): return
            xg_cap[(mod, "x")] = inp[0].detach()
            if out.requires_grad: out.register_hook(lambda g_, mod=mod: xg_cap.__setitem__((mod, "g"), g_.detach()))
        for m_ in xg_blocks: m_.register_forward_hook(_xg_hook)
    lrec = None
    if vcon and cfg.get("localrec"):  # layerwise: ricostruzione locale in contesto denso fino a 'until', poi std (beta=0)
        lrec = dict(until=int(cfg["localrec"].get("until", Q)), task=float(cfg["localrec"].get("task", 0.0)), ctx=cfg["localrec"].get("ctx", "dense"), start=int(cfg["localrec"].get("start", 0)))
        lrec_blocks = [m_ for m_ in model.modules() if type(m_).__name__ == "VCONBlock"]; lrec_cap = {}
        if cfg["localrec"].get("blocks"):  # solo i blocchi encoder [lo, hi]; gli altri restano all'SVD iniziale fino a 'until'
            lo_, hi_ = cfg["localrec"]["blocks"]; lrec_blocks = [m_ for m_, j_ in stage_map(model, dict(vcon_stages=12)) if lo_ <= j_ <= hi_]
        def _lrec_hook(mod, inp): lrec_cap[mod] = inp[0]
        for m_ in lrec_blocks: m_.register_forward_pre_hook(_lrec_hook)
    n_z1 = n_units = 0  # frazione realizzata di z=1 per intervallo
    if probe:
        step = probe['start']; eval_steps = None; n_probe = 0
    torch.cuda.reset_peak_memory_stats()
    if prof is not None: prof.measure(0, 1.0 if vcon else None)  # layerwise: profilo prima del primo step (std: stato appena compresso; VCON: beta=1, denso)
    for ep in range(epochs):
        model.train()
        if stream:
            batches = tr[0].epoch(ep, bs)
        else:
            perm = torch.randperm(n, device=dev, generator=gen)
        torch.cuda.synchronize(); t0 = t_seg = time.time()
        for b in range(spe):
            if stream:
                xs, ys = next(batches)
                kw = inputs(cfg["model"], xs.to(dev, non_blocking=True)); yb = ys.to(dev, non_blocking=True)
            else:
                idx = perm[b * bs:(b + 1) * bs]
                kw = inputs(cfg["model"], x_all[idx], gen, train=True); yb = y_all[idx]
            lam = 1.0
            if cfg.get("mixup", 0) > 0:
                lam = float(torch.distributions.Beta(cfg["mixup"], cfg["mixup"]).sample())
                p2 = torch.randperm(bs, device=dev, generator=gen)
                kw["pixel_values"] = lam * kw["pixel_values"] + (1 - lam) * kw["pixel_values"][p2]; y2 = yb[p2]
            beta = None
            if swap:  # E1: z ~ Bernoulli(alpha_t) per unita'; 'beta' registrato = 1 - alpha_t (stessa convenzione di VCON)
                zt = sw.draw(step); beta = 1.0 - sw.alpha(step); n_z1 += int(zt.sum()); n_units += len(zt)
            elif omix is not None:  # O1: 'beta' registrato = 1 - alpha_t; da Q in poi la rete originale viene liberata
                a_o = omix_alpha(step, Q); beta = 1.0 - a_o
                if a_o >= 1.0: omix.release()
            elif lrec is not None:  # ricostruzione locale: beta=0 (la loss di task, se presente, e' sulla rete compressa)
                beta = 0.0; manager.set_vcon_beta(0.0)
            elif vcon and cfg.get("compat"):  # layerwise: rete tutta compressa (beta=0) + termine di compatibilita' (sotto, dopo la loss principale)
                beta = 0.0; manager.set_vcon_beta(0.0)
            elif vcon and cfg.get("vcon_stages"):  # layerwise: compressione a stadi; blocco encoder i nello stadio s_i, finestra [s_i Q/S, (s_i+1) Q/S)
                beta = stage_betas(stg, step, Q, cfg)  # 'beta' registrato = max sui blocchi (0 solo a compressione completa)
            elif vcon:
                beta = beta_at(step, Q, cfg.get("beta_shape", "linear"))  # ablation 7: forma di beta
                manager.set_vcon_beta(beta)
            if gradual is not None: gradual.set_ratio(gradual.ratio * (1.0 - beta_at(step, Qg, cfg.get("beta_shape", "linear"))))
            hid = bool(cfg.get("kd") and cfg["kd"].get("hidden"))  # KD anche sugli hidden state (peso cfg["kd"]["hidden"]), corrispondenza 1:1 dei blocchi
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if omix is not None:
                    lg = mix_logits(model, omix.m, kw, a_o)
                else:
                    out = model(**kw, output_hidden_states=True) if hid else model(**kw)
                    lg = out.logits
            loss = lam * F.cross_entropy(lg.float(), yb) + ((1 - lam) * F.cross_entropy(lg.float(), y2) if lam < 1 else 0)
            if teacher is not None:  # distillazione sui logit: alpha*tau^2*KL(teacher||student) + (1-alpha)*CE; il forward del teacher e' nel tempo e nei FLOPs
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    tout = teacher(**kw, output_hidden_states=True) if hid else teacher(**kw)
                    tg = tout.logits.float()
                tau, al = cfg["kd"].get("tau", 1.0), cfg["kd"].get("alpha", 1.0)
                kl = F.kl_div(F.log_softmax(lg.float() / tau, -1), F.softmax(tg / tau, -1), reduction="batchmean") * tau * tau
                loss = al * kl + (1 - al) * loss
                if hid and cfg["kd"].get("hidden_mode") == "cka":  # 1 - CKA lineare a livello di token, solo sui blocchi [lo, hi] (indici di hidden_states)
                    lo_, hi_ = cfg["kd"].get("layers", [5, 12]); hl = 0.0
                    if step < cfg["kd"].get("until", 10 ** 9):
                        for l_ in range(lo_, hi_ + 1):
                            X_ = out.hidden_states[l_].float().flatten(0, 1); Y_ = tout.hidden_states[l_].float().flatten(0, 1)
                            X_ = X_ - X_.mean(0); Y_ = Y_ - Y_.mean(0)
                            hl = hl + 1 - (X_.T @ Y_).norm() ** 2 / ((X_.T @ X_).norm() * (Y_.T @ Y_).norm()).clamp_min(1e-6)
                        hl = hl / (hi_ - lo_ + 1)
                        if step % 500 == 0: print(f"[{cfg['id']}] cka-loss step {step} = {hl.item():.4f}", flush=True)
                        loss = loss + cfg["kd"]["hidden"] * hl
                elif hid:  # MSE normalizzato per blocco: ||h_s - h_t||^2 / ||h_t||^2, media sui blocchi
                    hl = sum(((a_.float() - b_.float()) ** 2).sum() / (b_.float() ** 2).sum().clamp_min(1e-6) for a_, b_ in zip(out.hidden_states[1:], tout.hidden_states[1:])) / (len(out.hidden_states) - 1)
                    loss = loss + cfg["kd"]["hidden"] * hl
            if lrec is not None and lrec["start"] <= step < lrec["until"]:
                # ingressi di ogni layer: dalla rete densa (ctx=dense, beta=1) o dalla rete compressa (ctx=broken, beta=0);
                # bersaglio: uscita del layer denso congelato sullo stesso ingresso; MSE normalizzato, media sui layer
                if lrec["ctx"] == "dense":
                    manager.set_vcon_beta(1.0); lrec_cap.clear()
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): model(**kw)
                    manager.set_vcon_beta(0.0)
                else:
                    pass  # lrec_cap gia' riempito dal forward principale a beta=0
                rl = 0.0
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    for m_ in lrec_blocks:
                        xin = lrec_cap[m_].detach()[:, ::4]  # 1 token su 4 (memoria: 72 layer nel grafo)
                        with torch.no_grad(): tgt = m_.block_a(xin).float()
                        rl = rl + ((m_.block_b(xin).float() - tgt) ** 2).sum() / (tgt ** 2).sum().clamp_min(1e-6)
                rl = rl / len(lrec_blocks)
                if step % 500 == 0: print(f"[{cfg['id']}] localrec step {step} rel_err={rl.item():.4f}", flush=True)
                loss = lrec["task"] * loss + rl
            if cmp_ is not None and step < cmp_["until"]:  # compatibilita': rete densa (block_a congelato) con UN blocco encoder a caso compresso; stessa mixup
                li = int(torch.randint(12, (1,), generator=cmp_gen).item())
                for m_, j_ in cmp_map: m_.beta = 0.0 if j_ == li else 1.0
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lgc = model(**kw).logits
                loss = cmp_["main"] * loss + cmp_["lam"] * (lam * F.cross_entropy(lgc.float(), yb) + ((1 - lam) * F.cross_entropy(lgc.float(), y2) if lam < 1 else 0))
                for m_, j_ in cmp_map: m_.beta = 0.0
            opt.zero_grad(set_to_none=True)
            if omix is not None and a_o == 0.0:  # O1, t = 0: la rete compressa non e' nel grafo -> nessun gradiente; si salta solo opt.step
                th.loss[th.step] = loss.detach().float(); th.step += 1; sched.step()
            else:
                loss.backward()
                th.after_backward(loss, beta)
                if xg is not None and beta is not None and beta > 0:
                    # incrocio x/g: il gradiente dei fattori compressi si ricompone da ingresso x e segnale d'errore g presi da due reti:
                    # 'blend' = la rete VCON al beta corrente (passo appena fatto), 'broken' = la stessa rete a beta=0, stesso batch.
                    xg_cap["on"] = False
                    keep = {p_: (p_.grad.clone() if p_.grad is not None else None) for p_ in params}
                    bl = {k_: v_ for k_, v_ in xg_cap.items() if k_ != "on"}; xg_cap.clear(); xg_cap["on"] = True
                    manager.set_vcon_beta(0.0)
                    with torch.autocast("cuda", dtype=torch.bfloat16): lgb = model(**kw).logits
                    lb = lam * F.cross_entropy(lgb.float(), yb) + ((1 - lam) * F.cross_entropy(lgb.float(), y2) if lam < 1 else 0)
                    opt.zero_grad(set_to_none=True); lb.backward()
                    br = {k_: v_ for k_, v_ in xg_cap.items() if k_ != "on"}; xg_cap.clear(); xg_cap["on"] = True
                    manager.set_vcon_beta(beta)
                    for p_, g_ in keep.items(): p_.grad = g_
                    src = dict(blend=bl, broken=br)
                    with torch.no_grad():
                        for m_ in xg_blocks:
                            X = src[xg["x"]][(m_, "x")].float().flatten(0, -2)
                            G = src[xg["g"]][(m_, "g")].float().flatten(0, -2) * ((1.0 - beta) if xg["g"] == "blend" else 1.0)
                            U = m_.block_b.weight.float(); V = m_.block_b.linear_V.weight.float()
                            m_.block_b.weight.grad = (G.T @ (X @ V.T)).to(m_.block_b.weight.dtype)
                            m_.block_b.linear_V.weight.grad = ((G @ U).T @ X).to(V.dtype)
                            if m_.block_b.bias is not None: m_.block_b.bias.grad = G.sum(0).to(m_.block_b.bias.dtype)
                    del bl, br, src, keep
                elif xg is not None:
                    xg_cap.clear(); xg_cap["on"] = True
                if cfg.get('freeze_shared_until') and step < int(cfg['freeze_shared_until']):  # layerwise: LN/embedding/testa fermi (grad None -> AdamW non li tocca)
                    for n_, p_ in model.named_parameters():
                        if any(t_ in n_ for t_ in ("classifier", "embeddings", "layernorm")): p_.grad = None
                _lm = float(cfg['localrec'].get('lr_mult', 1.0)) if (lrec is not None and lrec['start'] <= step < lrec['until']) else 1.0  # lr moltiplicata nella fase di ricostruzione
                if _lm != 1.0:
                    for g_ in opt.param_groups: g_['lr'] *= _lm
                opt.step()
                if _lm != 1.0:
                    for g_ in opt.param_groups: g_['lr'] /= _lm
                sched.step()
            manager.reapply_masks()
            if ema is not None:
                d_t = min(ema_d, (1 + step) / (10 + step))
                torch._foreach_mul_(ema, d_t); torch._foreach_add_([e for e in ema], [p.detach() for p in params], alpha=1 - d_t)
                if gradual is not None: gradual.mask_ema(params, ema)
            if omix is not None:  # O1: fwd+bwd della compressa se alpha > 0, solo forward dell'originale se alpha < 1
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
                rec = dict(step=step, epoch=round(step / spe, 4), flops=flops_total, train_time_s=t_train, interval_time_s=seg,
                           interval_steps=step - last_step, interval_steps_beta_pos=n_pos - sum(r_["interval_steps_beta_pos"] for r_ in intervals), beta=beta)
                if gradual is not None: rec["density"] = round(gradual.density(), 5)
                if swap:  # valutazione sempre con tutte le unita' compresse (anche durante la transizione)
                    rec["alpha"] = 1.0 - beta; rec["frac_z1"] = n_z1 / max(n_units, 1); rec["eval_all_compressed"] = True
                    n_z1 = n_units = 0; sw.all_compressed()
                if cfg.get("eval_raw"):
                    rec["val_raw"] = evaluate(model, cfg["model"], vaG[0], vaG[1]); rec["test_raw"] = evaluate(model, cfg["model"], teG[0], teG[1])
                if ema is not None: _swap(params, ema)
                rec["val"] = evaluate(model, cfg["model"], vaG[0], vaG[1]); rec["test"] = evaluate(model, cfg["model"], teG[0], teG[1])
                if ema is not None: _swap(params, ema)
                if prof is not None: prof.measure(step, beta)  # layerwise: profilo con i pesi correnti (non EMA) e beta corrente
                if step in cfg.get("save_steps", ()):  # layerwise: stato per analisi a posteriori (pesi correnti, EMA come lista allineata ai parametri allenabili); tempo escluso dal tempo di training
                    torch.save(dict(step=step, beta=beta, state=model.state_dict(), ema_names=[n_ for n_, p_ in model.named_parameters() if p_.requires_grad],
                                    ema=[e_.detach().cpu() for e_ in ema] if ema is not None else None), os.path.join(outdir, f"state_{step}.pt"))
                model.train(); intervals.append(rec); last_step = step
                print(f"[{cfg['id']}] step {step} ep {rec['epoch']:.2f} beta={beta} val={rec['val']:.2f} test={rec['test']:.2f} t={t_train:.0f}s", flush=True)
                torch.cuda.synchronize(); t_seg = time.time()
            if stream and step in (20, 100, 300):
                torch.cuda.synchronize(); print(f"[{cfg['id']}] step {step}: {step * bs / (time.time() - t0 + t_train):.0f} img/s", flush=True)
        if stream:
            batches.close()
        torch.cuda.synchronize(); t_train += time.time() - t_seg
        acc = float("nan") if va is not None else evaluate(model, cfg["model"], te[0].to(dev), te[1].to(dev))  # con validazione staccata il test non si guarda durante il training
        if va is not None and not eval_steps:  # validazione staccata dal train: pesi correnti ed EMA
            vr = evaluate(model, cfg["model"], va[0].to(dev), va[1].to(dev)); ve = None
            if ema is not None:
                _swap(params, ema); ve = evaluate(model, cfg["model"], va[0].to(dev), va[1].to(dev)); _swap(params, ema)
            vcurve.append((ep + 1, step, flops_total, t_train, beta, vr, ve))
            print(f"[{cfg['id']}] val ep {ep+1}: raw={vr:.2f} ema={ve}", flush=True)
        curve.append((ep + 1, step, acc, float(th.loss[step - 1])))
        print(f"[{cfg['id']}] ep {ep+1}/{epochs} step {step} beta={beta} loss={curve[-1][3]:.3f} test_acc={acc:.2f}", flush=True)
    if prof is not None: prof.save(os.path.join(outdir, "profile.csv"))
    th.save(os.path.join(outdir, "theory.npz"))
    extra = {}
    if swap: sw.all_compressed(); extra["swap_history"] = sw.history
    elif vcon and (const or ema is not None): manager.set_vcon_beta(0.0)
    if ema is not None:  # test finale con i pesi EMA (unica valutazione sul test per il modello EMA)
        _swap(params, ema); extra["test_ema"] = evaluate(model, cfg["model"], te[0].to(dev), te[1].to(dev)); _swap(params, ema)
    extra["val_curve"] = vcurve
    if intervals:
        import csv as _csv
        with open(os.path.join(outdir, "intervals.csv"), "w", newline="") as f_:
            w_ = _csv.DictWriter(f_, fieldnames=list(intervals[0].keys())); w_.writeheader(); w_.writerows(intervals)
        extra["intervals"] = intervals
    return curve, dict(train_time_s=t_train, peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30, train_flops=flops_total, steps=T, **extra)
