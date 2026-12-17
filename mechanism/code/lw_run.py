#!/usr/bin/env python
"""layerwise: copia di results_closure/code/closure_run.py con (a) cfg `vcon_blocks` (lista di indici di blocco encoder): VCON solo su quei blocchi, gli altri
compressi in un colpo dal passo 0; (b) cfg `profile: true`: profilo dell'errore per layer (lw_profile.py) salvato in profile.csv. Output in layerwise/runs/.
Testo originale: Copia di phase0/run.py per results_closure (ViT/BERT). Differenze: (1) usa closure_engine (swap + probe), (2) log e CSV solo in
results_closure/runs/, mai in phase0/logs o phase0/results, (3) non allena mai un nuovo denso: il checkpoint di partenza deve
esistere in phase0/ckpt, (4) method 'stochastic_swap' = stesso avvolgimento di VCON, regola di miscela diversa (E1),
(5) --probe START WARM MEASURE: run breve per il picco di memoria (E3), (6) --selftest: test di E1 prima del lancio,
(7) method 'output_mix' (O1): compressione identica al braccio std + rete originale densa congelata separata, miscela dei logit.
Uso: python closure_run.py --config <cfg.yaml> [--probe S W M --probe-tag TAG] [--selftest]"""
import argparse, csv, json, os, sys, time
import yaml
CODE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(CODE, "..", ".."))
MECH = os.path.join(REPO, "mechanism")
CONFIGS, RES = os.path.join(MECH, "configs"), os.path.join(MECH, "results")       # configs of the runs; statistics and calibrated bases
DATA = os.environ.get("VCON_DATA", os.path.join(REPO, "data"))                     # as scripts/prepare_data.py
CKPT = os.environ.get("VCON_CKPT", os.path.join(REPO, "checkpoints"))              # dense starting models (scripts/train.py trains them)
OUTR = os.path.join(os.environ.get("VCON_RUNS", os.path.join(REPO, "runs")), "mechanism")  # outputs and saved states of new runs
sys.path.insert(0, REPO); sys.path.insert(0, CODE)  # `lib`, `closure_swap`, `closure_omix`: thin wrappers around the vcon package
import torch
from lib import data as D
from lw_engine import *
from lib.cost import FlopsModel
from lib.blockvcon import BlockVCON

COLS = ["atom", "commit_manifest", "run_id", "model", "dataset", "technique", "ratio", "method", "seed", "qt", "total_steps",
        "metric", "metric_name", "train_time_s", "peak_mem_gb", "train_flops", "theta_frozen", "epochs", "lr"]


def baseline_path(cfg):
    h = f"_h{cfg['val_holdout']}" if cfg.get("val_holdout") else ""  # denso allenato senza gli esempi di validazione
    return os.path.join(CKPT, f"{cfg['model']}_{cfg['dataset']}_s{cfg['seed']}_e{cfg['base_epochs']}{h}.pt")


def append_row(row):
    os.makedirs(OUTR, exist_ok=True); p = os.path.join(OUTR, "runs_vitbert.csv")
    new = not os.path.exists(p)
    with open(p, "a", newline="") as f:
        w = csv.DictWriter(f, COLS)
        if new: w.writeheader()
        w.writerow(row)


def run_one(cfg, tr, te, probe=None, selftest=False):
    va = None
    if cfg.get("val_holdout"):  # ultimi n esempi del train come validazione, tolti dall'allenamento (anche del denso di partenza)
        n_v = cfg["val_holdout"]; va = (tr[0][-n_v:], tr[1][-n_v:]); tr = (tr[0][:-n_v], tr[1][:-n_v])
    if cfg.get("train_n"):  # layerwise: sottoinsieme del train (primi n esempi dopo il holdout di validazione); il denso di partenza resta quello allenato su tutto
        tr = (tr[0][:cfg["train_n"]], tr[1][:cfg["train_n"]])
    out = os.path.join(OUTR, cfg["id"]); os.makedirs(out, exist_ok=probe is not None or selftest)
    assert cfg["method"] != "dense" and os.path.exists(baseline_path(cfg)), "il denso di partenza deve esistere"
    model = build_model(cfg["model"], cfg["seed"])
    method = cfg["method"]
    gradual = None
    sp = SPECS[cfg["model"]]
    manager = sp["mgr"](model)
    if method != "dense" and cfg["dataset"] != "imagenet":  # ImageNet: il baseline denso è il checkpoint HF già fine-tuned
        model.load_state_dict(torch.load(baseline_path(cfg)))
    swap = method == "stochastic_swap"
    omix_on = method == "output_mix"  # O1: il modello allenato e' compresso esattamente come nel braccio std
    vcon = method in ("vcon", "stochastic_swap")
    if method != "dense":
        crit = sp["targets"]
        if vcon and cfg.get("vcon_granularity") == "block":
            import copy
            model_c = copy.deepcopy(model)
            mgr_c = sp["mgr"](model_c)
            configure(mgr_c, cfg["model"], cfg["technique"], cfg["ratio"], method, cfg.get("flap_pools", False))
            manager = BlockVCON(model, model_c, mgr_c)
        else:
            configure(manager, cfg["model"], cfg["technique"], cfg["ratio"], method, cfg.get("flap_pools", False))
        lm = cfg.get("lrd_method")  # opzionale: LRD calibrata (es. svd-llm-v2) con n_calib immagini di train; default invariato (SVD troncata)
        qm = cfg.get("quant_method")  # opzionale: binarizzazione calibrata (gptq); default invariato (vanilla)
        calibrated = lm not in (None, "svd") or qm == "gptq" or cfg["technique"] in ("flap", "flapm", "wanda", "structmag")
        if lm:
            for c in crit: manager.set("lrd", "method", lm, criteria=c)
        if qm:
            for c in crit: manager.set("quantization", "method", qm, criteria=c)
        if calibrated:
            from torch.utils.data import DataLoader
            n_cal = cfg.get("n_calib", 256)
            xb = tr[0][:n_cal].cuda()
            if sp["text"]:
                rows = [{k: v[0].cpu() for k, v in inputs(cfg["model"], xb[i:i + 1]).items()} for i in range(len(xb))]
            else:
                rows = [dict(pixel_values=x) for x in D.preprocess(xb).cpu()]
            manager.set_calibration_data(DataLoader(rows, batch_size=32, shuffle=False))
        if vcon:  # calibrare prima di avvolgere i moduli (limite del framework: gli hook non trovano i moduli già VCON)
            if calibrated: manager.run_calibration(criteria=crit, device="cuda", offload_to_cpu=False, show_progress=False)
            vb = cfg.get("vcon_blocks")  # layerwise: VCON solo sui blocchi indicati (AND tra tipo di layer e block_id); gli altri restano compressi senza blend
            manager.init_vcon(criteria=crit if vb is None else [[t, b] for t in crit for b in vb])
            if calibrated:
                for scheme in manager.iter_filtered(criteria=crit): scheme.apply(hard=False)
            else:
                manager.apply(hard=False, criteria=crit)
        elif calibrated:
            if cfg.get("gradual"):  # ablation 8: Wanda graduale a maschera fissa (lib/gradual.py)
                from lib.gradual import GradualMask
                gradual = GradualMask(manager, crit)
            manager.apply(hard=False, criteria=crit, device="cuda", offload_to_cpu=False, show_progress=False)
            if gradual is not None: gradual.check()
        else:
            manager.apply(hard=False, criteria=crit)
        if vcon:
            if cfg.get("theta_frozen", True):
                manager.freeze_uncompressed_vcon()
            manager.set_vcon_beta(1.0)
    if selftest:
        return omix_selftest(model, cfg, tr, te) if omix_on else swap_selftest(model, manager, cfg, tr, te, crit)
    base_acc = evaluate(model, cfg["model"], te[0].cuda(), te[1].cuda())
    print(f"[{cfg['id']}] acc dopo compressione (pre-FT): {base_acc:.2f}")
    # FLOPs model: stato finale (β=0 per VCON): eff dims da block_b
    flops = FlopsModel(model, inputs(cfg["model"], (te[0] if cfg["dataset"] == "imagenet" else tr[0])[:8].cuda()), sp["tokens"], cfg.get("theta_frozen", True),
                       set_beta=manager.set_vcon_beta if vcon else None)
    teacher, tflops = None, 0.0
    if cfg.get("kd"):  # teacher = denso fine-tuned (stesso checkpoint di partenza); costo = solo forward (1/3 del costo fwd+bwd per campione)
        teacher = build_model(cfg["model"], cfg["seed"]); teacher.load_state_dict(torch.load(baseline_path(cfg))); teacher = teacher.cuda().eval()
        for q in teacher.parameters(): q.requires_grad_(False)
        fm_t = FlopsModel(teacher, inputs(cfg["model"], tr[0][:8].cuda()), sp["tokens"], True)
        tflops = fm_t.step_flops_per_sample(None) / 3
    holder, ofl = None, 0.0
    if omix_on:  # O1: rete originale = denso di partenza, congelata, in modalita' train come il ramo originale di VCON; costo = solo forward
        from closure_omix import OrigHolder
        o_ = build_model(cfg["model"], cfg["seed"]); o_.load_state_dict(torch.load(baseline_path(cfg))); o_ = o_.cuda().train()
        for q in o_.parameters(): q.requires_grad_(False)
        ofl = FlopsModel(o_, inputs(cfg["model"], tr[0][:8].cuda()), sp["tokens"], True).step_flops_per_sample(None) / 3
        holder = OrigHolder(o_); del o_
    assert not cfg.get("gradual") or gradual is not None, "gradual: solo Wanda one-shot"
    n_vb = sum(isinstance(m_, __import__('transformersurgeon.blocks', fromlist=['VCONBlock']).VCONBlock) for m_ in model.modules())
    print(f"[{cfg['id']}] VCONBlock: {n_vb}", flush=True)
    if cfg.get('vcon_blocks') is not None: assert n_vb == len(cfg['vcon_blocks']) * len(sp['targets']), (n_vb, cfg['vcon_blocks'])
    if cfg.get('init_from'):  # layerwise: trapianto. Lista di [run, step, gruppo]; i gruppi sono assegnati in ordine (l'ultimo che corrisponde vince).
        # gruppo: 'all' | 'factors' | 'shared' | 'factors_first6' | 'factors_last6'. Solo braccio oneshot (std); da VCON si prende block_b, block_a scartato.
        assert not vcon
        import re as _re
        def _grp(n):
            if any(s in n.lower() for s in ("classifier", "embeddings", "layernorm", "pooler")): return "shared"
            m_ = _re.search(r"layers?\.(\d+)\.", n)
            if m_ is None: return "shared"
            return "factors_first6" if int(m_.group(1)) < 6 else "factors_last6"
        cur = model.state_dict(); new = {}
        for run_, st_, g_ in cfg['init_from']:
            S_ = torch.load(os.path.join(OUTR, run_, f"state_{st_}.pt"), map_location="cuda")
            sd = {k.replace(".block_b", ""): v for k, v in S_["state"].items() if ".block_a" not in k}
            if S_.get("ema") is not None and cfg.get("init_ema", True):
                for n_, e_ in zip(S_["ema_names"], S_["ema"]): sd[n_.replace(".block_b", "")] = e_
            for k in cur:
                if k not in sd: continue
                gk = _grp(k)
                if g_ == "all" or g_ == gk or (g_ == "factors" and gk.startswith("factors")): new[k] = sd[k]
        missing = [k for k in cur if k not in new and cur[k].is_floating_point()]
        assert not missing, missing[:5]
        for k in cur:
            if k in new: cur[k] = new[k]
        if cfg.get('init_noise'):  # perturbazione dei fattori: W += sigma * rms(W) * N(0,1), per tensore (solo pesi dei layer compressi, non condivisi)
            g_ = torch.Generator(device="cuda").manual_seed(int(cfg.get('noise_seed', 1234))); nn_ = 0
            for k in cur:
                if cur[k].is_floating_point() and _grp(k) != "shared" and k.endswith("weight") and cur[k].dim() == 2:
                    w_ = cur[k].float(); cur[k] = (w_ + float(cfg['init_noise']) * w_.pow(2).mean().sqrt() * torch.randn(w_.shape, device=w_.device, generator=g_)).to(cur[k].dtype); nn_ += 1
            print(f"[{cfg['id']}] rumore relativo {cfg['init_noise']} su {nn_} tensori", flush=True)
        model.load_state_dict(cur)
        print(f"[{cfg['id']}] trapianto da {cfg['init_from']}: acc test = {evaluate(model, cfg['model'], te[0].cuda(), te[1].cuda()):.2f}", flush=True)
    if cfg.get('ls_refit'):  # pruning a maschera fissa: pesi sopravvissuti ricalcolati ai minimi quadrati (stile SparseGPT, maschera invariata)
        # mode 'dense': ingressi X dalla rete densa, bersaglio W_d X (ogni layer da solo);
        # 'seq': blocco per blocco, ingressi X_c dalla rete COMPRESSA (blocchi precedenti gia' ricalcolati), bersaglio W_d X_c;
        # 'seqcorr': come 'seq' ma bersaglio W_d X_d (uscita del layer denso sui suoi ingressi densi): corregge anche l'errore accumulato a monte.
        import re as _re2
        nI = int(cfg['ls_refit'].get('n', 512)); damp = float(cfg['ls_refit'].get('damp', 0.01)); mode = cfg['ls_refit'].get('mode', 'dense')
        dn_ = build_model(cfg["model"], cfg["seed"]); dn_.load_state_dict(torch.load(baseline_path(cfg))); dn_ = dn_.cuda().eval()
        pm = {n_: m_ for n_, m_ in model.named_modules() if isinstance(m_, torch.nn.Linear) and m_._buffers.get('weight_mask') is not None}
        dm = dict(dn_.named_modules())
        def _bidx(n_): mm_ = _re2.search(r"layers?\.(\d+)\.", n_); return int(mm_.group(1)) if mm_ else -1
        def _refit(m_, Wd, H, C):
            H = H + damp * H.diagonal().mean() * torch.eye(H.shape[0], device=H.device)
            M = m_._buffers['weight_mask'].bool(); k = int(M.sum(1).max())
            idx = torch.argsort((~M).to(torch.int8), dim=1, stable=True)[:, :k]
            valid = torch.gather(M, 1, idx)
            Hs = H[idx[:, :, None], idx[:, None, :]]
            Hs = torch.where(valid[:, :, None] & valid[:, None, :], Hs, torch.zeros_like(Hs)) + torch.diag_embed((~valid).float())
            rhs = torch.gather(Wd @ C.T, 1, idx) * valid  # riga i: (C w_d,i)_S
            ws = torch.linalg.solve(Hs, rhs) * valid
            Wn = torch.zeros_like(Wd); Wn.scatter_(1, idx, ws); m_.weight.copy_((Wn * M).to(m_.weight.dtype))
        def _collect(names):
            Xc, Xd = {}, {}
            hc = [pm[n_].register_forward_pre_hook(lambda mod, inp, n_=n_: Xc.setdefault(n_, []).append(inp[0].detach().float().flatten(0, -2))) for n_ in names] if mode != 'dense' else []
            hd = [dm[n_.replace('.block_b', '')].register_forward_pre_hook(lambda mod, inp, n_=n_: Xd.setdefault(n_, []).append(inp[0].detach().float().flatten(0, -2))) for n_ in names]
            G = {n_: [0.0, 0.0] for n_ in names}
            model.eval()
            with torch.no_grad():
                for i_ in range(0, nI, 32):
                    Xc.clear(); Xd.clear(); kw_ = _batch(i_)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        dn_(**kw_)
                        if mode != 'dense': model(**kw_)
                    with torch.autocast('cuda', enabled=False):
                        for n_ in names:
                            xd = torch.cat(Xd[n_]); xc = torch.cat(Xc[n_]) if mode != 'dense' else xd
                            G[n_][0] = G[n_][0] + xc.T @ xc
                            G[n_][1] = G[n_][1] + (xc.T @ xd if mode == 'seqcorr' else 0.0)
            for h_ in hc + hd: h_.remove()
            return {n_: (g[0], g[1] if mode == 'seqcorr' else g[0]) for n_, g in G.items()}
        aug_ = bool(cfg['ls_refit'].get('aug', False))
        if aug_:  # Gram su n immagini di train augmentate (crop/flip come il training, ciclando sul train): piu' dati della calibrazione standard
            _gen = torch.Generator(device="cuda").manual_seed(cfg["seed"] + 123)
            def _batch(i_): ii = torch.arange(i_, i_ + 32) % len(tr[0]); return inputs(cfg["model"], tr[0][ii].cuda(), _gen, train=True)
        else:
            def _batch(i_): return inputs(cfg["model"], tr[0][i_:i_ + 32].cuda())
        if mode == 'sgd':  # stesso obiettivo locale di 'dense' (min ||W X_d - W_d X_d||^2 per layer, maschera fissa) ma con Adam a minibatch augmentati: rumore + tutto il train
            S_ = int(cfg['ls_refit'].get('steps', 4500)); bs_ = int(cfg['ls_refit'].get('bs', 128)); lr_ = float(cfg['ls_refit'].get('lr', 1e-4))
            Ms = {n_: pm[n_]._buffers['weight_mask'].bool() for n_ in pm}
            Ws = {n_: (pm[n_].weight.detach().float() * Ms[n_]).clone().requires_grad_(True) for n_ in pm}
            Wds = {n_: dm[n_.replace('.block_b', '')].weight.detach().float() for n_ in pm}
            opt_ = torch.optim.Adam(list(Ws.values()), lr=lr_)
            Xd = {}
            hd = [dm[n_.replace('.block_b', '')].register_forward_pre_hook(lambda mod, inp, n_=n_: Xd.__setitem__(n_, inp[0].detach().float().flatten(0, -2))) for n_ in pm]
            g2 = torch.Generator(device="cuda").manual_seed(cfg["seed"] + 321); g3 = torch.Generator().manual_seed(cfg["seed"] + 7)
            for s_ in range(S_):
                ii = torch.randint(0, len(tr[0]), (bs_,), generator=g3)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): dn_(**inputs(cfg["model"], tr[0][ii].cuda(), g2, train=True))
                loss_ = 0.0
                for n_ in pm:
                    x_ = Xd[n_]; e_ = x_ @ (Ws[n_] * Ms[n_] - Wds[n_]).T
                    loss_ = loss_ + e_.pow(2).sum() / (x_ @ Wds[n_].T).pow(2).sum()
                opt_.zero_grad(set_to_none=True); loss_.backward(); opt_.step()
                if s_ % 500 == 0 or s_ == S_ - 1: print(f"[{cfg['id']}] sgd-refit passo {s_} errore relativo medio {loss_.item() / len(pm):.4f}", flush=True)
            for h_ in hd: h_.remove()
            with torch.no_grad():
                for n_ in pm: pm[n_].weight.copy_((Ws[n_] * Ms[n_]).to(pm[n_].weight.dtype))
            del Ws, opt_, Xd
        if mode == 'fisher':  # obiettivo pesato dal task: min sum_t sum_i g_ti^2 ((w_i - w_d,i) . x_t)^2, g = gradiente della CE del DENSO all'uscita del layer
            # con etichette campionate dal denso (Fisher vera, come OBS); ogni riga i ha la sua H_i = sum_t g_ti^2 x_t x_t^T. Un blocco alla volta per la memoria.
            gF = torch.Generator(device="cuda").manual_seed(cfg["seed"] + 99); ferr, ferr0, fw = [], [], []
            for p_ in dn_.parameters(): p_.requires_grad_(False)
            for b_ in sorted({_bidx(n_) for n_ in pm}):
                names = [n_ for n_ in pm if _bidx(n_) == b_]
                H = {n_: 0.0 for n_ in names}; cap = {}; hs = []
                def _fh(mod, inp, out, n_):
                    cap[n_] = inp[0].detach(); out.register_hook(lambda g, n_=n_: cap.__setitem__(n_ + "#g", g.detach()))
                for n_ in names: hs.append(dm[n_.replace('.block_b', '')].register_forward_hook(lambda mod, inp, out, n_=n_: _fh(mod, inp, out, n_)))
                for i_ in range(0, nI, 32):
                    kw_ = _batch(i_); kw_ = {k: (v.requires_grad_(True) if k == "pixel_values" else v) for k, v in kw_.items()}
                    with torch.autocast("cuda", dtype=torch.bfloat16): lg_ = dn_(**kw_).logits.float()
                    ys = torch.multinomial(torch.softmax(lg_.detach(), -1), 1, generator=gF).squeeze(1)
                    F.cross_entropy(lg_, ys, reduction="sum").backward()
                    with torch.autocast('cuda', enabled=False):
                        for n_ in names:
                            X_ = cap[n_].float().flatten(0, -2); G_ = cap[n_ + "#g"].float().flatten(0, -2).pow(2)
                            H[n_] = H[n_] + torch.einsum('ti,tj,tk->ijk', G_, X_, X_)
                for h_ in hs: h_.remove()
                with torch.no_grad():
                    for n_ in names:
                        m_ = pm[n_]; Wd = dm[n_.replace('.block_b', '')].weight.float(); Hn = H[n_]
                        Hn = Hn + damp * Hn.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] * torch.eye(Hn.shape[1], device=Hn.device)
                        M = m_._buffers['weight_mask'].bool(); k = int(M.sum(1).max())
                        idx = torch.argsort((~M).to(torch.int8), dim=1, stable=True)[:, :k]; valid = torch.gather(M, 1, idx)
                        ar = torch.arange(Hn.shape[0], device=Hn.device)[:, None, None]
                        Hs = Hn[ar, idx[:, :, None], idx[:, None, :]]
                        Hs = torch.where(valid[:, :, None] & valid[:, None, :], Hs, torch.zeros_like(Hs)) + torch.diag_embed((~valid).float())
                        rhs = torch.gather(torch.einsum('ijk,ik->ij', Hn, Wd), 1, idx) * valid
                        ws = torch.linalg.solve(Hs, rhs) * valid
                        Wn = torch.zeros_like(Wd); Wn.scatter_(1, idx, ws); m_.weight.copy_((Wn * M).to(m_.weight.dtype))
                        X_ = cap[n_].float().flatten(0, -2); Gq = cap[n_ + "#g"].float().flatten(0, -2).pow(2)  # diagnostica sull'ultimo batch
                        Wm = Wd * M; Wl = Wn * M
                        ferr.append(((X_ @ (Wl - Wd).T).pow(2).sum() / (X_ @ Wd.T).pow(2).sum()).item()); ferr0.append(((X_ @ (Wm - Wd).T).pow(2).sum() / (X_ @ Wd.T).pow(2).sum()).item())
                        fw.append(((Gq * (X_ @ (Wl - Wd).T).pow(2)).sum() / (Gq * (X_ @ (Wm - Wd).T).pow(2)).sum()).item())
                del H; torch.cuda.empty_cache()
            print(f"[{cfg['id']}] fisher-refit: errore d'uscita relativo {sum(ferr0)/len(ferr0):.4f} -> {sum(ferr)/len(ferr):.4f}; errore pesato Fisher / iniziale {sum(fw)/len(fw):.4f}", flush=True)
        groups = [] if mode in ('sgd', 'fisher') else ([list(pm)] if mode == 'dense' else [[n_ for n_ in pm if _bidx(n_) == b_] for b_ in sorted({_bidx(n_) for n_ in pm})])
        for names in groups:
            G = _collect(names)
            with torch.no_grad():
                for n_ in names: _refit(pm[n_], dm[n_.replace('.block_b', '')].weight.float(), *G[n_])
            del G
        del dn_; torch.cuda.empty_cache()
        print(f"[{cfg['id']}] ls_refit ({mode}) su {len(pm)} layer; acc test = {evaluate(model, cfg['model'], te[0].cuda(), te[1].cuda()):.2f}", flush=True)
    if cfg.get('init_factors_from'):  # layerwise, braccio VCON: solo i fattori compressi (block_b) da uno stato [run, step]; condivisi e block_a restano originali
        assert vcon
        run_, st_ = cfg['init_factors_from']
        S_ = torch.load(os.path.join(OUTR, run_, f"state_{st_}.pt"), map_location="cuda")
        sd = {k.replace(".block_b", ""): v for k, v in S_["state"].items() if ".block_a" not in k}
        if S_.get("ema") is not None and cfg.get("init_ema", True):
            for n_, e_ in zip(S_["ema_names"], S_["ema"]): sd[n_.replace(".block_b", "")] = e_
        cur = model.state_dict(); nb = 0
        for k in cur:
            if ".block_b" in k and cur[k].is_floating_point():
                cur[k] = sd[k.replace(".block_b", "")]; nb += 1
        model.load_state_dict(cur)
        print(f"[{cfg['id']}] fattori da {cfg['init_factors_from']} ({nb} tensori)", flush=True)
    if cfg.get('post_hook'):  # misure post-hoc su uno stato salvato: il chiamante passa una funzione (model, manager, vcon, tr, va, te) -> risultato
        return cfg['post_hook'](model, manager, vcon, tr, va, te)
    prof = None
    if cfg.get('profile'):
        from lw_profile import ErrProfile
        rs_, cs_ = torch.get_rng_state(), torch.cuda.get_rng_state()  # build_model richiama torch.manual_seed: ripristino il generatore globale (MixUp) per non alterare il training
        dn = build_model(cfg['model'], cfg['seed']); dn.load_state_dict(torch.load(baseline_path(cfg))); dn = dn.cuda().eval()
        nP = cfg.get('profile_n', 256)
        prof = ErrProfile(model, dn, inputs(cfg['model'], va[0][:nP].cuda()), va[1][:nP].cuda()); del dn
        torch.set_rng_state(rs_); torch.cuda.set_rng_state(cs_)
    curve, cost = train(model, manager, cfg, tr, te, out, flops, vcon, va, teacher, tflops, gradual=gradual, swap=swap, probe=probe, omix=holder, ofl=ofl, prof=prof)
    if holder is not None: holder.release()
    if probe:
        return cost
    del teacher
    if vcon: manager.cancel_vcon(keep_block_b=True)
    final = evaluate(model, cfg["model"], te[0].cuda(), te[1].cuda())
    test_raw = final
    if "test_ema" in cost: final = cost["test_ema"]  # metrica principale con EMA; pesi correnti in curve.json
    if method == "dense":
        os.makedirs(os.path.dirname(baseline_path(cfg)), exist_ok=True)
        torch.save(model.state_dict(), baseline_path(cfg))
    with open(os.path.join(out, "curve.json"), "w") as f:
        json.dump(dict(cfg=cfg, acc_after_compression=base_acc, curve=curve, final=final, test_raw=test_raw, cost=cost), f, indent=1)
    append_row(dict(atom=cfg.get("atom", ""), commit_manifest="START_MANIFEST.sha256+closure_code", run_id=cfg["id"], model=cfg["model"], dataset=cfg["dataset"],
                    technique=cfg.get("technique", "none"), ratio=cfg.get("ratio", 0), method=method, seed=cfg["seed"],
                    qt=cfg.get("q_epochs", "") if (vcon or omix_on) else "", total_steps=cost["steps"], metric=round(final, 3),
                    metric_name="top1_acc", train_time_s=round(cost["train_time_s"], 1), peak_mem_gb=round(cost["peak_mem_gb"], 2),
                    train_flops=f"{cost['train_flops']:.4e}", theta_frozen=cfg.get("theta_frozen", True) if vcon else "",
                    epochs=cfg["epochs"], lr=cfg["lr"]))
    print(f"[{cfg['id']}] FINAL top1={final:.2f}  time={cost['train_time_s']:.0f}s  mem={cost['peak_mem_gb']:.1f}GB  flops={cost['train_flops']:.3e}")
    return final


def swap_selftest(model, manager, cfg, tr, te, crit):
    """Test di E1 prima del lancio. Restituisce un dict con gli esiti."""
    import copy
    res = {}
    sw = SwapController(model, 100, cfg["seed"])
    x = inputs(cfg["model"], te[0][:16].cuda())
    model.eval()
    def logits(m):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return m(**x).logits.float()
    # 1) z = 0 ovunque -> modello denso di partenza
    sw.all_original(); l0 = logits(model)
    dense = build_model(cfg["model"], cfg["seed"]); dense.load_state_dict(torch.load(baseline_path(cfg))); dense.eval()
    res["z0_vs_dense_maxabs"] = (l0 - logits(dense)).abs().max().item(); del dense
    # 2) z = 1 ovunque -> modello compresso one-shot indipendente (stessa compressione e calibrazione, braccio std)
    sw.all_compressed(); l1 = logits(model)
    c = dict(cfg, method="oneshot"); m2 = build_model(cfg["model"], cfg["seed"]); m2.load_state_dict(torch.load(baseline_path(cfg)))
    mg2 = SPECS[cfg["model"]]["mgr"](m2); configure(mg2, cfg["model"], cfg["technique"], cfg["ratio"], "oneshot", cfg.get("flap_pools", False))
    lm, qm = cfg.get("lrd_method"), cfg.get("quant_method")
    if lm:
        for c_ in crit: mg2.set("lrd", "method", lm, criteria=c_)
    if qm:
        for c_ in crit: mg2.set("quantization", "method", qm, criteria=c_)
    calibrated = lm not in (None, "svd") or qm == "gptq" or cfg["technique"] in ("flap", "flapm", "wanda", "structmag")
    if calibrated:
        from torch.utils.data import DataLoader
        xb = tr[0][:cfg.get("n_calib", 256)].cuda()
        rows = [{k: v[0].cpu() for k, v in inputs(cfg["model"], xb[i:i + 1]).items()} for i in range(len(xb))] if SPECS[cfg["model"]]["text"] else [dict(pixel_values=x_) for x_ in D.preprocess(xb).cpu()]
        mg2.set_calibration_data(DataLoader(rows, batch_size=32, shuffle=False))
        mg2.apply(hard=False, criteria=crit, device="cuda", offload_to_cpu=False, show_progress=False)
    else:
        mg2.apply(hard=False, criteria=crit)
    m2.eval(); l2 = logits(m2)
    res["z1_vs_compressed_maxabs"] = (l1 - l2).abs().max().item(); res["logit_scale"] = l2.abs().max().item()
    res["z1_vs_compressed_argmax_agree"] = (l1.argmax(-1) == l2.argmax(-1)).float().mean().item(); del m2
    # 3) frazione realizzata di z = 1 contro alpha_t (simulazione del generatore su Q = 4500 step, 10 tratti)
    g = SwapController(model, 4500, cfg["seed"]); fr = []
    for t in range(0, 4500):
        z = torch.rand(len(g.blocks), generator=g.gen) < g.alpha(t); fr.append((g.alpha(t), z.float().mean().item()))
    import numpy as np
    a = np.array(fr); res["frac_vs_alpha_bins"] = [(round(a[k:k+450, 0].mean(), 3), round(a[k:k+450, 1].mean(), 3)) for k in range(0, 4500, 450)]
    # 4) block_a eseguito durante la transizione, mai dopo Q; gradiente None sui block_b non selezionati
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
    return res


def omix_selftest(model, cfg, tr, te):
    """Test di O1 prima del lancio: alpha = 0 -> denso; alpha = 1 -> compresso; alpha intermedio -> combinazione esatta;
    reti eseguite solo quando servono; gradiente solo sulla rete compressa."""
    from closure_omix import mix_logits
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
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--id", help="override run id")
    ap.add_argument("--probe", nargs=3, type=int, metavar=("START", "WARM", "MEASURE"))
    ap.add_argument("--probe-tag", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.id: cfg["id"] = a.id
    root = DATA
    data = D.load_qnli(root) if cfg["dataset"] == "qnli" else D.load_cifar100(root)
    tr, te = data["train"], data["test"]
    if a.selftest:
        cfg["id"] = "selftest_" + cfg["id"]
        res = run_one(cfg, tr, te, selftest=True)
        print("SELFTEST", json.dumps(res)); json.dump(res, open(os.path.join(OUTR, cfg["id"], "selftest.json"), "w"), indent=1)
        return
    if a.probe:
        cfg["id"] = "probe_" + cfg["id"]; cfg["log_theory"] = False
        res = run_one(cfg, tr, te, probe=dict(start=a.probe[0], warm=a.probe[1], measure=a.probe[2]))
        p = os.path.join(OUTR, "memory_raw.csv"); new = not os.path.exists(p)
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
