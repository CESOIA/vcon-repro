#!/usr/bin/env python
"""Statistica delle attivazioni su cui si calcola l'aggiornamento dei layer compressi, a confronto con quella del denso.
Per ogni layer compresso (72, ViT LRD 85%) si raccolgono, su 2048 immagini di train senza augment con le loro etichette:
  x = ingresso del layer, g = gradiente della CE rispetto all'uscita del layer (blocco VCON: uscita miscelata).
Riferimento: la rete densa esatta (stato iniziale, tutti i beta = 1).
Contesti misurati: stato iniziale a beta=0 (= std al passo 0), stati salvati a beta=0 (rete compressa) o al beta salvato (rete miscelata usata da VCON).
Misure per layer (poi media):
  covdist  = ||C - C_d||_F / ||C_d||_F, C = X^T X / N (momento secondo degli ingressi)
  capture  = energia del denso catturata dalle prime r=28 direzioni principali di C, relativa al massimo possibile (prime 28 di C_d):
             tr(P C_d P) / tr(P_d C_d P_d). Dice quanto e' buono, per il denso, il sottospazio che si sceglierebbe guardando questi ingressi.
  gcos     = cos(G, G_d), G = sum_t g_t x_t^T: direzione dell'aggiornamento del peso del layer rispetto a quella che darebbe il denso.
Uso: python lw_actstat.py SPEC [...]  con SPEC = init | RUN:STEP:c (beta=0) | RUN:STEP:b (beta salvato) -> results/actstat.csv"""
import csv, os, sys
import torch, torch.nn.functional as F, yaml
CODE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, CODE)
import lw_run as R
from lw_engine import inputs
from transformersurgeon.blocks import VCONBlock

N = 2048; RK = 28


def eig(C):  # in doppia precisione su CPU: cusolver fallisce sui momenti mal condizionati della rete rotta
    if not torch.isfinite(C).all(): print('  attenzione: valori non finiti', flush=True); C = torch.nan_to_num(C, 0.0, 0.0, 0.0)
    ev, U = torch.linalg.eigh(C.double().cpu()); return ev.float().cuda(), U.float().cuda()


def main():
    specs = sys.argv[1:]
    cfg = yaml.safe_load(open(f"{R.CONFIGS}/lw_p2_lrdn_vcon_s0.yaml")); cfg["id"] = "tmpactstat"; cfg["profile"] = False
    data = R.D.load_cifar100(R.DATA); tr, te = data["train"], data["test"]

    def hook(model, manager, vcon, tr_, va, te_):
        blocks = {n: m for n, m in model.named_modules() if isinstance(m, VCONBlock)}
        init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        x, y = tr_[0][:N], tr_[1][:N]; model.eval()
        for p in model.parameters(): p.requires_grad_(False)

        def stats(beta):
            for m in blocks.values(): m.beta = beta
            C = {n: 0.0 for n in blocks}; G = {n: 0.0 for n in blocks}; cap = {}; hs = []

            def fh(mod, inp, out, n):
                cap[n] = inp[0].detach(); out.register_hook(lambda g: cap.__setitem__(n + "#g", g.detach()))
            for n, m in blocks.items(): hs.append(m.register_forward_hook(lambda mod, inp, out, n=n: fh(mod, inp, out, n)))
            for i in range(0, N, 128):
                xin = inputs("vit_s16", x[i:i + 128].cuda())["pixel_values"].requires_grad_(True)
                with torch.autocast("cuda", dtype=torch.bfloat16): lg = model(pixel_values=xin).logits
                F.cross_entropy(lg.float(), y[i:i + 128].cuda(), reduction="sum").backward()
                with torch.autocast("cuda", enabled=False):
                    for n in blocks:
                        X = cap[n].float().flatten(0, -2); Gm = cap[n + "#g"].float().flatten(0, -2)
                        C[n] = C[n] + X.T @ X; G[n] = G[n] + Gm.T @ X
            for h in hs: h.remove()
            return {n: C[n] / N for n in blocks}, G

        Cd, Gd = stats(1.0)
        Pd = {}
        for n in blocks:
            ev, U = eig(Cd[n]); Pd[n] = (U[:, -RK:], ev[-RK:].sum())
        rows = []
        if "rand" in specs:  # riferimento: sottospazio di 28 direzioni casuali
            g_ = torch.Generator(device="cuda").manual_seed(0)
            ca = [(torch.trace(Q.T @ Cd[n] @ Q) / Pd[n][1]).item() for n in blocks for Q in [torch.linalg.qr(torch.randn(Cd[n].shape[0], RK, device="cuda", generator=g_)).Q]]
            print(f"rand capture={sum(ca)/len(ca):.3f}", flush=True); specs2 = [s_ for s_ in specs if s_ != "rand"]
            if not specs2: return [dict(spec="rand", beta=1.0, covdist=float("nan"), capture=sum(ca) / len(ca), gcos=float("nan"))]
        for sp in specs:
            model.load_state_dict(init_sd); beta = float(sp.split("@")[1]) if sp.startswith("init@") else 0.0  # init@b: rete iniziale miscelata a beta=b
            if not sp.startswith("init"):
                run, step, ctx = sp.split(":")
                st = torch.load(f"{R.OUTR}/{run}/state_{step}.pt", map_location="cuda")
                src = dict(st["state"])
                if st.get("ema") is not None: src.update(dict(zip(st["ema_names"], st["ema"])))
                src = {k.replace(".block_b", ""): v for k, v in src.items() if ".block_a" not in k}
                cur = model.state_dict()
                for k in cur:
                    if ".block_a" in k: continue
                    kk = k.replace(".block_b", "")
                    if kk in src: cur[k] = src[kk]
                model.load_state_dict(cur)
                if ctx == "b": beta = float(st["beta"]) if st.get("beta") is not None else 0.0
            C, G = stats(beta)
            cd, ca, gc = [], [], []
            for n in blocks:
                cd.append(((C[n] - Cd[n]).norm() / Cd[n].norm()).item())
                U = eig(C[n])[1][:, -RK:]
                ca.append((torch.trace(U.T @ Cd[n] @ U) / Pd[n][1]).item())
                gc.append(F.cosine_similarity(G[n].flatten(), Gd[n].flatten(), 0).item())
            r = dict(spec=sp, beta=beta, covdist=sum(cd) / len(cd), capture=sum(ca) / len(ca), gcos=sum(gc) / len(gc))
            print(f"{sp:34s} beta={beta:.3f} covdist={r['covdist']:.3f} capture={r['capture']:.3f} gcos={r['gcos']:+.3f}", flush=True)
            rows.append(r)
        return rows

    cfg["post_hook"] = hook
    rows = R.run_one(cfg, tr, te)
    d = os.path.join(R.OUTR, cfg["id"]); os.path.isdir(d) and os.rmdir(d)
    p = os.path.join(R.RES, "actstat.csv"); new = not os.path.exists(p)
    with open(p, "a", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0].keys())); new and w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
