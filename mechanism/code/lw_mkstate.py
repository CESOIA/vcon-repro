#!/usr/bin/env python
"""Stati ibridi per scomporre i fattori al passo 4600: per ogni layer compresso W = U @ V (rango 28), SVD di W per tre sorgenti
(init = SVD troncata iniziale, vcon = VCON@4600 EMA, std = std@4600 EMA); ibrido = vettori singolari da una sorgente, valori singolari da un'altra,
ripartiti come U*sqrt(S), sqrt(S)*V^T. Bias dei layer dalla sorgente dei vettori; condivisi (LN, embedding, testa) da VCON (irrilevanti, vedi trapianti).
Salva runs/lw18_mk_<nome>/state_4600.pt (chiavi std, ema=None) da usare con init_from [lw18_mk_<nome>, 4600, all].
Stampa anche le statistiche: differenza relativa degli spettri e sovrapposizione dei sottospazi tra sorgenti."""
import os, sys
import torch, yaml
CODE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, CODE)
import lw_run as R

HYB = dict(VV=("vcon", "vcon"), IV=("init", "vcon"), VI=("vcon", "init"), SV=("std", "vcon"), VS=("vcon", "std"), SS=("std", "std"))


def load(run):
    st = torch.load(f"{R.OUTR}/{run}/state_4600.pt", map_location="cuda")
    sd = {k.replace(".block_b", ""): v for k, v in st["state"].items() if ".block_a" not in k}
    for n, e in zip(st["ema_names"], st["ema"]): sd[n.replace(".block_b", "")] = e.cuda()
    return sd


def main():
    cfg = yaml.safe_load(open(os.environ.get("MK_CFG", f"{R.CONFIGS}/lw_p2v2_lrdn_std_s0.yaml"))); cfg["id"] = "tmpmk"; cfg["profile"] = False
    SEED = int(os.environ.get("MK_SEED", 0)); cfg["seed"] = SEED; SUF = os.environ.get("MK_TAG", "") + (f"_s{SEED}" if SEED else "")
    data = (R.D.load_qnli if cfg["dataset"] == "qnli" else R.D.load_cifar100)(R.DATA); tr, te = data["train"], data["test"]

    def hook(model, manager, vcon, tr_, va, te_):
        ini = {k: v.detach().clone() for k, v in model.state_dict().items()}
        src = dict(init=ini, vcon=load("lw_p2_lrdn_vcon_s0"), std=load("lw_p2v2_lrdn_std_s0")) if not (SEED or os.environ.get("MK_TAG")) else dict(init=ini, vcon=ini, std=ini)
        if os.environ.get("MK_VSRC"): src = dict(init=ini, vcon=load(os.environ["MK_VSRC"]), std=load(os.environ["MK_SSRC"]))  # altri seed: sorgenti indicate
        layers = [k[:-len(".linear_V.weight")] for k in src["init"] if k.endswith(".linear_V.weight")]
        svd = {s: {} for s in src}
        for s in src:
            for l in layers:
                W = src[s][l + ".weight"].float() @ src[s][l + ".linear_V.weight"].float()
                U, S, Vh = torch.linalg.svd(W, full_matrices=False); r = src[s][l + ".linear_V.weight"].shape[0]
                svd[s][l] = (U[:, :r], S[:r], Vh[:r])
        # statistiche
        for a, b in (("init", "vcon"), ("init", "std"), ("vcon", "std")):
            ds, ou, ov = [], [], []
            for l in layers:
                Ua, Sa, Va = svd[a][l]; Ub, Sb, Vb = svd[b][l]
                ds.append(((Sa - Sb).norm() / Sa.norm()).item()); ou.append(((Ua.T @ Ub).norm() ** 2 / Ua.shape[1]).item()); ov.append(((Va @ Vb.T).norm() ** 2 / Va.shape[0]).item())
            print(f"{a:5s} vs {b:5s}: diff. relativa spettro {sum(ds)/len(ds):.3f}  sovrapp. sottospazio uscita {sum(ou)/len(ou):.3f} ingresso {sum(ov)/len(ov):.3f}", flush=True)
        def prod(s, l): return src[s][l + ".weight"].float() @ src[s][l + ".linear_V.weight"].float()

        def PU(s, l): U = svd[s][l][0]; return U @ U.T

        def PV(s, l): V = svd[s][l][2]; return V.T @ V
        # set2: W costruita esplicitamente, poi SVD di rango r. Nome -> (funzione W(l), sorgente dei bias)
        SET2 = dict(
            IVb=(lambda l: svd["init"][l][0] @ torch.diag(svd["vcon"][l][1]) @ svd["init"][l][2], "vcon"),   # direzioni init, spettro VCON, bias VCON
            VVbI=(lambda l: prod("vcon", l), "init"),                                                       # VCON con i bias iniziali
            spanV_mapI=(lambda l: PU("vcon", l) @ prod("init", l) @ PV("vcon", l), "vcon"),                # sottospazi VCON, mappa interna init
            spanI_mapV=(lambda l: PU("init", l) @ prod("vcon", l) @ PV("init", l), "vcon"),                # sottospazi init, mappa interna VCON
            outI=(lambda l: PU("init", l) @ prod("vcon", l), "vcon"),                                       # VCON riportata nel sottospazio di uscita init
            inI=(lambda l: prod("vcon", l) @ PV("init", l), "vcon"),                                        # VCON riportata nel sottospazio di ingresso init
            half=(lambda l: 0.5 * (prod("init", l) + prod("vcon", l)), "vcon"),                             # metà spostamento
            quarter=(lambda l: 0.75 * prod("init", l) + 0.25 * prod("vcon", l), "vcon"))
        if os.environ.get("MK_SET") == "4":  # da zero: peso DENSO proiettato su sottospazi naive / calibrati (SVD-LLM v2), mappa migliore in norma di Frobenius
            dense = torch.load(R.baseline_path(cfg), map_location="cuda")
            cal = {n: (b[0].cuda(), b[1].cuda()) for n, b in torch.load(os.path.join(R.RES, f"calib_bases{SUF}.pt")).items()}
            def Wd(l): return dense[l + ".weight"].float()
            def Pin(l): Q = cal[l][0]; return Q @ Q.T
            def Pout(l): Q = cal[l][1]; return Q @ Q.T
            SET4 = dict(calIn=lambda l: Wd(l) @ Pin(l), calOut=lambda l: Pout(l) @ Wd(l), naiveChk=lambda l: Wd(l))
            for name, fW in SET4.items():
                out = {k: v.clone() for k, v in src["init"].items()}
                for l in layers:
                    r = svd["init"][l][1].shape[0]; U, S, Vh = torch.linalg.svd(fW(l), full_matrices=False); U, S, Vh = U[:, :r], S[:r], Vh[:r]; q = S.sqrt()
                    out[l + ".weight"] = (U * q).to(src["init"][l + ".weight"].dtype); out[l + ".linear_V.weight"] = (q[:, None] * Vh).to(src["init"][l + ".linear_V.weight"].dtype)
                d = f"{R.OUTR}/lw18_mk_{name}{SUF}"; os.makedirs(d, exist_ok=True)
                torch.save(dict(step=0, state={k: v.cpu() for k, v in out.items()}, ema=None), f"{d}/state_0.pt"); print("salvato", d, flush=True)
            return None
        if os.environ.get("MK_SET") == "3":  # spazio dei fattori: componente lungo il gradiente iniziale della rete rotta (lw_align ALIGN_SAVE)
            gr = torch.load(os.environ["MK_GRADS"], map_location="cuda")["broken"]; gen = torch.Generator(device="cuda").manual_seed(7)
            def fac(s, l): return torch.cat([src[s][l + ".weight"].float().flatten(), src[s][l + ".linear_V.weight"].float().flatten()])
            E, C, CV = {}, {}, {}
            for l in layers:
                e = -torch.cat([gr[l][0].flatten(), gr[l][1].flatten()]).float(); E[l] = e / e.norm()
                C[l] = ((fac("std", l) - fac("init", l)) @ E[l]).item(); CV[l] = ((fac("vcon", l) - fac("init", l)) @ E[l]).item()
                print(f"{l}: proiezione std {C[l]:+.4f} vcon {CV[l]:+.4f} |D_std| {(fac('std', l) - fac('init', l)).norm():.3f}", flush=True) if l.endswith("layers.5.mlp.fc1") else None
            print(f"cos medio nello spazio dei fattori: std {sum(C[l] / (fac('std', l) - fac('init', l)).norm().item() for l in layers)/len(layers):+.4f} "
                  f"vcon {sum(CV[l] / (fac('vcon', l) - fac('init', l)).norm().item() for l in layers)/len(layers):+.4f}", flush=True)
            def rnd(l): z = torch.randn(E[l].shape, device="cuda", generator=gen); return z / z.norm()
            SET3 = dict(S_noGb=("std", lambda l: -C[l] * E[l]), V_noGb=("vcon", lambda l: -CV[l] * E[l]), V_plusGb=("vcon", lambda l: C[l] * E[l]),
                        V_plusGb3=("vcon", lambda l: 3 * C[l] * E[l]), V_plusGb10=("vcon", lambda l: 10 * C[l] * E[l]), V_plusRnd3=("vcon", lambda l: 3 * abs(C[l]) * rnd(l)))
            for name, (s, fd) in SET3.items():
                out = {k: v.clone() for k, v in src[s].items() if k in src["init"]}
                for l in layers:
                    f = fac(s, l) + fd(l); nU = src["init"][l + ".weight"].numel()
                    out[l + ".weight"] = f[:nU].view_as(src["init"][l + ".weight"]).to(src["init"][l + ".weight"].dtype)
                    out[l + ".linear_V.weight"] = f[nU:].view_as(src["init"][l + ".linear_V.weight"]).to(src["init"][l + ".linear_V.weight"].dtype)
                d = f"{R.OUTR}/lw18_mk_{name}{os.environ.get('MK_OUTSUF', '')}"; os.makedirs(d, exist_ok=True)
                torch.save(dict(step=4600, state={k: v.cpu() for k, v in out.items()}, ema=None), f"{d}/state_4600.pt"); print("salvato", d, flush=True)
            return None
        todo = SET2 if os.environ.get("MK_SET") == "2" else {n: None for n in HYB}
        for name in todo:
            out = {k: v.clone() for k, v in src["vcon"].items() if k in src["init"]}
            for l in layers:
                if todo[name] is None:
                    sv, ss = HYB[name]; U, _, Vh = svd[sv][l]; S = svd[ss][l][1]; bsrc = sv
                else:
                    fW, bsrc = todo[name]; r = svd["init"][l][1].shape[0]
                    U, S, Vh = torch.linalg.svd(fW(l), full_matrices=False); U, S, Vh = U[:, :r], S[:r], Vh[:r]
                q = S.sqrt()
                out[l + ".weight"] = (U * q).to(src["init"][l + ".weight"].dtype)
                out[l + ".linear_V.weight"] = (q[:, None] * Vh).to(src["init"][l + ".linear_V.weight"].dtype)
                out[l + ".bias"] = src[bsrc][l + ".bias"].clone()
            assert set(out) == set(src["init"]), set(src["init"]) - set(out)
            d = f"{R.OUTR}/lw18_mk_{name}{os.environ.get('MK_OUTSUF', '')}"; os.makedirs(d, exist_ok=True)
            torch.save(dict(step=4600, state={k: v.cpu() for k, v in out.items()}, ema=None), f"{d}/state_4600.pt")
            print("salvato", d, flush=True)
        return None

    cfg["post_hook"] = hook
    R.run_one(cfg, tr, te)
    d = os.path.join(R.OUTR, cfg["id"]); os.path.isdir(d) and os.rmdir(d)


if __name__ == "__main__":
    main()
