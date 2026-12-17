#!/usr/bin/env python
"""VCON fa una calibrazione implicita? Sovrapposizione dei sottospazi di ingresso (righe di V) e di uscita (colonne di U) di ogni stato con quelli
dell'inizializzazione CALIBRATA (SVD-LLM v2, cella lrdc) e di quella naive (SVD troncata). Sovrapposizione = ||Qa^T Qb||^2 / r.
Fase 1 (CALIB_PHASE=save): salva le basi dell'init calibrato in results/calib_bases.pt (hook sul config lrdc).
Fase 2: python lw_calibov.py RUN STEP [...] (RUN=init per l'init naive) -> stampa e results/calibov.csv"""
import csv, os, sys
import torch, yaml
CODE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, CODE)
import lw_run as R
from transformersurgeon.blocks import VCONBlock
SEED = int(os.environ.get("MK_SEED", 0))
BP = os.path.join(R.RES, f"calib_bases{os.environ.get('MK_TAG', '')}{'_s%d' % SEED if SEED else ''}.pt")


def qb(U, V): return torch.linalg.qr(V.float().T).Q, torch.linalg.qr(U.float()).Q


def main():
    a = sys.argv[1:]; phase = os.environ.get("CALIB_PHASE")
    conf = "lw_p2v2_lrdc_vcon_s0" if phase == "save" else "lw_p2_lrdn_vcon_s0"
    cfg = yaml.safe_load(open(os.environ.get("CAL_CFG", f"{R.CONFIGS}/{conf}.yaml"))); cfg["id"] = "tmpcalibov"; cfg["profile"] = False; cfg["seed"] = SEED
    data = (R.D.load_qnli if cfg["dataset"] == "qnli" else R.D.load_cifar100)(R.DATA); tr, te = data["train"], data["test"]

    def hook(model, manager, vcon, tr_, va, te_):
        blocks = {n: m for n, m in model.named_modules() if isinstance(m, VCONBlock)}
        own = {n: qb(m.block_b.weight.detach(), m.block_b.linear_V.weight.detach()) for n, m in blocks.items()}
        if phase == "save":
            torch.save({n: (b[0].cpu(), b[1].cpu()) for n, b in own.items()}, BP); print("salvate", BP); return []
        cal = {n: (b[0].cuda(), b[1].cuda()) for n, b in torch.load(BP).items()}
        def ov(A, B): return ((A.T @ B) ** 2).sum().item() / A.shape[1]
        rows = []
        for run, step in zip(a[::2], a[1::2]):
            if run == "init": bs = own
            else:
                st = torch.load(f"{R.OUTR}/{run}/state_{step}.pt", map_location="cuda"); sd = dict(st["state"])
                if st.get("ema") is not None: sd.update(dict(zip(st["ema_names"], st["ema"])))
                sd = {k.replace(".block_b", ""): v for k, v in sd.items() if ".block_a" not in k}
                bs = {n: qb(sd[n + ".weight"], sd[n + ".linear_V.weight"]) for n in blocks}
            r = dict(run=run, step=step)
            for side, j in (("in", 0), ("out", 1)):
                r[f"{side}_cal"] = sum(ov(bs[n][j], cal[n][j]) for n in blocks) / len(blocks)
                r[f"{side}_naive"] = sum(ov(bs[n][j], own[n][j]) for n in blocks) / len(blocks)
            print(f"{run:26s} {step:>6} ingresso: vs calibrato {r['in_cal']:.4f} vs naive-init {r['in_naive']:.4f} | uscita: vs calibrato {r['out_cal']:.4f} vs naive-init {r['out_naive']:.4f}", flush=True)
            rows.append(r)
        return rows

    cfg["post_hook"] = hook
    rows = R.run_one(cfg, tr, te)
    d = os.path.join(R.OUTR, cfg["id"]); os.path.isdir(d) and os.rmdir(d)
    if rows:
        p = os.path.join(R.RES, "calibov.csv"); new = not os.path.exists(p)
        with open(p, "a", newline="") as fh:
            w = csv.DictWriter(fh, list(rows[0].keys())); new and w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
