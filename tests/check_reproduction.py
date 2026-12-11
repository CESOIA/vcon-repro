#!/usr/bin/env python
"""Rerun the first N steps of a paper run and compare its evaluation intervals with the logged ones in results/runs/.

    python tests/check_reproduction.py configs/main/vit_s16/a23_vit_lrdp85_const_vcon_s0.yaml --steps 1000

The rerun writes to a temporary $VCON_RUNS (or --out) and stops after --steps optimisation steps (all steps before are unchanged).
ViT/BERT runs are deterministic on the same hardware and software: validation, test and FLOPs must match exactly. Qwen runs are not
bit-for-bit deterministic (no deterministic algorithms are forced): differences up to --qwen-tol (perplexity) are reported as a pass.
Exit code 0 = pass."""
import argparse, os, subprocess, sys, tempfile
import pandas as pd, yaml
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("--steps", type=int, default=1000); ap.add_argument("--out")
    ap.add_argument("--qwen-tol", type=float, default=0.5)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config)); rid = cfg["id"]
    lm = not cfg.get("model", "").startswith(("vit", "bert"))
    out = a.out or tempfile.mkdtemp(prefix="vcon_check_")
    env = dict(os.environ, VCON_RUNS=out)
    if lm: env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    cmd = [sys.executable, os.path.join(REPO, "scripts", "train_lm.py" if lm else "train.py"), "--config", a.config, "--stop-at-step", str(a.steps)]
    print(" ".join(cmd), "->", out, flush=True)
    subprocess.run(cmd, env=env, check=True)
    new_id = f"{rid}_stop{a.steps}"
    if lm:
        n = pd.read_csv(os.path.join(out, "qwen", new_id + ".csv")); o = pd.read_csv(os.path.join(REPO, "results", "runs", "qwen", rid + ".csv"))
        cols = ["val_loss", "test_wiki_ppl", "flops"]
    else:
        n = pd.read_csv(os.path.join(out, new_id, "intervals.csv")); o = pd.read_csv(os.path.join(REPO, "results", "runs", rid, "intervals.csv"))
        cols = ["val", "test", "flops"]
    j = n.merge(o, on="step", suffixes=("_new", "_logged"))
    assert len(j), "no common evaluation step"
    ok = True
    for c in cols:
        d = (j[c + "_new"] - j[c + "_logged"]).abs().max()
        tol = 0.0 if not lm or c == "flops" else (a.qwen_tol if c == "test_wiki_ppl" else a.qwen_tol / 50)
        print(f"{c:15s} max |new - logged| = {d:.6g} over {len(j)} points (tolerance {tol})")
        ok &= bool(d <= tol)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
