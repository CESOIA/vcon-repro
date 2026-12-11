#!/usr/bin/env python
"""Run a list of configs one after the other on one GPU, skipping runs that already finished.

    python scripts/run_queue.py configs/main/vit_s16            # every config under a folder
    python scripts/run_queue.py configs/index.csv --group main  # the configs of one group of configs/index.csv
    python scripts/run_queue.py a.yaml b.yaml --dry-run

A run is finished when its outputs exist ($VCON_RUNS/<id>/curve.json for ViT/BERT, a row in $VCON_RUNS/qwen/runs_qwen.csv for Qwen).
Logs: $VCON_RUNS/logs/<id>.log. Failed runs are listed in $VCON_RUNS/logs/failed.txt and the queue continues."""
import argparse, csv, glob, os, subprocess, sys
import yaml
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RUNS = os.environ.get("VCON_RUNS", os.path.join(REPO, "runs"))


def configs(args):
    out = []
    for a in args.paths:
        if a.endswith(".csv"):
            out += [os.path.join(REPO, r["config"]) for r in csv.DictReader(open(a)) if not args.group or r["group"] == args.group or r["group"].startswith(args.group + "/")]
        elif os.path.isdir(a):
            out += sorted(glob.glob(os.path.join(a, "**", "*.yaml"), recursive=True))
        else:
            out.append(a)
    return out


def done(cfg):
    if cfg.get("model", "").startswith(("vit", "bert")):
        return os.path.exists(os.path.join(RUNS, cfg["id"], "curve.json"))
    p = os.path.join(RUNS, "qwen", "runs_qwen.csv")
    return os.path.exists(p) and any(r["run_id"] == cfg["id"] for r in csv.DictReader(open(p)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+"); ap.add_argument("--group"); ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    logs = os.path.join(RUNS, "logs"); os.makedirs(logs, exist_ok=True)
    todo = configs(args)
    for f in todo:
        cfg = yaml.safe_load(open(f))
        if done(cfg):
            print("done   ", cfg["id"]); continue
        lm = not cfg.get("model", "").startswith(("vit", "bert"))  # Qwen configs have no `model` key
        cmd = [sys.executable, os.path.join(REPO, "scripts", "train_lm.py" if lm else "train.py"), "--config", f]
        print("running", cfg["id"], flush=True)
        if args.dry_run: continue
        env = dict(os.environ)
        if lm: env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")  # as in the Qwen paper runs
        with open(os.path.join(logs, cfg["id"] + ".log"), "w") as lf:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env).returncode
        if rc != 0 or not done(cfg):
            open(os.path.join(logs, "failed.txt"), "a").write(f"{cfg['id']}\t{f}\n"); print("FAILED ", cfg["id"], flush=True)


if __name__ == "__main__":
    main()
