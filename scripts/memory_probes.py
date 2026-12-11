#!/usr/bin/env python
"""Peak GPU memory in training (closure experiment E3): short dedicated runs, 10 warm-up steps, reset of the statistics, 50 measured
steps, evaluation excluded, same batch and precision as the main runs. For every model and compression method (seed-0 configs of the
main table): std, KD, KD+act, VCON and VCON+KD during the transition (t < Q) and after Q; stochastic_swap at mid transition and after Q,
output_mix in the VCON transition window and after Q. Results: rows of $VCON_RUNS/memory_raw.csv; the number of processes on the GPU before every probe is written
to $VCON_RUNS/memory_gpu_before.txt (should be 0). Already measured probes are skipped.

    python scripts/memory_probes.py [--dry-run] [--only vit_s16]"""
import argparse, csv, os, subprocess, sys
import yaml
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RUNS = os.environ.get("VCON_RUNS", os.path.join(REPO, "runs"))
WARM, MEAS = 10, 50
PH = {"vit_s16": (2000, 4500), "bert_base": (2500, 5778), "qwen2.5-0.5b": (0, 60)}  # (start during the transition, start after Q): 60 steps all before / after Q
MID = {"vit_s16": 4500 // 2 - 30, "bert_base": 5778 // 2 - 30, "qwen2.5-0.5b": 0}   # mid transition (Qwen: Q = 60, the window covers the transition)


def arm_of(cfg_path):
    """Arm from the config: method + kd block (KD+act = kd with hidden-state matching)."""
    c = yaml.safe_load(open(os.path.join(REPO, cfg_path))); kd = c.get("kd")
    if c["method"] == "vcon": return "vcon_kd" if kd else "vcon"
    return ("kd_act" if kd.get("hidden") else "kd") if kd else "std"


def probes():
    rows = list(csv.DictReader(open(os.path.join(REPO, "configs", "index.csv"))))
    out = []
    for r in rows:
        if r["group"] != "main" or not r["run_id"].endswith("_s0"): continue
        a = arm_of(r["config"]); m = r["model"]
        if a in ("vcon", "vcon_kd"):
            out += [(m, r["config"], PH[m][0], f"{a}:transition"), (m, r["config"], PH[m][1], f"{a}:after_Q")]
        else:
            out.append((m, r["config"], 0, a))
    for r in rows:
        if r["group"].startswith("closure/") and r["run_id"].endswith("_s0"):
            m = r["model"]
            if "e1_" in r["group"]:
                out += [(m, r["config"], MID[m], "stochastic_swap:mid_transition"), (m, r["config"], PH[m][1], "stochastic_swap:after_Q")]
            else:  # output_mix: same transition window as VCON
                out += [(m, r["config"], PH[m][0], "output_mix:transition"), (m, r["config"], PH[m][1], "output_mix:after_Q")]
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--only")
    a = ap.parse_args()
    raw = os.path.join(RUNS, "memory_raw.csv")
    have = {(r["run_id"].removeprefix("probe_"), r["phase"]) for r in csv.DictReader(open(raw))} if os.path.exists(raw) else set()
    P = probes(); print(len(P), "probes")
    os.makedirs(os.path.join(RUNS, "logs"), exist_ok=True)
    for m, cfg, start, tag in P:
        rid = os.path.basename(cfg)[:-5]
        if (a.only and a.only != m) or (rid, tag) in have: continue
        print(rid, tag, start, flush=True)
        if a.dry_run: continue
        n = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        open(os.path.join(RUNS, "memory_gpu_before.txt"), "a").write(f"{rid}|{tag}|{len(n.splitlines()) if n else 0}\n")
        lm = m.startswith("qwen"); env = dict(os.environ)
        if lm: env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
        else: env.pop("PYTORCH_ALLOC_CONF", None)
        cmd = [sys.executable, os.path.join(REPO, "scripts", "train_lm.py" if lm else "train.py"), "--config", os.path.join(REPO, cfg),
               "--probe", str(start), str(WARM), str(MEAS), "--probe-tag", tag]
        with open(os.path.join(RUNS, "logs", f"probe_{rid}_{tag.replace(':', '_')}.log"), "w") as lf:
            subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)


if __name__ == "__main__":
    main()
