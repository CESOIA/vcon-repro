"""Paths shared by the analysis scripts. Inputs: configs/ and results/runs/ (raw logs); outputs: results/derived/ (CSV),
results/tables/ (LaTeX) and results/figures/. Every script can be run on its own, in the order of analysis/make_all.sh."""
import os
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CONFIGS = os.path.join(REPO, "configs")
RUNS = os.environ.get("VCON_RESULTS_RUNS", os.path.join(REPO, "results", "runs"))
DER = os.path.join(REPO, "results", "derived")
TAB = os.path.join(REPO, "results", "tables")
FIG = os.path.join(REPO, "results", "figures")
for _d in (DER, TAB, FIG):
    os.makedirs(_d, exist_ok=True)


def intervals_path(run_id, model):
    """Evaluation intervals of a run (ViT/BERT: <run>/intervals.csv; Qwen: qwen/<run>.csv)."""
    return os.path.join(RUNS, "qwen", run_id + ".csv") if str(model).startswith("qwen") else os.path.join(RUNS, run_id, "intervals.csv")
