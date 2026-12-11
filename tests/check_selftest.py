#!/usr/bin/env python
"""Read the output of a --selftest run on stdin, echo it, and exit != 0 unless the SELFTEST line satisfies every check.
Used by run_selftests.sh for the Qwen script, whose self-tests print the measurements without a pass/fail flag."""
import json, sys
text = sys.stdin.read(); sys.stdout.write(text)
lines = [l for l in text.splitlines() if l.startswith("SELFTEST ")]
if not lines: sys.exit("no SELFTEST line")
d = json.loads(lines[-1][len("SELFTEST "):])
checks = {}
if d.get("passed") is not None: checks["passed"] = d["passed"] is True
for k in ("z0_vs_dense_maxabs", "z1_vs_compressed_maxabs", "alpha0_vs_dense_maxabs", "alpha1_vs_compressed_maxabs", "alpha03_vs_combination_maxabs"):
    if k in d: checks[k] = d[k] == 0.0
for k in ("unselected_blockb_grad_none", "selected_blockb_has_grad", "orig_params_grad_none"):
    if k in d: checks[k] = d[k] is True
if "after_Q_blocka_calls" in d: checks["after_Q_blocka_calls"] = d["after_Q_blocka_calls"] == 0
if "transition_blocka_calls" in d: checks["blocka_calls == n_z0"] = d["transition_blocka_calls"] == d["transition_n_z0"]
if "frac_vs_alpha_bins" in d: checks["frac_vs_alpha (|diff| <= 0.05)"] = all(abs(a - f) <= 0.05 for a, f in d["frac_vs_alpha_bins"])
if "flops_rel_err" in d: checks["flops_rel_err"] = d["flops_rel_err"] < 1e-9
for k, v in (("alpha0_calls_orig_comp", [1, 0]), ("alpha1_calls_orig_comp", [0, 1]), ("alpha03_calls_orig_comp", [1, 1])):
    if k in d: checks[k] = list(d[k]) == v
if "comp_params_with_grad" in d: a, b = d["comp_params_with_grad"].split("/"); checks["comp_params_with_grad"] = a == b
if not checks: sys.exit("no known check in SELFTEST line")
bad = [k for k, ok in checks.items() if not ok]
print("SELFTEST CHECKS:", "all passed" if not bad else "FAILED " + ", ".join(bad), f"({len(checks)} checks)")
sys.exit(1 if bad else 0)
