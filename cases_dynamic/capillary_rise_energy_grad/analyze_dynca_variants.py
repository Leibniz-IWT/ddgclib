#!/usr/bin/env python3
"""Compare the smoke runs of the full Lagrangian driver
(``cases_dynamic/capillary_rise/capillary_rise_2D_dynCA.py``) across the
sound-speed sweep and the free-surface modifications.

Reads ``cases_dynamic/capillary_rise/results/dynca_2d_*_smoke.json`` and
writes ``results/dynca_variants.json`` plus
``fig/dynca_variants_{height,pressure}.png`` in this case directory.

Usage:  python cases_dynamic/capillary_rise_energy_grad/analyze_dynca_variants.py
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_FIG = os.path.join(_HERE, "fig")
_RESULTS = os.path.join(_HERE, "results")
_DYNCA = os.path.join(_HERE, "..", "capillary_rise", "results")


def label_of(r: dict, name: str) -> str:
    """Human-readable variant label from the result file name (which
    carries every flag) plus the stored options."""
    core = name.replace("dynca_2d_water_R0.5mm", "").replace(".json", "").strip("_")
    bits = [core or "baseline"]
    if r.get("ca_model"):
        bits.append(f"model={r['ca_model']['name']}")
    else:
        bits.append("measured CA(t)")
    if r.get("delta_diff", 0.0):
        bits.append(f"delta={r['delta_diff']:g}")
    if r.get("quiescent"):
        bits.append("QUIESCENT")
    return " | ".join(bits)


def is_fixed(name: str) -> bool:
    """Runs made after the corner-vertex fix carry 'fix' or 'guard' in the tag."""
    return "fix" in name or "guard" in name


def main() -> dict:
    rows = []
    for path in sorted(glob.glob(os.path.join(_DYNCA, "dynca_2d_water_R0.5mm*_smoke.json"))):
        with open(path) as f:
            r = json.load(f)
        r["_file"] = os.path.basename(path)
        rows.append(r)
    if not rows:
        print("no smoke results found")
        return {}
    rows.sort(key=lambda r: (not is_fixed(r["_file"]), r["l2_h_norm"]))
    print("%-72s %8s %8s %8s %9s %9s %6s %7s" % (
        "variant (fixed driver first, sorted by L2)", "h_end/exp", "err%", "L2", "p_s_max", "p_s_min", "caps", "steps"))
    summary = []
    for r in rows:
        ps_max = max(r.get("p_surf_max", [0.0])[1:] or [0.0])
        ps_min = min(r.get("p_surf_min", [0.0])[1:] or [0.0])
        entry = {
            "file": r["_file"], "label": label_of(r, r["_file"]),
            "h_end": r["h_sim"][-1], "h_exp_end": r["h_exp"][-1],
            "err_final_rel": r["err_final_rel"], "l2": r["l2_h_norm"],
            "p_surf_max": ps_max, "p_surf_min": ps_min,
            "n_cap_events": r.get("n_cap_events", 0),
            "n_cl_cap_events": r.get("n_cl_cap_events", 0),
            "steps": r["steps"], "aborted": r.get("aborted"), "mass_err": r["mass_err"],
            "c0_factor": r.get("c0_factor", 10.0), "K_eos": r.get("K_eos"),
        }
        entry["fixed_driver"] = is_fixed(r["_file"])
        summary.append(entry)
        print("%-72s %8.3f %8.1f %8.3f %9.1f %9.1f %6d %7d %s" % (
            entry["label"][:72], entry["h_end"] / entry["h_exp_end"], 100 * entry["err_final_rel"],
            entry["l2"], ps_max, ps_min, entry["n_cap_events"], entry["steps"],
            f"ABORT: {entry['aborted']}" if entry["aborted"] else ""))

    shown = [r for r in rows if is_fixed(r["_file"]) and not r.get("quiescent")]
    shown.append(next(r for r in rows if r["_file"] == "dynca_2d_water_R0.5mm_smoke.json"))
    fig, ax = plt.subplots(figsize=(9, 5.5))
    r0 = shown[0]
    ax.plot(np.array(r0["t_ode"]), np.array(r0["h_ode_dynCA"]) * 100, "k--", lw=1,
            label="reduced ODE, measured CA(t)")
    for r in shown:
        t = np.array(r["t"])
        st = dict(lw=2.2, color="k") if r["_file"] == "dynca_2d_water_R0.5mm_smoke.json" else dict(lw=1.2)
        ax.plot(t, np.array(r["h_sim"]) * 100, label=label_of(r, r["_file"]) +
                (" (ORIGINAL, before fix)" if "color" in st else ""), **st)
    t = np.array(shown[0]["t"])
    ax.plot(t, np.array(shown[0]["h_exp"]) * 100, "ko", ms=3, mfc="none", label="experiment")
    ax.set_xlabel("t [s]"); ax.set_ylabel("h [cm]")
    ax.set_title("full Lagrangian driver after the corner fix, water R = 0.5 mm")
    ax.legend(fontsize=6); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(_FIG, "dynca_variants_height.png"), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for r in shown:
        if "p_col_std" not in r:
            continue
        t = np.array(r["t"])
        st = dict(lw=2.2, color="k") if r["_file"] == "dynca_2d_water_R0.5mm_smoke.json" else dict(lw=1.0)
        axes[0].semilogy(t[1:], np.maximum(r["p_col_std"][1:], 1e-2), label=label_of(r, r["_file"]), **st)
        axes[1].plot(t, r["p_surf_min"], label=label_of(r, r["_file"]), **st)
    for ax, ttl in zip(axes, ("std of EOS pressure in the column (noise)", "min EOS pressure of surface half-cells")):
        ax.axhline(0.0, color="k", lw=0.8)
        ax.set_xlabel("t [s]"); ax.set_ylabel("p [Pa]"); ax.set_title(ttl)
        ax.grid(True, alpha=0.3); ax.legend(fontsize=5)
    fig.tight_layout()
    fig.savefig(os.path.join(_FIG, "dynca_variants_pressure.png"), dpi=150)
    plt.close(fig)
    with open(os.path.join(_RESULTS, "dynca_variants.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("  -> fig/dynca_variants_height.png, fig/dynca_variants_pressure.png, results/dynca_variants.json")
    return {"rows": summary}


if __name__ == "__main__":
    main()
