#!/usr/bin/env python3
"""Collect ``results/meniscus_*.json`` into a table and the mesh-convergence
figure ``fig/meniscus_convergence.png``.

Usage:  python cases_dynamic/capillary_rise_energy_grad/summarize_meniscus_runs.py
"""
from __future__ import annotations

import glob
import json
import math
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_FIG = os.path.join(_HERE, "fig")
_RESULTS = os.path.join(_HERE, "results")


def main() -> dict:
    rows = []
    for path in sorted(glob.glob(os.path.join(_RESULTS, "meniscus_*.json"))):
        with open(path) as f:
            r = json.load(f)
        r["_file"] = os.path.basename(path)
        rows.append(r)
    if not rows:
        print("no meniscus results found")
        return {}
    hdr = ("%-52s %3s %5s %5s %8s %8s %8s %8s %8s %8s %9s %7s %8s"
           % ("run", "dim", "n", "nv", "L2h/exp", "L2h/A", "L2h/B", "L2th/exp", "L2th/B",
              "th_end", "YL_med", "steps", "wall[s]"))
    print(hdr)
    for r in rows:
        print("%-52s %3d %5d %5d %8.4f %8.4f %8s %8.4f %8s %9s %9.1e %7d %8.1f" % (
            r["_file"].replace("meniscus_", "").replace(".json", "")[:52], r["dim"], r["n"],
            r["n_vertices"], r["l2_h_vs_exp"], r["l2_h_vs_A"],
            ("%.4f" % r["l2_h_vs_B"]) if "l2_h_vs_B" in r else "-",
            r["l2_theta_vs_exp"], ("%.4f" % r["l2_theta_vs_B"]) if "l2_theta_vs_B" in r else "-",
            "%.2f/%.2f" % (r["theta_final_deg"], r["theta_exp_final_deg"]),
            r["yl_residual_median"], r["steps"], r["wall_s"]))

    # convergence figure: short-window linear-friction water runs
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    summary = {"rows": [{k: v for k, v in r.items() if k not in ("history", "A", "B")} for r in rows]}
    for ax, dim in zip(axes, (2, 3)):
        sel = [r for r in rows if r["dim"] == dim and "_short" in r["_file"]
               and r["model"]["name"] == "linear-friction" and r["fluid"] == "water"
               and r["operator"] == "ddgclib"]
        sel.sort(key=lambda r: r["n"])
        if not sel:
            continue
        n = np.array([r["n"] for r in sel], float)
        hm = np.array([r["h_mesh"] for r in sel])
        eB = np.array([r["l2_h_vs_B"] for r in sel])
        eT = np.array([r["l2_theta_vs_B"] for r in sel])
        ax.loglog(hm * 1e6, eB, "o-", label="L2(h_C - h_B)")
        ax.loglog(hm * 1e6, eT, "s-", label=r"L2($\theta_C - \theta_B$)")
        ax.loglog(hm * 1e6, eB[0] * (hm / hm[0]), "k:", lw=1, label="first order")
        rate = math.log(eB[0] / eB[-1]) / math.log(hm[0] / hm[-1]) if len(sel) > 1 else float("nan")
        ax.set_title(f"{dim}D discrete meniscus vs lumped model (rate {rate:.2f})")
        ax.set_xlabel("mesh size [um]"); ax.set_ylabel("normalised L2")
        ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=8)
        summary[f"convergence_{dim}d"] = {"n": n.tolist(), "h_mesh": hm.tolist(),
                                          "l2_h_vs_B": eB.tolist(), "l2_theta_vs_B": eT.tolist(),
                                          "rate_h": rate}
    fig.tight_layout()
    fig.savefig(os.path.join(_FIG, "meniscus_convergence.png"), dpi=150)
    fig.savefig(os.path.join(_FIG, "meniscus_convergence.pdf"))
    plt.close(fig)
    print("  -> fig/meniscus_convergence.png")
    with open(os.path.join(_RESULTS, "meniscus_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("  -> results/meniscus_summary.json")
    return summary


if __name__ == "__main__":
    main()
