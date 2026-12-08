"""Cotangent against Voronoi two-point viscous flux on the three 2D shear
flows (2026-12-08).

In 2D the Voronoi two-point weight of an edge, |S^V_ij| / |d_ij|, is the
cotangent weight (cot a + cot b) / 2 of the P1 stiffness on every mesh
(test_voronoi_viscous_flux.py), and on a Delaunay mesh every weight at a
free vertex is nonnegative, so the step bounds agree too.  The runs of
``--viscous-flux two_point_voronoi`` should therefore repeat the preset
runs (cotangent) to round-off.  This script reads the series of both and
writes, per case, motion arm and refinement:

    rel_dE = max over samples |E_vor(t_k) - E_cot(t_k)| / E_cot(t_k)

with E the nodal L2 error of the README, the number of steps of each run
and the largest difference of the sample times.

    python cases_dynamic/shear_verification/compare_viscous_fluxes.py
"""
from __future__ import annotations

import csv
import os

CASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(CASE_DIR, 'results')
CASES = ('shear_wave_2D', 'couette_startup_2D', 'stokes_second_2D')


def _read(path: str) -> list[dict[str, str]]:
    with open(path) as fh:
        return list(csv.DictReader(fh))


def compare(case: str, flux: str = 'two_point_voronoi') -> list[dict]:
    base, other = (os.path.join(RESULTS, case),
                   os.path.join(RESULTS, f'{case}_{flux}'))
    runs_b = {(r['arm'], r['refinement']): r
              for r in _read(os.path.join(base, 'runs.csv'))}
    runs_o = {(r['arm'], r['refinement']): r
              for r in _read(os.path.join(other, 'runs.csv'))}
    ser_b, ser_o = (_read(os.path.join(d, 'series.csv')) for d in (base, other))
    rows = []
    for key in sorted(set(runs_b) & set(runs_o)):
        sb = [r for r in ser_b if (r['arm'], r['refinement']) == key]
        so = [r for r in ser_o if (r['arm'], r['refinement']) == key]
        n = min(len(sb), len(so))
        rel = max(abs(float(a['l2']) - float(b['l2'])) / float(b['l2'])
                  for a, b in zip(so[:n], sb[:n]))
        dt = max(abs(float(a['t']) - float(b['t']))
                 for a, b in zip(so[:n], sb[:n]))
        rows.append(dict(case=case, arm=key[0], refinement=int(key[1]),
                         n_steps_cot=int(runs_b[key]['n_steps']),
                         n_steps_vor=int(runs_o[key]['n_steps']),
                         l2_max_cot=float(runs_b[key]['l2_max']),
                         l2_max_vor=float(runs_o[key]['l2_max']),
                         rel_dE=rel, max_dt_sample=dt,
                         n_samples=n))
    return rows


def main() -> list[dict]:
    rows = [r for case in CASES for r in compare(case)]
    out = os.path.join(RESULTS, 'viscous_flux_comparison_2026-12-08.csv')
    with open(out, 'x', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({k: (f'{v:.3g}' if isinstance(v, float) else v)
               for k, v in r.items()})
    return rows


if __name__ == '__main__':
    main()
