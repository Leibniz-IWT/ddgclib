#!/usr/bin/env python3
"""Step-size / protocol independence of the hysteresis measurement.

For every run in the argument list (complete or partial: the branches
that are missing are simply skipped) this prints

  * the advancing branch: apparent angle, contact radius, residual and
    volume error of every point (so the budget dependence is visible),
  * the branch separation at equal *actual* volume, over whatever
    overlap the recorded branches have,

and writes stepstudy.json for the LaTeX report.
"""
import json
import pickle
import sys

import numpy as np

V0 = 0.2431938781605427


def load(tag):
    with open(f'hyst_{tag}.pkl', 'rb') as f:
        return pickle.load(f)


def sep_at_equal_volume(run):
    """theta_a, theta_r and dRf where the branches overlap in volume."""
    res = run['results']
    vol = np.array([r['volume'] for r in res])
    th = np.array([r['theta'] for r in res])
    rf = np.array([r['RadFoot'] for r in res])
    ph = np.array([r['phase'] for r in res])
    up, dn = ph == 'up', ph == 'down'
    out = {}
    if up.sum() < 2 or dn.sum() < 1:
        return None
    iu, idn = np.argsort(vol[up]), np.argsort(vol[dn])
    vu, tu, ru = vol[up][iu], th[up][iu], rf[up][iu]
    vd, td, rd = vol[dn][idn], th[dn][idn], rf[dn][idn]
    lo, hi = max(vu[0], vd[0]), min(vu[-1], vd[-1])
    if hi <= lo:
        return None
    g = np.linspace(lo, hi, 400)
    du = np.interp(g, vu, tu) - np.interp(g, vd, td)
    dr = np.interp(g, vu, ru) - np.interp(g, vd, rd)
    k = int(np.argmax(du))
    return dict(theta_a=float(np.interp(g[k], vu, tu)),
                theta_r=float(np.interp(g[k], vd, td)),
                dtheta=float(du[k]), dRf=float(dr[k]),
                vol_at_sep=float(g[k]),
                vol_range=[float(lo), float(hi)])


def up_branch(run):
    res = [r for r in run['results'] if r['phase'] == 'up']
    if not res:
        return None
    th = np.array([r['theta'] for r in res])
    ve = np.array([abs(r['volume'] / r['V_target'] - 1) for r in res])
    mf = np.array([r['maxForce'] for r in res])
    return dict(theta_a=float(th.max()), theta_a_at=float(th.argmax()),
                vol_err_max=float(ve.max()), resid_max=float(mf.max()),
                n=len(res))


def main():
    out = {}
    for tag in sys.argv[1:]:
        r = load(tag)
        a = r['args']
        m = dict(budget=int(a['max_steps']), dt=float(a['dt']),
                 polytropic=float(r['params']['polytropic']),
                 n_up=int(a['n_up']), n_down=int(a['n_down']),
                 dtheta=float(a['dtheta']), density=float(a['density']),
                 clean=bool(a.get('clean', False)))
        m['up'] = up_branch(r)
        m['sep'] = sep_at_equal_volume(r)
        res = r['results']
        m['vol_lag_max'] = float(max(abs(x['volume'] / x['V_target'] - 1)
                                     for x in res))
        m['resid_max'] = float(max(x['maxForce'] for x in res))
        m['n_points'] = len(res)
        m['p_min'] = float(min(x['p_apex'] for x in res))
        m['p_target_min'] = float(min(
            2.0 / (x['V_target'] / V0) ** (1.0 / 3.0) for x in res))
        out[tag] = m
        s = m['sep']
        print(f"{tag:9s} budget={m['budget']:4d} dt={m['dt']:.4f} k={m['polytropic']:4.0f} "
              f"nup={m['n_up']:2d} clean={int(m['clean'])}: "
              f"up: th_a={m['up']['theta_a']:.2f} ver={100*m['up']['vol_err_max']:.1f}% "
              f"res={m['up']['resid_max']:.1e} | "
              + (f"sep: dth={s['dtheta']:+.2f} dRf={s['dRf']:+.4f} "
                 f"(th_a={s['theta_a']:.2f} th_r={s['theta_r']:.2f} at V={s['vol_at_sep']:.3f})"
                 if s else "sep: n/a")
              + f" | lag={100*m['vol_lag_max']:.0f}% p_min={m['p_min']:.3f}",
              flush=True)
    with open('stepstudy.json', 'w') as f:
        json.dump(out, f, indent=1)


def up_branch_diff(runA, runB):
    """theta_A - theta_B and Rf_A - Rf_B on the ADVANCING branch only.

    The advancing branch is free of the unloading artefact, so this is
    the converged, protocol-clean measure of the pinning: both runs are
    inflated from the same initial mesh through the same volume ladder.
    """
    def up(run):
        res = [r for r in run['results'] if r['phase'] == 'up']
        v = np.array([r['volume'] for r in res])
        o = np.argsort(v)
        return (v[o], np.array([r['theta'] for r in res])[o],
                np.array([r['RadFoot'] for r in res])[o])
    va, ta, ra = up(runA)
    vb, tb, rb = up(runB)
    lo, hi = max(va[0], vb[0]), min(va[-1], vb[-1])
    g = np.linspace(lo, hi, 300)
    dth = np.interp(g, va, ta) - np.interp(g, vb, tb)
    drf = np.interp(g, va, ra) - np.interp(g, vb, rb)
    return dict(vol_range=[float(lo), float(hi)],
                dtheta_mean=float(dth.mean()), dtheta_max=float(dth.max()),
                dtheta_min=float(dth.min()),
                dRf_mean=float(drf.mean()), dRf_max=float(drf.max()),
                dRf_min=float(drf.min()))



if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'diff':
        A, B = load(sys.argv[2]), load(sys.argv[3])
        d = up_branch_diff(A, B)
        print(f'{sys.argv[2]} - {sys.argv[3]} on the advancing branch '
              f'(V in [{d["vol_range"][0]:.3f},{d["vol_range"][1]:.3f}]):')
        print(f'  dtheta = {d["dtheta_min"]:+.2f} .. {d["dtheta_max"]:+.2f} '
              f'(mean {d["dtheta_mean"]:+.2f}) deg')
        print(f'  dRf    = {d["dRf_min"]:+.4f} .. {d["dRf_max"]:+.4f} '
              f'(mean {d["dRf_mean"]:+.4f}) R')
    else:
        main()


