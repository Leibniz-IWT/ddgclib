"""
fit_beta_surface.py
===================

Reproduces the per-system surface parameters of the Butler closure in
``bubble_enrtl_electrostatic_toy``:

    mu_i^ex,S(X^S) = beta * mu_i^ex,B(X^S)          BETA_SURFACE[salt], A_H2SO4

H2SO4  beta and the molar surface area A_s, fitted jointly to Morgan and Davis,
       J. Am. Chem. Soc. 38 (1916) 555, Table I, all 23 transcribed rows (4.67 to
       83.06 wt %, m = 0.5 to 50 mol/kg).  sigma0 = 55.1 mN/m is fixed (measured).
       Temperature: the table gives 0, 30 and 50 C.  Each row and the water row
       are interpolated to 25 C with the parabola through their three values.
       The fit target is 71.97 mN/m plus the 25 C increment over their water.
KOH    beta alone, fitted to the primary measured sets over their whole range
       (Weissenborn and Pugh 1996, Int. Critical Tables 1928, Walker 1973,
       22 points to 40 wt %).  Each set enters as its increment over water at
       its own temperature, added to 71.97 mN/m.  sigma0 and A_s: code values.
KCl    beta alone against the 7 measured sets (44 points to 4.4 mol/kg).

Decision rule for KOH and KCl: the fitted beta is adopted unless it lies within
two standard errors of 1, or the RMS gain over beta = 1 is smaller than the
scatter between the data sources (residual of the pooled data about a cubic in
m through the origin).  Otherwise beta = 1, the predictive form.

The tau come from the osmotic fits (``detachment_fitted.fit_salt``).  The KOH
and KCl sets are read with the loader of the manuscript study
``manuscript/tex_langmuir_rebuttal/studies/sigma_high_conc``.

Run:  python fit_beta_surface.py
Out:  out/surface_params_fit.json, out/surface_params_fit_points.csv
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import bubble_enrtl_electrostatic_toy as toy
from make_water_figure_sets import fitted_salts

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
MD_CSV = HERE / "enrtl_fit" / "data" / "h2so4_morgan_davis1916_table1.csv"
_STUDIES = HERE / "manuscript" / "tex_langmuir_rebuttal" / "studies"
M_H2SO4 = 98.079e-3          # kg/mol
SIGMA_W0 = 1e3 * toy.SIGMA_W
A_H2SO4_RULE = 1.31e5        # m^2/mol, value of the area rule used until 2026-12-04
PRIMARY = {"KOH": ("WP1996", "ICT1928", "NASA1973"),
           "KCl": ("WP1996", "Belton1935", "ICT1928", "Giermann2025", "Chen2017_20C", "Chen2017_30C", "Sadeghi2010")}


def morgan_davis_25C() -> pd.DataFrame:
    """Table I reduced to 25 C: columns set, wt_percent, m, sigma (71.97 + increment), d30."""
    d = pd.read_csv(MD_CSV, comment="#")
    cols = ["sigma_0C", "sigma_30C", "sigma_50C"]
    d = d[np.isfinite(d[cols]).all(axis=1)]
    s25 = np.array([np.polyval(np.polyfit([0.0, 30.0, 50.0], r, 2), 25.0) for r in d[cols].to_numpy()])
    water = d["wt_percent_H2SO4"].to_numpy() == 0
    wt = d["wt_percent_H2SO4"].to_numpy()[~water]
    return pd.DataFrame(dict(set="MorganDavis1916", wt_percent=wt, m=wt / (100.0 - wt) / M_H2SO4,
                             sigma=SIGMA_W0 + s25[~water] - s25[water][0],
                             d30=d["sigma_30C"].to_numpy()[~water] - d["sigma_30C"].to_numpy()[water][0]))


def measured_sets(name: str) -> pd.DataFrame:
    """Primary sets of KOH or KCl on the 71.97 mN/m water basis."""
    for p in (_STUDIES / "sigma_high_conc" / "scripts", _STUDIES / "density_qiu", HERE / "manuscript"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import analyse_and_plot as ap
    return pd.concat([pd.DataFrame(dict(set=s["key"], m=s["m"], sigma=SIGMA_W0 + s["dsig"]))
                      for s in ap.build_sets() if s["salt"] == name and s["key"] in PRIMARY[name]], ignore_index=True)


def model_mN(m, salt: toy.Salt, beta: float) -> np.ndarray:
    return np.array([1e3 * toy.butler_surface_tension(float(x), salt, beta=float(beta))[0] for x in m])


def fit(fun, x0s, lo, hi, y) -> dict:
    """Least squares from several starts, linearised standard errors (n - p degrees of freedom)."""
    best = min((least_squares(lambda p: fun(p) - y, x0, bounds=(lo, hi), x_scale=np.abs(x0), diff_step=1e-4,
                              xtol=1e-12, ftol=1e-12) for x0 in x0s), key=lambda r: r.cost)
    x, n = best.x, len(y)
    jac = np.column_stack([(fun(x + h) - fun(x - h)) / (2 * np.linalg.norm(h))
                           for h in 1e-4 * np.diag(np.maximum(np.abs(x), 1e-2))])
    res = fun(x) - y
    cov = np.linalg.inv(jac.T @ jac) * float(res @ res) / (n - len(x))
    se = np.sqrt(np.diag(cov))
    rel = 100 * res / y
    return dict(x=x, se=se, corr=cov / np.outer(se, se), res=res, n=n, rms_mN=float(np.sqrt(np.mean(res**2))),
                mare_percent=float(np.mean(np.abs(rel))), max_rel_percent=float(rel[np.argmax(np.abs(rel))]))


def fit_h2so4(salt: toy.Salt) -> tuple[dict, pd.DataFrame]:
    d = morgan_davis_25C()
    m, y = d["m"].to_numpy(), d["sigma"].to_numpy()
    fun = lambda p: model_mN(m, replace(salt, A_s=p[1]), p[0])
    starts = [(0.8, 6.5e4), (0.7, 1.31e5), (0.9, 4e4), (0.75, 2e5), (1.0, 2.6e4), (0.6, 2.6e5)]
    lo, hi = [0.3, 1.3e4], [1.2, 4e5]
    f = fit(fun, starts, lo, hi, y)
    one = fit(lambda p: model_mN(m, replace(salt, A_s=A_H2SO4_RULE), p[0]), [(0.7,), (0.9,)], [0.3], [1.2], y)
    loo = np.array([fit(lambda p, k=k: np.delete(fun(p), k), [tuple(f["x"])], lo, hi, np.delete(y, k))["x"]
                    for k in range(len(y))])
    code = model_mN(m, salt, toy.surface_beta(salt))
    out = dict(beta=float(f["x"][0]), A_s=float(f["x"][1]), se_beta=float(f["se"][0]), se_A_s=float(f["se"][1]),
               corr_beta_A_s=float(f["corr"][0, 1]), n=f["n"], m_min=float(m.min()), m_max=float(m.max()),
               rms_mN=f["rms_mN"], mare_percent=f["mare_percent"], max_rel_percent=f["max_rel_percent"],
               leave_one_out_beta=[float(loo[:, 0].min()), float(loo[:, 0].max())],
               leave_one_out_A_s=[float(loo[:, 1].min()), float(loo[:, 1].max())],
               V_of_area_rule_cm3_mol=float(1e6 * (f["x"][1] / (1.091 * toy.N_A ** (1 / 3))) ** 1.5),
               beta_alone_A_s_rule=dict(beta=float(one["x"][0]), se=float(one["se"][0]), rms_mN=one["rms_mN"],
                                        mare_percent=one["mare_percent"], max_rel_percent=one["max_rel_percent"]),
               sigma0_N_m=salt.sigma0, tau_sw=salt.tau_sw, tau_ws=salt.tau_ws,
               code=dict(beta=toy.surface_beta(salt), A_s=salt.A_s, rms_mN=float(np.sqrt(np.mean((code - y) ** 2)))))
    return out, d.assign(salt="H2SO4", sigma_model_code=code, used_in_fit=True)


def fit_one_to_one(name: str, salt: toy.Salt) -> tuple[dict, pd.DataFrame]:
    d = measured_sets(name)
    m, y = d["m"].to_numpy(), d["sigma"].to_numpy()
    fun = lambda p: model_mN(m, salt, p[0])
    f = fit(fun, [(0.5,), (0.8,), (1.0,)], [0.05], [2.5], y)
    rms1 = float(np.sqrt(np.mean((fun((1.0,)) - y) ** 2)))
    X = np.vander(m, 4)[:, :3]                                   # m^3, m^2, m
    r = (y - SIGMA_W0) - X @ np.linalg.lstsq(X, y - SIGMA_W0, rcond=None)[0]
    scatter = float(np.sqrt(np.sum(r**2) / (len(r) - 3)))
    z = float(abs(f["x"][0] - 1.0) / f["se"][0])
    fitted = z >= 2.0 and (rms1 - f["rms_mN"]) >= scatter
    without = {}
    for k in PRIMARY[name]:
        s = (d["set"] != k).to_numpy()
        without[k] = float(fit(lambda p, s=s: model_mN(m[s], salt, p[0]), [(float(f["x"][0]),)], [0.05], [2.5], y[s])["x"][0])
    code = model_mN(m, salt, toy.surface_beta(salt))
    out = dict(beta_fitted=float(f["x"][0]), se_beta=float(f["se"][0]), n=f["n"], m_max=float(m.max()),
               sets=list(PRIMARY[name]), rms_mN=f["rms_mN"], mare_percent=f["mare_percent"],
               max_rel_percent=f["max_rel_percent"], rms_mN_beta_1=rms1, rms_gain_mN=rms1 - f["rms_mN"],
               scatter_between_sources_mN=scatter, distance_from_1_in_se=z,
               beta_without_one_set=without, beta_adopted=float(f["x"][0]) if fitted else 1.0,
               form="fitted" if fitted else "predictive (beta = 1)", sigma0_N_m=salt.sigma0, A_s=salt.A_s,
               tau_sw=salt.tau_sw, tau_ws=salt.tau_ws,
               code=dict(beta=toy.surface_beta(salt), rms_mN=float(np.sqrt(np.mean((code - y) ** 2)))))
    return out, d.assign(salt=name, sigma_model_code=code, used_in_fit=fitted)


def main() -> None:
    salts, _ = fitted_salts(("KOH", "H2SO4", "KCl"))
    S = {s.name: s for s in salts}
    res, pts = {}, []
    res["H2SO4"], p = fit_h2so4(S["H2SO4"])
    pts.append(p)
    for name in ("KOH", "KCl"):
        res[name], p = fit_one_to_one(name, S[name])
        pts.append(p)
    OUT.mkdir(exist_ok=True)
    (OUT / "surface_params_fit.json").write_text(json.dumps(res, indent=2))
    pts = pd.concat(pts, ignore_index=True)
    pts["model_minus_meas_mN_m"] = pts["sigma_model_code"] - pts["sigma"]
    pts[["salt", "set", "m", "sigma", "sigma_model_code", "model_minus_meas_mN_m", "used_in_fit"]].to_csv(
        OUT / "surface_params_fit_points.csv", index=False, float_format="%.6g")
    print(json.dumps(res, indent=2))
    ok = (abs(res["H2SO4"]["beta"] - toy.BETA_SURFACE["H2SO4"]) < 5e-4
          and abs(res["H2SO4"]["A_s"] / toy.A_H2SO4 - 1) < 2e-3
          and all(abs(res[n]["beta_adopted"] - toy.BETA_SURFACE[n]) < 5e-4 for n in ("KOH", "KCl")))
    print("fitted values agree with the code values" if ok else
          f"WARNING: fit differs from the code values {toy.BETA_SURFACE}, A_H2SO4 = {toy.A_H2SO4}")


if __name__ == "__main__":
    main()
