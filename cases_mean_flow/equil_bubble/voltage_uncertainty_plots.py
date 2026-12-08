"""
voltage_uncertainty_plots.py
============================

Two plots requested after review:

 (A) ELECTROWETTING sweep -- the three-phase contact-angle channel that is held
     CONSTANT in the other rate figures (they use E_cell=None). Here we vary the
     applied potential and show its (large) effect on detachment size D_d and
     detachment frequency f, at fixed molality, for the DATA-FITTED systems.
     -> fig/detachment_rates/electrowetting_sweep.png

 (B) UNCERTAINTY vs CURRENT DENSITY -- the fig3 histogram is at a SINGLE fixed j,
     so it says nothing about how uncertainty scales with current. Here we
     propagate the j-dependent uncertainty (sigma scale + Nernst-layer delta,
     which sets the concentration-polarization shift m_surf -> sigma(m_surf))
     and plot the relative 90% band of D_d and f vs j. Tests the expectation
     that higher current -> more polarization/non-linearity -> more uncertainty.
     -> fig/detachment_rates/uncertainty_vs_current.png

Run:  python voltage_uncertainty_plots.py          # KOH + H2SO4 (manuscript)
      python voltage_uncertainty_plots.py --kcl    # KCl comparison chain:
          fig/detachment_rates/electrowetting_sweep_KCL.png   (KOH+H2SO4+KCl, m=4)
          fig/detachment_rates/uncertainty_vs_current_KCL.png (KOH vs KCl, m=4)
      python voltage_uncertainty_plots.py --n-mc 200000 --solver-draws 1000 \\
                                          --seed 1 --suffix _r2
          both KOH uncertainty figures (single gravity and Earth vs Mars) from
          ONE common set of draws, written with the suffix (pdf, png, _data.csv
          and the cache _uvc_common_cache_r2.npz). Untagged files are not
          touched. Sample-size test: manuscript/tex_langmuir_rebuttal/studies/
          mc_convergence/.
      python voltage_uncertainty_plots.py --n-mc 100000 --solver-draws 1000 \\
                                          --seed 1 --suffix _r2 --compact
          the same two figures in the final-size layout, written as
          ..._r2_compact.* and redrawn from the cache _uvc_common_cache_r2.npz
          (the cache name does not carry the _compact suffix).
"""
from __future__ import annotations
import os
import numpy as np
import matplotlib.pyplot as plt

import bubble_enrtl_electrostatic_toy as toy
from pulloff_models import EnvState, Buoyancy, CapillaryPinning, BulkDEP, Electrowetting
from bubble_kinetics import (NernstDiffusionLayer, monte_carlo, UncertainParam,
                             detachment_rate, BubbleGrowth)
from detachment_fitted import fitted_system, sigma_rel_uncertainty

_FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig", "detachment_rates")
from fig_style import (SALT_COLORS as _COL, SALT_LINESTYLES as _LS,
                       COMPACT_WIDTH_IN)


def _style(compact=False):
    from fig_style import apply_style, apply_compact_style
    (apply_compact_style if compact else apply_style)()
    plt.rcParams.update({"figure.dpi": 110})


# compact (final-size) layout: legends go below the axes, as in Figures 12, 13
_LEG_BELOW = dict(loc="upper center", bbox_to_anchor=(0.5, -0.27),
                  borderaxespad=0.0, handlelength=2.6)


# ---------------------------------------------------------------------------
# (A) electrowetting sweep: theta -> D_d -> f vs applied |E_cell - E_pzc|
#
# The tail of D_d(dE) FLATTENS because the Young-Lippmann law drives the
# contact angle theta down until it hits the saturation floor theta_min (5 deg),
# after which further voltage does nothing (contact-angle saturation; Mugele &
# Baret 2005).  Panel (a) exposes this mechanism explicitly.  Analytic onset:
#     eta_sat = cos(theta_min) - cos(theta_0),
#     |dE|_sat = sqrt( eta_sat * sigma / (0.5 * C_dl) ).
# Beyond |dE|_sat the plateau height is the Fritz diameter at theta_min,
# D_floor ~ theta_min * sqrt(sigma / (g*drho)), i.e. it scales as sqrt(sigma).
# ---------------------------------------------------------------------------
# Display names for plot labels: a bare "H2SO4" prints without
# subscripts, so map it to mathtext.  KOH and KCl need no change.
_DISP = {"H2SO4": r"H$_2$SO$_4$"}


def disp(name: str) -> str:
    """Salt name typeset for plot labels."""
    return _DISP.get(name, name)


def fig_electrowetting(systems, m_fix, dE_max=0.50, tag="", compact=False):
    """``compact`` draws the figure at its final size (6.5 in wide, legends
    below the axes) and appends ``_compact`` to the output filename."""
    _style(compact)
    ew = Electrowetting()
    theta_min = ew.theta_min
    if compact:
        tag += "_compact"
        figsize, ann_fs, leg_fs = (COMPACT_WIDTH_IN, 4.1), 7, 7.5
        leg_a = leg_b = leg_c = dict(
            loc="upper center", bbox_to_anchor=(0.5, -0.3), borderaxespad=0.0,
            handlelength=1.6, handletextpad=0.5, borderpad=0.35, labelspacing=0.35)
    else:
        figsize, ann_fs, leg_fs = (16.5, 4.7), 8.5, 8
        leg_a, leg_b, leg_c = (dict(loc="upper right"), dict(loc="lower left"),
                               dict(loc="lower right"))
    fig, (axT, axD, axF) = plt.subplots(1, 3, figsize=figsize)
    dE = np.linspace(0.0, dE_max, 60)
    onset = {}
    sweep = {}
    for name, sysf in systems.items():
        c = _COL.get(name, "C2")
        p = toy.ELECTROCHEM_PARAMS.get(name, toy.ELECTROCHEM_PARAMS["KOH"])
        sig = sysf.sigma_lv(m_fix)
        theta0 = sysf.theta_0
        # analytic saturation onset for the annotation
        eta_sat = np.cos(theta_min) - np.cos(theta0)
        dE_sat = np.sqrt(eta_sat * sig / (0.5 * p["C_dl"]))
        onset[name] = (dE_sat, c)
        ls = _LS.get(name, "-")
        Th, Dd, freq = [], [], []
        for d in dE:
            env = EnvState(rho_l=sysf.rho_l, C_dl=p["C_dl"], E_pzc=p["E_pzc"],
                           E_cell=p["E_pzc"] - d)
            th_eff = Electrowetting().theta_shift(theta0, sig, env)  # clamped theta(dE)
            Th.append(np.rad2deg(th_eff))
            r = toy.detachment_volume(sig, theta0, models=[
                Buoyancy(), CapillaryPinning(), BulkDEP(), Electrowetting()], env=env)
            if r["converged"]:
                res = detachment_rate(r["V"], r["sigma_eff"], r["theta_eff"],
                                      m_fix, 1000.0, sysf.reaction(), sysf.growth())
                Dd.append(r["D"] * 1e3); freq.append(res.f_detach)
            else:
                Dd.append(np.nan); freq.append(np.nan)
        sweep[name] = (sig, dE_sat, Th, Dd, freq)
        lab = f"{disp(name)} ($m$={m_fix}, $\\sigma_{{lv}}$={sig*1e3:.1f} mN m$^{{-1}}$)"
        axT.plot(dE, Th, color=c, ls=ls, label=lab)
        axD.plot(dE, Dd, color=c, ls=ls, label=f"{disp(name)} ($m$={m_fix})")
        axF.semilogy(dE, freq, color=c, ls=ls, label=f"{disp(name)} ($m$={m_fix})")
        # per-system saturation-onset marker in every panel
        for ax in (axT, axD, axF):
            ax.axvline(dE_sat, color=c, ls=":", lw=1.3, alpha=0.7)

    # shade the saturated (theta = theta_min) region from the earliest onset
    dE0 = min(v[0] for v in onset.values())
    for ax in (axT, axD, axF):
        ax.axvspan(dE0, dE_max, color="0.85", alpha=0.5, zorder=0)

    # panel (a): the mechanism -- theta(dE) and the saturation floor
    axT.axhline(np.rad2deg(theta_min), color="k", ls="--", lw=1.2)
    if compact:        # three lines in the free corner under the curves
        ann, ann_xy = "\n", dict(xytext=(0.0, np.rad2deg(theta_min)+1.5),
                                 ha="left", va="bottom")
    else:
        ann, ann_xy = " ", dict(xytext=(dE_max*0.30, np.rad2deg(theta_min)+8))
    axT.annotate(f"$\\theta_{{min}}$ = {np.rad2deg(theta_min):.0f}$^\\circ$"
                 f"{ann}(contact-angle\nsaturation floor)",
                 xy=(dE_max*0.62, np.rad2deg(theta_min)),
                 fontsize=ann_fs, **ann_xy,
                 arrowprops=dict(arrowstyle="->", color="k", lw=1))
    axT.set_xlabel(r"Applied $|E_{cell}-E_{pzc}|$ (V)")
    axT.set_ylabel(r"Contact angle $\theta_{\mathrm{ls}}(\Delta E)$ (deg)")
    if compact:
        axT.set_title("(a) Mechanism: Young-Lippmann\n"
                      "drives $\\theta$ down, then it saturates\n"
                      "at $\\theta_{min}$ "
                      "($\\cos\\theta=\\cos\\theta_0+\\eta_{\\mathrm{EW}}$,\n"
                      "$\\eta_{\\mathrm{EW}}\\propto\\Delta E^2$)")
    else:
        axT.set_title("(a) Mechanism: Young-Lippmann drives $\\theta$ down,\n"
                      "then it saturates at $\\theta_{min}$ "
                      "($\\cos\\theta=\\cos\\theta_0+\\eta_{\\mathrm{EW}}$, "
                      "$\\eta_{\\mathrm{EW}}\\propto\\Delta E^2$)")
    axT.set_ylim(0, 34)
    axT.legend(fontsize=leg_fs, **leg_a)

    # panel (b): the observable -- D_d flattens at the saturation onset
    axD.set_xlabel(r"Applied $|E_{cell}-E_{pzc}|$ (V)")
    axD.set_ylabel(r"Detachment diameter $D_d$ (mm)")
    if compact:
        axD.set_title("(b) $D_d$ shrinks, then flattens\npast "
                      "$|\\Delta E|_{sat}$ (plateau = Fritz\n$D_d$ at "
                      "$\\theta_{min}$, $\\propto\\sqrt{\\sigma}$)")
    else:
        axD.set_title("(b) $D_d$ shrinks, then flattens past "
                      "$|\\Delta E|_{sat}$\n(plateau = Fritz $D_d$ at "
                      "$\\theta_{min}$, $\\propto\\sqrt{\\sigma}$)")
    # annotate the onset value (use the mean; the two systems are within ~0.01 V)
    dE_sat_txt = ", ".join(f"{disp(k)}={v[0]:.2f} V" for k, v in onset.items())
    if compact:        # legend title on two lines, after the first salt
        dE_sat_txt = dE_sat_txt.replace(", ", ",\n", 1)
    # compact: centred between the last onset marker and the right spine
    x_sat = (0.5*(max(v[0] for v in onset.values()) + axD.get_xlim()[1])
             if compact else 0.5*(dE0+dE_max))
    axD.text(x_sat, axD.get_ylim()[1]*0.9, "Saturated:\n$\\theta=\\theta_{min}$",
             ha="center", va="top", fontsize=ann_fs, color="0.35")
    axD.legend(fontsize=leg_fs, **leg_b,
               title=f"$|\\Delta E|_{{sat}}$: {dE_sat_txt}", title_fontsize=leg_fs)

    # panel (c): the rate consequence -- f rises then plateaus too
    axF.set_xlabel(r"Applied $|E_{cell}-E_{pzc}|$ (V)")
    axF.set_ylabel(r"Detachment frequency $f$ (Hz)")
    if compact:
        axF.set_title("(c) Frequency rises with\n"
                      "voltage, then plateaus\n"
                      "(electrowetting-assisted\n"
                      "removal, $j=1000$ A m$^{-2}$)")
    else:
        axF.set_title("(c) Frequency rises with voltage, then plateaus\n"
                      "(electrowetting-assisted removal; $j=1000$ A m$^{-2}$)")
    axF.legend(fontsize=leg_fs, **leg_c)

    if compact:
        fig.tight_layout(pad=0.3, w_pad=0.6)
    else:
        fig.tight_layout()
    _save(fig, f"electrowetting_sweep{tag}.png", compact)
    # raw data of the three panels (one row per salt and polarisation)
    import csv
    with open(os.path.join(_FIG, f"electrowetting_sweep{tag}_data.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([f"# m = {m_fix} mol/kg, theta_0 = 30 deg, theta_min = "
                    f"{np.rad2deg(theta_min):g} deg, j = 1000 A/m2 (frequency)"])
        w.writerow(["salt", "sigma_lv_mN_per_m", "dE_sat_V", "dE_V", "theta_ls_deg",
                    "D_d_mm", "f_Hz"])
        for name, (sg, de_s, th, dd, fq) in sweep.items():
            for row in zip(dE, th, dd, fq):
                w.writerow([name, 1e3 * sg, de_s, *row])
    for name, (dE_sat, _) in onset.items():
        print(f"  {name}: theta saturates (theta->{np.rad2deg(theta_min):.0f} deg) "
              f"at |dE|_sat = {dE_sat:.3f} V  -> D_d plateau beyond this")


# ---------------------------------------------------------------------------
# (B) uncertainty vs current density (j-dependent sources only)
# ---------------------------------------------------------------------------
def _mc_params(sysf):
    """The two uncertain inputs of the propagation, in sampling order."""
    return [UncertainParam("sigma_scale", 1.0, rel_sigma=0.05),
            UncertainParam("delta", sysf.delta, dist="lognormal",
                           rel_sigma=0.4)]


def _mc_sigma(sysf, sigma_rel_unc, m_bulk, j, d):
    """Surface molality and perturbed surface tension for the draw ``d``."""
    ms = NernstDiffusionLayer(delta=d["delta"], D=sysf.D, n=sysf.polar_n,
                              sign=sysf.polar_sign, M_solute=sysf.M_salt
                              ).surface_molality(m_bulk, j)
    # Concentration-dependent sigma uncertainty: reinterpret the unit
    # draw as a standard-normal deviate and scale it by the fit's own
    # relative uncertainty at this surface molality (grows past the
    # window), instead of a flat +-5%.
    z = (d["sigma_scale"] - 1.0) / 0.05
    return ms, sysf.sigma_lv(ms) * (1.0 + z * sigma_rel_unc(ms))


def _mc_eval(sysf, sigma_rel_unc, m_bulk, j, g, d):
    """One Monte-Carlo evaluation for the draw ``d`` (see ``_mc_band``)."""
    ms, sig = _mc_sigma(sysf, sigma_rel_unc, m_bulk, j, d)
    r = toy.detachment_volume(sig, sysf.theta_0,
                              models=sysf.pulloff_models(),
                              env=sysf.env(j=j, g=g))
    if not r["converged"]:
        return {}
    res = detachment_rate(r["V"], r["sigma_eff"], r["theta_eff"], ms, j,
                          sysf.reaction(), BubbleGrowth(site_density=sysf.site_density))
    return {"Dd": res.D_d * 1e3, "f": res.f_detach, "ms": ms}


def _mc_band(sysf, sigma_rel_unc, m_bulk, j, n_mc, g=toy.G_GRAV, seed=1):
    """Monte-Carlo band of D_d / f / m_surf at one current density.

    ``g`` defaults to terrestrial gravity, so existing callers are unchanged
    (``EnvState.g`` already defaulted to the same value).  It is exposed so the
    identical draw sequence can be replayed at Martian gravity: ``monte_carlo``
    is seeded, and the Nernst layer, hence ``m_surf`` and ``j_lim``, carries no
    gravity, so the only difference between two runs is the pull-off mechanics.
    """
    def ev(d):
        return _mc_eval(sysf, sigma_rel_unc, m_bulk, j, g, d)
    return monte_carlo(ev, _mc_params(sysf), n=n_mc, seed=seed)


# ---------------------------------------------------------------------------
# Common-draw Monte Carlo (revision round 2, 2026-11-25)
#
# ``_mc_band`` reseeds ``monte_carlo`` at every current density, so one seed
# already means one draw sequence that is replayed at every j and at both
# gravities.  ``mc_common_draws`` makes that explicit: it generates the
# sequence once, in exactly the order ``monte_carlo`` consumes it, evaluates
# it at every (g, j) in a process pool and keeps the per-draw samples.  The
# percentile bands computed from them (``_bands_from_samples``) are those of
# ``_mc_band`` with the same ``n_mc`` and ``seed``.
# ---------------------------------------------------------------------------
_POOL_CTX = None


def _pool_eval(task):
    j, g, d = task
    sysf, sigma_rel_unc, m_bulk = _POOL_CTX
    try:
        r = _mc_eval(sysf, sigma_rel_unc, m_bulk, j, g, d)
    except Exception:
        r = {}
    return (r.get("Dd", np.nan), r.get("ms", np.nan)) if r else (np.nan, np.nan)


def _pool_sigma(task):
    j, chunk = task
    sysf, sigma_rel_unc, m_bulk = _POOL_CTX
    return [_mc_sigma(sysf, sigma_rel_unc, m_bulk, j, d) for d in chunk]


def mc_common_draws(sysf, sigma_rel_unc, m_bulk, js, gs, n_mc, seed=1,
                    workers=None, solver_draws=None):
    """Per-draw D_d (mm) and m_surf for one draw sequence at every (g, j).

    Returns ``(Dd, ms, draws, info)`` with ``Dd`` and ``ms`` of shape
    ``(len(gs), len(js), n_mc)`` (NaN for a draw that did not converge),
    ``draws`` of shape ``(n_mc, 2)`` (sigma_scale, delta) and ``info`` a dict.

    ``solver_draws`` (default: all) is the number of leading draws that go
    through the Young-Laplace solver at every (g, j).  Without applied bias
    the solver output obeys the Fritz similarity law D_d = C sqrt(sigma/g)
    with one constant C (fixed contact angle), and a draw fails to converge
    exactly when sigma <= 0.  If ``solver_draws < n_mc`` the constant is taken
    from the solver draws, both properties are asserted on ALL of them, and
    the remaining draws are evaluated with the law (their sigma still comes
    from ``_mc_sigma``).  This makes sample sizes of 1e5 affordable, the
    solver costs about 0.6 s per draw and current density.
    """
    global _POOL_CTX
    import multiprocessing as mp
    rng = np.random.default_rng(seed)
    params = _mc_params(sysf)
    draws = [{p.name: p.sample(rng) for p in params} for _ in range(n_mc)]
    k = n_mc if solver_draws is None else max(1, min(int(solver_draws), n_mc))
    tasks = [(float(j), float(g), d) for g in gs for j in js for d in draws[:k]]
    _POOL_CTX = (sysf, sigma_rel_unc, m_bulk)
    workers = workers or os.cpu_count() or 1
    draws_a = np.array([[d["sigma_scale"], d["delta"]] for d in draws])
    info = dict(solver_draws=k, fritz_C=np.nan, fritz_dev=np.nan)
    with mp.get_context("fork").Pool(workers) as pool:
        out = []
        for i, r in enumerate(pool.imap(_pool_eval, tasks, chunksize=8)):
            out.append(r)
            if (i + 1) % 5000 == 0:
                print(f"    solver {i + 1}/{len(tasks)}", flush=True)
        out = np.array(out, float).reshape(len(gs), len(js), k, 2)
        if k == n_mc:
            return out[..., 0], out[..., 1], draws_a, info
        stasks = [(float(j), draws[i:i + 500]) for j in js
                  for i in range(0, n_mc, 500)]
        sg = np.array([x for r in pool.imap(_pool_sigma, stasks) for x in r],
                      float).reshape(len(js), n_mc, 2)
    ms_all, sig = sg[..., 0], sg[..., 1]
    Dd = np.full((len(gs), len(js), n_mc), np.nan)
    pos = sig > 0.0
    ratio = np.array([out[gi, :, :, 0] * np.sqrt(g / np.where(pos, sig, np.nan)[:, :k])
                      for gi, g in enumerate(gs)])
    assert np.array_equal(np.isfinite(out[..., 0]),
                          np.broadcast_to(pos[:, :k], out[..., 0].shape)), \
        "solver convergence and sigma > 0 disagree"
    assert np.array_equal(out[0, :, :, 1][pos[:, :k]], ms_all[:, :k][pos[:, :k]])
    C = float(np.nanmedian(ratio))
    dev = float(np.nanmax(np.abs(ratio / C - 1.0)))
    assert dev < 1e-6, f"Fritz law violated by the solver draws: {dev:.3g}"
    for gi, g in enumerate(gs):
        Dd[gi] = np.where(pos, C * np.sqrt(np.where(pos, sig, 1.0) / g), np.nan)
        Dd[gi, :, :k] = out[gi, :, :, 0]
    ms = np.where(np.isfinite(Dd), np.broadcast_to(ms_all, Dd.shape), np.nan)
    info.update(fritz_C=C, fritz_dev=dev)
    print(f"    Fritz law on {k} solver draws x {len(js)} currents x "
          f"{len(gs)} gravities: C = {C:.10g}, max rel dev = {dev:.3g}")
    return Dd, ms, draws_a, info


def _bands_from_samples(Dd, ms):
    """Percentile bands along the last axis, as ``monte_carlo`` reports them
    (failed draws dropped).  Input shape ``(n_j, n_mc)``."""
    med, lo, hi, msur, nkeep = [], [], [], [], []
    for d, m in zip(Dd, ms):
        ok = np.isfinite(d)
        med.append(np.percentile(d[ok], 50)); lo.append(np.percentile(d[ok], 5))
        hi.append(np.percentile(d[ok], 95))
        msur.append(np.percentile(m[np.isfinite(m)], 50))
        nkeep.append(int(ok.sum()))
    return dict(zip(("med", "lo", "hi", "msur", "nkeep"),
                    map(np.array, (med, lo, hi, msur, nkeep))))


def fig_uncertainty_vs_current(name, sysf, m_bulk, sigma_rel_unc, window,
                               n_mc=90, n_j=11, tag="", bands=None,
                               compact=False):
    """``bands`` (output of ``_bands_from_samples``) replaces the Monte Carlo
    of this function, ``tag`` is appended to the output filename.  With
    ``bands`` the plotted data are also written to ``..._data.csv``.
    ``compact`` draws the final-size layout and appends ``_compact``."""
    _style(compact)
    if compact:
        tag += "_compact"
    c_bulk = m_bulk * 997.0 / (1.0 + m_bulk * sysf.M_salt)
    jlim = sysf.nernst().limiting_current(c_bulk)
    js = np.linspace(0.02 * jlim, 0.9 * jlim, n_j)

    Dd_med, Dd_lo, Dd_hi, msur, rel = [], [], [], [], []
    if bands is not None:
        Dd_med, Dd_lo, Dd_hi, msur = (bands[k] for k in ("med", "lo", "hi", "msur"))
        rel = list(100 * (Dd_hi - Dd_lo) / Dd_med)
    for j in (js if bands is None else ()):
        mc = _mc_band(sysf, sigma_rel_unc, m_bulk, j, n_mc)
        d = mc["Dd"]
        Dd_med.append(d["p50"]); Dd_lo.append(d["p05"]); Dd_hi.append(d["p95"])
        msur.append(mc["ms"]["p50"])
        rel.append(100 * (d["p95"] - d["p05"]) / d["p50"])
    Dd_med, Dd_lo, Dd_hi, msur = map(np.array, (Dd_med, Dd_lo, Dd_hi, msur))
    _extrap = js[msur > window]
    j_cross = float(_extrap[0]) if _extrap.size else None
    if bands is not None:
        _save_csv(f"uncertainty_vs_current{tag}_data.csv",
                  "j_A_m2,j_over_jlim,Dd_p50_mm,Dd_p05_mm,Dd_p95_mm,"
                  "rel_spread_90_pct,msurf_p50_mol_kg,n_kept",
                  np.column_stack([js, js / jlim, Dd_med, Dd_lo, Dd_hi, rel,
                                   msur, bands["nkeep"]]),
                  f"{name}, m_bulk={m_bulk:g} mol/kg, g=Earth, n_mc={n_mc}"
                  f"{bands.get('note', '')}, "
                  f"j_lim={jlim:.6g} A/m2, fit-window edge m={window:g}, "
                  f"window-cross j={j_cross}")

    nl = "\n" if compact else " "
    fig, (axB, axR) = plt.subplots(
        1, 2, figsize=((COMPACT_WIDTH_IN, 3.4) if compact else (12.5, 4.8)))
    if j_cross is not None:
        for ax in (axB, axR):
            ax.axvspan(j_cross, js[-1], color="0.85", zorder=0)
    axB.fill_between(js, Dd_lo, Dd_hi, color="C0", alpha=0.25, label="90% band")
    axB.plot(js, Dd_med, "C0-", label="Median $D_d$")
    axB.axvline(jlim, color="grey", ls=":", label=f"$j_{{lim}}\\approx${jlim:.0f}")
    if j_cross is not None:
        axB.axvline(j_cross, color="0.5", ls="--", lw=0.9,
                    label=f"$m_{{surf}}=${window:.0f} (fit-window edge)")
    axB.set_xlabel(r"Current density $j$ (A m$^{-2}$)")
    axB.set_ylabel(r"Detachment diameter $D_d$ (mm)")
    axB.set_title(f"(a) {name}, $m$={m_bulk}: $D_d$ 90% band{nl}widens toward $j_{{lim}}$")
    axB.legend(fontsize=8, **(dict(_LEG_BELOW, ncol=2, columnspacing=1.0,
                                   handlelength=1.8) if compact else {}))
    axR.plot(js, rel, "C3-o", ms=4)
    if j_cross is not None:
        axR.axvline(j_cross, color="0.5", ls="--", lw=0.9)
    axR.set_xlabel(r"Current density $j$ (A m$^{-2}$)")
    axR.set_ylabel(r"$D_d$ relative 90% spread (%)")
    axR.set_title("(b) Uncertainty grows with current\n"
                  f"(shaded: $m_{{surf}}$ beyond the{nl}e-NRTL fit window)")
    ax2 = axR.twinx()
    ax2.plot(js, msur, "k--", alpha=0.5)
    ax2.axhline(window, color="0.5", ls=":", lw=0.9)
    ax2.set_ylabel(r"Median $m_{surf}$ (mol kg$^{-1}$)", color="k")
    if compact:
        _compact_j_ticks(axB, axR)
        fig.tight_layout(pad=0.3, w_pad=1.0)
    else:
        fig.tight_layout()
    _save(fig, f"uncertainty_vs_current{tag}.png", compact)
    print(f"  {name}: Dd rel-spread {rel[0]:.1f}% (j={js[0]:.0f}) -> "
          f"{rel[-1]:.1f}% (j={js[-1]:.0f}); m_surf {msur[0]:.2f}->{msur[-1]:.2f}; "
          f"window-cross j={j_cross}")


def fig_uncertainty_vs_current_multi(entries, m_bulk, tag="", n_mc=90, n_j=11):
    """Overlay of the uncertainty-vs-current figure for several systems.

    ``entries`` maps system name -> (fitted system, sigma_rel_unc callable,
    fit-window edge in mol/kg).  All systems are run at the SAME bulk molality
    ``m_bulk`` so the bands are directly comparable (e.g. KOH vs KCl at m=4).
    Output: fig/detachment_rates/uncertainty_vs_current{tag}.png
    """
    _style()
    fig, (axB, axR) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax2 = axR.twinx()
    for name, (sysf, sigma_rel_unc, window) in entries.items():
        c = _COL.get(name, "C2")
        c_bulk = m_bulk * 997.0 / (1.0 + m_bulk * sysf.M_salt)
        jlim = sysf.nernst().limiting_current(c_bulk)
        js = np.linspace(0.02 * jlim, 0.9 * jlim, n_j)

        Dd_med, Dd_lo, Dd_hi, msur, rel = [], [], [], [], []
        for j in js:
            mc = _mc_band(sysf, sigma_rel_unc, m_bulk, j, n_mc)
            d = mc["Dd"]
            Dd_med.append(d["p50"]); Dd_lo.append(d["p05"]); Dd_hi.append(d["p95"])
            msur.append(mc["ms"]["p50"])
            rel.append(100 * (d["p95"] - d["p05"]) / d["p50"])
        Dd_med, Dd_lo, Dd_hi, msur = map(np.array, (Dd_med, Dd_lo, Dd_hi, msur))
        _extrap = js[msur > window]
        j_cross = float(_extrap[0]) if _extrap.size else None

        axB.fill_between(js, Dd_lo, Dd_hi, color=c, alpha=0.22)
        axB.plot(js, Dd_med, color=c, ls="-", label=f"{disp(name)} median $D_d$")
        axB.axvline(jlim, color=c, ls=":", alpha=0.8,
                    label=f"{disp(name)} $j_{{lim}}\\approx${jlim:.0f}")
        axR.plot(js, rel, color=c, marker="o", ms=4, label=disp(name))
        ax2.plot(js, msur, color=c, ls="--", alpha=0.5)
        ax2.axhline(window, color=c, ls=":", lw=0.9, alpha=0.7)
        if j_cross is not None:
            for ax in (axB, axR):
                ax.axvline(j_cross, color=c, ls="--", lw=0.9, alpha=0.8)
        print(f"  {name}: Dd rel-spread {rel[0]:.1f}% (j={js[0]:.0f}) -> "
              f"{rel[-1]:.1f}% (j={js[-1]:.0f}); m_surf {msur[0]:.2f}->{msur[-1]:.2f}; "
              f"window-cross j={j_cross}")

    axB.set_xlabel(r"Current density $j$ (A m$^{-2}$)")
    axB.set_ylabel(r"Detachment diameter $D_d$ (mm)")
    axB.set_title(f"(a) $m$={m_bulk:g}: median $D_d$ and 90% band vs $j$")
    axB.legend(fontsize=8)
    axR.set_xlabel(r"Current density $j$ (A m$^{-2}$)")
    axR.set_ylabel(r"$D_d$ relative 90% spread (%)")
    axR.set_title("(b) Relative spread grows with current\n"
                  "(dashed verticals: $m_{surf}$ crosses the fit window;\n"
                  "dashed curves + dotted levels: median $m_{surf}$ / window)")
    axR.legend(fontsize=8, loc="upper left")
    ax2.set_ylabel(r"Median $m_{surf}$ (mol kg$^{-1}$)", color="k")
    fig.tight_layout()
    _save(fig, f"uncertainty_vs_current{tag}.png")


# ---------------------------------------------------------------------------
# (C) the same uncertainty propagation at Earth vs Martian gravity
#
# Companion to (B).  The point is that the two halves of the reduced-gravity
# uncertainty argument are separate and both visible here:
#
#   panel (b)  the ABSOLUTE 90% interval widens on Mars, in proportion to the
#              diameter itself (factor sqrt(g_E/g_M) = 1.62).  A tolerance
#              quoted in millimetres is genuinely worse on Mars.
#   panel (c)  the RELATIVE 90% interval is unchanged, because the pinned
#              Young-Laplace shape is self-similar in the capillary length and
#              g carries no uncertainty of its own.
#
# The comparison is like-for-like by construction: monte_carlo is seeded, both
# runs draw the same sigma_scale/delta sequence, and the Nernst layer has no
# gravity in it, so m_surf(j), j_lim and the fit-window crossing are identical
# between the two.  Only the pull-off mechanics differ.
# ---------------------------------------------------------------------------
def fig_uncertainty_vs_current_gravity(name, sysf, m_bulk, sigma_rel_unc, window,
                                       n_mc=90, n_j=11, tag="", bands=None,
                                       compact=False):
    """``bands`` maps "Earth"/"Mars" to the output of ``_bands_from_samples``
    and replaces the Monte Carlo and its cache.  With ``bands`` the plotted
    data are also written to ``..._data.csv``.  ``compact`` draws the
    final-size layout and appends ``_compact`` to the figure and data
    filenames (not to the cache name)."""
    _style(compact)
    from pulloff_models import G_EARTH, G_MARS
    c_bulk = m_bulk * 997.0 / (1.0 + m_bulk * sysf.M_salt)
    jlim = sysf.nernst().limiting_current(c_bulk)
    js = np.linspace(0.02 * jlim, 0.9 * jlim, n_j)

    # The Monte Carlo is ~2000 Young-Laplace solves and dominates the runtime,
    # while the plotting is iterated far more often than the physics changes.
    # Cache the arrays next to the figure, keyed by the run parameters.
    cache = os.path.join(_FIG, f"_uvc_gravity_cache{tag}.npz")
    key = np.array([m_bulk, n_mc, n_j, sysf.theta_0, jlim])
    runs, cached = {}, None
    if bands is None and os.path.exists(cache):
        z = np.load(cache)
        if z["key"].shape == key.shape and np.allclose(z["key"], key):
            cached = z
            print(f"  (reusing cached Monte Carlo: {cache})")
    for lab, gval, col in (("Earth", G_EARTH, "C0"), ("Mars", G_MARS, "C1")):
        if bands is not None:
            med, lo, hi, msur, nkeep = (bands[lab][k] for k in
                                        ("med", "lo", "hi", "msur", "nkeep"))
        elif cached is not None:
            med, lo, hi, msur = (cached[f"{lab}_{k}"]
                                 for k in ("med", "lo", "hi", "msur"))
            nkeep = cached[f"{lab}_nkeep"]
        else:
            med, lo, hi, msur, nkeep = [], [], [], [], []
            for j in js:
                mc = _mc_band(sysf, sigma_rel_unc, m_bulk, j, n_mc, g=gval)
                d = mc["Dd"]
                med.append(d["p50"]); lo.append(d["p05"]); hi.append(d["p95"])
                msur.append(mc["ms"]["p50"]); nkeep.append(len(d["samples"]))
            med, lo, hi, msur, nkeep = map(
                np.array, (med, lo, hi, msur, nkeep))
        runs[lab] = dict(g=gval, col=col, med=med, lo=lo, hi=hi, msur=msur,
                         absw=hi - lo, rel=100.0 * (hi - lo) / med,
                         nkeep=nkeep)
    if cached is None and bands is None:
        os.makedirs(_FIG, exist_ok=True)
        np.savez(cache, key=key,
                 **{f"{lab}_{k}": runs[lab][k]
                    for lab in runs for k in ("med", "lo", "hi", "msur",
                                              "nkeep")})

    # m_surf is gravity-free, so the fit-window crossing is shared; assert it.
    assert np.allclose(runs["Earth"]["msur"], runs["Mars"]["msur"]), \
        "m_surf must not depend on g"
    _extrap = js[runs["Earth"]["msur"] > window]
    j_cross = float(_extrap[0]) if _extrap.size else None

    if compact:
        tag += "_compact"                  # after the cache name was built
    fig, (axB, axA) = plt.subplots(
        1, 2, figsize=((COMPACT_WIDTH_IN, 3.9) if compact else (12.5, 4.8)))
    axR = axA.twinx()                      # relative spread shares panel (b)
    for ax in (axB, axA):
        if j_cross is not None:
            ax.axvspan(j_cross, js[-1], color="0.85", zorder=0,
                       label=(rf"$m_{{surf}} > {window:g}$ (beyond the fit window)"
                              if compact and ax is axB else None))

    for lab, r in runs.items():
        gl = f"{lab} ($g$={r['g']:.2f} m s$^{{-2}}$)"
        axB.fill_between(js, r["lo"], r["hi"], color=r["col"], alpha=0.22)
        axB.plot(js, r["med"], color=r["col"], ls="-", label=f"{gl} median")
        axA.plot(js, r["absw"], color=r["col"], marker="o", ms=4,
                 label=f"{gl}, absolute")
        # The two relative curves coincide to ~1e-6 %, so drawing them the same
        # way hides Earth completely underneath Mars and it reads as one line.
        # Earth is a broad underlay, Mars a thin dashed overlay, so the
        # coincidence is what the reader actually sees.
        if lab == "Earth":
            axR.plot(js, r["rel"], color="0.35", lw=3.5 if compact else 5, alpha=0.35,
                     solid_capstyle="round", label="Earth, relative")
        else:
            axR.plot(js, r["rel"], color="k", lw=1.3, ls="--",
                     marker="o", ms=3.0, label="Mars, relative (overlaid)")

    axB.set_xlabel(r"Current density $j$ (A m$^{-2}$)")
    axB.set_ylabel(r"Detachment diameter $D_d$ (mm)")
    if compact:
        axB.set_title(f"(a) {disp(name)}, $m$={m_bulk:g}: $D_d$ and 90% band\n"
                      "(Mars bubbles are larger and\ntheir band is wider)")
        leg = _LEG_BELOW
    else:
        axB.set_title(f"(a) {disp(name)}, $m$={m_bulk:g}: $D_d$ and 90% band\n"
                      "(Mars bubbles are larger and their band is wider)")
        leg = dict(loc="upper left")
    axB.legend(fontsize=8, **leg)

    ratio_abs = runs["Mars"]["absw"] / runs["Earth"]["absw"]
    dev = 100.0 * np.max(np.abs(runs["Mars"]["rel"] / runs["Earth"]["rel"] - 1.0))
    axA.set_xlabel(r"Current density $j$ (A m$^{-2}$)")
    axA.set_ylabel(r"$D_d$ absolute 90% width (mm)")
    axR.set_ylabel(r"$D_d$ relative 90% spread (%)")
    if compact:
        axA.set_title("(b) The absolute interval scales with\nthe bubble "
                      f"(Mars/Earth = {ratio_abs.mean():.2f}, "
                      "i.e. $\\sqrt{g_\\oplus/g_M}$),\nthe relative spread "
                      f"is unchanged\n(grey/black, coincide to {dev:.2g}%)")
    else:
        axA.set_title("(b) The absolute interval scales with the bubble "
                      f"(Mars/Earth = {ratio_abs.mean():.2f},\n"
                      r"i.e. $\sqrt{g_\oplus/g_M}$), the relative spread "
                      f"is unchanged (grey/black, coincide to {dev:.2g}%)")
    h1, l1 = axA.get_legend_handles_labels()
    h2, l2 = axR.get_legend_handles_labels()
    axA.legend(h1 + h2, l1 + l2, fontsize=8, **leg)

    if compact:
        _compact_j_ticks(axB, axA)
        fig.tight_layout(pad=0.3, w_pad=1.0)
    else:
        fig.tight_layout()
    if bands is not None:
        E, M = runs["Earth"], runs["Mars"]
        _save_csv(f"uncertainty_vs_current_gravity{tag}_data.csv",
                  "j_A_m2,j_over_jlim,msurf_p50_mol_kg,"
                  + ",".join(f"{lab}_{c}" for lab in ("Earth", "Mars") for c in
                             ("Dd_p50_mm", "Dd_p05_mm", "Dd_p95_mm",
                              "abs_width_90_mm", "rel_spread_90_pct", "n_kept")),
                  np.column_stack([js, js / jlim, E["msur"]]
                                  + [r[k] for r in (E, M) for k in
                                     ("med", "lo", "hi", "absw", "rel", "nkeep")]),
                  f"{name}, m_bulk={m_bulk:g} mol/kg, n_mc={n_mc}"
                  f"{bands['Earth'].get('note', '')}, "
                  f"g_Earth={G_EARTH:g}, g_Mars={G_MARS:g} m/s2, "
                  f"j_lim={jlim:.6g} A/m2, fit-window edge m={window:g}, "
                  f"window-cross j={j_cross}")
    _save(fig, f"uncertainty_vs_current_gravity{tag}.png", compact)
    print(f"  m_surf {runs['Earth']['msur'][0]:.2f} -> "
          f"{runs['Earth']['msur'][-1]:.2f} (identical at both g); "
          f"window-cross j={j_cross}")
    for lab, r in runs.items():
        print(f"  {lab}: D_d {r['med'][0]:.3f}->{r['med'][-1]:.3f} mm; "
              f"abs width {r['absw'][0]:.4f}->{r['absw'][-1]:.4f} mm; "
              f"rel {r['rel'][0]:.2f}%->{r['rel'][-1]:.2f}%; "
              f"MC kept {r['nkeep'].min()}-{r['nkeep'].max()}/{n_mc}")
    print(f"  absolute-width ratio Mars/Earth: {ratio_abs.min():.4f} to "
          f"{ratio_abs.max():.4f} (mean {ratio_abs.mean():.4f})")
    print(f"  relative-spread max discrepancy Mars vs Earth: {dev:.3g}%")
    return runs, js, ratio_abs, dev


def _compact_j_ticks(*axes):
    """Current-density ticks every 5000 A/m2: at the final size the default
    2500 spacing makes the five-digit labels touch."""
    from matplotlib.ticker import MultipleLocator
    for ax in axes:
        ax.xaxis.set_major_locator(MultipleLocator(5000))


def _save(fig, name, compact=False):
    os.makedirs(_FIG, exist_ok=True)
    out_path = os.path.join(_FIG, name)
    if compact:
        from fig_style import COMPACT_SAVE_KW, COMPACT_DPI
        kw, dpi = COMPACT_SAVE_KW, COMPACT_DPI
    else:
        kw, dpi = dict(bbox_inches="tight"), 140
    fig.savefig(out_path, dpi=dpi, facecolor="white", **kw)
    if out_path.lower().endswith(".png"):
        fig.savefig(out_path[:-4] + ".pdf", facecolor="white", **kw)
    plt.close(fig)
    print(f"Wrote {os.path.join(_FIG, name)}")


def _save_csv(name, header, table, comment):
    """Raw plotted data next to the figure."""
    os.makedirs(_FIG, exist_ok=True)
    out_path = os.path.join(_FIG, name)
    np.savetxt(out_path, table, delimiter=",", fmt="%.10g",
               header=f"# {comment}\n{header}", comments="")
    print(f"Wrote {out_path}")


def fig_uncertainty_common(name, sysf, m_bulk, sigma_rel_unc, window,
                           n_mc, seed, tag, n_j=11, workers=None,
                           solver_draws=None, compact=False):
    """Both uncertainty-vs-current figures from ONE set of draws.

    The single-gravity figure (``uncertainty_vs_current{tag}``) and the
    Earth-versus-Mars figure (``uncertainty_vs_current_gravity{tag}``) are
    drawn from the same per-draw samples, so the Earth curve of the second is
    the curve of the first.  The samples are cached in
    ``_uvc_common_cache{tag}.npz`` (a file of its own, the cache of
    ``fig_uncertainty_vs_current_gravity`` is not touched).  ``tag`` must be
    non-empty so that the untagged figure files are never overwritten.
    ``compact`` only changes the layout and the figure and data filenames
    (``..._compact``), the cache name and key are the same.
    """
    from pulloff_models import G_EARTH, G_MARS
    if not tag:
        raise ValueError("fig_uncertainty_common needs a non-empty suffix")
    c_bulk = m_bulk * 997.0 / (1.0 + m_bulk * sysf.M_salt)
    jlim = sysf.nernst().limiting_current(c_bulk)
    js = np.linspace(0.02 * jlim, 0.9 * jlim, n_j)
    cache = os.path.join(_FIG, f"_uvc_common_cache{tag}.npz")
    key = np.array([m_bulk, n_mc, n_j, sysf.theta_0, jlim, seed,
                    n_mc if solver_draws is None else min(solver_draws, n_mc)])
    Dd = None
    if os.path.exists(cache):
        z = np.load(cache)
        if z["key"].shape == key.shape and np.allclose(z["key"], key):
            Dd, ms = z["Dd"], z["ms"]
            info = {k: z[k] for k in ("solver_draws", "fritz_C", "fritz_dev")}
            print(f"  (reusing cached Monte Carlo: {cache})")
        else:
            raise SystemExit(f"{cache} holds a different run, choose another "
                             "suffix or remove it")
    if Dd is None:
        Dd, ms, draws, info = mc_common_draws(
            sysf, sigma_rel_unc, m_bulk, js, (G_EARTH, G_MARS), n_mc, seed,
            workers, solver_draws)
        os.makedirs(_FIG, exist_ok=True)
        np.savez_compressed(cache, key=key, js=js, gs=np.array([G_EARTH, G_MARS]),
                            Dd=Dd, ms=ms, draws=draws, seed=seed, **info)
    bands = {lab: _bands_from_samples(Dd[i], ms[i])
             for i, lab in enumerate(("Earth", "Mars"))}
    note = f", seed={seed}"
    if int(info["solver_draws"]) < n_mc:
        note += (f", first {int(info['solver_draws'])} draws by the "
                 f"Young-Laplace solver and the rest by D_d = C sqrt(sigma/g) "
                 f"with C = {float(info['fritz_C']):.10g} mm (max rel dev on "
                 f"the solver draws {float(info['fritz_dev']):.2g})")
    for b in bands.values():
        b["note"] = note
    fig_uncertainty_vs_current(name, sysf, m_bulk, sigma_rel_unc, window,
                               n_mc=n_mc, n_j=n_j, tag=tag, bands=bands["Earth"],
                               compact=compact)
    return fig_uncertainty_vs_current_gravity(
        name, sysf, m_bulk, sigma_rel_unc, window, n_mc=n_mc, n_j=n_j,
        tag=tag, bands=bands, compact=compact)


def main(kcl=False, gravity=False, n_mc=None, seed=1, suffix="", workers=None,
         solver_draws=None, compact=False):
    _data = os.path.join(os.path.dirname(__file__), "enrtl_fit", "data")
    koh_csv = os.path.join(_data, "koh_hamer_wu.csv")
    koh, _, koh_window = fitted_system("KOH", koh_csv)
    koh_sigma_unc = sigma_rel_uncertainty("KOH", koh_csv)
    h2so4, _, _ = fitted_system("H2SO4",
                                os.path.join(_data, "h2so4_que2011_fig10.csv"))
    if n_mc is not None or suffix:
        # Revision round 2: both KOH figures (single gravity and Earth vs
        # Mars) from one common set of draws, written under a suffix.
        print(f"(B+C) uncertainty vs current, common draws "
              f"(n_mc={n_mc or 90}, seed={seed}, suffix='{suffix}')")
        fig_uncertainty_common("KOH", koh, m_bulk=6.0,
                               sigma_rel_unc=koh_sigma_unc, window=koh_window,
                               n_mc=n_mc or 90, seed=seed, tag=suffix,
                               workers=workers, solver_draws=solver_draws,
                               compact=compact)
        return
    if gravity:
        # Only the Earth-vs-Mars companion figure.  Deliberately does NOT
        # regenerate uncertainty_vs_current.png, which is held pending review
        # of a fit-window change unrelated to gravity.
        print("(C) uncertainty vs current, Earth vs Mars (KOH)")
        fig_uncertainty_vs_current_gravity("KOH", koh, m_bulk=6.0,
                                           sigma_rel_unc=koh_sigma_unc,
                                           window=koh_window)
        return
    if not kcl:
        print("(A) electrowetting sweep")
        fig_electrowetting({"KOH": koh, "H2SO4": h2so4}, m_fix=6.0)
        print("(B) uncertainty vs current (KOH)")
        fig_uncertainty_vs_current("KOH", koh, m_bulk=6.0,
                                   sigma_rel_unc=koh_sigma_unc, window=koh_window)
        return
    # --- KCl comparison chain (_KCL tags).  m is capped by KCl saturation
    # (4.803 mol/kg), so ALL systems run at m=4 for a like-for-like overlay.
    kcl_csv = os.path.join(_data, "kcl_hamer_wu.csv")
    kcl_sys, _, kcl_window = fitted_system("KCl", kcl_csv)
    kcl_sigma_unc = sigma_rel_uncertainty("KCl", kcl_csv)
    print("(A) electrowetting sweep (KOH + H2SO4 + KCl, m=4)")
    fig_electrowetting({"KOH": koh, "H2SO4": h2so4, "KCl": kcl_sys},
                       m_fix=4.0, tag="_KCL")
    print("(B) uncertainty vs current (KOH vs KCl, m=4)")
    fig_uncertainty_vs_current_multi(
        {"KOH": (koh, koh_sigma_unc, koh_window),
         "KCl": (kcl_sys, kcl_sigma_unc, kcl_window)},
        m_bulk=4.0, tag="_KCL")


if __name__ == "__main__":
    import argparse
    _ap = argparse.ArgumentParser(description=__doc__.split("Run:")[0],
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    _ap.add_argument("--kcl", action="store_true", help="KCl comparison chain")
    _ap.add_argument("--gravity", action="store_true",
                     help="only the Earth-vs-Mars figure (90 draws, cached)")
    _ap.add_argument("--n-mc", type=int, default=None,
                     help="draws per current density. With --suffix: both KOH "
                          "uncertainty figures from one common set of draws")
    _ap.add_argument("--seed", type=int, default=1, help="Monte-Carlo seed "
                     "of the common-draw run (default 1)")
    _ap.add_argument("--suffix", default="", help="filename suffix of the "
                     "common-draw figures, data and cache (e.g. _r2)")
    _ap.add_argument("--workers", type=int, default=None,
                     help="processes of the common-draw run (default: all)")
    _ap.add_argument("--solver-draws", type=int, default=None,
                     help="common-draw run: leading draws evaluated with the "
                          "Young-Laplace solver (default: all). The rest use "
                          "the Fritz law D_d = C sqrt(sigma/g) checked on them")
    _ap.add_argument("--compact", action="store_true",
                     help="common-draw run: final-size layout (6.5 in wide, "
                          "legends below the axes), files get _compact")
    _a = _ap.parse_args()
    main(kcl=_a.kcl, gravity=_a.gravity, n_mc=_a.n_mc, seed=_a.seed,
         suffix=_a.suffix, workers=_a.workers, solver_draws=_a.solver_draws,
         compact=_a.compact)
