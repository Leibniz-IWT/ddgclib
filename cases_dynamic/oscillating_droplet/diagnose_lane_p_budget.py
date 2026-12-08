#!/usr/bin/env python3
"""laneP (2026-12): energy budget of the projected step, by sub-step.

MEASUREMENT ONLY.  An arm of ``diagnose_lane_d_arms.py`` is run through
the SHIPPED runner (``run_arm``), so the score is the case's own and no
time loop is written here.  Around that run the library functions the
retopology closure and the integrator call are wrapped (module
attributes, restored afterwards; nothing of the library is changed), and
after every sub-step three energies are read:

    KE  = sum_i  m_i |u_i|^2 / 2
    E_s = gamma * (length of the interface polyline, 2D)
          gamma * (area of the interface triangles, 3D)
    E_c = sum_i sum_k  m_ik ( e_k(rho_ik) - e_k(rho0_k) ),
          e_k(rho) = int p_k(rho) / rho^2 d rho     (Tait-Murnaghan),
          rho_ik = eos_k.density(p_phase_ik)         (the pressure the
          force reads)

The sub-steps, in the order ``multiphase_rebuild_with_ledger`` and
``symplectic_euler`` run them:

    stage1   remap only: duals on the OLD connectivity at the new
             positions, per-phase split, EOS pressures
    rebuild  connectivity rebuild (or duals only) + duals
    eos      per-phase split + EOS pressures from the Lagrangian masses
             on the new sub-volumes (the step's compression response
             appears here)
    redistribute   per-phase masses re-targeted to the snapshot
             pressures (KE changes: m changes at fixed u)
    eos2     EOS pressures from the redistributed masses
    restore, anchor   remap only: pressure structure and level
    step     velocity update, vertex move, boundary conditions

The velocity update is split by force part with the exact work of the
symplectic Euler step, ``W = dt * sum_i F_i . (u_i + u_i') / 2`` (its
sum over the parts is the KE change of the update to round-off): the
pressure flux, the viscous flux, the surface tension and the reference
force of ``force_balance``.

Next to the budget two properties of the projection are measured per
call on the bulk vertices of each phase:

    stiffness   the regression slope of the pressure change a call
                RETAINS (structure only: the phase mean removed) on the
                elastic response of the cell to the step's volume strain,
                eos(rho V_prev / V_now) - p_prev.  1 = the fluid of the
                EOS, 0 = no pressure response at all.
    divergence  rms over the bulk vertices of (V_now / V_prev - 1) / dt
                (phase mean removed): the rate at which cells change
                volume.  An incompressible flow has none.

Sub-commands (repo root, ddg env python)::

    python cases_dynamic/oscillating_droplet/diagnose_lane_p_budget.py run --dim 2 --arm fb --out DIR
    python cases_dynamic/oscillating_droplet/diagnose_lane_p_budget.py table --out DIR
    python cases_dynamic/oscillating_droplet/diagnose_lane_p_budget.py gradient --dim 2 --arm fb_p1000_dual_only

``run`` takes the options of ``diagnose_lane_d_arms.py run`` that it
forwards (``--refine``, ``--horizon``, ``--k-factor``, ``--dt``) and
writes ``lanePbudget.json`` next to the arm's ``score.json``; ``table``
prints the markdown tables of every budget under ``DIR``; ``figure --out
DIR --keff DIR2 --png FILE`` draws the retained stiffness against the
cadence and the late error against the effective bulk modulus.
``gradient`` is a static test (no run): the pressure part of the
discrete force against the gradient of ``sum p V`` over the per-phase
sub-volumes the equation of state reads; it prints its summary.  The lane log
is ``docs_temp/debug_session/laneP-projection-over-decay.md``.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from cases_dynamic.oscillating_droplet import (  # noqa: E402
    diagnose_lane_d_arms as arms,
)
from cases_dynamic.oscillating_droplet.src._analytical import (  # noqa: E402
    perturbation_surface_energy_2d,
)
from cases_dynamic.oscillating_droplet.src._params import (  # noqa: E402
    R0, epsilon as EPS_CASE, gamma, l,
)
from cases_dynamic.oscillating_droplet.src._two_fluid_3d import (  # noqa: E402
    perturbation_surface_energy_3d,
)

SUBSTEPS = ('stage1', 'rebuild', 'eos', 'redistribute', 'eos2', 'restore',
            'anchor', 'step')
PARTS = ('pressure', 'viscous', 'surface_tension', 'reference')
# the first call of a run projects the setup state (every cadence); its
# rows, with the step that follows it, are kept apart
TAGS = ('first', 'projected', 'unprojected')
# the functions of ddgclib.operators.multiphase_stress that carry the
# pressure part (the second one under pressure_force='energy_gradient',
# laneF 2026-12)
_PRESSURE_PARTS = ('pressure_flux', 'pressure_force_energy_gradient')
REMAP_STEPS = ('stage1', 'rebuild', 'eos', 'redistribute', 'eos2',
               'restore', 'anchor')


def perturbation_energy(dim: int) -> float:
    """Free energy of the case perturbation (the E0 of laneQ and laneR)."""
    energy = (perturbation_surface_energy_2d if dim == 2
              else perturbation_surface_energy_3d)
    return float(energy(R0, EPS_CASE, l, gamma))


def _tait_energy(eos, rho: float) -> float:
    """e(rho) - e(rho0) of the Tait-Murnaghan law, per unit mass."""
    n, K, P0, r0 = eos.n, eos.K, eos.P0, eos.rho0
    a = P0 - K / n

    def e(r):
        return -a / r + K * r ** (n - 1) / (n * (n - 1) * r0 ** n)
    return e(rho) - e(r0)


class Budget:
    """Wraps the library calls of one run and accumulates the budget."""

    def __init__(self, dim: int):
        self.dim = dim
        self.on = False
        self.dt = None
        self.HC = None
        self.mps = None
        self.last = None            # energies at the last checkpoint
        self.tag = 'first'          # cadence tag of the current call
        self.acc = {t: {s: np.zeros(3) for s in SUBSTEPS} for t in TAGS}
        self.work = {t: dict.fromkeys(PARTS, 0.0) for t in TAGS}
        self.calls = dict.fromkeys(TAGS, 0)
        self.series: list[list[float]] = []
        self.t = 0.0
        self.iface = None           # interface simplices as vertex tuples
        self.iface_dirty = True
        self._in_refresh = False
        self._n_refresh = 0
        self._prev_exit = None      # {v: (k, p, V)} at the previous exit
        self._now = None            # {v: V} after the first split
        self.sxy = defaultdict(float)
        self.sxx = defaultdict(float)
        self.div_sum = defaultdict(float)
        self.umax_sum = 0.0
        self.work_closure = 0.0
        self._ke_pred = None
        self._remap = False

    # -- energies ---------------------------------------------------------
    def _interface(self):
        HC, dim = self.HC, self.dim
        if self.iface is None or self.iface_dirty:
            name = 'interface_edges' if dim == 2 else 'interface_triangles'
            xmap = {v.x: v for v in HC.V}
            simplices = [tuple(xmap.get(x) for x in s)
                         for s in getattr(HC, name)]
            if all(v is not None for s in simplices for v in s):
                self.iface = simplices
                self.iface_dirty = False
            elif self.iface is None:
                raise RuntimeError('interface simplices are stale')
        return self.iface

    def energies(self) -> np.ndarray:
        HC, dim, mps = self.HC, self.dim, self.mps
        ke = 0.0
        ec = 0.0
        for v in HC.V:
            ke += 0.5 * float(v.m) * float(np.dot(v.u[:dim], v.u[:dim]))
            for k in range(mps.n_phases):
                if v.dual_vol_phase[k] > 1e-30 and v.m_phase[k] > 1e-30:
                    eos = mps.phases[k].eos
                    rho = float(eos.density(v.p_phase[k]))
                    ec += float(v.m_phase[k]) * _tait_energy(eos, rho)
        size = 0.0
        for s in self._interface():
            x = [v.x_a[:dim] for v in s]
            if dim == 2:
                size += float(np.linalg.norm(x[1] - x[0]))
            else:
                size += 0.5 * float(np.linalg.norm(
                    np.cross(x[1] - x[0], x[2] - x[0])))
        return np.array([ke, gamma * size, ec])

    def mark(self, label: str) -> None:
        e = self.energies()
        if self.last is not None:
            self.acc[self.tag][label] += e - self.last
        self.last = e

    # -- bulk cells: stiffness and divergence -----------------------------
    def _bulk(self):
        out = {}
        for v in self.HC.V:
            ph = int(getattr(v, 'phase', -1))
            if ph < 0 or getattr(v, 'is_interface', False) or \
                    getattr(v, 'boundary', False):
                continue
            if v.dual_vol_phase[ph] > 1e-30:
                out[v] = (ph, float(v.p_phase[ph]),
                          float(v.dual_vol_phase[ph]))
        return out

    def _response(self) -> None:
        """At the exit of a call: retained against elastic response."""
        exit_now = self._bulk()
        prev, vol_now = self._prev_exit, self._now
        self._prev_exit = exit_now
        if prev is None or vol_now is None or not self.dt:
            return
        for ph in range(self.mps.n_phases):
            eos = self.mps.phases[ph].eos
            d_ret, d_el, strain = [], [], []
            for v, (k, p_prev, v_prev) in prev.items():
                if k != ph or v not in exit_now or v not in vol_now \
                        or exit_now[v][0] != ph:
                    continue
                v_now = vol_now[v][2]
                rho_prev = float(eos.density(p_prev))
                d_el.append(float(eos.pressure(rho_prev * v_prev / v_now))
                            - p_prev)
                d_ret.append(exit_now[v][1] - p_prev)
                strain.append(v_now / v_prev - 1.0)
            if len(d_el) < 2:
                continue
            d_el = np.array(d_el) - np.mean(d_el)
            d_ret = np.array(d_ret) - np.mean(d_ret)
            strain = np.array(strain) - np.mean(strain)
            self.sxy[ph] += float(d_ret @ d_el)
            self.sxx[ph] += float(d_el @ d_el)
            self.div_sum[ph] += float(np.sqrt(np.mean(strain ** 2))) / self.dt

    # -- wrappers ---------------------------------------------------------
    def install(self) -> None:
        import ddgclib.dynamic_integrators._integrators_dynamic as integ
        import ddgclib.methods._retopo as retopo
        import ddgclib.operators.mass_redistribution as redis
        import ddgclib.operators.multiphase_stress as stress
        from ddgclib.methods import SolverMethods

        self._saved = [
            (SolverMethods, 'integrate', SolverMethods.integrate),
            (retopo, 'multiphase_rebuild_with_ledger',
             retopo.multiphase_rebuild_with_ledger),
            (redis, 'redistribute_mass_multiphase',
             redis.redistribute_mass_multiphase),
            (redis, 'restore_pressure_multiphase',
             redis.restore_pressure_multiphase),
            (redis, 'anchor_phase_pressure_levels',
             redis.anchor_phase_pressure_levels),
            (integ, '_compute_accel', integ._compute_accel),
        ]
        _integrate = SolverMethods.integrate
        _ledger = retopo.multiphase_rebuild_with_ledger
        _redis = redis.redistribute_mass_multiphase
        _restore = redis.restore_pressure_multiphase
        _anchor = redis.anchor_phase_pressure_levels
        _accel = integ._compute_accel
        me = self

        def integrate(methods, HC, bV, dudt_fn, *, dt, **kw):
            if kw.get('_reference_step') or kw.get('mps') is None:
                return _integrate(methods, HC, bV, dudt_fn, dt=dt, **kw)
            me.on, me.dt, me.HC, me.mps = True, dt, HC, kw['mps']
            me._patch_mps(kw['mps'])
            try:
                return _integrate(methods, HC, bV, dudt_fn, dt=dt, **kw)
            finally:
                me.on = False

        def ledger(HC, bV, dim, mps, rebuild, refresh_old, **kw):
            if not me.on:
                return _ledger(HC, bV, dim, mps, rebuild, refresh_old, **kw)
            me.mark('step')                 # move + bc since the update
            if me._ke_pred is not None:
                # KE at this entry against KE after the velocity update
                me.work_closure += me.last[0] - me._ke_pred
            me.tag = ('first' if not sum(me.calls.values()) else
                      'projected' if kw.get('project_now', True)
                      else 'unprojected')
            me.calls[me.tag] += 1
            me._n_refresh = 0
            me._now = None
            me._remap = bool(kw.get('remap_active', False))

            def rebuild_w():
                rebuild()
                me.mark('rebuild')

            def refresh_old_w():
                refresh_old()

            out = _ledger(HC, bV, dim, mps, rebuild_w, refresh_old_w, **kw)
            me.mark('anchor' if me._remap else 'eos2')   # nothing left
            me._response()
            me.series.append([me.t, *map(float, me.last)])
            return out

        def redistribute(*a, **kw):
            out = _redis(*a, **kw)
            if me.on:
                me.mark('redistribute')
            return out

        def restore(*a, **kw):
            out = _restore(*a, **kw)
            if me.on:
                me.mark('restore')
            return out

        def anchor(*a, **kw):
            out = _anchor(*a, **kw)
            if me.on:
                me.mark('anchor')
            return out

        def compute_accel(dudt_fn, verts, workers=None, **dudt_kwargs):
            accel = _accel(dudt_fn, verts, workers, **dudt_kwargs)
            if not me.on:
                return accel
            dim, dt = me.dim, me.dt
            raw = getattr(dudt_fn, 'unbalanced', dudt_fn)
            total = {v: float(v.m) * np.asarray(raw(v), float)[:dim]
                     for v in verts}

            def without(*names):
                saved = [getattr(stress, name) for name in names]
                for name in names:
                    setattr(stress, name,
                            lambda *a, **k: np.zeros(dim))
                try:
                    return {v: float(v.m) * np.asarray(raw(v), float)[:dim]
                            for v in verts}
                finally:
                    for name, fn in zip(names, saved):
                        setattr(stress, name, fn)
            no_p = without(*_PRESSURE_PARTS)
            no_v = without('viscous_flux')
            w = dict.fromkeys(PARTS, 0.0)
            ke_gain = 0.0
            umax = 0.0
            for v in verts:
                u = np.asarray(v.u[:dim], float)
                a = np.asarray(accel[v], float)[:dim]
                ubar = u + 0.5 * dt * a
                f_all = float(v.m) * a
                f_p = total[v] - no_p[v]
                f_v = total[v] - no_v[v]
                f_ref = f_all - total[v]
                w['pressure'] += dt * float(f_p @ ubar)
                w['viscous'] += dt * float(f_v @ ubar)
                w['surface_tension'] += dt * float(
                    (total[v] - f_p - f_v) @ ubar)
                w['reference'] += dt * float(f_ref @ ubar)
                ke_gain += dt * float(f_all @ ubar)
                umax = max(umax, float(np.linalg.norm(u)))
            for name, val in w.items():
                me.work[me.tag][name] += val
            me._ke_pred = me.last[0] + ke_gain
            me.umax_sum += umax
            me.t += dt
            return accel

        SolverMethods.integrate = integrate
        retopo.multiphase_rebuild_with_ledger = ledger
        redis.redistribute_mass_multiphase = redistribute
        redis.restore_pressure_multiphase = restore
        redis.anchor_phase_pressure_levels = anchor
        integ._compute_accel = compute_accel

    def _patch_mps(self, mps) -> None:
        if getattr(mps, '_laneP_patched', False):
            return
        mps._laneP_patched = True
        _refresh = mps.refresh
        _pressures = mps.compute_phase_pressures
        me = self

        def refresh(*a, **kw):
            me._in_refresh = True
            try:
                out = _refresh(*a, **kw)
            finally:
                me._in_refresh = False
            if me.on:
                me.iface_dirty = True
                me._n_refresh += 1
                first = me._n_refresh == 1
                if first:
                    me._now = me._bulk()    # volumes the step produced
                me.mark('stage1' if (me._remap and first) else 'eos')
            return out

        def pressures(*a, **kw):
            out = _pressures(*a, **kw)
            if me.on and not me._in_refresh:
                me.mark('eos2')
            return out

        mps.refresh = refresh
        mps.compute_phase_pressures = pressures

    def uninstall(self) -> None:
        for obj, name, fn in self._saved:
            setattr(obj, name, fn)

    # -- result -----------------------------------------------------------
    def result(self) -> dict:
        n = sum(self.calls.values())
        e0 = perturbation_energy(self.dim)
        doc = {
            'E0': e0, 'dt': self.dt, 'calls': self.calls,
            'columns': ['KE', 'E_surface', 'E_compression'],
            'substeps_over_E0': {
                t: {s: (self.acc[t][s] / e0).tolist() for s in SUBSTEPS}
                for t in self.acc},
            'work_over_E0': {t: {p: self.work[t][p] / e0 for p in PARTS}
                             for t in self.work},
            'update_minus_measured_KE_over_E0': self.work_closure / e0,
            'stiffness_retained': {
                str(k): self.sxy[k] / self.sxx[k]
                for k in self.sxx if self.sxx[k] > 0},
            'divergence_rms_mean_per_s': {
                str(k): self.div_sum[k] / max(n - 1, 1)
                for k in self.div_sum},
            'umax_mean_over_R0_per_s': self.umax_sum / max(n, 1) / R0,
            'series_t_KE_Es_Ec': self.series[::max(1, len(self.series)
                                                   // 400)],
            'energies_first': self.series[0][1:] if self.series else None,
            'energies_last': self.series[-1][1:] if self.series else None,
        }
        return doc


def run(dim: int, arm: str, out: str, **kw) -> dict:
    budget = Budget(dim)
    budget.install()
    try:
        doc = arms.run_arm(dim, arm, out, **kw)
    finally:
        budget.uninstall()
    res = budget.result()
    res.update({k: doc[k] for k in ('dim', 'arm', 'refinement', 'k_factor',
                                    'horizon', 'l2', 'l2_two_fluid',
                                    'quarter_mean_err_two_fluid')})
    mod = sys.modules[
        f'cases_dynamic.oscillating_droplet.{arms.RUNNER[dim]}']
    path = os.path.join(mod._RESULTS, 'lanePbudget.json')
    with open(path, 'w') as f:
        json.dump(res, f, indent=1)
    print(f'budget written to {path}')
    return res


def table(out: str) -> None:
    docs = []
    for path in sorted(glob.glob(os.path.join(out, '*', 'results',
                                              'lanePbudget.json'))):
        with open(path) as f:
            docs.append((os.path.basename(os.path.dirname(
                os.path.dirname(path))), json.load(f)))
    for name, d in docs:
        e0 = d['E0']
        first, last = np.array(d['energies_first']), np.array(
            d['energies_last'])
        print(f"\n### {name}  (l2 {d['l2']:.5f}, two-fluid "
              f"{d['l2_two_fluid']:.5f}, late error two-fluid "
              f"{d['quarter_mean_err_two_fluid'][-1]:+.4f}, calls "
              f"{d['calls']}, dt {d['dt']:.4e})\n")
        print('| sub-step | calls | d KE | d E_surface | d E_compression '
              '| sum |')
        print('|---|---|---|---|---|---|')
        tot = np.zeros(3)
        # under the remap the pressures between stage 1 and the restore
        # are scratch values (the raw EOS recompute, laneH): one row
        tags = [t for t in TAGS if d['calls'].get(t)]
        remap = any(np.any(np.array(d['substeps_over_E0'][t]['stage1']))
                    for t in tags)
        for tag in tags:
            sub = {s: np.array(d['substeps_over_E0'][tag][s])
                   for s in SUBSTEPS}
            rows = ([('stage1 to anchor', sum(sub[s] for s in REMAP_STEPS)),
                     ('of which redistribute, KE only',
                      sub['redistribute'] * [1, 0, 0]),
                     ('step', sub['step'])] if remap else list(sub.items()))
            for s, row in rows:
                if not s.startswith('of which'):
                    tot += row
                if not np.any(np.abs(row) > 5e-7):
                    continue
                print(f"| {s} | {tag} ({d['calls'][tag]}) | {row[0]:+.5f} "
                      f"| {row[1]:+.5f} | {row[2]:+.5f} | {row.sum():+.5f} |")
        print(f"| all sub-steps | | {tot[0]:+.5f} | {tot[1]:+.5f} | "
              f"{tot[2]:+.5f} | {tot.sum():+.5f} |")
        end = (last - first) / e0
        print(f"| end minus state after the first call | | {end[0]:+.5f} | "
              f"{end[1]:+.5f} | {end[2]:+.5f} | {end.sum():+.5f} |")
        w = {p: sum(d['work_over_E0'][t][p] for t in d['work_over_E0'])
             for p in PARTS}
        print('\nWork of the velocity update over E0: '
              + ', '.join(f'{p} {w[p]:+.5f}' for p in PARTS)
              + f" (sum {sum(w.values()):+.5f}; KE lost between update and "
                f"next call {d['update_minus_measured_KE_over_E0']:+.2e})")
        print('Stiffness retained (outer, droplet): '
              + ', '.join(f"{d['stiffness_retained'].get(k, float('nan')):.4f}"
                          for k in ('0', '1'))
              + '; divergence rms [1/s]: '
              + ', '.join(f"{d['divergence_rms_mean_per_s'].get(k, 0.0):.4e}"
                          for k in ('0', '1'))
              + f"; mean of max|u| / R0 [1/s]: "
                f"{d['umax_mean_over_R0_per_s']:.4e}")


def gradient(dim: int, arm: str, n_bulk: int = 8,
             rel_step: float = 1e-5) -> dict:
    """Is the pressure force the gradient of the volumes the EOS reads?

    The arm's setup, one retopology call of the run (zero force, dt = 0:
    the state the first force evaluation sees), then for every interface
    vertex and *n_bulk* bulk vertices next to the interface: the pressure
    part of the discrete force ``F_p`` against the central difference of
    ``sum_j sum_k p_jk V_jk`` in the vertex position at fixed pressures
    (``V_jk``: the per-phase dual sub-volumes after the run's own
    unprojected retopology call).  An energy-consistent pair has
    ``F_p = sum p dV / dx`` at every vertex.  Use an arm that keeps the
    connectivity and does not project again (``fb_p1000_dual_only`` in
    2D, ``fb_p1000`` in 3D)."""
    import ddgclib.operators.multiphase_stress as stress
    from ddgclib.dynamic_integrators._integrators_dynamic import _move

    methods = arms.arm_methods(dim, arm)
    HC, bV, mps, bc_set, dudt_fn, _r, _params = arms._setup(
        methods, dim, **arms.arm_setup(dim, arm))
    methods.integrate(HC, bV, lambda v: np.zeros(dim), dt=0.0, n_steps=1,
                      bc_set=bc_set, mps=mps)
    retopo = methods.retopologize_fn(mps=mps)
    raw = getattr(dudt_fn, 'unbalanced', dudt_fn)

    def pressure_force(v):
        total = float(v.m) * np.asarray(raw(v), float)[:dim]
        saved = [getattr(stress, name) for name in _PRESSURE_PARTS]
        for name in _PRESSURE_PARTS:
            setattr(stress, name, lambda *a, **k: np.zeros(dim))
        try:
            rest = float(v.m) * np.asarray(raw(v), float)[:dim]
        finally:
            for name, fn in zip(_PRESSURE_PARTS, saved):
                setattr(stress, name, fn)
        return total - rest

    verts = list(HC.V)          # a vertex hashes by position: key by id
    p0 = {id(v): np.array(v.p_phase, float) for v in verts}

    def volumes():
        return {id(v): np.array(v.dual_vol_phase, float) for v in verts}
    step = rel_step * min(
        float(np.linalg.norm(v.x_a[:dim] - nb.x_a[:dim]))
        for v in verts for nb in v.nn)
    iface = [v for v in verts if getattr(v, 'is_interface', False)]
    bulk = [v for v in verts if not getattr(v, 'is_interface', False)
            and v not in bV
            and any(getattr(nb, 'is_interface', False) for nb in v.nn)]
    bulk.sort(key=lambda v: tuple(v.x_a[:dim]))
    rows = []
    for v in iface + bulk[::max(1, len(bulk) // n_bulk)][:n_bulk]:
        x0 = np.array(v.x_a[:dim], float)
        f = pressure_force(v)
        g = np.zeros(dim)
        for a in range(dim):
            e = np.zeros(dim)
            e[a] = step
            _move(v, x0 + e, HC, bV)
            retopo(HC, bV, dim)
            v_plus = volumes()
            _move(v, x0 - e, HC, bV)
            retopo(HC, bV, dim)
            v_minus = volumes()
            g[a] = sum(float(p0[i] @ (v_plus[i] - v_minus[i]))
                       for i in p0) / (2.0 * step)
        _move(v, x0, HC, bV)
        retopo(HC, bV, dim)
        rows.append({'interface': bool(getattr(v, 'is_interface', False)),
                     'x_over_R0': (x0 / R0).tolist(), 'F_p': f.tolist(),
                     'grad': g.tolist()})
    fi = np.array([r['F_p'] for r in rows if r['interface']])
    gi = np.array([r['grad'] for r in rows if r['interface']])
    fb = np.array([r['F_p'] for r in rows if not r['interface']])
    gb = np.array([r['grad'] for r in rows if not r['interface']])
    ratio = np.linalg.norm(fi, axis=1) / np.linalg.norm(gi, axis=1)
    scale = float(np.linalg.norm(fi, axis=1).mean())
    doc = {
        'dim': dim, 'arm': arm, 'n_interface': len(fi), 'n_bulk': len(fb),
        'pressure_levels': sorted({round(float(p), 6) for i in p0
                                   for p in p0[i]}),
        'interface_ratio_min_median_max': [
            float(ratio.min()), float(np.median(ratio)), float(ratio.max())],
        'interface_force_mean': scale,
        'bulk_force_max_over_scale': float(
            np.linalg.norm(fb, axis=1).max() / scale),
        'bulk_residual_max_over_scale': float(
            np.linalg.norm(fb - gb, axis=1).max() / scale),
        'interface_residual_mean_over_scale': float(
            np.linalg.norm(fi - gi, axis=1).mean() / scale),
        'bulk_grad_mean_max_over_scale': [
            float(np.linalg.norm(gb, axis=1).mean() / scale),
            float(np.linalg.norm(gb, axis=1).max() / scale)],
        'rows': rows,
    }
    print(json.dumps({k: v for k, v in doc.items() if k != 'rows'},
                     indent=1))
    return doc


def _load(out: str) -> list[dict]:
    docs = []
    for path in sorted(glob.glob(os.path.join(out, '*', 'results',
                                              'lanePbudget.json'))):
        with open(path) as f:
            d = json.load(f)
        n_proj = d['calls'].get('projected', 0) + d['calls'].get('first', 0)
        n_off = d['calls'].get('unprojected', 0)
        # cadence from the call counts (inf: the first call only)
        d['N'] = (1 if not n_off else float('inf') if n_proj == 1
                  else round((n_proj + n_off) / n_proj))
        docs.append(d)
    return docs


def figure(out: str, keff: str, png: str) -> None:
    """Left: the stiffness a run retains against the cadence N, with
    (N - 1) / N.  Middle: the late error of the 2D droplet against the
    effective bulk modulus k (N - 1) / N of every (N, k) pair run at one
    time step (k = the factor on both bulk moduli).  Right: the same
    without N = 1, enlarged."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.size': 9, 'font.family': 'serif'})
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(9.0, 2.9))
    pos = {1: 0, 2: 1, 3: 2, 5: 3, float('inf'): 4}
    xs = np.array(sorted(pos.values()))
    ax0.plot(xs, [0, 1 / 2, 2 / 3, 4 / 5, 1], color='k', ls='-', lw=1,
             label='$(N-1)/N$')
    for dim, color, marker in ((2, 'tab:orange', 'o'), (3, 'tab:blue', 's')):
        pts = [(pos[d['N']], d['stiffness_retained']['1'])
               for d in _load(out) if d['dim'] == dim and d['N'] in pos
               and d['arm'].startswith('fb')]
        ax0.plot(*zip(*sorted(pts)), ls='none', marker=marker, mfc='none',
                 color=color, ms=7 if dim == 2 else 5, label=f'{dim}D run')
    ax0.set_xticks(xs, ['1', '2', '3', '5', 'first\ncall only'])
    ax0.set_xlabel('projection cadence $N$')
    ax0.set_ylabel('retained stiffness $s$')
    ax0.legend(frameon=False)

    style = {1: ('tab:orange', 'o'), 2: ('tab:blue', 's'),
             3: ('tab:green', '^'), 5: ('tab:purple', 'D'),
             float('inf'): ('tab:brown', 'v')}
    for N, (color, marker) in style.items():
        pts = [(d['k_factor'] * (1 - 1 / N),
                d['quarter_mean_err_two_fluid'][-1])
               for d in _load(keff) if d['N'] == N]
        if pts:
            label = 'first call only' if N == float('inf') else f'$N={N}$'
            for ax in (ax1, ax2) if N > 1 else (ax1,):
                ax.plot(*zip(*sorted(pts)), ls='none', marker=marker,
                        mfc='none', color=color, label=label)
    ax1.axhline(0.0, color='k', ls=':', lw=0.8)
    for ax in (ax1, ax2):
        ax.set_xlabel(r'effective bulk modulus $k\,(N-1)/N$')
        ax.set_ylabel(r'late error / $\epsilon R_0$')
    ax1.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(png, dpi=200)
    print('written', png)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('run')
    p.add_argument('--dim', type=int, required=True)
    p.add_argument('--arm', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--refine', type=int)
    p.add_argument('--horizon', type=int, default=1)
    p.add_argument('--k-factor', type=float, default=1.0, dest='k_factor')
    p.add_argument('--dt', type=float)
    p = sub.add_parser('table')
    p.add_argument('--out', required=True)
    p = sub.add_parser('figure')
    p.add_argument('--out', required=True, help='the budget runs')
    p.add_argument('--keff', required=True,
                   help='the (N, k) runs at one time step')
    p.add_argument('--png', required=True)
    p = sub.add_parser('gradient')
    p.add_argument('--dim', type=int, required=True)
    p.add_argument('--arm', required=True)
    p.add_argument('--n-bulk', type=int, default=8, dest='n_bulk')
    a = ap.parse_args()
    if a.cmd == 'run':
        run(a.dim, a.arm, a.out, refine=a.refine, horizon=a.horizon,
            k_factor=a.k_factor, dt=a.dt)
    elif a.cmd == 'gradient':
        gradient(a.dim, a.arm, a.n_bulk)
    elif a.cmd == 'figure':
        figure(a.out, a.keff, a.png)
    else:
        table(a.out)
