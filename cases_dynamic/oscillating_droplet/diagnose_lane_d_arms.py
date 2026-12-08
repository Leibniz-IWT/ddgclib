#!/usr/bin/env python3
"""laneD (2026-12): every method axis that was added or changed since
2026-09-25, tried on the oscillating droplet in 2D and 3D.

MEASUREMENT ONLY.  Every arm is ``PRESETS[BASE[dim]]`` or
``preset.replace(...)``; the arm names map to ``replace`` keywords in
:data:`ARMS` (the pattern of ``diagnose_3d_edge_area_source.py``).  An
arm is scored by the SHIPPED runner (``oscillating_droplet_2D.py`` /
``_3D.py`` ``main(methods=...)``, output directories redirected like
``diagnose_box_shift.py fullrun``), so the score is the case's own and
no time loop is written here.  Next to the runner's ``score.json`` /
``methods.json`` each arm gets a ``laneD.json`` with the channels the
score does not carry: quarter-horizon mean errors (laneG of July),
KE max, R_max peak and end, the interface flag counts, the number of
``WallClampBC`` put-backs and the vertex count.

Sub-commands (repo root, ddg env python)::

    python cases_dynamic/oscillating_droplet/diagnose_lane_d_arms.py list
    python cases_dynamic/oscillating_droplet/diagnose_lane_d_arms.py run --dim 2 --arm NAME --out DIR
    python cases_dynamic/oscillating_droplet/diagnose_lane_d_arms.py iface --dim 3 --arm NAME --out DIR [--n-steps 10]
    python cases_dynamic/oscillating_droplet/diagnose_lane_d_arms.py table --out DIR

``run`` writes ``DIR/<dim>d_<arm>/results/``; ``iface`` traces the
interface flag count over the first rebuilds (the laneX observation on
the square droplet); ``table`` prints the markdown table of every arm
found under ``DIR``.  ``--out`` is required: probe runs go to scratch,
the kept table is the lane log
(``docs_temp/debug_session/laneD-droplet-all-methods.md``).

laneE (2026-12-04): the 3D default shape is ``perturbation='legendre'``
(``src/_params.py:perturbation_3d``).  Every 3D number of the laneD log
that is not a ``legendre*`` arm was measured on the old shape and is
reproduced with ``run --dim 3 --arm NAME --perturbation cos`` (written
to ``DIR/3d_<arm>_cos/``); without the option an arm runs on the
default shape, which is how laneE re-judged the arms
(``docs_temp/debug_session/laneE-legendre-default.md``).

laneR (2026-12-06): the 3D runner scores against the 3D two-fluid
reference as well (``src/_two_fluid_3d.py``) and takes the options of
the 2D gate: ``run --dim 3 --arm NAME --horizon 2`` (the 2x endurance
horizon, ``DIR/3d_<arm>_h2/``), ``--refine N [--refine-outer M]``
(``DIR/3d_<arm>_r<N>[_o<M>]/``) and ``--eps-setup 0`` (the unperturbed
droplet of the same configuration, ``DIR/3d_<arm>_eps0/``; its scores
are normalised by the case's epsilon).  The verdicts are printed by
``diagnose_lane_t_gate.py table --dim 3`` and the eps = 0 subtraction
by ``diagnose_lane_r_3d.py``.

laneS (2026-12-06): ``run --dim 2 --arm NAME --eps E`` runs the case at
the amplitude E in place of the case epsilon (the runner's module-level
``epsilon``; every score is normalised by E R0, so a share of the error
that is nonlinear in the amplitude scales with E and a discretisation
share does not; ``DIR/2d_<arm>[_r<N>]_e<E>/``), and ``--eps-setup 0``
applies to ``--dim 2`` as well (the unperturbed 2D droplet,
``DIR/2d_<arm>[_r<N>]_eps0/``).  ``laneD.json`` carries ``excursion``:
the largest R_max - R0, the smallest R_min - R0 and the largest
abs(r_apex - R0) of the run in units of eps R0.  ``--k-factor F``
(2D) multiplies both bulk moduli by F (sound speed times sqrt(F); the
runner's acoustic step follows; ``DIR/2d_<arm>[_r<N>]_k<F>/``).
``--c-visc C`` (2D and 3D) sets the constant of the runners' viscous
step (``src/_params.py:c_visc``, 0.5) for the run; ``--c-visc inf`` is
the runner's step before laneS and reproduces the runner-step runs made
before laneS on the meshes where the bound is active (2D droplet
refinement 4 or finer: laneT's and laneC's 4/4 rows, laneC's outer 5 /
droplet 4 cell); ``DIR/<dim>d_<arm>..._cv<C>/``.  ``--dt`` runs are
held to the acoustic and capillary step only and reproduce as before.

``merge_cdist`` cannot be carried by a preset (it is a length): the
merge arms set it to :data:`MERGE_FRAC` of the smallest edge of the
setup mesh (:func:`merge_cdist_for`).
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from cases_dynamic.oscillating_droplet.diagnose_box_shift import (  # noqa: E402
    _cfl_dt,
)
from cases_dynamic.oscillating_droplet.src._params import (  # noqa: E402
    R0, epsilon as EPS_CASE, l, rho_d, rho_o, mu_d, mu_o, gamma, K_d, K_o,
    L_domain, n_refine_outer, n_refine_droplet, perturbation_3d,
)
from cases_dynamic.oscillating_droplet.src._setup import (  # noqa: E402
    setup_oscillating_droplet,
)
from ddgclib.methods import PRESETS  # noqa: E402

# laneT (2026-12-04) made projection_every=2 the 2D default.  The 2D
# arms stay replace keywords on the preset laneD and laneT measured
# against, the default until then (projection every step), so that every
# number of both lane logs is reproduced by the same command; the arm
# 'p2' IS the new default 'oscillating_droplet_2D'.
# laneQ (2026-12-07) did the same in 3D: the 3D arms stay replace keywords
# on the default until then ('oscillating_droplet_3D_unbalanced': every
# axis the preset 'oscillating_droplet_3D' had before that date), so the
# 3D numbers of the laneD, laneE and laneR logs are reproduced by the
# same command; the arm 'fb_p2' IS the new default
# 'oscillating_droplet_3D'.
BASE = {2: 'oscillating_droplet_2D_projection1',
        3: 'oscillating_droplet_3D_unbalanced'}
RUNNER = {2: 'oscillating_droplet_2D', 3: 'oscillating_droplet_3D'}
REFINE = {2: (n_refine_outer, n_refine_droplet), 3: (2, 2)}
MERGE_FRAC = 0.1
_MERGE = 'MERGE_FRAC * dx_min'      # placeholder resolved by arm_methods

_REMAP3 = dict(connectivity='delaunay', remap='conservative')
_VOTE = dict(simplex_vote='mass_fraction', split_method='simplex')
_FB = dict(force_balance='reference_residual')      # laneQ (December)
_EG = dict(pressure_force='energy_gradient')         # laneF (December)

# dim -> arm name -> SolverMethods.replace(...) keywords
ARMS: dict[int, dict[str, dict]] = {
    2: {
        'base': {},
        # the other shipped presets, as replace keywords (controls)
        'dual_only': dict(connectivity='dual_only', remap=None),
        'bare': dict(remap=None),
        'p2': dict(projection_every=2),
        'p3': dict(projection_every=3),         # laneT neighbour
        'p5': dict(projection_every=5),
        'p10': dict(projection_every=10),       # laneC (December)
        # single axes
        'membership': dict(frozen_set='membership'),
        'orient_legacy': dict(area_orientation='dual_midpoint'),
        'noredis': dict(remap=None, redistribute_mass=False),
        'dual_only_noredis': dict(connectivity='dual_only', remap=None,
                                  redistribute_mass=False),
        'ledger_adopt': dict(phase_ledger='adopt'),
        'ledger_snapshot': dict(phase_ledger='snapshot'),
        'closure_skip': dict(face_closure='skip'),
        'split_simplex': dict(split_method='simplex'),
        'csf_dual': dict(curvature_path='csf_dual'),
        'wall_clamp': dict(wall_clamp='project'),
        'vote': dict(_VOTE),
        'vote_merge': dict(_VOTE, merge_method='mass_conserving',
                           merge_cdist=_MERGE),
        'merge_mc': dict(merge_method='mass_conserving', merge_cdist=_MERGE),
        'merge_all': dict(merge_cdist=_MERGE),
        # combinations (chosen from the single-axis results)
        'p2_dual_only': dict(connectivity='dual_only', remap=None,
                             projection_every=2),
        'p3_dual_only': dict(connectivity='dual_only', remap=None,
                             projection_every=3),      # laneT neighbour
        'p5_dual_only': dict(connectivity='dual_only', remap=None,
                             projection_every=5),
        # laneQ (December): the unperturbed droplet at rest
        'fb': dict(_FB),
        'fb_p2': dict(_FB, projection_every=2),
        'fb_p3': dict(_FB, projection_every=3),
        'fb_p5': dict(_FB, projection_every=5),
        # laneP (December): the projection at the first call only (the
        # counter never comes back to 0 within a run)
        'p1000': dict(projection_every=1000000),
        'fb_p10': dict(_FB, projection_every=10),
        'fb_p1000': dict(_FB, projection_every=1000000),
        'fb_p1000_dual_only': dict(_FB, connectivity='dual_only', remap=None,
                                   projection_every=1000000),
        # the static test of the laneP log only (the simplex split loses
        # the droplet in a run, laneD)
        'fb_p1000_dual_only_simplex': dict(
            _FB, connectivity='dual_only', remap=None,
            projection_every=1000000, split_method='simplex'),
        # laneF (December): the pressure force as the gradient of the
        # stored compression energy
        'p2_eg': dict(_EG, projection_every=2),
        'fb_p2_eg': dict(_FB, **_EG, projection_every=2),
        'fb_p1000_eg': dict(_FB, **_EG, projection_every=1000000),
        'fb_p1000_dual_only_eg': dict(_FB, **_EG, connectivity='dual_only',
                                      remap=None, projection_every=1000000),
    },
    3: {
        'base': {},
        'delaunay': dict(connectivity='delaunay'),
        # single axes on the dual_only preset
        'pij_simplex': dict(edge_area_source='p_ij_simplex'),
        'p2': dict(projection_every=2),
        'p3': dict(projection_every=3),         # laneR
        'p5': dict(projection_every=5),
        'p10': dict(projection_every=10),       # laneR
        'noredis': dict(redistribute_mass=False),
        'ledger_adopt': dict(phase_ledger='adopt'),
        'ledger_snapshot': dict(phase_ledger='snapshot'),
        'closure_skip': dict(face_closure='skip'),
        'split_simplex': dict(split_method='simplex'),
        'csf_dual': dict(curvature_path='csf_dual'),
        'wall_clamp': dict(wall_clamp='project'),
        'vote': dict(_VOTE),
        # the conservative remap, re-tried after lanes O, Q and B
        'remap': dict(_REMAP3),
        'remap_pij_simplex': dict(_REMAP3, edge_area_source='p_ij_simplex'),
        'remap_membership': dict(_REMAP3, frozen_set='membership'),
        'remap_p2': dict(_REMAP3, projection_every=2),
        'remap_p5': dict(_REMAP3, projection_every=5),
        # combinations (chosen from the single-axis results)
        'remap_pij_simplex_p2': dict(_REMAP3, edge_area_source='p_ij_simplex',
                                     projection_every=2),
        'pij_simplex_noredis': dict(edge_area_source='p_ij_simplex',
                                    redistribute_mass=False),
        'pij_simplex_p2': dict(edge_area_source='p_ij_simplex',
                               projection_every=2),
        'pij_simplex_p3': dict(edge_area_source='p_ij_simplex',
                               projection_every=3),      # laneR
        'pij_simplex_p5': dict(edge_area_source='p_ij_simplex',
                               projection_every=5),      # laneR
        'pij_simplex_p10': dict(edge_area_source='p_ij_simplex',
                                projection_every=10),    # laneR
        # setup choice (not a method axis): the volume-preserving l mode
        # (the default shape since laneE; these arms name it explicitly)
        'legendre': dict(_setup=dict(perturbation='legendre')),
        'legendre_pij_simplex': dict(_setup=dict(perturbation='legendre'),
                                     edge_area_source='p_ij_simplex'),
        'legendre_noredis': dict(_setup=dict(perturbation='legendre'),
                                 redistribute_mass=False),
        'legendre_pij_simplex_noredis': dict(
            _setup=dict(perturbation='legendre'),
            edge_area_source='p_ij_simplex', redistribute_mass=False),
        'legendre_p2': dict(_setup=dict(perturbation='legendre'),
                            projection_every=2),
        # laneQ (December): the unperturbed droplet at rest
        'fb': dict(_FB),
        'fb_p2': dict(_FB, projection_every=2),
        'fb_p3': dict(_FB, projection_every=3),
        'fb_p5': dict(_FB, projection_every=5),
        'fb_p10': dict(_FB, projection_every=10),
        'fb_p1000': dict(_FB, projection_every=1000000),    # laneP
        'fb_noredis': dict(_FB, redistribute_mass=False),
        'fb_pij_simplex': dict(_FB, edge_area_source='p_ij_simplex'),
        'fb_p2_pij_simplex': dict(_FB, projection_every=2,
                                  edge_area_source='p_ij_simplex'),
        'fb_p2_csf_dual': dict(_FB, projection_every=2,
                               curvature_path='csf_dual'),
        # laneF (December): the pressure force as the gradient of the
        # stored compression energy
        'p2_eg': dict(_EG, projection_every=2),
        'fb_p2_eg': dict(_FB, **_EG, projection_every=2),
        'fb_p1000_eg': dict(_FB, **_EG, projection_every=1000000),
    },
}


def _setup(methods, dim: int, eps: float = EPS_CASE, **setup_kw):
    ro, rd = REFINE[dim]
    return setup_oscillating_droplet(
        dim=dim, R0=R0, epsilon=eps, l=l, rho_d=rho_d, rho_o=rho_o,
        mu_d=mu_d, mu_o=mu_o, gamma=gamma, K_d=K_d, K_o=K_o,
        L_domain=L_domain, refinement_outer=ro, refinement_droplet=rd,
        methods=methods, **setup_kw,
    )


def merge_cdist_for(dim: int) -> float:
    """``MERGE_FRAC`` of the smallest edge of the setup mesh of the base
    preset (the length the merge arms pass as ``merge_cdist``)."""
    HC = _setup(PRESETS[BASE[dim]], dim)[0]
    return MERGE_FRAC * min(
        float(np.linalg.norm(v.x_a[:dim] - nb.x_a[:dim]))
        for v in HC.V for nb in v.nn
        if np.linalg.norm(v.x_a[:dim] - nb.x_a[:dim]) > 1e-15)


def arm_setup(dim: int, arm: str, perturbation: str | None = None) -> dict:
    """Setup choices of the arm (the ``_setup`` entry: not method axes).
    *perturbation* (3D, ``--perturbation``) overrides the shape."""
    kw = dict(ARMS[dim][arm].get('_setup', {}))
    if perturbation is not None:
        kw['perturbation'] = perturbation
    return kw


def arm_methods(dim: int, arm: str):
    preset = BASE[dim]
    methods = PRESETS[preset]
    kw = {k: v for k, v in ARMS[dim][arm].items() if k != '_setup'}
    if not kw:
        return methods
    if kw.get('merge_cdist') == _MERGE:
        kw['merge_cdist'] = merge_cdist_for(dim)
    return methods.replace(label=f"{methods.label} [laneD arm {arm}]",
                           notes=f"laneD arm {arm!r} of preset {preset!r}: "
                                 f"{kw}", **kw)


# ---------------------------------------------------------------------------
# run: one arm through the shipped runner
# ---------------------------------------------------------------------------
def _quarter_means(err) -> list[float]:
    return [float(np.mean(x)) for x in np.array_split(np.asarray(err), 4)]


def run_arm(dim: int, arm: str, out_root: str,
            perturbation: str | None = None, horizon: int = 1,
            refine: int | None = None, dt: float | None = None,
            box: int = 1, refine_outer: int | None = None,
            eps_setup: float | None = None,
            eps: float | None = None, k_factor: float = 1.0,
            c_visc: float | None = None) -> dict:
    from cases_dynamic.oscillating_droplet.src._analytical import (
        max_radius_envelope, radius_perturbation,
        radius_perturbation_two_fluid,
    )
    from ddgclib._boundary_conditions import WallClampBC

    methods = arm_methods(dim, arm)
    mod = importlib.import_module(
        f'cases_dynamic.oscillating_droplet.{RUNNER[dim]}')
    setup_kw = arm_setup(dim, arm, perturbation)
    out = os.path.join(out_root, f'{dim}d_{arm}'
                       + (f'_{perturbation}' if perturbation else '')
                       + (f'_r{refine}' if refine else '')
                       + (f'_o{refine_outer}' if refine_outer else '')
                       + (f'_box{box}' if box != 1 else '')
                       + ('_dt' if dt else '')
                       + (f'_e{eps:g}' if eps is not None else '')
                       + (f'_k{k_factor:g}' if k_factor != 1.0 else '')
                       + (f'_cv{c_visc:g}' if c_visc is not None else '')
                       + (f'_eps{eps_setup:g}' if eps_setup is not None
                          else '')
                       + (f'_h{horizon}' if horizon != 1 else ''))
    refinement = list(REFINE[dim])
    if refine:              # laneT: refinement study (outer = droplet)
        refinement = [refine, refine]
    if refine_outer:        # laneC: the outer mesh alone
        refinement[0] = refine_outer
    if dim == 2:
        mod.n_refine_outer, mod.n_refine_droplet = refinement
    elif tuple(refinement) != REFINE[3]:        # laneR
        setup_kw['refinement'] = tuple(refinement)
    if eps_setup is not None:                   # laneR: the eps = 0 control
        setup_kw['epsilon_setup'] = eps_setup
    if eps is not None:     # laneS: the 2D case at another amplitude
        mod.epsilon = eps
    eps_run = EPS_CASE if eps is None else eps
    if k_factor != 1.0:     # laneS: the compressibility of both phases
        mod.K_d, mod.K_o = k_factor * K_d, k_factor * K_o
    if c_visc is not None:  # laneS: the viscous step (inf = before laneS)
        mod.c_visc = c_visc
    if box != 1:            # laneC: the wall at box * 5 R0, the outer mesh
        k = int(np.log2(box))           # spacing kept (2^k times the box)
        if 2 ** k != box:
            raise ValueError('--box must be a power of 2')
        mod.L_domain = box * L_domain
        mod.n_refine_outer += k
    if dt:                  # laneC: the same physical dt on several meshes
        setup_kw['dt'] = dt
    if horizon != 1:        # laneT: 2D endurance horizon of the tail gate
        setup_kw['horizon'] = horizon
    mod._FIG = os.path.join(out, 'fig')
    mod._RESULTS = os.path.join(out, 'results')
    mod._SNAPSHOTS = os.path.join(mod._RESULTS, 'snapshots')

    def _skip(*_a, **_k):
        raise RuntimeError('animation skipped (laneD arm run)')
    mod.dynamic_plot_fluid = _skip

    seen: dict = {'put_backs': 0, 'clamp_calls': 0}
    score_name = 'oscillation_score' if dim == 2 else 'oscillation_score_3d'
    _score = getattr(mod, score_name)

    def score_fn(diags, **kw):
        seen['diags'] = diags
        return _score(diags, **kw)
    setattr(mod, score_name, score_fn)

    _setup_fn = mod.setup_oscillating_droplet

    def setup_fn(**kw):
        res = _setup_fn(**kw)
        seen['n_vertices_setup'] = sum(1 for _ in res[0].V)
        return res
    mod.setup_oscillating_droplet = setup_fn

    _record = mod.record_methods

    def record_fn(path, m, HC, extra=None):
        seen['n_vertices_end'] = sum(1 for _ in HC.V)
        seen['max_abs_coord_end'] = float(max(
            np.max(np.abs(v.x_a[:dim])) for v in HC.V))
        extra = dict(extra or {}, arm=arm, base_preset=BASE[dim],
                     replace=ARMS[dim][arm])
        return _record(path, m, HC, extra=extra)
    mod.record_methods = record_fn

    _apply = WallClampBC.apply

    def apply_fn(self, mesh, dt, target_vertices=None):
        n = _apply(self, mesh, dt, target_vertices)
        seen['put_backs'] += int(n)
        seen['clamp_calls'] += 1
        return n
    WallClampBC.apply = apply_fn

    t0 = time.perf_counter()
    try:
        mod.main(methods=methods, **setup_kw)
    finally:
        WallClampBC.apply = _apply
    wall = time.perf_counter() - t0

    # the runner suffixes the artifacts of a non-default shape
    shape = setup_kw.get('perturbation', perturbation_3d)
    suffix = '' if dim == 2 or shape == perturbation_3d else f'_{shape}'
    if dim == 3 and tuple(refinement) != REFINE[3]:
        suffix += f'_r{refinement[0]}{refinement[1]}'
    if eps_setup is not None:
        suffix += f'_eps{eps_setup:g}'
    if horizon != 1:
        suffix += f'_h{horizon}'
    with open(os.path.join(mod._RESULTS, f'score{suffix}.json')) as f:
        score = json.load(f)
    diags = seen['diags']
    t = np.array([float(d['t']) for d in diags])
    inp = score['inputs']
    scale = eps_run * R0
    R_max = np.array([float(d['R_max']) for d in diags])
    R_min = np.array([float(d['R_min']) for d in diags])
    KE = np.array([float(d['KE']) for d in diags])
    n_if = np.array([int(d['n_interface']) for d in diags])
    doc = {
        'dim': dim, 'arm': arm, 'base_preset': BASE[dim],
        'setup': ({} if dim == 2 else {'perturbation': shape}),
        'horizon': horizon,
        'refinement': (refinement if dim == 3 else
                       [mod.n_refine_outer, mod.n_refine_droplet]),
        'eps_setup': eps_setup, 'eps': eps_run, 'k_factor': k_factor,
        'c_visc': mod.c_visc,
        'box': box, 'dt_override': dt,
        'replace': {k: v for k, v in methods.to_dict().items()
                    if k not in ('label', 'notes')
                    and v != PRESETS[BASE[dim]].to_dict()[k]},
        'l2': score['l2_error_normalized'],
        'linf': score['linf_error_normalized'],
        'tail': score['tail_growth'],
        'mass_drift': score['mass_drift'],
        'summary': score['summary'],
        'l2_two_fluid': score.get('l2_error_normalized_two_fluid'),
        'linf_two_fluid': score.get('linf_error_normalized_two_fluid'),
        'R_max_peak': float(R_max.max()), 'R_max_end': float(R_max[-1]),
        'excursion': [float((R_max.max() - R0) / scale),
                      float((R_min.min() - R0) / scale)],
        'KE_max': float(KE.max()), 't_KE_max': float(t[int(KE.argmax())]),
        'n_interface': [int(n_if[0]), int(n_if.min()), int(n_if.max()),
                        int(n_if[-1])],
        'n_vertices': [seen['n_vertices_setup'], seen['n_vertices_end']],
        'max_abs_coord_end_over_L': (seen['max_abs_coord_end']
                                     / (box * L_domain)),
        'clamp_put_backs': seen['put_backs'],
        'clamp_calls': seen['clamp_calls'],
        'wall_s': wall,
    }
    if dim == 2:
        r_apex = np.array([float(d['r_apex']) for d in diags])
        th = np.array([float(d['theta_apex']) for d in diags])
        doc['excursion'].append(float(np.abs(r_apex - R0).max() / scale))
        doc['r_apex_late_over_scale'] = _quarter_means(
            (r_apex - R0) / scale)[-1]
        ref = np.array([float(radius_perturbation(
            ti, thi, R0, eps_run, l, inp['omega'], inp['beta']))
            for ti, thi in zip(t, th)])
        tf = score['inputs_two_fluid']
        ref_tf = np.array([float(radius_perturbation_two_fluid(
            ti, thi, R0, eps_run, l, tf['omega'], tf['beta']))
            for ti, thi in zip(t, th)])
        doc['quarter_mean_err'] = _quarter_means((r_apex - ref) / scale)
        doc['quarter_mean_err_two_fluid'] = _quarter_means(
            (r_apex - ref_tf) / scale)
    else:
        env = np.asarray(max_radius_envelope(
            t, R0, EPS_CASE, inp['omega'], inp['beta'], l=l))
        doc['quarter_mean_err'] = _quarter_means((R_max - env) / scale)
        tf = score['inputs_two_fluid']      # laneR: src/_two_fluid_3d.py
        env_tf = np.asarray(radius_perturbation_two_fluid(
            t, 0.0, R0, EPS_CASE, l, tf['omega'], tf['beta']))
        doc['quarter_mean_err_two_fluid'] = _quarter_means(
            (R_max - env_tf) / scale)
        doc['dual_vol_drift_post'] = score.get('dual_vol_drift_post')
    with open(os.path.join(mod._RESULTS, 'laneD.json'), 'w') as f:
        json.dump(doc, f, indent=2)
    print(json.dumps(doc), flush=True)
    return doc


# ---------------------------------------------------------------------------
# iface: interface flag count over the first rebuilds (laneX observation)
# ---------------------------------------------------------------------------
def run_iface(dim: int, arm: str, n_steps: int,
              perturbation: str | None = None) -> dict:
    methods = arm_methods(dim, arm)
    HC, bV, mps, bc_set, dudt_fn, _r, _params = _setup(
        methods, dim, **arm_setup(dim, arm, perturbation))

    def census():
        ph = [int(getattr(v, 'phase', -9)) for v in HC.V]
        return {'n_interface': sum(bool(getattr(v, 'is_interface', False))
                                   for v in HC.V),
                'n_vertices': len(ph),
                'n_bulk_droplet': sum(
                    1 for v in HC.V if int(getattr(v, 'phase', -9)) == 1
                    and not getattr(v, 'is_interface', False)),
                'n_directed_edges': sum(len(v.nn) for v in HC.V)}

    trace = [census()]

    def cb(step, t, HC_cb, bV_cb=None, diagnostics=None):
        trace.append(census())

    dt = _cfl_dt(HC, dim, K_d, rho_d, gamma)
    methods.integrate(HC, bV, dudt_fn, dt=dt, n_steps=n_steps, bc_set=bc_set,
                      callback=cb, mps=mps)
    doc = {'dim': dim, 'arm': arm, 'config': methods.to_dict(), 'dt': dt,
           'n_interface': [c['n_interface'] for c in trace],
           'n_bulk_droplet': [c['n_bulk_droplet'] for c in trace],
           'n_directed_edges': [c['n_directed_edges'] for c in trace],
           'n_vertices': [c['n_vertices'] for c in trace]}
    print(json.dumps({k: doc[k] for k in doc if k != 'config'}), flush=True)
    return doc


# ---------------------------------------------------------------------------
# table
# ---------------------------------------------------------------------------
def table(out_root: str) -> str:
    rows = []
    for dim in (2, 3):
        for arm in ARMS[dim]:
            for sfx in ('', '_cos', '_legendre'):   # --perturbation runs
                p = os.path.join(out_root, f'{dim}d_{arm}{sfx}', 'results',
                                 'laneD.json')
                if os.path.exists(p):
                    with open(p) as f:
                        rows.append(json.load(f))
    lines = ['| dim | arm | replace | l2 | tail | linf | l2 two-fluid | '
             'mass drift | R_max peak | KE max | quarter means | '
             'n_interface (start, min, max, end) | put-backs |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        q = ', '.join(f'{x:+.3f}' for x in r['quarter_mean_err'])
        tf = ('n/a' if r['l2_two_fluid'] is None
              else f"{r['l2_two_fluid']:.5f}")
        lines.append(
            f"| {r['dim']} | `{r['arm']}` | `{dict(r['replace'], **r.get('setup', {}))}` | "
            f"{r['l2']!r} | {r['tail']!r} | {r['linf']:.5f} | {tf} | "
            f"{r['mass_drift']:.1e} | {r['R_max_peak']:.6f} | "
            f"{r['KE_max']:.4e} | {q} | {r['n_interface']} | "
            f"{r['clamp_put_backs']} |")
    return '\n'.join(lines)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('task', choices=('list', 'run', 'iface', 'table'))
    ap.add_argument('--dim', type=int, choices=(2, 3))
    ap.add_argument('--arm')
    ap.add_argument('--n-steps', type=int, default=10)
    ap.add_argument('--out')
    ap.add_argument('--perturbation', choices=('cos', 'legendre'),
                    help="3D: initial shape of the arm (default: the arm's "
                         "own, else perturbation_3d of src/_params.py)")
    ap.add_argument('--horizon', type=int, default=1,
                    help='run: horizon * t_end with the standard frame '
                         'cadence (laneT; 3D since laneR), written to '
                         'DIR/<dim>d_<arm>_h<N>/')
    ap.add_argument('--refine', type=int, default=None,
                    help='run: outer and droplet refinement (laneT; 3D '
                         'since laneR; default the pinned 3/3 in 2D and '
                         '2/2 in 3D), written to DIR/<dim>d_<arm>_r<N>/')
    ap.add_argument('--dt', type=float, default=None,
                    help='2D run: a fixed time step in place of the CFL one '
                         '(laneC: the same dt on several meshes), written '
                         'to DIR/2d_<arm>[_r<N>]_dt/')
    ap.add_argument('--refine-outer', type=int, default=None,
                    help='run: the outer refinement alone (laneC; the '
                         'droplet keeps --refine or the pinned one), '
                         'written to DIR/<dim>d_<arm>[_r<N>]_o<M>/')
    ap.add_argument('--box', type=int, default=1,
                    help='2D run: the wall at BOX * 5 R0 (a power of 2; the '
                         'outer refinement is raised by log2(BOX) so the '
                         'outer spacing is kept; laneC), written to '
                         'DIR/2d_<arm>[_r<N>]_box<BOX>/')
    ap.add_argument('--eps-setup', type=float, default=None,
                    help='run: build the mesh with this amplitude in '
                         'place of the case epsilon (laneR: 0 = the '
                         'unperturbed droplet; 2D since laneS; scores stay '
                         'normalised by the case epsilon), written to '
                         'DIR/<dim>d_<arm>_eps<E>/')
    ap.add_argument('--k-factor', type=float, default=1.0,
                    help='2D run: both bulk moduli times F (laneS), '
                         'written to DIR/2d_<arm>[_r<N>]_k<F>/')
    ap.add_argument('--eps', type=float, default=None,
                    help='2D run: the case amplitude (laneS; the scores '
                         'are normalised by this amplitude), written to '
                         'DIR/2d_<arm>[_r<N>]_e<E>/')
    ap.add_argument('--c-visc', type=float, default=None,
                    help='run: the constant of the viscous step '
                         '(src/_params.py:c_visc; laneS); inf = the '
                         "runner's step before laneS, written to "
                         'DIR/<dim>d_<arm>..._cv<C>/')
    a = ap.parse_args()
    if a.task == 'list':
        for dim in (2, 3):
            for arm, kw in ARMS[dim].items():
                print(dim, arm, kw)
        sys.exit(0)
    if a.out is None:
        ap.error('--out DIR is required')
    if a.task == 'table':
        print(table(a.out))
        sys.exit(0)
    if a.dim is None or a.arm not in ARMS[a.dim]:
        ap.error('--dim and a known --arm are required')
    if a.perturbation and a.dim != 3:
        ap.error('--perturbation applies to --dim 3')
    os.makedirs(a.out, exist_ok=True)
    if ((a.dt or a.box != 1) and (a.dim != 2 or a.task != 'run')):
        ap.error('--dt and --box apply to run --dim 2')
    if ((a.horizon != 1 or a.refine or a.refine_outer
         or a.eps_setup is not None) and a.task != 'run'):
        ap.error('--horizon, --refine, --refine-outer and --eps-setup '
                 'apply to run')
    if a.eps is not None and (a.dim != 2 or a.task != 'run'
                              or a.eps <= 0):
        ap.error('--eps (positive) applies to run --dim 2')
    if a.k_factor != 1.0 and (a.dim != 2 or a.task != 'run'):
        ap.error('--k-factor applies to run --dim 2')
    if a.c_visc is not None and (a.task != 'run' or not a.c_visc > 0):
        ap.error('--c-visc (positive) applies to run')
    if a.task == 'run':
        run_arm(a.dim, a.arm, a.out, a.perturbation, a.horizon, a.refine,
                a.dt, a.box, a.refine_outer, a.eps_setup, a.eps,
                a.k_factor, a.c_visc)
    else:
        doc = run_iface(a.dim, a.arm, a.n_steps, a.perturbation)
        path = os.path.join(
            a.out, f'iface_{a.dim}d_{a.arm}'
            + (f'_{a.perturbation}' if a.perturbation else '') + '.json')
        with open(path, 'w') as f:
            json.dump(doc, f, indent=2)
        print(f'wrote {path}')
