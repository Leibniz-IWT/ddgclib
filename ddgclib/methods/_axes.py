"""Registry of every method choice in the dynamic (Lagrangian) pipeline.

This module is DATA.  Each :class:`MethodAxis` names one decision the
solver makes (time integrator, connectivity policy, per-phase volume
split, ...).  Each :class:`MethodOption` names one allowed value, says
where in the code it lives, what its measured status is, and which lane
log / test is the evidence.

Two kinds of axis exist:

``explicit``
    A field of :class:`ddgclib.methods.SolverMethods`.  The value is
    chosen by the user and applied by the builders in ``_config.py``.

``reported`` (``explicit=False``)
    The code picks the value implicitly (by dimension, by whether a
    cache exists, by which function was called).  These are not
    controllable today; :func:`ddgclib.methods.effective_methods`
    resolves them on a concrete mesh so they are RECORDED next to every
    result.  Making one of them controllable is a code change to the
    operator layer, not to this registry.

Status vocabulary (``MethodOption.status``):

- ``validated``      default of a pinned case / regression-locked
- ``opt-in``         tested, works, deliberately not the default
- ``experimental``   exists, no regression net, use with care
- ``measured-worse`` A/B'd against the default and rejected (DO-NOT)
- ``broken``         known to give wrong results in some regime
- ``dead``           no production caller / superseded

Keep this file in sync with ``METHODS.md`` (regenerate the tables with
``python -m ddgclib.methods --markdown``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = ['MethodOption', 'MethodAxis', 'AXES', 'AXIS_GROUPS', 'STATUSES']

STATUSES = (
    'validated', 'opt-in', 'experimental', 'measured-worse', 'broken', 'dead',
)


@dataclass(frozen=True)
class MethodOption:
    """One allowed value of a method axis."""

    key: Any
    summary: str
    status: str
    where: str
    evidence: str = ''
    dims: tuple[int, ...] = (1, 2, 3)
    phases: str = 'both'   # 'single' | 'multi' | 'both'

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(
                f"bad status {self.status!r} for option {self.key!r}; "
                f"allowed: {STATUSES}"
            )


@dataclass(frozen=True)
class MethodAxis:
    """One decision the dynamic pipeline makes."""

    name: str
    title: str
    group: str
    options: tuple[MethodOption, ...]
    default: Any = None
    kind: str = 'choice'      # 'choice' | 'int' | 'float' | 'bool' | 'object'
    explicit: bool = True
    applies_to: str = 'both'  # 'single' | 'multi' | 'both'
    control: str = ''         # where the value is applied at runtime
    notes: str = ''

    def keys(self) -> list[Any]:
        return [o.key for o in self.options]

    def option(self, key: Any) -> MethodOption:
        for o in self.options:
            if o.key == key:
                return o
        raise KeyError(
            f"unknown value {key!r} for axis {self.name!r}; "
            f"allowed: {self.keys()}"
        )


def _opt(key, summary, status, where, evidence='', dims=(1, 2, 3), phases='both'):
    return MethodOption(key, summary, status, where, evidence, dims, phases)


AXIS_GROUPS = (
    'problem', 'time', 'connectivity', 'thermodynamics', 'forces',
    'particles', 'dual geometry', 'execution',
)

_LANE = 'docs_temp/debug_session/'

_AXES: list[MethodAxis] = [
    # ------------------------------------------------------------------
    # problem class
    # ------------------------------------------------------------------
    MethodAxis(
        name='mesh', title='Mesh representation', group='problem',
        default='complex', explicit=False,
        control='how the case builds HC (domain builders always build '
                'hyperct.Complex); reported from type(HC) and HC._SC',
        notes='SETUP CHOICE, NOT AN AXIS (laneB 2026-10-05): the droplet-in-box '
              'builders ddgclib.geometry.domains.droplet_in_box_2d / _3d take '
              'box_shift="move_all" (default: the outer box is translated onto '
              'the droplet by one HC.V.move_all, every vertex kept) or '
              '"evict" (the loop of single moves used until 2026-10-05, which '
              'lost one outer vertex per key collision: 2D refinement 3 6 of '
              '145, 3D refinement 2 3 of 189, the (L, ..., L) corner always '
              'among them, so the convex hull was cut at that corner and the '
              'builder Delaunay papered over the holes with larger cells). The '
              'setups of oscillating_droplet, electrolysis_bubble (its '
              'off-centre 2D builder uses the same helper) and '
              'shearing_plate_droplet pass it through and record it in '
              'params["box_shift"]; every runner writes it into the extra '
              'block of methods.json; diagnose_box_shift.py measures both '
              'arms. Every droplet, electrolysis and shearing-plate number '
              'pinned before laneB was produced on the "evict" mesh and is '
              'reproduced by that value (static_droplet_2D 1.1847162859108737e-03, '
              '3D plateau 7.274172e-05, 2D baseline l2 0.17479361640597058 and '
              '3D 0.24811340819647862 to the bit). '
              'SECOND SETUP CHOICE (laneD 2026-12; default changed by laneE '
              '2026-12-04): '
              'setup_oscillating_droplet(perturbation=) and '
              'oscillating_droplet_3D.py --perturbation. "cos" (the 2D '
              'shape, and the 3D default until 2026-12-04: every 3D '
              'number before that date) deforms to R0 (1 + eps cos(l '
              'theta)); in 3D '
              'that is (4 P_2 - 1) / 3, the l = 2 mode at 4/3 of the '
              'amplitude plus an l = 0 part that shrinks the droplet '
              'volume by 4.73 % (labelled simplices, refinement 2/2) '
              'while the masses are those of the sphere: p_d reads 33.7 '
              'Pa instead of 10 after the first step. "legendre" deforms '
              'to R0 (1 + eps P_l(cos theta)), the mode the Rayleigh-Lamb '
              'reference describes (volume +0.11 %, p_d 9.69 Pa): same '
              'preset, l2 0.10102577175913009 against '
              '0.24811443122046267, linf 0.185 against 0.599, R_max_peak '
              '0.010552 against 0.010790, KE max 7.29e-8 against 1.74e-6 '
              'J, tail (a ratio to the head KE) 0.15008 against 0.08417 '
              '(absolute tail KE 1.09e-8 against 1.47e-7 J). laneD left '
              'the default unchanged (the tail ratio is worse, flip '
              'rule). laneE 2026-12-04 (the owner\'s decision, not a '
              'flip-rule adoption): "legendre" IS THE 3D DEFAULT '
              '(perturbation=None resolves to PERTURBATION_DEFAULT = '
              '{2: "cos", 3: "legendre"}; runner default perturbation_3d '
              'in src/_params.py), baseline_oscillation_3d.json re-pinned '
              'on it (workstation: l2 0.10102577175913009 / tail '
              '0.1500827821684199 / R_max_peak 0.010552403800366223), the '
              'old pin kept as baseline_oscillation_3d_cos.json and '
              'reached by perturbation="cos" (--perturbation cos: '
              '0.24811443122046267 / 0.08417379610321848 on the '
              'workstation against the dev PC pin 0.24811443136179492 / '
              '0.0841737962816189); both are held by '
              'test_case_oscillating_droplet.py::'
              'TestOscillationBaseline3D (slow). oscillation_score_3d('
              'perturbation=) reads P_l(cos theta) or cos(l theta) in its '
              'apex secondary score accordingly. 2D is unchanged to the '
              'bit. The diagnose drivers of lanes J, M, O, Q and T pass '
              'perturbation="cos" explicitly (their logs were measured '
              'on it); recorded in '
              'params["perturbation"], score.json and methods.json',
        options=(
            _opt('complex', 'hyperct.Complex vertex-vertex flag complex '
                 '(v.nn sets) + raw top-simplex list HC._simplices', 'validated',
                 'hyperct/_complex.py:Complex',
                 'the only representation any ddgclib code path uses'),
            _opt('simplicial', 'Complex(simplicial=True) with the hyperct '
                 'SimplicialComplex / _ops index-array layer (branch '
                 'wip/simplicial-layer, not on master)', 'broken',
                 'hyperct (branch wip/simplicial-layer: _simplicial.py, _ops/, '
                 'Complex._simplices setter hooks)',
                 'audit 2026-09-25: unused by ddgclib; 4 verified sync defects '
                 '(retriangulation ignored, invalidate no-op, collapse holes, '
                 'read side effects); parked on the branch 2026-09-25'),
        ),
    ),
    MethodAxis(
        name='phases', title='Phase model', group='problem',
        default='single',
        control='selects dudt_i vs multiphase_dudt_i and _retopologize vs '
                '_retopologize_multiphase',
        options=(
            _opt('single', 'One fluid; v.p from pressure_model or held; '
                 'forces from operators.stress.stress_force', 'validated',
                 'ddgclib/operators/stress.py:stress_force',
                 'Hagen-Poiseuille / hydrostatic machine-precision equilibria '
                 '(for NODAL pressures: with dual-cell averages the wall half '
                 'cells break the linear precision, 2D static residual 1.9075 '
                 'm/s^2 at every refinement, laneP). laneP: with an EOS and '
                 'gravity the discrete hydrostatic equilibrium is a saddle of '
                 'the discrete energy: slow modes grow at 1.13 g/c0 (0.353 1/s '
                 'on the 2D column; the same in a closed box, where the stiffness '
                 'matrix is symmetric to 5e-10; 1.01 g/c0 at refinement 2, so it '
                 'does not refine away), followed in a real run (amplitude x4.816 '
                 'at 200 acoustic times, cosh(sigma t) 4.816). Viscosity turns the growth into '
                 'creep (rate ~ 1/mu: 1.2e-4 1/s at mu = 0.5 rho c0 dx); with '
                 'the viscosity of water the no-slip drop exceeds c0 at 64 t_ac. '
                 'FREE SURFACE: the open-fan force is not an energy gradient '
                 '(stiffness asymmetry 11 to 16 %, closed fans symmetric to '
                 '5e-10); without viscosity the no-slip column flutters at '
                 'refinement 2 (0.75 1/s, x61 in a real run against x59 '
                 'predicted) and 4 (1.22 1/s), not at 3 and never with a closed '
                 'lid; 0.05 rho c0 dx of viscosity removes it '
                 '(cases_dynamic/Hydrostatic_column/diagnose_column.py)'),
            _opt('multi', 'Sharp-interface n-phase model on MultiphaseSystem; '
                 'per-phase summed stress + surface tension', 'validated',
                 'ddgclib/operators/multiphase_stress.py:multiphase_stress_force',
                 'oscillating droplet 2D/3D pins (test_case_oscillating_droplet.py). '
                 'laneW 2026-10-05: every multiphase setup (droplet, dam break, '
                 'electrolysis + Fritz, shearing plate) builds its force and '
                 'retopology function from SolverMethods (dudt_fn with '
                 'body_force= for gravity, retopologize_fn); no setup, shipped '
                 'runner or maintained driver binds multiphase_dudt_i or '
                 '_retopologize_multiphase by hand (the unconverted stale '
                 'driver diagnose_split_methods.py and the other exceptions '
                 'are listed in the laneW log, section 9) '
                 '(test_methods.py::TestSetupsBuildFromMethods; every pin, both '
                 'droplet baselines and the lane L / B smoke digests '
                 'bit-identical)'),
            _opt('film', 'Thin-film SURFACE mesh (a 2-manifold in 3D, no bulk): '
                 'force = -gamma HNdA_i (Heron cotangent mean curvature) '
                 'with optional velocity damping; no pressure, no viscous '
                 'flux, no dual mesh (compute_vd does not apply), so the '
                 'connectivity must be frozen or a surface-aware custom '
                 'callable', 'experimental',
                 'ddgclib/operators/surface_tension.py:surface_tension_acceleration',
                 'laneX 2026-10-06: the liquid_bridge_equilibrium Case 1 '
                 'catenoid hold and the liquid_bridge_cfd_dem film run through '
                 'dudt_fn(HC, gamma=, damping=) on the liquid_bridge_film_3D / '
                 '_cfd_dem_3D presets (until then both called the volumetric '
                 'stress_force on the surface mesh and crashed on the missing '
                 'v.vd); a catenoid is a minimal surface, so the integrated '
                 'axial force of the interior vertices is the error '
                 '(measurements: laneX log). laneX fix 1: on every interior '
                 'vertex of the Case 1 catenoid grid the force equals the '
                 'discrete area gradient -gamma dA/dx_i to 3.5e-10 / 1.0e-9 '
                 'of the largest vertex force (refinements 2 / 3, central '
                 'differences of the one-ring areas), pinned by '
                 'test_case_runners_smoke.py; the non-vanishing local '
                 'curvature there is the area gradient of the degree-{4,8} '
                 'grid itself, not an operator error', dims=(3,)),
        ),
    ),
    # ------------------------------------------------------------------
    # time integration
    # ------------------------------------------------------------------
    MethodAxis(
        name='integrator', title='Time integrator', group='time',
        default='symplectic_euler',
        control='ddgclib.dynamic_integrators.<name>(HC, bV, dudt_fn, ...)',
        notes='TIME STEP, NOT AN AXIS (laneS 2026-12-06, ' + _LANE
              + 'laneS-viscous-time-step.md): dt is the input of '
              'SolverMethods.integrate and is recorded in methods.json '
              'under extra. The droplet runners take min(0.25 dx_min / c_s, '
              '0.5 sqrt(rho dx_min^3 / gamma), c_visc min dx^2 / nu_k) with '
              'ddgclib.operators.multiphase_stress.explicit_viscous_dt '
              '(edges and the phases the two-point viscous flux sees on '
              'each) and c_visc = 0.5 (src/_params.py); extra carries '
              'dt_viscous, c_visc and viscous_number (max nu dt / dx^2 of '
              'the step taken). An explicit dt of the 2D runner '
              '(main(dt=), diagnose_lane_d_arms.py --dt) is held to the '
              'acoustic and capillary terms only, so the fixed-step runs '
              'made before laneS reproduce; diagnose_lane_d_arms.py run '
              '--c-visc inf runs the step before laneS (the runner-step '
              'runs made before laneS at droplet refinement 4 or finer). '
              'The other cases still write the acoustic and capillary '
              'terms by hand.',
        options=(
            _opt('symplectic_euler', 'u += dt a; x += dt u_new (Lagrangian)',
                 'validated',
                 'ddgclib/dynamic_integrators/_integrators_dynamic.py:symplectic_euler',
                 'every pinned dynamic case. laneS 2026-12-06: explicit in '
                 'the viscous term. The two-point viscous flux of the '
                 'multiphase force is a graph Laplacian L (matrix equal to '
                 'the shipped force to 3e-16); the step is stable for '
                 'dt lambda_max(L) <= 2, which on the set-up meshes of the '
                 '2D droplet is nu dt / dx^2 = 0.823 / 0.860 / 0.808 / 0.764 '
                 'on the deciding edge at 2/2 / 3/3 / 4/4 / 5/5, but 11.25 '
                 'on the stitched outer 5 / droplet 4 mesh, whose isolated '
                 'short edge does not set the spectrum (there the edge form '
                 'is 22.5 times stricter than the operator; the Gershgorin '
                 'bound min_i m_i / sum_j w_ij is 0.48 to 0.56 of the edge '
                 'number on the diagonal meshes and 6.8 on 5/4). Measured '
                 'at 4/4: stable '
                 'at 0.798 over 960 steps, lost at 0.829 by step 192 '
                 '(laneC of December: 0.77 stable, 0.92 lost; 5/5 at 1.39 '
                 'lost within 24 steps on every arm). The droplet runners '
                 'bound the number at 0.5 (see the note above): no pinned '
                 'run changes its step (2D 3/3 0.10, the 2/3 fast mirror '
                 '0.25, 3D 2/2 0.17); the bound is active on every 2D mesh '
                 'with droplet refinement 4 or finer (outer 2 to 5) and on '
                 'none with 2 or 3; 4/4 runs at 5.1772e-05 s instead of '
                 '6.3598e-05 s (l2 0.03322897667722985, was '
                 '0.03325906484992221) and 5/5 at 1.0170e-05 s is stable '
                 'over the full horizon (11238 steps, l2 0.048064407730066185 '
                 '/ two-fluid 0.05708111014660309, KE max 0.194 E0, mass '
                 'drift 2.0e-13; the previous default 0.28547495214777846 / '
                 '0.2969368066528828)'),
            _opt('euler', 'x += dt u_old; u += dt a (forward Euler, Lagrangian)',
                 'opt-in',
                 'ddgclib/dynamic_integrators/_integrators_dynamic.py:euler',
                 'cube_flow demos and the u=0 static floor tests only; laneK: with '
                 'an EOS it GROWS at CFL 0.25 even on fixed connectivity '
                 '(symplectic_euler is stable to dt c_s/dx = 1.5)'),
            _opt('rk45', 'scipy RK45 per macro step; duals/edge cache frozen at '
                 'macro-step start (stale within stages)', 'experimental',
                 'ddgclib/dynamic_integrators/_integrators_dynamic.py:rk45',
                 'audit 2026-09-25 §1.2: no per-stage dual rebuild; skips BCs '
                 'when no interior vertices'),
            _opt('euler_velocity_only', 'Eulerian fixed mesh, u += dt a only. '
                 'Validation/equilibrium checks ONLY (CLAUDE.md)', 'opt-in',
                 'ddgclib/dynamic_integrators/_integrators_dynamic.py:euler_velocity_only',
                 'Poiseuille equilibrium tests'),
            _opt('euler_adaptive', 'Advective-CFL adaptive dt; velocity_only=True '
                 'by default (Eulerian), else forward Euler', 'experimental',
                 'ddgclib/dynamic_integrators/_integrators_dynamic.py:euler_adaptive',
                 'audit §1.3: no sound-speed term in the CFL; not used by any case'),
        ),
    ),
    MethodAxis(
        name='viscous_dt_factor',
        title='Time step from the current viscous stencil', group='time',
        default=None, kind='float', applies_to='single',
        control='SolverMethods.integrate(dt=, t_end=, mu=) passes dt_fn = '
                'partial(operators.time_step.simplex_viscous_dt, c_visc=c) '
                'and t_end to symplectic_euler',
        notes='Added 2026-12-07 (shear flows of cases_dynamic/'
              'shear_verification). The stiffness K of the simplex-gradient '
              'viscous flux (F = -K u) follows the connectivity while the '
              'vertex masses stay those of the set-up cells, so on a mesh '
              'that is rebuilt every step a step fixed from the set-up mesh '
              'drifts out of the explicit stability range.',
        options=(
            _opt(None, 'Fixed step: the dt given to integrate on every step, '
                 'n_steps steps', 'validated',
                 'ddgclib/dynamic_integrators/_integrators_dynamic.py:'
                 'symplectic_euler',
                 'every pinned case', phases='single'),
            _opt('c>0', 'After the retopology of every step take min(dt, '
                 'c min_i m_i / K_ii, t_end - t), K_ii = mu sum_T |T| '
                 '|grad(phi_i)|^2 the stiffness diagonal of the simplex-'
                 'gradient flux on the current simplices; the run ends at '
                 't_end. Stable for c <= 1 with non-negative edge weights '
                 '(Gershgorin), unstable for c > 2. Needs viscous_flux='
                 "'simplex_gradient' and integrator='symplectic_euler'. "
                 "With viscous_flux='two_point_voronoi' (2026-12-07) K_ii = "
                 'mu sum_j |w_ij| with the Voronoi weights, so c <= 1 is '
                 'sufficient for any signs',
                 'opt-in',
                 'ddgclib/operators/time_step.py:simplex_viscous_dt',
                 'test_viscous_time_step.py: the bound equals c min m_i / '
                 'K_ii with K_ii read from the force; a random field decays '
                 'at c = 1 and grows by more than 1e3 in 30 steps at c = 2.5. '
                 'Prototype (manuscripts/single_phase/02_candidate_cases, '
                 'appendix B.2): with the fixed step 0.1 h^2 / nu the moving '
                 'shear wave at H/32 reached max dt K_ii / m_i = 1.49 after '
                 'reconnection (1.2 at set-up) and became noisy; 0.05 h^2 / '
                 'nu (<= 0.75) did not. Presets shear_wave_2D, '
                 'couette_startup_2D and stokes_second_2D use c = 0.5',
                 dims=(2, 3), phases='single'),
        ),
    ),
    # ------------------------------------------------------------------
    # connectivity / retopology
    # ------------------------------------------------------------------
    MethodAxis(
        name='connectivity', title='Connectivity (retopology) policy',
        group='connectivity', default='delaunay',
        control='retopologize_fn / skip_triangulation / remesh_mode / '
                'periodic_axes on the integrator; bound into the multiphase '
                'retopo partial by SolverMethods.retopologize_fn()',
        notes='Formerly spread over five switches and named differently '
              'per case (retopo_policy_2d "delaunay_remap", 3D CLI '
              '"delaunay|dual_only", dam break partial).',
        options=(
            _opt('delaunay', 'Per-step global scipy Delaunay rebuild '
                 '(connect_and_cache_simplices), boundary_from_simplices, '
                 'compute_vd, dual volumes/edge-area cache', 'validated',
                 'ddgclib/dynamic_integrators/_integrators_dynamic.py:_retopologize',
                 '2D droplet default WITH remap (laneE); bare (no remap) is '
                 'measured-worse for multiphase: 2D l2 0.490 / 3D 1.524 (lane5, laneB; '
                 '3D 1.59654 / tail 0.35888 on the default shape '
                 'perturbation=legendre against dual_only 0.10103 / 0.15008, '
                 'laneE 2026-12-04). '
                 'SINGLE-PHASE + EOS without remap: measured unstable in every '
                 'laneK arm (a flip changes a dual volume by 33-100 %, read as '
                 '3e4-5e4 Pa; blows up at CFL 0.01, c_s 10 or 100, n 1 or 7.15, '
                 'redistribution on or off); use remap=conservative (laneR). '
                 'FREE SURFACE (laneP): the rebuild triangulates the convex hull '
                 'of the cloud, so the gap between a moved free surface and the '
                 'hull is filled with near-degenerate simplices. Even WITH '
                 'remap=conservative the 2D hydrostatic column reaches 42 m/s at '
                 '3 t_ac (laneO 2026-10-05, with the correct orientation of the '
                 '2D area vectors: 111.7 m/s at 2.2 t_ac, volume 1.037; the '
                 'legacy rule area_orientation=dual_midpoint gives the 42.10 '
                 'again), the total volume stays pinned to the hull and the '
                 'column carries half the hydrostatic head (integrated L2 4.9e3 '
                 'Pa = rho g H / 2); from the equilibrium masses it exceeds c0 '
                 'at 95 t_ac; 3D 7.1 m/s. Use delaunay_material. In 1D the '
                 'rebuild is the sorted chain and equals a non-reconnecting loop '
                 'to round-off (hydrostatic_1D preset)',
                 dims=(1, 2, 3)),
            _opt('delaunay_material', 'Per-step Delaunay rebuild that keeps the '
                 'fluid domain: the boundary of the previous connectivity is '
                 'material, the simplices Delaunay adds between a free surface '
                 'and the convex hull are removed again (geometric test: winding '
                 'number of the simplex centroid about the old boundary; exposed '
                 'flat wall simplices are dropped). 2D: domain kept to round-off. '
                 '3D: kept up to the slivers of free-surface diagonal flips (no '
                 'facet recovery); the relative volume change is returned and '
                 'warned above domain_tol. Half-cell boundary volumes, no '
                 'edge-area cache (2D shared dual vertices, 3D p_ij ring). Single '
                 'phase; with remap=conservative it runs the single-phase remap '
                 'around the rebuild', 'opt-in',
                 'ddgclib/methods/_retopo.py:retopologize_material_delaunay',
                 'laneP 2026-10-01, with remap=conservative on the hydrostatic '
                 'column (free surface). 2D: 200 t_ac from uniform density max|u| '
                 'envelope 1.24e-4 m/s (dual_only 1.14e-4), from the equilibrium '
                 'masses bounded at a reconnection noise floor of 2.3e-6 m/s '
                 '(dual_only decays to 4.2e-9); mass drift below 3e-14; largest '
                 'offset K (s - 1) of the mass rescale 0.99 Pa; domain volume '
                 'change 0 to round-off in every call. 3D (189 vertices): '
                 '100 t_ac envelope 5.6e-4 to 5.7e-4 m/s in two processes '
                 '(dual_only_bare 2.4e-4), from the equilibrium masses a floor '
                 'of 9.9e-7 (dual_only_bare 5.4e-7); '
                 'domain change at most 1.2e-6 per call (the four corner squares '
                 'at the first rebuild), 1.6e-6 summed over 185 calls, offset 2.4 '
                 'Pa. laneT 2026-10-02: until then the 3D drop run was '
                 'reproducible between processes to 2 digits only after about '
                 '10 t_ac (40 t_ac envelope 1.718e-3 to 1.731e-3 in 4 '
                 'interpreters; the 100 t_ac range above is from before); it is '
                 'bit-identical in every interpreter now (40 t_ac envelope '
                 '1.7288e-3), but still decided by ties: a 1e-15 shift of the '
                 'interior vertices moves the peak at 0.87 t_ac by 1.25e-3 '
                 'relative and the kinetic energy at 8 t_ac by 2.2 % '
                 '(cospherical mesh, free-surface edge areas). '
                 'A 0.004 bowl pushed into the builder surface in one go changes '
                 'the 3D domain by 9.8e-5. Interior integrated pressure error '
                 '(2D) 36 to 42 Pa against 0.23 Pa on the builder mesh: that is '
                 'the offset between cell centroid and vertex on the Delaunay '
                 'cells (attribution run: 31.3 Pa integrated, rho g x rms offset '
                 '31.1 Pa, error against the nodal value 0.20 Pa, builder mesh '
                 '0.18). REVIEW FIX: the first peel was topological (a simplex '
                 'went when it exposed a facet that was not an old boundary '
                 'facet) and removed FLUID in 3D, where the diagonals of planar '
                 'wall squares change between rebuilds: lattice cube total '
                 'volume down to 0.790, 41.7 % lost in one call on the coarsest '
                 'lattice; with the geometric test the volume is 1 to 1e-15 and '
                 'every 1D / 2D number is bit-identical. Re-deriving the '
                 'boundary orientation at each call is a DO-NOT (a thin surface '
                 'simplex inverts during the step: winding numbers 0.5, 3D '
                 'domain flicker 8e-5 per call, peak 0.185 instead of 0.157 m/s). '
                 'WITHOUT the remap it is the laneK instability (128 m/s). '
                 'Needs HC._simplices before the first call; no merge step, no '
                 'inlet / outlet BCs, backend not applied. '
                 'test_material_delaunay.py (18), test_case_hydrostatic.py',
                 dims=(2, 3), phases='single'),
            _opt('dual_only', 'skip_triangulation=True: keep builder connectivity, '
                 'refresh v.boundary tags, duals, dual volumes (and per-phase '
                 'split / redistribution / EOS for multiphase) every step',
                 'validated',
                 'ddgclib/dynamic_integrators/_integrators_dynamic.py:_retopologize '
                 '(skip_triangulation branch)',
                 '3D droplet default (laneB l2 0.24811 on the shape "cos"; '
                 'laneE 2026-12-04 re-pin on the default shape '
                 'perturbation=legendre: l2 0.10102577175913009 / tail '
                 '0.1500827821684199, workstation); 2D opt-in (l2 0.17857, lane5). '
                 'Cannot follow large deformation (dam break NaN-aborts, laneF). '
                 'laneK: single-phase + EOS is stable here without any remap '
                 '(pressure force = exact volume gradient to 1e-10; '
                 'symplectic_euler stable to dt c_s/dx = 1.5). laneS: on a builder '
                 'mesh it now reads simplex_exact volumes and runs with free '
                 '(untagged) surface vertices, which raised IndexError before: '
                 'free-surface box, g = 0, 1e-6 m/s seed decays 1.5e-6 -> 2.0e-9 '
                 'over 8 acoustic times (test_builder_simplex_cache.py). laneP: '
                 'hydrostatic_2D / hydrostatic_2D_periodic presets (200 t_ac: '
                 'max|u| envelope 1.1e-4 / 1.1e-6 m/s from uniform density, '
                 '4.2e-9 / 3.4e-11 from the equilibrium masses). 3D SINGLE '
                 'PHASE + EOS: do not use, the 3D branch zeroes the dual volume '
                 'of every frozen vertex, so wall cells read P0: hydrostatic 3D '
                 'column max|u| 3.9e-2 m/s and integrated L2 1.5e4 Pa (1.5 '
                 'rho g H) at 100 t_ac even from the equilibrium masses; use '
                 'dual_only_bare. laneG 2026-10-06: electrolysis_bubble_3D '
                 'preset (static bubble, g = 0, refinement 1/1, 2000 steps: '
                 'Laplace jump 224.1 Pa against 144 and KE_max 4.2e-9 J, '
                 'where the Delaunay rebuild without remap swings -7675 to '
                 '+1893 Pa with KE_max 7.8e-7; see the preset notes) and '
                 'electrolysis_bubble_2D (refinement 2/3, 1500 steps: 72.83 Pa '
                 'against gamma / R0 = 72, KE_max 3.5e-9 J, where the Delaunay '
                 'rebuild reaches 8065.6 Pa and |u| 2.47 m/s; refinement 1/2: '
                 '75.84, bit-identical to the Delaunay rebuild, which does not '
                 'flip on that mesh in the window)',
                 dims=(2, 3)),
            _opt('dual_only_bare', 'Frozen connectivity, boundary retagged from '
                 'HC.boundary(), compute_vd + cache_dual_volumes (half-cell '
                 'boundary volumes, no edge-area cache) + per-phase split; NO '
                 'mps.refresh, NO redistribution. Multiphase: no EOS update '
                 '(p_phase frozen at its setup value). Single phase: the EOS in '
                 'dudt_fn reads the refreshed dual volumes, so the pressure is '
                 'live', 'validated',
                 'ddgclib/methods/_retopo.py:bare_dual_refresh',
                 'static_droplet_2D pin 1.1847162859108737e-03 (was the '
                 'case-local _dual_only_retopo closure; audit F11: validates '
                 'surface tension against a FROZEN pressure field). laneP: the '
                 'integrator boundary_filter is honoured (default None = whole '
                 'hull frozen, unchanged). Single phase the EOS in dudt_fn is '
                 'live, so this is the fixed-connectivity path with wall half '
                 'cells and p_ij faces in 3D: hydrostatic_3D preset, 100 t_ac '
                 'max|u| envelope 2.4e-4 m/s (uniform density start) / 5.4e-7 '
                 '(equilibrium masses), integrated L2 0.99 Pa = 1.0e-4 rho g H. '
                 'laneQ 2026-10-05: the 3D dual faces follow the axis '
                 'edge_area_source (None = the legacy ring walk; hydrostatic_3D '
                 'reads the exact p_ij_simplex cache since laneQ)',
                 dims=(2, 3)),
            _opt('frozen', 'retopologize_fn=False: NO topology or dual refresh at '
                 'all. Surface meshes / A.5.a static probes only', 'opt-in',
                 'ddgclib/dynamic_integrators/_integrators_dynamic.py:_do_retopologize',
                 'A.5.a frozen-mesh floors 2.3749e-3 (2D) / 6.0153e-05 (3D); '
                 'multiphase p_phase is NEVER updated on this path; laneK: with an '
                 'EOS the pressure is inert (dual volumes never refreshed), so a '
                 'stable frozen run is NOT evidence of EOS stability'),
            _opt('adaptive', 'hyperct.remesh.adaptive_remesh local split/collapse/flip '
                 'preserving the v.phase interface; 2D only', 'opt-in',
                 'hyperct/remesh/_driver.py:adaptive_remesh via '
                 '_retopologize(remesh_mode="adaptive")',
                 'lane4 upstream conservation fix; l2 0.326 at refine 3/3 '
                 '(second-best after dual_only); no pinned case uses it. laneT '
                 '2026-10-02: until then the remeshed complex depended on memory '
                 'addresses (the driver oriented each edge by id(), and a '
                 'collapse keeps the first vertex of the pair): 6 final states '
                 'in 6 interpreters on the 2D droplet after 60 steps (KE '
                 '1.1467e-5 to 1.1483e-5); one since (edges oriented in HC.V '
                 'order, test_determinism.py). Every number quoted for this '
                 'value before laneT is one realisation of that spread',
                 dims=(2,)),
            _opt('periodic', 'retopologize_periodic: wrap, ghost-cell Delaunay, '
                 'min-image duals (2D only in stress.py). Multiphase: '
                 'retopologize_multiphase_periodic adds mps.refresh + '
                 'redistribution + EOS (no remap, no cadence)', 'experimental',
                 'ddgclib/geometry/periodic.py:retopologize_periodic; '
                 'ddgclib/methods/_retopo.py:retopologize_multiphase_periodic',
                 'laneG 2026-10-06: the periodic rebuild keeps one image per '
                 'simplex (centroid in the fundamental domain, ties of '
                 'cocircular seam squares broken by a deterministic offset '
                 'shared by a vertex and its ghosts) and measures the seam '
                 'simplices with minimum-image coordinates '
                 '(simplex_dual_volumes(periods=)): unit square refinement 3 '
                 'after one rebuild 256 simplices (261 before), total dual '
                 'volume 1.0 to round-off (2.488 at laneP, 1.0195 with the '
                 'centroid filter alone), every facet 1 or 2 owners, 0 '
                 'interior vertices tagged boundary (6 before); refinement 4 '
                 'and the periodic box (refinement 2) likewise exact; the 2D '
                 'shearing-plate mesh 0.0006 = the box (1.94 x before, 8 '
                 'facets with 3 owners). frozen_set, edge_area_source, remap '
                 'and projection_every are applied on this path since laneG '
                 '(retopologize_multiphase_periodic runs '
                 'multiphase_rebuild_with_ledger, the closure of '
                 '_retopologize_multiphase); skip_triangulation / remesh / '
                 'backend are still ignored. LIMIT: the 3D dual faces of seam '
                 'edges are built from unwrapped coordinates (the '
                 'minimum-image rebuild of dual_area_vector is 2D only), so '
                 'the 3D shearing case is a setup + smoke pin. With the '
                 'shearing-plate presets on remap=conservative the 2D short '
                 'window (refinement 3/3, 1649 steps to t = 0.05 s) completes '
                 'with its 32 interface vertices, jump 6.018 Pa (gamma / R = '
                 '6), droplet volume ratio 0.983992 against 0.984008 at setup; '
                 'remap=None goes unstable at t = 0.042 s in the row next to '
                 'the plates (|u| 2.4 U_wall at t = 0.05 s) '
                 '(test_case_shearing_plate.py). '
                 'laneT: the 3D rebuild is the same in every interpreter since '
                 '2026-10-02 (5 steps of the shearing-plate 3D short setup: 2 '
                 'final states in 6 interpreters before, KE 6.258e-6 or '
                 '6.276e-6); '
                 'before laneG shearing_plate_droplet 2D was unstable (interface '
                 'lost by t=0.044 s) and 3D crashed in setup; domain_bounds is a build-time '
                 'argument (geometry), periodic_axes the method field. laneP, '
                 'single phase + EOS: not usable. After ONE retopologize_periodic '
                 'of periodic_rectangle (unit square, refinement 3) the total '
                 'dual volume is 2.488 (exact 1.0; seam simplices are measured '
                 'with raw coordinates), the cache holds 287 simplices instead '
                 'of 256, 45 of 136 vertices fail dual-face closure (29 of them '
                 'interior) and 6 interior vertices are tagged boundary; the '
                 'hydrostatic column exceeds c0 at 0.66 t_ac (diagnose_column.py '
                 'periodic). The Hydrostatic_2D_periodic runner therefore uses '
                 'free-slip walls on dual_only',
                 dims=(2, 3)),
            _opt('custom', 'User-supplied retopologize_fn callable (e.g. '
                 'static_droplet_2D bare dual-only, Hagen_Poiseuile_3D cylinder)',
                 'experimental',
                 'ddgclib/dynamic_integrators/_integrators_dynamic.py:_do_retopologize '
                 '(callable branch)',
                 'recorded by label only; kwargs forwarded by declared name'),
        ),
    ),
    MethodAxis(
        name='remap', title='Conservative retopology remap', group='connectivity',
        default=None,
        control='retopo_remap= in _retopologize_multiphase and '
                'retopologize_multiphase_periodic (multiphase partials; both '
                'run multiphase_rebuild_with_ledger since laneG) or in '
                '_retopologize (single-phase partial built by '
                'SolverMethods.retopologize_fn)',
        notes='Same axis, two implementations. Multiphase: projection of the '
              'PRE-call field (cadence on projection_every). Single-phase: '
              'fresh snapshot, so the step\'s compression survives and there '
              'is no cadence to choose.',
        options=(
            _opt(None, 'No remap: reconnection changes dual volumes, EOS reads '
                 'them as compression', 'validated',
                 'ddgclib/dynamic_integrators/_integrators_dynamic.py:_retopologize_multiphase',
                 'required value under dual_only (remap is a silent no-op there). '
                 'laneX 2026-10-07: on the cube2droplet square droplet (Delaunay '
                 '+ per-phase redistribution, refinement 4) this value erodes '
                 'the droplet to no bulk vertex by t = 0.4 s of the 1 s run '
                 '(the phase-1 bulk count 41 -> 25 -> 21 -> 13 over the first '
                 '20 steps, pressure 25 to 249 Pa against 0.89), so the '
                 'cube_to_droplet presets carry conservative; reachable as '
                 'the runner arm bare = preset.replace(remap=None)'),
            _opt('conservative', 'Pressure field invariant across the rebuild. '
                 'MULTIPHASE: stage-1 dual refresh on OLD connectivity, rebuild, '
                 'per-phase redistribution, vol_corr gauge, '
                 'restore_pressure_multiphase, anchor_phase_pressure_levels. '
                 'SINGLE-PHASE: fresh snapshot eos(m / V_old-connectivity) at the '
                 'current positions, rebuild, re-target EVERY vertex with a dual '
                 'volume (frozen walls included), one exact mass rescale',
                 'validated',
                 'ddgclib/operators/mass_redistribution.py:restore_pressure_multiphase, '
                 'anchor_phase_pressure_levels (multi); snapshot_pressure_fresh, '
                 'redistribute_mass_single_phase(include_frozen=True) via '
                 '_retopologize(retopo_remap=) (single)',
                 '2D droplet default (laneD/E, l2 0.17479); dam break survives '
                 'reconnection (laneF); 3D multiphase measured-worse (laneE l2 1.873 '
                 'vs 0.248, DO-NOT; confirmed cache-free by laneI). SINGLE-PHASE '
                 '(laneK prototype, laneR library): box + EOS stable where bare '
                 'Delaunay blows up at any CFL / c_s / n; final KE within 0.2 % of '
                 'dual_only; pinned by test_single_phase_remap.py. Interior-only '
                 'or stale-v.p variants are measured DO-NOTs (laneK P2, P3). '
                 'laneP: the uniform offset K (s - 1) of the mass rescale '
                 '(laneR known limit) is NOT what breaks a free-surface column: '
                 'without the rescale the convex-hull arm is worse (59.4 against '
                 '42.1 m/s, mass drift +1.5 %, total volume 1.03; '
                 'diagnose_column.py remap; both measured before laneO, with '
                 'the correct 2D area orientation the convex arm with the '
                 'rescale reaches 111.7 m/s), and once the hull fill is removed '
                 '(connectivity=delaunay_material) the offset stays below 1 Pa '
                 '(convex arm: up to 2.7e3 Pa per rebuild) and the run with and '
                 'without the rescale agree to 3 digits. No gauge was added. '
                 'laneG 2026-10-06, PERIODIC path: the shearing-plate presets '
                 'carry it (2D short window completes with the 32 interface '
                 'vertices, jump 6.018 Pa against 6, volume ratio 0.983992 '
                 'against 0.984008 at setup; remap=None blows up at t = 0.042 '
                 's, |u| 2.4 U_wall, jump 12.4 Pa); a mass SOURCE must scale '
                 'the anchor reference (add_phase_mass does: without it the '
                 'anchored level is a function of the volume only and the 3D '
                 'electrolysis bubble did not grow while its EOS pressure '
                 'climbed to 4807 Pa); the first remap call fixes the '
                 'reference, so a setup must not run the remap before its '
                 'pressure preload (the shearing setup applies its one-time '
                 'periodic pass with remap=None). 3D electrolysis static '
                 'bubble (g = 0, refinement 1/1, 2000 steps): jump 241.9 Pa '
                 'against 144 (dual_only 224.1, no remap -4872 with the jump '
                 'swinging +-5000 Pa at every flip), KE_max 4.6e-9 J against '
                 '7.8e-7; see the electrolysis presets. laneX 2026-10-07, '
                 'cube2droplet (square droplet, Delaunay + per-phase '
                 'redistribution, refinement 4, 5000 steps of 2e-4 s): the '
                 'cube_to_droplet_2D preset carries it, integrated bulk jump '
                 '+0.9481 Pa against gamma / R_eq = 0.8862 (+6.99 %), '
                 'circularity 0.9079; remap=None (the historic setup, runner '
                 'arm bare) erodes the droplet to no bulk vertex by t = 0.4 s '
                 '(circularity 0); dual_only -2.2761 Pa (-357 %). 3D (cube, '
                 'refinement 2, 2000 steps of 5e-5 s): see the laneX log. '
                 'laneD 2026-12, 3D droplet re-tried after lanes O, Q and B '
                 '(full outer mesh): delaunay + remap l2 1.8733135900241624 '
                 '/ tail 0.25332 (July 1.87348 / 0.25327 on the lossy mesh); '
                 'with edge_area_source=p_ij_simplex 1.739068711463642 / '
                 '0.26980; with projection_every 2 / 5: 1.21276 / 0.82873 '
                 'and 1.21219 / 0.95710 (with p_ij_simplex and 2: 1.32416 / '
                 '0.81190); every arm inflates one-signed (quarter means '
                 '+0.26 to +2.5) and stays measured worse than dual_only '
                 '0.24811 / 0.08417: the rejection did not depend on the '
                 'lossy mesh or on the fan cache. laneE 2026-12-04 (3D '
                 'droplet on its default shape since that date, '
                 'perturbation=legendre, dual_only pin 0.10103 / 0.15008, '
                 'workstation): delaunay + remap l2 2.04919391868207 / '
                 'tail 0.258924744269898, with p_ij_simplex '
                 '1.9348838701381266 / 0.31344, with projection_every 2 / '
                 '5 1.3141178471726498 / 0.79815 and 1.316960049496691 / '
                 '0.90868 (quarter means +0.26 to +2.8): the rejection '
                 'does not depend on the initial shape either',
                 dims=(2, 3)),
            _opt('volume', 'SINGLE-PHASE, masses kept: the volume the EOS '
                 'reads is carried through the rebuild. Each vertex keeps an '
                 'offset delta_i = V_eos_i - V_i, updated at a rebuild by '
                 'V_i^old(x) - V_i^new(x) (same positions), so density, '
                 'pressure and stored energy do not jump; between rebuilds '
                 'V_eos changes with the dual volume. Excludes '
                 'redistribute_mass', 'experimental',
                 'ddgclib/operators/mass_redistribution.py:'
                 'carry_dual_volume_offsets via _retopologize(retopo_remap='
                 '"volume") (Delaunay and periodic paths)',
                 '2026-12-08, cases_dynamic/reconnection_conservation '
                 '(README); test_reconnection_remap.py',
                 dims=(2, 3), phases='single'),
        ),
    ),
    MethodAxis(
        name='remap_unchanged',
        title='Conservative remap on a rebuild that reconnects nothing',
        group='connectivity', default='keep',
        control='remap_unchanged= in _retopologize and '
                'retopologize_material_delaunay (the single-phase remap); '
                'bound into the retopology partial by '
                'SolverMethods.retopologize_fn() when not the default',
        notes='lane V-review 2026-12 (' + _LANE + 'laneV-impenetrability-and-vote.md, '
              'section 12.4). Read only with phases="single" and '
              'remap="conservative" (SolverMethods refuses a non-default value '
              'elsewhere). The multiphase remap is a different closure and is '
              'not touched.',
        options=(
            _opt('keep', 'The edge set is compared across the rebuild '
                 '(mass_redistribution.connectivity_edges); when it is '
                 'unchanged no dual volume changed and every mass is left '
                 'untouched: the remap is the exact identity there',
                 'validated',
                 'ddgclib/dynamic_integrators/_integrators_dynamic.py:_retopologize, '
                 'ddgclib/methods/_retopo.py:retopologize_material_delaunay',
                 'lane V-review 2026-12, DEFAULT. Box decay of '
                 'test_single_phase_remap.py (200 steps, 3 reconnecting '
                 'rebuilds): the state at t = dt equals the dual_only arm to '
                 'the bit (KE 0.43990437705748414 in both; 0.4399043770574842 '
                 'before), which repairs test_remap_matches_fixed_connectivity '
                 'at the cause; KE end 0.008987112540608529 against '
                 '0.00898711254060852. Material Delaunay 2D column '
                 '(test_material_delaunay.py, 136 steps, 10 reconnecting): '
                 'umax 0.20282519399577323 against 0.2028251939957982. '
                 'hydrostatic_2D remap arm, 40 acoustic times (905 steps, 28 '
                 'reconnecting): KE end 2.721558596040624e-06 against '
                 '2.7215585961848294e-06, integrated pressure l2 against the '
                 'hydrostatic solution 177.887867193 Pa against 177.887867195 '
                 '(rho g H 9810), mass drift 8.0e-16 against 4.5e-15. '
                 'hydrostatic_3D remap arm: all 37 rebuilds reconnect, '
                 'bit-identical. Every pin holds inside its unchanged '
                 'tolerance, none re-pinned. Premise (same edge set = same '
                 'dual volumes) measured in 2D only: the reconstruction moves '
                 'a mass by at most 1.55e-15 relative over 1200 unchanged-edge '
                 'rebuilds; UNVERIFIED in 3D, where an edge set does not '
                 'strictly determine the tetrahedra and no run has an '
                 'unchanged-edge rebuild. Cost: two O(E) edge sets per '
                 'rebuild, less than the skipped reconstruction (box 0.83 s '
                 'against 0.88 to 0.95 s, hydrostatic 2D 4.33 against 4.54 s) '
                 '(TestRemapOnAnUnchangedEdgeSet, 4)', phases='single'),
            _opt('reconstruct', 'Before lane V-review: the masses are re-targeted '
                 'to scale * rho(p_snapshot) * Vol on every rebuild, which '
                 'returns them one ulp off when nothing reconnected',
                 'broken',
                 'ddgclib/operators/mass_redistribution.py:redistribute_mass_single_phase',
                 'every single-phase remap run before lane V-review 2026-12; '
                 'reachable by .replace(remap_unchanged="reconstruct"). 29 of '
                 'the 41 masses of the box come back one ulp high from a '
                 'rebuild that reconnected nothing (total 1000.0000000000006 '
                 'against 1000.0000000000005), so the remap arm differed from '
                 'the fixed-connectivity arm at t = dt (the failing '
                 'test_remap_matches_fixed_connectivity of '
                 'docs_temp/HANDOFF_2026-10-10.md section 2). Kept to '
                 'reproduce earlier numbers only', phases='single'),
        ),
    ),
    MethodAxis(
        name='delaunay_ties',
        title='Ties of the material Delaunay rebuild (cospherical points)',
        group='connectivity', default=None, applies_to='single',
        control='delaunay_ties= in retopologize_material_delaunay; bound '
                'into the retopology partial by '
                'SolverMethods.retopologize_fn() when not None; the value '
                'that ran is left on HC._delaunay_ties and reported by '
                'effective_methods',
        notes='lane H 2026-12-04 (' + _LANE + 'laneH-delaunay-ties.md), 2D '
              'default by lane K 2026-12-05 (' + _LANE
              + 'laneK-delaunay-ties-2d.md). Read '
              'only with connectivity="delaunay_material" (SolverMethods '
              'refuses a non-None value elsewhere). A Delaunay triangulation '
              'is not unique where dim + 2 or more points are cospherical; '
              'the plain rebuild of _retopologize (connectivity="delaunay") '
              'has no tie rule and still takes whatever qhull returns. '
              'Measured there by lane K '
              '(cases_dynamic/diagnose_delaunay_ties.py plain / '
              'droplet_pin): the 2D droplet default (refinement 3/3, 317 '
              'vertices) has 100 tied facets on its builder mesh (98, 96, '
              '92, 84, 80 after steps 3 to 7, 24 after step 100) and 8 '
              'seeds of a 1e-15 shift decide up to 32 to 42 edges '
              'differently in 29 to 37 of the first 100 steps (first at '
              'step 3); the pinned score moves by 5.6e-05 relative under '
              'the shift (l2 0.038839182 to 0.038841363, pin tolerance '
              '1e-07) and by 4.6e-12 between the OpenBLAS kernels SkylakeX '
              'and Haswell unshifted. The 2D dam break (145 vertices) has '
              'no tied facet on its builder mesh or in its first 100 steps '
              'and no edge differs under the shift. The rule was not moved '
              'into the shared rebuild. Tie tolerance: 1e-10 of the squared '
              'circumradius of the simplex (not an axis): relative, so for '
              'a sliver with a very large circumradius it is a loose '
              'absolute distance, a neighbour that is not cospherical can '
              'be grouped into the cell and the previous simplices kept '
              '(hysteresis; lane H reviewer: no Delaunay violation beyond '
              '-2.4e-15 seen); a genuine flip is delayed by at most the '
              'step in which the configuration passes within 1e-10 of '
              'cospherical.',
        options=(
            _opt(None, '"previous" in both dimensions', 'validated',
                 'ddgclib/methods/_retopo.py:retopologize_material_delaunay',
                 'DEFAULT. 3D since lane H 2026-12-04, 2D since lane K '
                 '2026-12-05 (owner decision; until then None was "qhull" '
                 'in 2D). The 2D flip moved three pins: '
                 'test_case_hydrostatic.py PIN_2D_REMAP_KE_40 '
                 '2.721558596123262e-06 -> 1.407159497893853e-06, '
                 'test_material_delaunay.py PIN_UMAX 0.20282519399577198 -> '
                 '0.2029544789831138 and PIN_VOLUME 0.995147730045464 -> '
                 '0.9951490775167587; .replace(delaunay_ties="qhull") gives '
                 'the values HEAD gave before the lane on the workstation '
                 'to the bit (2.721558596040624e-06, 0.20282519399577323, '
                 '0.9951477300454616)'),
            _opt('previous', 'The new simplices are grouped into Delaunay '
                 'cells (neighbours whose far vertex is on the circumsphere '
                 'to 1e-10 of the squared radius); a cell that the previous '
                 'simplices also triangulate (same volume, same facets '
                 'towards the rest of the mesh) keeps the previous '
                 'simplices. Every triangulation of a cospherical cell is '
                 'Delaunay, so the result still is; the tie is decided by '
                 'history, not by round-off', 'validated',
                 'ddgclib/methods/_retopo.py:keep_tied_simplices',
                 'lane H 2026-12-04, the 3D default. hydrostatic_3D remap '
                 'arm (refinement 2, uniform-density start, 189 vertices; '
                 'cases_dynamic/Hydrostatic_column/diagnose_column.py ties). '
                 'Pinned run, 2 t_ac (37 steps): max|u| peak '
                 '0.1525294242861752, KE end 0.5299813807996917 on the '
                 'OpenBLAS kernels SkylakeX (default here), '
                 'OPENBLAS_NUM_THREADS=1 and PYTHONHASHSEED=12345; Haswell / '
                 'Zen / Nehalem 0.15252942428619026, Sandybridge '
                 '0.1525294242861972 (spread 2.2e-14); 8 seeds of a 1e-15 '
                 'shift of the interior vertices 0.1525294242861631 to '
                 '0.1525294242861908 (KE end spread 1.7e-13). 320 edges '
                 'change in the first 5 rebuilds (the builder lattice '
                 'resolving), none after; the remap moves no mass after '
                 'step 5. Against the analytical compressible hydrostatic '
                 'profile (integrated, rho g H = 9810 Pa) at 40 t_ac: l2 '
                 '173.657 Pa, max |p V - int P dV| 4.446, KE end 1.7413e-05, '
                 'max|u| end 1.434e-03, mass drift 2.4e-15, the same to 10 '
                 'digits from 8 seeds; "qhull" from the same 8 seeds and '
                 'unshifted: l2 176.78 to 178.45, max_int 4.294 to 4.334, '
                 'KE end 1.788e-05 to 1.875e-05, max|u| end 1.467e-03 to '
                 '1.484e-03 (fixed-connectivity preset: 174.95 / 3.716 / '
                 '6.388e-06 / 2.939e-04). At 10 t_ac l2 308.86 against '
                 '311.05 (one run each), KE end 1.4787e-04 against '
                 '1.3647e-04. So: reproducible, and no worse against the '
                 'analytical profile (better in l2, KE and max|u|, 3 % worse '
                 'in the largest cell error). Pins '
                 'PIN_3D_REMAP_UMAX_PEAK / PIN_3D_REMAP_KE_END re-pinned to '
                 'these values. 2D (explicit only, not the default; '
                 'hydrostatic_2D remap arm, refinement 3, 40 t_ac, one run): '
                 'KE end 1.1404e-05 against 1.2319e-05 with qhull (preset '
                 '1.0039e-05), l2 62.59 against 63.10 Pa (preset 51.26), 292 '
                 'against 678 changed edges; on the pinned 2D run '
                 '(refinement 2, 40 t_ac) KE end 1.407159497893853e-06 '
                 'against 2.721558596040624e-06 (preset '
                 '9.87276507002688e-07), l2 174.37 against 177.89 Pa '
                 '(preset 139.34). Not adopted in 2D by lane H; the 2D '
                 'default since lane K 2026-12-05, measured there '
                 '(diagnose_column.py ties --only hydrostatic_2D; '
                 'cases_dynamic/diagnose_delaunay_ties.py). 2D builder '
                 'lattice: the two triangles on either side of every square '
                 'edge are cocircular (two corners, two cell centres); the '
                 'first rebuild of the untouched refinement 2 column keeps '
                 'all 64 triangles (qhull swaps 24 diagonals) and four '
                 '1e-15 shifts change none (qhull 26, 32, 20, 28). Pinned '
                 '2D remap run (refinement 2, 40 t_ac, 905 steps): KE end '
                 '1.407159497893853e-06 on SkylakeX, 1.4071594978928225e-06 '
                 'on Haswell and Sandybridge (1.0e-18 apart), '
                 '1.4071594978868056e-06 to 1.407159497898617e-06 over 8 '
                 'seeds of a 1e-15 shift (spread 1.2e-17), l2 174.3713 Pa '
                 'to 1.3e-10, max |p V - int P dV| 11.6927, 72 changed '
                 'edges in 11 rebuilds (last at step 683). "qhull" on the '
                 'same run takes one of two branches under the shift: KE '
                 'end 2.7216e-06 (unshifted on all three kernels, 3 of 8 '
                 'seeds) or 1.5840e-06 (5 of 8), l2 177.8879 or 173.4358 '
                 'Pa, max_int 11.6810 or 11.6668, 154 or 228 changed edges. '
                 'So against the analytical profile "previous" is 2.0 % '
                 'better in l2 than the branch the old pin sat on and 0.54 '
                 '% WORSE than the other, lower in KE than both (preset '
                 '9.87e-07), and 0.10 % / 0.22 % worse in the largest cell '
                 'error. Refinement 3: l2 62.5881 against 63.0965 (preset '
                 '51.2564), max_int 1.3113 against 1.3348. 2D material '
                 'column of test_material_delaunay.py (6 t_ac, mid-ringing): '
                 'volume off the compressed column 0.995 by 1.491e-04 '
                 'against 1.477e-04 (fixed connectivity 1.210e-04), bottom '
                 'pressure 0.969627 against 0.970019 rho g H (0.991856): '
                 'both 1 % WORSE. Static capillary rise remap arm against '
                 'Young-Laplace: 2D (refinement 2, young_laplace start, 300 '
                 't_ac) h_error_rel 0.05121673 against 0.05121703, p_l2 '
                 '3.18355 against 3.19593 Pa, p_max_int 3.702232e-06 '
                 'against 3.702216e-06, KE end 6.489e-14 against 6.475e-14 '
                 '(preset 0.00291 / 2.99369 / 4.4348e-06); 3D (refinement '
                 '1, 20 t_ac; lane H reviewer, re-measured by lane K to the '
                 'digits given) h_error_rel 0.0653363 against 0.0652574 to '
                 '0.0652665 over three kernels of qhull, p_max_int '
                 '1.5014e-08 against 1.4282e-08 to 1.4932e-08, KE end '
                 '1.1197e-11 against 1.0721e-11 to 1.1097e-11, max|u| end '
                 '9.629e-04 against 9.341e-04 to 9.481e-04, p_l2 2.6376 '
                 'inside 2.6303 to 2.6844: marginally WORSE than the qhull '
                 'band, reproducible to 1e-12 across kernels. 3D '
                 'hydrostatic remap arm, the unpinned numbers of the lane P '
                 '/ T / Q logs re-measured (refinement 2; "previous" / one '
                 'qhull realisation): 100 t_ac max|u| over the last 4 t_ac '
                 '6.532e-04 / 5.550e-04, l2 149.18 / 152.49 Pa; 40 t_ac '
                 'max|u| over the last tenth 1.4882e-03 / 1.5434e-03 (lane '
                 'T: 1.7288e-03 before lane Q); equilibrium start 40 t_ac '
                 '5.006e-07 / 6.313e-07, l2 0.796 / 0.782 Pa; refinement 1, '
                 '40 t_ac l2 2247.0 / 2174.0 Pa, peak 0.09694997056886807 / '
                 '0.09716646018013729. 2D refinement 3 (the unpinned '
                 'numbers of the METHODS.md row; "previous" / one qhull '
                 'realisation): 200 t_ac max|u| over the last 4 t_ac '
                 '1.2386e-04 / 1.2441e-04, l2 56.596 / 56.614 Pa; 100 t_ac '
                 '3.604e-04 / 3.626e-04, l2 57.521 / 57.195 Pa. NOT covered '
                 'by the rule: a 2D lattice at rest (equilibrium start, '
                 'refinement 3, 100 t_ac). The vertices oscillate through '
                 'the cocircular positions at 1e-06 m/s, so the diagonals '
                 'flip by the strict criterion: 116136 changed edges in '
                 '4468 of 4525 rebuilds (qhull 100074 to 112420), l2 '
                 '41.9353 Pa in 8 of 9 runs (unshifted and 7 seeds of a '
                 '1e-15 shift, 8 digits) and 43.1925 in one; qhull 39.358 '
                 '(unshifted) to 46.078 over the same 9. Limits: a cell is '
                 'kept only when '
                 'the previous simplices fill it and close on the same '
                 'facets, so a tied cell whose vertex set changed is '
                 'decided by qhull again; qhull still decides the order of '
                 'the simplices, hence the 1e-14 above and not bit identity '
                 'across kernels '
                 '(TestRetopologizeMaterialDelaunay::'
                 'test_3d_ties_keep_the_previous_simplices, '
                 'test_2d_ties_keep_the_previous_simplices, '
                 'TestColumn3D::test_remap_arm_holds_the_3d_column, '
                 'TestColumnSettlesOver40AcousticTimes::'
                 'test_remap_arm_settles_like_the_fixed_connectivity)',
                 dims=(2, 3), phases='single'),
            _opt('qhull', 'Before lanes H and K: every rebuild takes the '
                 'triangulation qhull returns, which decides a tied cell by '
                 'round-off', 'broken',
                 'hyperct/ddg/_retriangulation.py:connect_and_cache_simplices',
                 'every material Delaunay run before lane H 2026-12-04 '
                 '(3D) and before lane K 2026-12-05 (2D); broken on a '
                 'structured mesh, reachable by '
                 '.replace(delaunay_ties="qhull"). 2D: the pinned remap run '
                 'of the hydrostatic column takes one of two branches under '
                 'a 1e-15 shift (KE at 40 t_ac 2.7216e-06 or 1.5840e-06, l2 '
                 '177.89 or 173.44 Pa), see "previous". 3D: the 4 '
                 'corners of every frozen wall square of the 3D column and '
                 'the cube centre behind it are cospherical at every step, '
                 'so both diagonals are Delaunay and round-off picks one: '
                 'all 37 rebuilds of the pinned run reconnect (3006 changed '
                 'edges; 54756 over 739 rebuilds at 40 t_ac) and the remap '
                 'moves 2.2 % of the total mass between vertices per step. '
                 'max|u| peak 0.15269571220608844 on the default kernel '
                 'here (the value of the cloud machine too), '
                 '0.15275751113121536 on Haswell / Zen / Nehalem, '
                 '0.15277807434119478 on Sandybridge, 0.15260174907471286 '
                 'to 0.1530447139893388 over 8 seeds of a 1e-15 shift, '
                 '0.15305813130485327 on the machine that pinned it '
                 '(lane Q): the old pin could not be reproduced by any '
                 'tree on another machine. Kept to reproduce earlier '
                 'numbers only', dims=(2, 3), phases='single'),
        ),
    ),
    MethodAxis(
        name='projection_every', title='Pressure-projection cadence',
        group='connectivity', default=1, kind='int', applies_to='multi',
        control='projection_every= in _retopologize_multiphase and '
                'retopologize_multiphase_periodic (partials, laneG); '
                'counter on mps._projection_call_idx',
        options=(
            _opt(1, 'Every call: per-phase masses re-targeted to the PRE-call '
                 'pressure snapshot', 'validated',
                 'ddgclib/dynamic_integrators/_integrators_dynamic.py:_retopologize_multiphase',
                 'all pins; attributed cause of the 2D over-decay (laneH) and '
                 'half the 3D bump (laneG). laneT 2026-12-04: no longer the '
                 '2D droplet default (preset oscillating_droplet_2D_projection1 '
                 'keeps it, pinned). Its l2 on the 2D droplet GROWS under '
                 'refinement: 0.05462 / 0.17439 / 0.26601 at 2/2, 3/3, 4/4 '
                 '(l2_two_fluid 0.03881 / 0.18420 / 0.27734; last-quarter '
                 'mean error -0.030 / -0.284 / -0.406 of eps R0), and its '
                 'late-KE ratio is 0.60 of the two-fluid reference\'s '
                 '(tail_deviation_two_fluid -0.404). Still the default of '
                 'every other multiphase preset and of 3D. laneC '
                 '2026-12-06: at one time step on 2/2 to 5/5 l2 0.05474 / '
                 '0.17361 / 0.26554 / 0.28543308505888254, last-quarter '
                 'mean error -0.0267 / -0.2826 / -0.4055 / -0.4330 '
                 '(levelling off near -0.44); the gap to N=2 (-0.244 / '
                 '-0.312 / -0.344 / -0.348) does not vanish under '
                 'refinement and does not depend on the time step (3/3: '
                 'l2 0.17439 / 0.17370 / 0.17361 at dt 6.2e-05 / 2.8e-05 '
                 '/ 1.4e-05). laneR 2026-12-06 (3D droplet, the default '
                 'there; scored against the 3D two-fluid reference, '
                 'docs_temp/debug_session/laneR-3d-two-fluid-reference.md): '
                 'l2 0.10102577175913009, l2_two_fluid '
                 '0.09160674675632004, KE max 1.1608 of the free energy of '
                 'the perturbation (the unperturbed droplet alone: 1.0825; '
                 'it settles at R_max +0.42 eps R0), KE monotone after the '
                 'reference peak on 1x, 2x and 4x. With the eps = 0 run '
                 'subtracted a one-signed over-decay against the two-fluid '
                 'reference, last-quarter mean -0.505 at 2/2 and -0.529 at '
                 '3/3 (l2 0.396 / 0.413): the 3D counterpart of the 2D '
                 'over-decay. Refinement 1/1, 2/2, 3/3: l2 3.210 / 0.101 / '
                 '0.438 (not converging; 2/2 is a sign change). laneP '
                 '2026-12-07 (' + _LANE + 'laneP-projection-over-decay.md): '
                 'THE MECHANISM. A projected call re-targets the masses to '
                 'the pre-call pressures, so of the elastic response of its '
                 'cells to the step, K dV / V, the call retains the '
                 'fraction 0.0000 (regression slope over the bulk cells, '
                 'phase mean removed; 2D 3/3 and 3D 2/2): with N=1 the '
                 'phases have no bulk modulus except for their mean '
                 'pressure, at any K and any time step (2D with the force '
                 'balance: l2 0.27584 / 0.27572 at dt 6.2e-05 / 4.4e-05, '
                 '0.27590 with both bulk moduli x 16). No sub-step of the '
                 'projection removes the energy (the redistribution changes '
                 'KE by +0.0006 E0 over the 2D run, -0.0007 E0 in 3D). The '
                 'velocity field is not solenoidal (rms rate of cell volume '
                 'change 0.21 / 0.29 1/s in the outer / droplet phase '
                 'against 0.012 / 0.017 with the projection at the first '
                 'call only; max|u| / R0 is 0.34 1/s) and the viscous flux '
                 'dissipates it: viscous work -0.944 E0 against -0.515 E0 '
                 'in 2D, -1.234 against -1.126 in 3D. The other presets '
                 'that ship N=1, one run each against the Laplace jump '
                 '(N=1 / N=2): cube_to_droplet_2D +6.99 % / +8.67 % (first '
                 'call only +16.94 %), cube_to_droplet_3D +9.86 % / +68.3 % '
                 '(+139.5 %), shearing plate 2D short window 6.0181 / '
                 '6.0628 Pa for 6 (quiescent 6.0182 / 6.0716), electrolysis '
                 'static bubble 3D 2/2 165.41 / 162.10 Pa for 144, 2D 2/3 '
                 '72.83 / 72.62 Pa for 72: N=1 holds the pressure level '
                 'that the unprojected calls let drift, and is not '
                 'replaced in any of them'),
            _opt('N>1', 'Project every N-th call; off-cadence remap snapshots '
                 'are strain-advanced (evolve_snapshot_local_strain)', 'validated',
                 'ddgclib/operators/mass_redistribution.py:evolve_snapshot_local_strain',
                 'laneH: delaunay+remap N=2 gives l2 0.03796 (-78%) and matches '
                 'the two-fluid reference to ~2%; tail gate uncalibrated; '
                 '3D untested; forbidden under bare delaunay (ValueError). '
                 'laneD 2026-12 (full outer mesh, workstation): 2D delaunay '
                 '+ remap N=2 l2 0.03884136316899254 / tail 1.39367 / '
                 'l2_two_fluid 0.02306, N=5 0.04221 / 1.37662 / 0.02658; 2D '
                 'dual_only N=2 (preset '
                 'oscillating_droplet_2D_dual_only_projection2) l2 '
                 '0.028752043369977175 / tail 1.35594 / l2_two_fluid '
                 '0.01226, N=5 0.03048 / 1.37263 / 0.01402: the best '
                 'agreement with the two-fluid reference measured so far. '
                 'The KE shape of that reference has tail 1.6783 on this '
                 'horizon (peak at 0.1234 s, t_end 0.1143 s) and the N>1 '
                 'arms correlate with it at 0.985 to 0.990 (N=1: 0.597, tail '
                 '0.99989), so the tail gate rejects the faithful run: NOT '
                 'adopted (flip rule), gate recalibration is the open '
                 'decision. 3D (no longer untested): dual_only N=2 l2 '
                 '0.28898 / tail 0.21087, N=5 0.42309 / 0.42216 (late '
                 'inflation, quarter means +0.24 / +0.26 and +0.46 / +0.49 '
                 'in the second half); on the volume-preserving IC '
                 '(perturbation=legendre) N=2 0.10171 / 0.45274 against N=1 '
                 '0.10103 / 0.15008: no gain in 3D. laneE 2026-12-04 '
                 '(legendre is the 3D default shape and the pin since): '
                 'N=2 confirmed to the bit (0.10170586990097823 / '
                 '0.4527436474565017); N=5 l2 0.0830251291623092 / tail '
                 '0.5049036360556823 (linf 0.120 against 0.185, quarter '
                 'means +0.064, +0.105, +0.022, -0.092): the best 3D l2 '
                 'measured, but the KE tail ratio is 3.4 times the pin\'s, '
                 'so it fails the flip rule and is NOT adopted (no 3D '
                 'two-fluid reference exists to judge that tail against). '
                 'laneT 2026-12-04: N=2 ADOPTED as the 2D droplet default '
                 '(preset oscillating_droplet_2D; 2D only, the 3D preset '
                 'stays at 1) under the tail gate recalibrated on the '
                 'two-fluid KE shape (src/_metrics.py:tail_gate_two_fluid; '
                 'debugging_plan.md protocol rule 5). Refinement 3/3, '
                 'delaunay + remap, against N=1: l2 0.03884136316899254 '
                 'against 0.17439096487275688, l2_two_fluid 0.02306 against '
                 '0.18420, tail deviation from the reference -0.16958 '
                 'against -0.40422, KE max / surface energy 0.194 (bound 1; '
                 'the bare-Delaunay pump 6.9e3). 2x horizon: tail deviation '
                 '-0.00738 (N=1 -0.29872), late growth 0.854 (reference '
                 '0.861), l2_two_fluid 0.01906 (N=1 0.24814). Neighbours at '
                 '3/3: N=3 0.04106 / dev -0.17635, N=5 0.04221 / -0.17974; '
                 'dual_only N=2 / 3 / 5 0.02875 / 0.03002 / 0.03048, dev '
                 '-0.19206 / -0.18816 / -0.18212; all pass on both horizons. '
                 'Refinement (delaunay + remap, N=2 against N=1): 2/2 l2 '
                 '0.15305 against 0.05462 (WORSE: the coarse mesh '
                 'under-decays, last-quarter mean error +0.216, which the '
                 'N=1 over-decay cancels, -0.030); 4/4 0.03326 against '
                 '0.26601 (N=3 0.03174, N=5 0.03088; last quarter -0.062 '
                 'against -0.406), 2x at 4/4 l2_two_fluid 0.08179 against '
                 '0.35573. The N=2 error moves from under- to over-decay '
                 'with refinement and is not shown converged. laneC '
                 '2026-12-06 (docs_temp/debug_session/'
                 'laneC-2d-default-mesh-convergence.md; 5/5 added, one '
                 'time step 1.4094e-05 s on 2/2 to 5/5 because the '
                 'runner\'s step is over the explicit viscous limit at '
                 '5/5): N=2 l2 0.15275 / 0.03896 / 0.03309 / '
                 '0.04803986769445109, l2_two_fluid 0.14116 / 0.02315 / '
                 '0.03957 / 0.05707160073190242, last-quarter mean error '
                 '+0.2170 / +0.0295 / -0.0611 / -0.0850 (steps -0.1875, '
                 '-0.0906, -0.0239: levelling off near -0.09, an '
                 'over-decay against both references, no order stated); '
                 'the l2 rises again at 5/5, so N=2 does NOT converge to '
                 'either reference. N=5 at 5/5 0.04629 / 0.05493 / '
                 '-0.0827. The refinement step 3/3 -> 4/4 of the late '
                 'error is the same at N = 2, 3, 5, 10 (-0.0906, -0.0908, '
                 '-0.0905, -0.0904 at a fixed dt) and without the remap '
                 '(dual_only N=2 -0.0875), with the wall at 10 R0 and at '
                 'three time steps: the cadence, the remap, the wall and '
                 'dt do not carry it, the mesh spacing does (droplet and '
                 'outer). No cadence dominates N=2 on every mesh (N = 3, '
                 '5, 10 lose at 3/3 on both references and fail the gate '
                 'at 2/2): no candidate. laneR 2026-12-06, 3D droplet '
                 '(dual_only, shape legendre, 2/2) against the 3D two-fluid '
                 'reference: N = 2 / 3 / 5 / 10 l2 0.10171 / '
                 '0.09082237499135766 / 0.08303 / 0.07695, l2_two_fluid '
                 '0.06479 / 0.06414144259537699 / 0.06573 / 0.06612 (N=1: '
                 '0.10103 / 0.09161); N = 3, 5, 10 pass the laneT gate on '
                 '1x and 2x. NOT ADOPTED in 3D: after the reference KE '
                 'maximum their KE grows again, 3.12 / 3.45 / 3.32 / 3.23 '
                 'times on 2x (N=1: 1.00), on 4x N=3 ends at a new KE '
                 'maximum 1.12 E0 and N=5 at 1.73 E0 (N=1 decays to 0.056 '
                 'E0), the pole leaves R_max (apex l2 on 2x 0.176 / 0.245 '
                 '/ 0.298 / 0.335 against 0.127), and at 3/3 N=3 is worse '
                 'than N=1 (0.552 / 0.523 against 0.438 / 0.403). The '
                 'regrowth is in the unperturbed droplet as well (eps = 0, '
                 'N=3). With the eps = 0 run subtracted N=3 reads l2 0.202 '
                 '/ two-fluid 0.224 at 2/2 and 0.037 / 0.053 at 3/3 (N=1: '
                 '0.366 / 0.396 and 0.383 / 0.413): it removes the '
                 'over-decay of the mode and pumps the discrete shape of '
                 'the cube-sphere. 3D rule: tail_gate_two_fluid(..., '
                 'regrowth=True). laneS 2026-12-06 (' + _LANE
                 + 'laneS-viscous-time-step.md), 2D N=2, the late error '
                 'separated by amplitude: e(eps) = a / eps + b + c eps in '
                 'units of eps R0. a is the motion of the UNPERTURBED '
                 'droplet (eps = 0 run of the same mesh: late apex offset '
                 '+0.306 / +0.116 / +0.034 / +0.020 of the case eps R0 at 2/2 / 3/3 '
                 '/ 4/4 / 5/5); with that run subtracted the late error at eps '
                 '0.05 is -0.089 / -0.087 / -0.095 / -0.105, within 0.018 on '
                 'the four meshes against a raw range of 0.30, so the mesh '
                 'trend of laneC and the sign change '
                 'next to the 3/3 pin are the shrinking offset of the '
                 'unperturbed droplet. b (linear in the amplitude) carries '
                 'the limit: -0.10 to -0.12 at 2/2, 3/3 and 4/4; at 4/4 '
                 'the subtracted error is -0.081 / -0.095 / -0.103 / -0.110 '
                 '/ -0.110 at eps 0.1 / 0.05 / 0.025 / 0.0125 / 0.00625. '
                 'The nonlinear share c eps is +0.011 to +0.025 at eps '
                 '0.05. Bulk moduli x 4 / 16 / 64 / 256 / 1024 at 3/3 '
                 '(subtracted): -0.080 / -0.070 / -0.069 / -0.062 / -0.064 against '
                 '-0.087 (the compressibility carries about a quarter). N=1 subtracted: -0.390 / -0.411 / -0.432 at 2/2 '
                 '/ 3/3 / 4/4. Signed pin beside the l2 at 3/3 '
                 '(late_mean_error_normalized): N=2 +0.028874454098002, '
                 'N=1 -0.28406242147974914. laneQ 2026-12-07 (' + _LANE +
                 'laneQ-droplet-at-rest.md): N=2 IS THE 3D DROPLET DEFAULT, '
                 'together with force_balance="reference_residual". With the '
                 'unperturbed droplet at rest the cadences 2 / 3 / 5 / 10 are '
                 'one run at 3D 2/2 (l2 0.11753 / 0.11815 / 0.11826 / '
                 '0.11820, two-fluid 0.13870 / 0.13904 / 0.13907 / 0.13899) '
                 'against 0.36325 / 0.39360 for N=1 (last-quarter error '
                 '-0.498, the every-step over-decay alone), their KE has one '
                 'maximum (0.130 E0 near 0.08 s) and regrowth 1.0000 on 1x '
                 'and 2x: the KE regrowth laneR measured (3.1 to 3.4 on 2x) '
                 'was the unperturbed droplet under a cadence above 1, not '
                 'the cadence. At 3/3: N=2 0.03947 / 0.04743, N=3 0.04023 / '
                 '0.04514 (regrowth 1.0024), N=1 0.38524 / 0.41615. 2D with '
                 'the balance at 3/3: N=1 0.27584 / 0.28722 (late error '
                 '-0.418), N=2 0.05418 / 0.06441 (-0.092), N=3 0.05164 / '
                 '0.06160, N=5 0.05037 / 0.06018. laneP 2026-12-07 ('
                 + _LANE + 'laneP-projection-over-decay.md): the fraction '
                 'of the elastic response a run retains is (N - 1) / N '
                 '(measured 0.5001 / 0.6668 / 0.8001 at N = 2 / 3 / 5 and '
                 '1.0000 with the projection at the first call only, '
                 'N=1000000, in 2D; 0.500 / 1.000 at N=2 / first call only '
                 'in 3D): cadence N is the EOS with the bulk modulus '
                 'K (N - 1) / N, which is why 2, 3, 5 and 10 are alike '
                 '(all nearly incompressible) and 1 is not. Control at one '
                 'time step 4.39e-05 s, 2D 3/3 with the force balance, '
                 'pairs of equal K (N - 1) / N: N=2 with K x 2, N=3 with '
                 'K x 1.5, N=5 with K x 1.25, first call only with K: l2 '
                 '0.04984 / 0.04927 / 0.04910 / 0.04914, late error '
                 'against the two-fluid reference -0.0887 / -0.0878 / '
                 '-0.0875 / -0.0876; N=2 with K and first call only with '
                 'K / 2: 0.05413 / 0.05438, -0.0938 / -0.0943. The first '
                 'call only, with the force balance: 2D 0.04919 / 0.05883 '
                 'at 3/3 and 0.05929 / 0.06879 at 4/4 (N=2: 0.05418 / '
                 '0.06441 and 0.06172 / 0.07164), 3D 2/2 0.11811 / 0.13890 '
                 '(N=2: 0.11753 / 0.13870, not better); without the '
                 'balance 2D 3/3 0.04337 / 0.02780 (worse than the N=2 pin, '
                 'which is a cancellation, laneS). No preset flipped',
                 phases='multi'),
        ),
    ),
    MethodAxis(
        name='displacement_eps', title='Skip-retopology displacement gate',
        group='connectivity', default=None, kind='float',
        control='displacement_eps= integrator kwarg (_do_retopologize)',
        options=(
            _opt(None, 'Retopologize every step', 'validated',
                 'ddgclib/dynamic_integrators/_integrators_dynamic.py:_do_retopologize'),
            _opt('eps>0', 'Skip when every vertex moved < eps since the last '
                 'call; first call always skips', 'measured-worse',
                 'ddgclib/dynamic_integrators/_integrators_dynamic.py:'
                 '_displacement_gate_should_skip',
                 'lane5 sweep: eps in {0.01,0.05,0.2} h_min all worse than either '
                 'extreme (cases_dynamic/oscillating_droplet/src/_params.py)'),
        ),
    ),
    MethodAxis(
        name='merge_cdist', title='Pre-retopology vertex merge', group='connectivity',
        default=None, kind='float',
        control='merge_cdist= integrator kwarg (forwarded to _retopologize)',
        options=(
            _opt(None, 'No merge', 'validated',
                 'ddgclib/dynamic_integrators/_integrators_dynamic.py:_retopologize'),
            _opt('cdist>0', 'HC.V.merge_all(cdist) before Delaunay; NOT '
                 'mass-conserving and does not merge m_phase', 'experimental',
                 'hyperct/_vertex.py:merge_all; ddgclib/multiphase.py:'
                 'mass_conserving_merge is the separate conserving path',
                 'DO-NOT wire into multiphase without per-phase ledger (laneF); '
                 'merge_method=mass_conserving (laneV) is the ledger-aware '
                 'merge of this distance'),
        ),
    ),
    MethodAxis(
        name='merge_method', title='How the pre-retopology merge lumps vertices',
        group='connectivity', default='merge_all',
        control='merge_method= in _retopologize (step 0, applied only when '
                'merge_cdist > 0 and the connectivity is rebuilt); bound '
                'into the retopology partial by SolverMethods.retopologize_fn()',
        notes='laneV 2026-10-07 (' + _LANE + 'laneV-impenetrability-and-vote.md). '
              'Inert without merge_cdist (SolverMethods refuses a non-default '
              'value without it).',
        options=(
            _opt('merge_all', 'HC.V.merge_all(cdist): one vertex of each close '
                 'pair is dropped with its mass, momentum and phase masses',
                 'validated',
                 'hyperct/_vertex.py:merge_all',
                 'the historic merge, inert on every preset (none sets '
                 'merge_cdist); with merge_cdist > 0 it is that axis\'s '
                 'experimental path, which drops the merged vertex\'s mass, '
                 'momentum and m_phase (DO-NOT wire into multiphase)'),
            _opt('mass_conserving', 'ddgclib.multiphase.mass_conserving_merge: '
                 'the survivor takes the sum of the masses, of the per-phase '
                 'ledger m_phase and of the momentum (u mass-weighted), p '
                 'averaged; a member of bV is preferred as the survivor so a '
                 'wall vertex is never merged away into a mobile one (laneL '
                 'known limit 4); the phase label and p_phase of the survivor '
                 'are left to the next refresh', 'opt-in',
                 'ddgclib/multiphase.py:mass_conserving_merge',
                 'laneV 2026-10-07 (diagnose_sliver_ejection.py --replace '
                 'merge_cdist=... --replace merge_method=mass_conserving). '
                 'Ledger exact: m, m_phase and momentum to 1e-14 '
                 '(test_merge_method.py, 4; merge_all loses the merged mass). '
                 'dam_break_2D refinement 4 (alpha 0.3, cdist 1.25e-3 = 0.1 '
                 'wall spacing), WITH .replace(wall_clamp=None): the '
                 'small-cell F/m spike of step 1725 is gone (|a|max 6.8e4 -> '
                 '8.4e3 m/s^2, |u|max 2.59 -> 0.50 m/s) but the run still '
                 'ends at step 2763 with a vertex under the floor '
                 '(15e22bcec5bfc59c, re-measured lane V-review 2026-12). ON '
                 'THE PRESET (wall_clamp=project, gap 1.25e-3) it completes '
                 'the 3170 steps with 544 vertices but |u|max 3.663, WORSE '
                 'than the preset without the merge (2.530): the merge and '
                 'the exclusion band interact at the toe (1580 put-backs '
                 'from step 1891, 3ea90b2a9bab492c). With the clamp at gap 0 '
                 '(the DO-NOT gap; cloud measurement before e1631e1, no '
                 'longer reachable since wall_clamp_bc refuses min_gap <= 0) '
                 'it completed with 541 of 545 vertices and |u|max 0.51. '
                 'Refinement 3 '
                 '(cdist 2.5e-3): never fires at alpha 0.3 / 0.2 '
                 '(bit-identical), one merge at alpha 0.1 (KE_liq end 5.15e-3 '
                 'against 5.72e-3, front 0.06743 against 0.06750, '
                 '0ee49ba2a4550aa7; the same with and without the clamp, 0 '
                 'put-backs). Not a default: merge_cdist is a fixed '
                 'length a preset cannot scale with the mesh, and the alpha '
                 '0.1 pin would move for one merge. Applied on the Delaunay '
                 '/ adaptive rebuild only (the periodic rebuild keeps '
                 'merge_all). '
                 'laneD 2026-12: 2D droplet preset with merge_cdist = 0.1 '
                 'dx_min (2.4867e-5 m): no pair comes that close in 1839 '
                 'steps, the full run is bit-identical under merge_all and '
                 'mass_conserving and to the preset; not applicable to the '
                 '3D dual_only preset (construction raises)'),
        ),
    ),
    MethodAxis(
        name='frozen_set', title='Frozen (wall) vertex set',
        group='connectivity', default='hull',
        control='frozen_set= in _retopologize / _retopologize_multiphase, '
                'bound into the retopology partial by '
                'SolverMethods.retopologize_fn()',
        notes='Which vertices the integrators do not move (bV). The tag '
              'v.boundary that compute_vd needs for half cells follows the '
              'topological boundary under both values. boundary_filter '
              '(build-time argument) narrows either set.',
        options=(
            _opt('hull', 'bV is rebuilt at every retopology from the '
                 'topological boundary of the new connectivity, narrowed by '
                 'boundary_filter. A vertex is frozen because it is on the '
                 'hull and released when it is not', 'validated',
                 'ddgclib/dynamic_integrators/_integrators_dynamic.py:_retopologize '
                 '(step 6)',
                 'every pin (all droplet, hydrostatic and electrolysis presets '
                 'run on it). FAILS when one vertex steps past a straight wall: '
                 'the wall vertices next to it leave the hull, are released and '
                 'integrated, and nothing re-captures them (audit 2026-09-25 '
                 'F10 C1). Measured by laneL: Hagen_Poiseuile_2D, 3000 steps: '
                 'walls released at step 1262 (two outlet buffer vertices '
                 'drift past the wall lines), 2 of 62 wall vertices still '
                 'frozen, 60 moved, largest displacement 3.46; dam_break_2D '
                 'in its two ejection configurations (alpha_art 0.2; 0.5 to '
                 't = 0.45 s): one step after the first vertex leaves the '
                 'tank the walls are released and all 32 wall vertices move '
                 '(test_frozen_set.py, '
                 'cases_dynamic/Hagen_Poiseuile/diagnose_frozen_set.py)'),
            _opt('membership', 'bV is persistent: a retopology keeps the '
                 'members that are still in the complex (and pass '
                 'boundary_filter), never adds a vertex because it is on the '
                 'hull and never drops one because it is not. A hull vertex '
                 'that is not a member (inlet, outlet, free surface, a vertex '
                 'that left through a wall) is tagged, gets a half cell and '
                 'is integrated; a member off the hull stays frozen with a '
                 'closed cell; capture at a wall is left to the BC that holds '
                 'bV (PositionalNoSlipWallBC)', 'opt-in',
                 'ddgclib/dynamic_integrators/_integrators_dynamic.py:_retopologize '
                 '(step 6)',
                 'laneL 2026-10-01. Hagen_Poiseuile_2D (preset), 3000 steps, past '
                 'the former collapse: 62 wall vertices, 62 still frozen, 0 '
                 'moved. dam_break_2D (preset): shipped run (1585 steps) final '
                 'state bit-identical to hull; in the two ejection '
                 'configurations 32 of 32 walls stay frozen and in place, but '
                 'the fluid still blows up and the run aborts with the same '
                 'QhullError 23 / 8 steps later than under hull (after 1303 '
                 'against 1280 steps; 3030 against 3022; the same in every '
                 'process since the tied simplex vote is deterministic, fix '
                 'round 1): the walls are not what fails there. Bit-identical '
                 'to hull while no vertex leaves the hull: 2D droplet with '
                 'remap (100 steps), electrolysis 2D (6330 steps, the shipped '
                 'horizon), electrolysis 3D (300 steps). CONNECTIVITY: '
                 'implemented for delaunay only. With adaptive it RAISES (in '
                 'SolverMethods and in both retopology functions): '
                 'hyperct.remesh protects vertices by v.boundary, not by bV. '
                 'Measured on a channel: one adaptive retopology left the 8 '
                 'wall vertices created by wall-edge splits unfrozen (10 of '
                 '18 against 18 of 18 under hull; integrated, they leave the '
                 'wall), and with 7 members off the hull adaptive_remesh '
                 'moved up to 7 of them (smoothing, up to 0.17) and removed '
                 'up to 5 (collapse). LIMITS: impenetrability is not '
                 'enforced (HP2D: one fluid vertex 5.1e-3 outside the top wall '
                 'at t = 30); a wall-row vertex injected by an inlet is frozen '
                 'only when PositionalNoSlipWallBC runs AFTER the inlet BC '
                 '(under hull the next retopology captured it); 3D: a vertex '
                 'whose dual fan fails is tagged and zero-volumed but not '
                 'frozen (0 occurrences in a jittered box and a 3D droplet); '
                 'merge_cdist can merge a member into a mobile vertex; '
                 'implemented for periodic since laneG 2026-10-06 '
                 '(retopologize_periodic(frozen_set=): the members that '
                 'survive the ub-face merge stay frozen, a hull vertex is not '
                 'added; test_frozen_set.py::test_membership_on_the_periodic_path), '
                 'not implemented for delaunay_material and custom '
                 'retopology (SolverMethods raises), not needed for dual_only '
                 '/ dual_only_bare / frozen (their bV never changes). '
                 'test_frozen_set.py (32). laneV 2026-10-07: impenetrability '
                 'is the axis wall_clamp (HP2D 54 -> 0 outside, dam break '
                 'refinement 4 completes); merge_method=mass_conserving '
                 'prefers a member as the merge survivor. '
                 'laneD 2026-12, oscillating droplet full horizons: the 2D '
                 'preset and the 3D delaunay + remap arm are bit-identical '
                 'under hull and membership (l2 0.17439096487275688 / '
                 '1.8733135900241624): no wall vertex leaves the hull of the '
                 'closed box',
                 dims=(2, 3)),
        ),
    ),
    MethodAxis(
        name='wall_clamp', title='Impenetrability of flat walls',
        group='connectivity', default=None,
        control='SolverMethods.wall_clamp_bc(planes= | box=, exclude=bV, '
                'min_gap=) returns the ddgclib._boundary_conditions.'
                'WallClampBC the setup adds to its bc_set (None when the '
                'axis is None); applied by the integrators after every move',
        notes='laneV 2026-10-07 (' + _LANE + 'laneV-impenetrability-and-vote.md). '
              'Walls are vertices: a fluid vertex can step between two of '
              'them (laneL known limit 1). The clamp is one-sided: the '
              'identity on a run in which no non-excluded vertex comes '
              'within min_gap of a named plane (0 put-backs on every pinned '
              'run), otherwise an exclusion band of width min_gap that '
              'holds the vertex at the gap and discards its inward velocity '
              'whether or not it crossed the wall (laneV 2.1: the '
              'refinement 4 dam break fires from step 1327, 1565 steps '
              'before the first crossing of the unclamped run; review '
              '2026-10-10). The planes and the gap are geometry (build-time '
              'arguments, recorded in extra as clamp_gap); only the policy '
              'is the axis. The band is inert only on the pinned '
              'configurations: at refinement 3 of the dam break the '
              'split_method=simplex / simplex_vote arms enter it (122 to 438 '
              'put-backs, lane V-review 2026-12), so an A/B of another axis '
              'on a clamped preset must report the put-backs or run both '
              'arms with wall_clamp=None. A preset that carries the axis must run on a '
              'setup that builds the clamp: SolverMethods.integrate refuses '
              'a bc_set without a WallClampBC (and one with it when the '
              'axis is None). Curved walls (the 3D pipe) are not covered.',
        options=(
            _opt(None, 'No clamp: a vertex that steps past a wall stays '
                 'outside (under frozen_set=hull it also releases the wall)',
                 'validated',
                 'ddgclib/methods/_config.py:SolverMethods.wall_clamp_bc',
                 'every pin until laneV 2026-10-07; reachable by '
                 '.replace(wall_clamp=None) on the flipped presets. Measured '
                 'laneV: dam_break_2D at refinement 4 (alpha 0.3, 3170 steps) '
                 'ends at step 2892 with an air vertex of 2.35e-6 m^2 at '
                 '(0.0653, -1.2e-6) under the floor; the pre-laneH HP2D '
                 'configuration of laneL (L 15, dt 0.01, 3000 steps) has up '
                 'to 54 vertices outside the wall lines from step 1248, '
                 'profile l2 0.554 on the downstream half'),
            _opt('project', 'Each step every non-excluded vertex past a plane '
                 'is put back to level + direction * min_gap on that axis and '
                 'its velocity component INTO the wall is zeroed (the '
                 'component away from it is kept). The arithmetic of the '
                 'case-local WallClampBC of the electrolysis case '
                 '(2026-07), now the library class', 'validated',
                 'ddgclib/_boundary_conditions.py:WallClampBC',
                 'laneV 2026-10-07, DEFAULT of dam_break_2D, dam_break_3D and '
                 'hagen_poiseuille_2D (the three electrolysis presets record '
                 'the clamp their setups applied since 2026-07, bit-identical '
                 'to the case-local class). One-sided, 0 put-backs on every '
                 'pinned run, so no pin moved (refinement 3 '
                 'dam break at alpha 0.3 / 0.2 / 0.1 bit-identical with 0 '
                 'put-backs, digests b69bcb3d7fce85df / cc2a87e93c46209b / '
                 '1f7e46cb66f4fadb on the cloud machine and on the '
                 'workstation, lane V-review 2026-12; the HP2D developing '
                 'pin l2 0.013084885355719682 equal; 3D dam break and '
                 'electrolysis pins unchanged). dam_break_2D refinement 4 '
                 '(alpha 0.3, 3170 steps): completes the horizon (0 outside) '
                 'instead of ending at step 2892 with a vertex under the '
                 'floor; HP2D laneL configuration: 54 -> 0 vertices outside, '
                 'profile l2 0.554 -> 0.399, transverse velocity 0.556 -> '
                 '8.4e-4, 109591 put-backs on 1849 of 3000 steps (an '
                 'exclusion band, not a put-back at the crossing: the '
                 'refinement 4 run fires from step 1327 and departs from the '
                 'unclamped run before its crossing at 2892, KE_liq at 0.1 s '
                 '3.5892e-3 against 3.6465e-3). GAP: the '
                 'put-down distance is geometry (setup argument clamp_gap, '
                 'default 0.1 of the wall vertex spacing, recorded in '
                 'params); with gap 0 the vertex lands ON the wall line, '
                 'becomes a hull vertex with a half cell open to the absolute '
                 'pressure (633 N on 2.1e-6 kg, |a| 3e8 m/s^2 absorbed by the '
                 'clamp every step at refinement 4): DO-NOT (one cloud '
                 'measurement of 2026-10-07; not reproducible through the '
                 'library since the review of 2026-10-10 made wall_clamp_bc '
                 'refuse min_gap <= 0). Curved walls '
                 '(the 3D pipe) have no clamp; the setup raises on a request '
                 '(test_wall_clamp.py, 8; pin PIN_PUSHED_DIGEST '
                 '39710661593753f5). '
                 'laneD 2026-12: setup_oscillating_droplet builds the clamp '
                 'on the closed box [-L, L]^dim (gap 0.1 of the wall '
                 'spacing: 1.25e-3 in 2D, 2.5e-3 in 3D); full horizons 0 '
                 'put-backs in 1839 (2D) / 872 (3D) calls and scores '
                 'bit-identical to the presets, which stay wall_clamp=None '
                 '(test_wall_clamp.py::TestOscillatingDroplet)',
                 dims=(2, 3)),
        ),
    ),
    # ------------------------------------------------------------------
    # thermodynamics / mass bookkeeping
    # ------------------------------------------------------------------
    MethodAxis(
        name='redistribute_mass', title='Pressure-preserving mass redistribution',
        group='thermodynamics', default=False, kind='bool',
        control='redistribute_mass= (integrator kwarg for single-phase, partial '
                'for multiphase); single-phase also needs pressure_model',
        options=(
            _opt(False, 'Lagrangian masses held against the new duals', 'opt-in',
                 'ddgclib/dynamic_integrators/_integrators_dynamic.py',
                 'multiphase noredist rings acoustically: 2D l2 0.495 (laneH); '
                 '3D l2 0.266 vs 0.248 but cleaner channels (laneG). '
                 'laneD 2026-12: 2D dual_only without it l2 0.62645 / tail '
                 '0.00576 (one-signed over-decay, quarter means -0.70 to '
                 '-0.48); 2D bare Delaunay without it loses the interface '
                 '(l2 13.47, flags 32 -> 0); 3D dual_only 0.2665845896380123 '
                 '/ 0.01013 (quarter means -0.371, -0.213, -0.208, -0.121; '
                 'mass drift 1e-16), with p_ij_simplex 0.32625367445775016 / '
                 '0.00955; on the volume-preserving IC '
                 '(perturbation=legendre) 0.37542 / 0.01511: '
                 'switching the redistribution off does not improve the l2 '
                 'on either initial shape. laneE 2026-12-04 (legendre is '
                 'the 3D default shape since): confirmed to the bit, '
                 '0.3754160200469402 / 0.015112334956078319 against the '
                 'pin 0.10103 / 0.15008 (quarter means -0.515, -0.376, '
                 '-0.284, -0.139); with p_ij_simplex 0.40937641996235 / '
                 '0.00978'),
            _opt(True, 'After each rebuild rescale masses so the pre-rebuild '
                 'pressure field is reproduced, exact total per phase',
                 'validated',
                 'ddgclib/operators/mass_redistribution.py:'
                 'redistribute_mass_multiphase / redistribute_mass_single_phase',
                 'every shipped multiphase setup binds True (M1 rollout); '
                 '3D A.5.b 1.44e-3 -> 7.38e-05 (Phase 2c). SINGLE-PHASE: on its '
                 'own it is NOT a cure for Delaunay + EOS (laneK: stale v.p '
                 'snapshot, frozen walls skipped, so wall flip jumps survive); '
                 'combine it with remap=conservative (laneR)'),
        ),
    ),
    MethodAxis(
        name='split_method', title='Per-phase dual-volume split at interface vertices',
        group='thermodynamics', default='neighbour_count', applies_to='multi',
        control='split_method= in mps.refresh (setup) AND in the retopo partial; '
                'the two MUST match',
        notes='A typo silently falls back to neighbour_count (multiphase.py '
              'tests only == "exact"). SolverMethods validates the key.',
        options=(
            _opt('neighbour_count', 'Interface vertex: fraction of 1-ring bulk '
                 'neighbours per phase times v.dual_vol', 'validated',
                 'ddgclib/multiphase.py:MultiphaseSystem.split_dual_volumes',
                 'all pins. laneP 2026-12-07 (' + _LANE
                 + 'laneP-projection-over-decay.md section 6; '
                 'diagnose_lane_p_budget.py gradient): NOT energy-consistent '
                 'with the pressure force. On the perturbed droplet with '
                 'uniform phase pressures the pressure part of the force on '
                 'an interface vertex is 1.98 to 2.00 times the gradient of '
                 'sum p V over these sub-volumes in 2D (3/3, 32 vertices; '
                 '3D 2/2: 1.35 to 2.44, median 1.84, 98 vertices), and on '
                 'the bulk vertices next to the interface it is zero where '
                 'that gradient is 0.27 to 0.32 (3D 0.35 to 0.71) of the '
                 'mean interface force. In a run with the projection at '
                 'the first call only the pressure flux does -0.278 E0 of '
                 'work and the EOS stores +0.098 (2D 3/3; 3D 2/2: -0.802 / '
                 '+0.270): the lead for the droplet over-decay that '
                 'remains at any cadence above 1. laneF 2026-12-07: the '
                 'exact gradient of these sub-volumes is the option '
                 'pressure_force=energy_gradient; it closes that budget '
                 '(2e-05 E0) and the over-decay stays (2D late error -0.094 '
                 '-> -0.081), so the mismatch is not its carrier; the '
                 'fractions are counts on the connectivity, so the split '
                 'is smooth over two cell widths where the centred force '
                 'is sharp', phases='multi'),
            _opt('exact', '2D: clip the barycentric dual polygon by the interface '
                 'polyline (NOT rescaled to v.dual_vol); 3D: PCA tangent plane '
                 'clip of the dual polyhedron, rescaled to v.dual_vol',
                 'measured-worse',
                 'ddgclib/geometry/_dual_split_2d.py:split_dual_polygon_2d / '
                 'split_dual_polyhedron_3d',
                 '3D end-to-end 1.75e-3 vs 1.44e-3 (worse); 2D retopo-neutral '
                 'but no metric gain (debugging_plan 2026-04-29)',
                 dims=(2, 3), phases='multi'),
            _opt('simplex', 'Each incident top-simplex contributes |T| / '
                 '(dim + 1) to the phase it is labelled with (simplex_phase, '
                 'the labels that define the interface): sub-volume presence '
                 '== interface_phases, the sub-volumes partition v.dual_vol '
                 'exactly, hull vertices included, and a one-cell-thick '
                 'tongue whose vertices are all interface vertices keeps its '
                 'liquid sub-volume (neighbour_count reads 0 there); the '
                 'shares are rescaled to v.dual_vol (zero on a 3D hull vertex)',
                 'opt-in',
                 'ddgclib/multiphase.py:MultiphaseSystem.split_dual_volumes',
                 'laneF 2026-10-05 (diagnose_sliver_ejection.py --replace '
                 'split_method=simplex): changes every multiphase run (every '
                 'interface split moves), not adopted. dam_break_2D refinement '
                 '3: alpha 0.2 and 0.1 complete the horizon (digests '
                 '2e483c47a3271a45 / b6f00767f3851509, |u|max 1.12 / 1.59); '
                 'the toe event is milder at alpha 0.2 (a_max 163 against 107 '
                 'm/s^2 at the sampled steps, KE_liq peak 3.75e-2 at 0.155 s) '
                 'but a new mechanism appears: the majority vote erases a lone '
                 'liquid vertex (tie -> lower phase ID = air), which then '
                 'carries 0.11 kg of liquid mass as an air vertex (stranded '
                 'under the snapshot ledger: it free-falls through the floor '
                 'at 0.33 m/s by step 1341; released under volume). '
                 'dam_break_3D with the exact faces: as clean as '
                 'neighbour_count (adc368cdb99b3f4a, |u|max 0.057 against '
                 '0.062, KE_liq peak 4.87e-6 against 4.08e-6 J). laneV '
                 '2026-10-07: refinement 4 (alpha 0.3) ejects at step 1343 '
                 'on an air sliver between two floor vertices (3.9e-6 m^2, '
                 '0.62 N of viscous force on 4.8e-6 kg); the lone-vertex '
                 'erasure is two whole-mass releases (0.110 kg at step 1182, '
                 '0.050 kg at 1206, interface -> bulk air); the vote arm is '
                 'simplex_vote=mass_fraction. '
                 'laneD 2026-12: NOT usable on the oscillating droplet as '
                 'set up. setup_oscillating_droplet assigns the per-phase '
                 'masses from the sub-volumes of the unperturbed mesh and '
                 'its final refresh re-splits at the perturbed positions; '
                 'neighbour_count is topological and does not see that, this '
                 'split reads the positions: p_phase at the 2D interface '
                 'vertices in [-86, 300] Pa (the clip limits) before the '
                 'first step against a jump of 5 Pa. Full runs: 2D l2 11.44 '
                 'with the interface lost (flags 32 -> 0), 3D NaN after t = '
                 '0.088 s. Unperturbed (epsilon = 0) the 2D droplet holds as '
                 'under neighbour_count (max|u| 2.10e-3 against 2.15e-3 m/s '
                 'at step 49). A setup follow-up (two repairs tried and '
                 'reverted, laneD log section 5), not a defect of the split',
                 dims=(2, 3), phases='multi'),
        ),
    ),
    MethodAxis(
        name='simplex_vote', title='Simplex relabelling vote after a rebuild',
        group='thermodynamics', default='bulk_majority', applies_to='multi',
        control='simplex_vote= in mps.refresh (setup) AND in the retopo '
                'partial (_retopologize_multiphase / '
                'retopologize_multiphase_periodic -> '
                'multiphase_rebuild_with_ledger); the two must match',
        notes='laneV 2026-10-07 (' + _LANE + 'laneV-impenetrability-and-vote.md). '
              'The vote derives the top-simplex labels (which define the '
              'interface and, under split_method=simplex, the sub-volumes) '
              'from the vertex state after every reconnection.',
        options=(
            _opt('bulk_majority', 'Majority among the bulk vertices of the '
                 'simplex (interface vertices do not vote); a tie goes to '
                 'the lower phase ID; a simplex of interface vertices only '
                 'takes the lowest of their interface_phases', 'validated',
                 'ddgclib/multiphase.py:MultiphaseSystem.'
                 'assign_simplex_phases_from_vertices',
                 'all pins. Erases a lone bulk vertex of the higher phase ID '
                 'whose incident simplices are all ties (laneF: the simplex '
                 'arm of the dam break, step 1182, 0.11 kg of liquid left '
                 'on an air vertex)', phases='multi'),
            _opt('mass_fraction', 'Every vertex votes with the weight of '
                 'phase k = its volume-equivalent mass share (m_phase[k] / '
                 'rho0_k, normalised over the phases); a vertex without a '
                 'ledger votes by its label; tie to the lower phase ID. '
                 'Reads the Lagrangian ledger instead of the stale '
                 'neighbour count, so interface vertices that still carry '
                 'liquid mass keep their liquid simplices', 'experimental',
                 'ddgclib/multiphase.py:MultiphaseSystem.'
                 'assign_simplex_phases_from_vertices',
                 'laneV 2026-10-07 (diagnose_sliver_ejection.py --replace '
                 'simplex_vote=mass_fraction ...), not adopted. With the '
                 'preset split neighbour_count the dam break (refinement 3, '
                 'alpha 0.2 and 0.1) EJECTS AT STEP 0 (|u| 250 m/s): the '
                 'interface vertices carry exact half fractions, every '
                 '(liquid, air, interface) triangle of the column face is a '
                 'tie that the preloaded liquid density tips, so the setup '
                 'final refresh relabels the face and p_liq hits the EOS clip '
                 '(DO-NOT). The simplex-split arms below were measured with '
                 '.replace(wall_clamp=None) (the cloud numbers predate the '
                 'preset flip; re-measured on the workstation, lane V-review '
                 '2026-12, log section 12): with split_method=simplex the '
                 'one-cell tongue survives (alpha 0.2: front 0.0760 against '
                 '0.0657, KE_liq peak 6.5e-3 against 3.75e-2 J, 1 whole-mass '
                 'event of 0.0159 kg against 0.160 kg) but a 9.1e-6 m^2 air '
                 'cell at the floor ejects at step 1407 (|a| 6.7e4); with '
                 'the merge (merge_cdist 2.5e-3, mass_conserving) it '
                 'completes the horizon at alpha 0.2 (front 0.0772, KE_liq '
                 'peak 4.19e-3, |u|max 0.49, 0.016 kg released, '
                 '73082212bde3fd2f) and at alpha 0.1 (front 0.0854 but '
                 '|u|max 2.85 against 1.40, 180 against 37 flip steps, 0.134 '
                 'kg released, e91ed94b8f0c1dd6). ON THE PRESET '
                 '(wall_clamp=project, gap 2.5e-3) the exclusion band fires '
                 'in each of these arms (122 / 148 / 438 put-backs) and the '
                 'numbers are: simplex + vote ejects at step 1365 on a '
                 '6.4e-6 m^2 air cell held at the gap line (0.0737, 0.0025); '
                 'with the merge alpha 0.2 completes (front 0.0758, KE_liq '
                 'peak 4.19e-3, |u|max 0.49, 4 whole-mass events / 0.0525 '
                 'kg, b69fd3c0d2df82f6) and alpha 0.1 completes (front '
                 '0.0852, |u|max 2.85, 166 flip steps, 7 events / 0.134 kg, '
                 '702e031de83a80f1): the same verdict. Refinement 4, alpha '
                 '0.3, on the preset with the simplex split and the merge '
                 '(gap and merge_cdist 1.25e-3; workstation, two processes): '
                 'completes, front 0.0823, |u|max 0.43, |a|max 1.39e3, 1796 '
                 'put-backs from step 1249, 173 whole-mass events moving '
                 '1.63 kg of the 2.5 kg of liquid through the pool '
                 '(238d56797f9fd4f5); the cloud logged front 0.0815, 110 '
                 'events / 1.21 kg for this arm, not reproduced by its '
                 'command (probably a gap-0 arm, log section 12.1). '
                 'Electrolysis static bubble (3D 1/1, 2000 steps): '
                 'bit-identical to the preset (7f61e7da0348ecf0); with the '
                 'simplex split the setup relabels 8 of 35 gas cells and the '
                 'bubble collapses (jump 101173 Pa against 144). '
                 'test_simplex_vote.py (8). '
                 'laneD 2026-12, oscillating droplet (with '
                 'split_method=simplex, the laneV DO-NOT): not usable. 3D: '
                 'the relabel at the setup refresh moves the interface of '
                 'the unperturbed droplet (98 -> 122 flags, 91 -> 59 bulk '
                 'droplet vertices, p_phase up to 300 Pa against 10) and the '
                 'run diverges (l2 59.8, R_max 9.3 R0). 2D: the labels are '
                 'unchanged for the first 12 rebuilds, but the run inherits '
                 'the setup inconsistency of the simplex split (l2 66.9, '
                 'flags 6 to 92; with merge_method=mass_conserving at 0.1 '
                 'dx_min 31.1 and 66 of 317 vertices merged)',
                 dims=(2, 3), phases='multi'),
        ),
    ),
    MethodAxis(
        name='phase_ledger',
        title='Per-phase mass ledger where a phase appears or disappears '
              'across a rebuild',
        group='thermodynamics', default='volume', applies_to='multi',
        control='ledger= in redistribute_mass_multiphase, forwarded as '
                'phase_ledger= by _retopologize_multiphase (and the restore '
                'reads its adopted pressures) and by '
                'retopologize_multiphase_periodic; bound into the multiphase '
                'retopology partial by SolverMethods.retopologize_fn() when '
                'not the default; needs redistribute_mass=True',
        notes='A reconnection can give an interface vertex its first bulk '
              'neighbour of a phase (the phase APPEARS there: sub-volume > 0 '
              'now, 0 in the snapshot) or take its last one (the phase '
              'DISAPPEARS: mass, no sub-volume). Which of the two ledgers '
              'the per-phase redistribution keeps decides what the force '
              'reads at that vertex. Inert on fixed connectivity (dual_only: '
              'presence never changes).',
        options=(
            _opt('snapshot', 'A phase is re-targeted only where the snapshot '
                 'had it. APPEARED: no mass, so compute_phase_pressures '
                 'publishes p_phase[k] = 0 ABSOLUTE while the force reads the '
                 'phase as present (sub-volume > 0): a pressure hole of P0 '
                 'on every face of that vertex. DISAPPEARED: the mass stays '
                 'without a sub-volume (stranded inertia)', 'broken',
                 'ddgclib/operators/mass_redistribution.py:_targets_by_snapshot',
                 'laneF 2026-10-05 (cases_dynamic/dam_break/'
                 'diagnose_sliver_ejection.py): the dam-break ejection that '
                 'lanes F and L attributed to a sliver cell. dam_break_2D at '
                 'alpha_art 0.2: the first and only hole of the run appears at '
                 'the flip of step 1427 (t = 0.1802 s) at the interface '
                 'vertex (0.0473, 0.0154) that gained its first bulk air '
                 'neighbour; its air pressure reads 0.0 against 101326 Pa in '
                 'the neighbouring air cell (dual volume 9.0e-5 m^2, NOT a '
                 'sliver; |a| 1.7 m/s^2 the step before), so that cell '
                 'feels |F| = 439 N on 1.1e-4 kg (|a| 3.9e6 m/s^2, |u| 497 '
                 'm/s = 502 u_ref in one step); the same flip strands 0.0415 '
                 'and 0.0333 kg of liquid mass without volume at two other '
                 'interface vertices. Invisible at P0 = 0 (every droplet, '
                 'electrolysis and shearing preset): the hole is then the '
                 'gauge reference. The shipped alpha_art 0.3 run has 0 holes '
                 'and 0 strandings over its 1585 steps (digest '
                 '952d4544676ca366), which is why it survives. '
                 'laneD 2026-12: bit-identical to volume on the oscillating '
                 'droplet (2D and 3D full horizons)',
                 phases='multi'),
            _opt('volume', 'The per-phase mass follows the per-phase '
                 'sub-volume: a phase that appeared at a vertex is targeted '
                 'at the local snapshot pressure of that phase (sub-volume '
                 'weighted mean over the 1-ring neighbours that had it, else '
                 'the phase level) and joins the conserving rescale; a phase '
                 'that disappeared releases its mass into the phase pool; '
                 'under the remap the restore keeps the adopted pressure. '
                 'Frozen vertices take part in the two presence changes only',
                 'validated',
                 'ddgclib/operators/mass_redistribution.py:_targets_by_volume; '
                 'restore_pressure_multiphase(adopted=)',
                 'laneF 2026-10-05, DEFAULT. Bit-identical wherever no phase '
                 'appears or disappears: the shipped dam break (952d4544676ca366), '
                 'the 2D droplet (400 steps) and electrolysis 2D (6330 steps, '
                 'a8301121c7bf44ab) have no such event (diagnose_phase_ledger.py '
                 'census), every fast and slow pin is unchanged (1236 / 32 '
                 'passed), the full 2D and 3D droplet runs reproduce their '
                 'baselines (see the lane log). dam_break_2D (refinement 3) '
                 'with face_closure=renormalise: alpha_art 0.2 and 0.1 complete '
                 'the 1585-step horizon with 0 holes, 0 strandings and no '
                 'vertex outside (|u|max 1.00 / 1.40 m/s, final digests '
                 'e98a3ce60a279df9 / 217114c814658816); with the snapshot '
                 'rule the same runs eject at step 1427 / 765. Cost, '
                 'measured: at the toe event the released toe vertices are '
                 'light and the interface pressure jump kicks them (alpha 0.2: '
                 'KE of liquid plus interface 3.1e-3 -> 3.5e-2 J at t = 0.189 '
                 's, back to 5.4e-3 by 0.199 s; the front measure retreats '
                 'from 0.0754 to 0.0645 because the toe is no longer liquid), '
                 'and at refinement 2 / alpha 0.1 a one-cell toe evaporates '
                 'into the pool (front measure back to 0.05; the snapshot '
                 'rule survives that run with the toe stranded as inertia, '
                 '|u|max 0.39 against 1.29). Neither rule alone carries the '
                 'refinement 3 runs: volume + face_closure=skip ejects at '
                 '1427 (|u| 394 m/s), snapshot + renormalise at 1427 (497)',
                 phases='multi'),
            _opt('adopt', 'As volume for a phase that appeared; a phase that '
                 'disappeared keeps its mass without a sub-volume (inertia '
                 'stays with the vertex, the force reads the phase as absent)',
                 'opt-in',
                 'ddgclib/operators/mass_redistribution.py:_targets_by_volume'
                 '(release=False)',
                 'laneF 2026-10-05. Bit-identical to snapshot while no phase '
                 'appears (refinement 2 / alpha 0.1: f309a551f5823e64, the toe '
                 'kept as stranded inertia, front measure 0.0587). dam_break_2D '
                 'refinement 3 / alpha 0.2: completes the horizon '
                 '(68300516b06ea197, |u|max 1.003 m/s, KE_liq peak 2.79e-2 J at '
                 '0.184 s like volume, KE_liq end 1.98e-3 against 2.39e-3, '
                 'front 0.0652 against 0.0654) with 2 stranded masses on 158 '
                 'steps and |a|max 899 m/s^2 at step 1428 (35 N on a 0.039 kg '
                 'interface vertex). Not the default: mass without a '
                 'sub-volume is outside the EOS ledger (the level anchor and '
                 'the pressure field see less liquid than exists), and a '
                 'stranded vertex is a heavy air particle that nothing holds '
                 'up (the simplex-split arm showed one falling through the '
                 'floor at 0.33 m/s). '
                 'laneD 2026-12: the oscillating droplet (P0 = 0, constant '
                 'interface set) is bit-identical under snapshot, volume and '
                 'adopt over the full 2D and 3D horizons',
                 phases='multi'),
        ),
    ),
    # ------------------------------------------------------------------
    # forces
    # ------------------------------------------------------------------
    MethodAxis(
        name='curvature_path', title='Interface curvature / surface-tension stencil',
        group='forces', default='integrated', applies_to='multi',
        control='curvature_path= on multiphase_dudt_i (dudt partial); bound '
                'by SolverMethods.dudt_fn, which every multiphase setup '
                'calls (setup_oscillating_droplet(methods=) since laneM; '
                'setup_dam_break_multiphase, setup_electrolysis_bubble, '
                'setup_fritz_dynamics and setup_shearing_plate_droplet since '
                'laneW, 2026-10-05): the value on a preset is applied, not '
                'only recorded (test_methods.py::TestSetupsBuildFromMethods)',
        notes='laneM 2026-10-05 (' + _LANE + 'laneM-curvature-path.md). The '
              "value 'stokes' (2026-05-27 Probe 2: the conormal boundary "
              'integral of the interface over the barycentric dual cell, '
              'integrated_hndA_i_interface, 2D aliasing integrated) was '
              'REMOVED: on a piecewise-linear surface the integral of the '
              'conormal along the two dual segments inside a triangle is '
              'n_T x (x_k - x_j) / 2 whatever the interior point, i.e. the '
              'gradient of the triangle area, which is the cotangent form; '
              'measured equal to integrated to 6.3e-16 (static 3D), 1.0e-15 '
              'at every force evaluation of 20 moving steps (dual_only and '
              'delaunay) and after a jitter + Delaunay rebuild that changes '
              'the interface triangles, exactly 0 in 2D, at 3.5x the cost in '
              '3D (0.39 against 0.11 ms per vertex, 0.538 against 0.507 s per '
              'step of the 2/2 run); full 2D run bit-identical to the '
              'baseline, full 3D run l2 0.2481144314795641 / tail '
              '0.08417379643261974 against 0.24811443136179492 / '
              '0.0841737962816189 (4.7e-10 / 1.8e-9 relative, inside the '
              '1.3e-9 / 3.8e-9 that a 1e-15 shift of the free vertices moves '
              'the same run by: protocol rule 8, two seeds). The '
              'reference integral is kept '
              'in cases_dynamic/oscillating_droplet/diagnose_curvature_path.py'
              ' (stokes_reference) so the equality can be re-measured; the '
              'coordinate-keyed cache that audit T2 found (HC._interface_x_to_v) '
              'went with the path.',
        options=(
            _opt('integrated', '2D: exact piecewise-linear FTC gamma*(t_next - t_prev) '
                 '(surface_tension_force_2d); 3D: cotangent/Heron '
                 'hndA_i_interface on the interface sub-mesh', 'validated',
                 'ddgclib/operators/multiphase_stress.py:_interface_surface_tension',
                 'all pins. The 3D apex cache HC._interface_edge_to_apex was '
                 'never invalidated (audit 2026-09-25 T1); FIXED in laneI '
                 '(cleared when the interface triangle set changes, '
                 'test_interface_cache_invalidation.py). laneI also showed the '
                 'droplet runs never flip interface triangles, so every pinned '
                 '3D score (dual_only, delaunay, delaunay+remap) is bit-identical '
                 'before/after the fix. laneM 2026-10-05: moving-mesh guard per '
                 'value and dimension (test_curvature_path.py: the force bound '
                 'by the preset after 3 steps + jitter + Delaunay rebuild equals '
                 'a fresh evaluation with the apex cache dropped); it is the '
                 'gradient of the discrete interface area (equal to the Stokes '
                 'conormal integral to 1e-15 on moving meshes, see the notes)',
                 dims=(2, 3), phases='multi'),
            _opt('csf_dual', 'Magnitude of the integrated stencil redirected along '
                 'the dual-face normal S_inner', 'measured-worse',
                 'ddgclib/operators/multiphase_stress.py:_csf_dual_surface_tension',
                 'laneM 2026-10-05 (every arm preset.replace(curvature_path='
                 "'csf_dual'), diagnose_curvature_path.py). Direction off the "
                 'FTC / cotangent force by up to 2.3 deg (2D static floor), 7.5 '
                 'deg (2D perturbed), 6.9 / 10.0 deg (3D static / perturbed), '
                 '4.3 deg (2D) and 7.9 deg (3D) along 20 moving steps, the '
                 'magnitude identical by construction; A.5.b floors 2D '
                 '2.2711535e-03 against 2.2716938e-03, 3D 7.2744148e-05 against '
                 '7.2741339e-05; full 2D droplet (oscillating_droplet_2D) l2 '
                 '0.2041112129331814 / tail 1.0252046890273294 against '
                 '0.17439096487276182 / 0.9998871416222597 (+17 %, KE grows '
                 'in the second half), full 3D (oscillating_droplet_3D) l2 '
                 '0.2784903890745515 / tail 0.08567541803104081 against '
                 '0.24811443136179492 / 0.0841737962816189 (+12 % / +1.8 %); '
                 '6x (2D) to 41x (3D) the cost per '
                 'vertex. Moving-mesh guard in test_curvature_path.py. '
                 'laneD 2026-12 re-measure (workstation, full outer mesh): '
                 '2D l2 0.2041112129331864 / tail 1.02520 against 0.17439 / '
                 '0.99989, 3D 0.2784903890507905 / 0.08568 against 0.24811 / '
                 '0.08417: worse on all four. laneE 2026-12-04 (3D droplet '
                 'on its default shape since that date, '
                 'perturbation=legendre): 0.14592803729895854 / '
                 '0.1516300739332938 against the pin 0.10102577175913009 / '
                 '0.1500827821684199 (+44 % / +1.0 %; quarter means +0.090, '
                 '+0.025, -0.208, -0.145): worse on both',
                 dims=(2, 3), phases='multi'),
        ),
    ),
    MethodAxis(
        name='pressure_flux', title='Pressure flux across the dual faces',
        group='forces', default='centred', applies_to='single',
        control='pressure_flux= on dudt_i / stress_force (dudt partial); '
                'registry operators.stress.pressure_flux_methods',
        notes='Added 2026-09-26 (capillary_rise_energy_grad). The multiphase '
              'force has its own axis, pressure_force (laneF, 2026-12).',
        options=(
            _opt('centred', 'Face-average -1/2 (p_i + p_j) A_ij: exact volume '
                 'gradient at uniform p (linear precision), no dissipation; '
                 'BLIND to the checkerboard density/pressure mode (the '
                 'face average of an alternating field is uniform)', 'validated',
                 'ddgclib/operators/stress.py:pressure_flux',
                 'every pinned case; capillary_rise static check: half-cell '
                 'closure 4e-15 (run_free_surface_static_check.py). laneH: the '
                 'linear precision is that of the face areas it reads (axis '
                 'edge_area_source): exact in 2D where the dual cell closes, '
                 'and with the 3D p_ij ring; with the 3D batch_e_star cache the '
                 'force of a linear pressure is off by 0.4 % on the builder '
                 'cylinder and by 1.3 % (median) / 21 % (max) on a jittered one, '
                 'and the developing pipe picks up radial velocity (6.3e-3 = '
                 '0.03 U_max; l2 0.0821 against 0.0566 with simplex_gradient: '
                 'diagnose_poiseuille.py arms3d, refinement 1, 600 steps, '
                 'results/laneH/arms3d*.json). Until laneT that l2 was 0.0811, '
                 '0.0821 or 0.1107 depending on the process; it is '
                 '0.08211494566330206 in every interpreter since, and a 1e-15 '
                 'shift of the interior vertices moves it between 0.079 and '
                 '0.169 (8 seeds): the arm is chaotic, quote it with that '
                 'spread. laneQ 2026-10-05: on the exact faces '
                 '(edge_area_source=p_ij_simplex) the same arm gives l2 '
                 '0.056658 and radial velocity 2.5e-17, i.e. the result of the '
                 'simplex_gradient volume form, at 44 s against 58 s',
                 phases='single'),
            _opt('acoustic-riemann', 'Lagrangian Godunov contact pressure '
                 'p* = 1/2 (p_i + p_j) - 1/2 rho_f c_f (u_j - u_i).n: momentum '
                 'conserving, zero for rigid translation, damps normal velocity '
                 'jumps; numerical bulk viscosity ~ rho c |d| on compressive '
                 'modes (low-Mach caveat). Needs an EOS pressure_model',
                 'measured-worse',
                 'ddgclib/operators/stress.py:pressure_flux_riemann',
                 'capillary_rise dynCA A/B 2026-09-26 (energy_grad README 5.6b): '
                 'with c_s = 10 u_ref the numerical viscosity rho c dx ~ 0.5 Pa s '
                 'is 700x mu; the column barely flows (smoke L2 0.53 vs 0.075 '
                 'centred + density diffusion; quiescent column drains as with '
                 'centred but the driven rise is lost). Correct for acoustic '
                 'velocity noise, wrong tool at low Mach; the density-diffusion '
                 'axis is the one to use. Unit tests: antisymmetry, rigid '
                 'translation, dissipativity (test_pressure_flux_stabilisation.py)',
                 phases='single'),
            _opt('simplex_gradient', 'Volume form: minus the integral over the '
                 'dual cell of the gradient of the piecewise-linear pressure, '
                 'F_i = -sum_T |T| / (dim + 1) grad(p)_T. Exact for a linear '
                 'pressure on any simplicial mesh and independent of the dual '
                 'face areas; zero for a uniform pressure at every vertex, hull '
                 'included (an open cell feels NO ambient pressure). Needs '
                 'HC._simplices', 'opt-in',
                 'ddgclib/operators/stress.py:pressure_force_simplex_gradient',
                 'laneH 2026-10-01. Force of a linear pressure exact to 1e-15 at '
                 'every vertex, hull included, on jittered Delaunay meshes in 2D '
                 'and 3D (test_simplex_gradient_flux.py). Preset '
                 'hagen_poiseuille_3D (prescribed pressure): largest radial '
                 'velocity in the window 2.6e-18 against 6.3e-3 with centred '
                 'on the e_star cache and 1.26e-5 with centred on the '
                 'p_ij ring (custom wrapper, 2.9x the wall time); l2 from the '
                 'developed profile 0.0566 / 0.0821 / 0.0566 '
                 '(refinement 1, 600 steps, diagnose_poiseuille.py arms3d). '
                 'Every arm is bit-identical from process to process since '
                 'laneT (2026-10-02). Before, the two centred arms were not: '
                 'over 9 processes the cache arm gave l2 0.08211 in 7 and '
                 '0.08111 in 2, the ring arm radial velocity 1.26e-5 in 6 and '
                 '3.65e-4 in 3. In 2D it reproduces centred '
                 '(l2 1.1998e-2 in both arms). LIMITS: not run with an EOS; not '
                 'for a free surface that the pressure should push outwards; '
                 'not a sum of pairwise antisymmetric fluxes',
                 dims=(2, 3), phases='single'),
        ),
    ),
    MethodAxis(
        name='pressure_force', title='Pressure part of the multiphase force',
        group='forces', default='centred', applies_to='multi',
        control='pressure_force= on multiphase_dudt_i / '
                'multiphase_stress_force (bound by SolverMethods.dudt_fn '
                'when not the default)',
        notes='laneF 2026-12-07 (' + _LANE + 'laneF-energy-gradient-pressure.md). The '
              'stored compression energy of a multiphase state is E_c = sum_jk '
              'm_jk e_k(rho_jk), rho_jk = m_jk / (c_k V_jk), de_k / drho = p_k / '
              'rho^2; its exact gradient is -sum_jk p_jk dV_jk / dx_i. Under '
              'split_method=neighbour_count V_jk = f_jk V_j with fractions '
              'that are counts on the connectivity (no dependence on the '
              'positions) and V_j the barycentric dual volume, so the '
              'gradient is sum_T P_T grad_i |T|. SolverMethods refuses '
              'energy_gradient with another split, under '
              'connectivity=periodic, in 1D and on a single-phase '
              'configuration. The single-phase counterpart of this axis is '
              'pressure_flux.',
        options=(
            _opt('centred', 'Face-average flux -1/2 (p_ik + p_jk) A_ij^(k) of '
                 'every per-phase sub-face (edge_phase_area_fractions; the '
                 'multiphase counterpart of pressure_flux=centred). With '
                 'uniform phase pressures it acts on interface vertices '
                 'only, as the pressure jump on the cut of the dual cell',
                 'validated',
                 'ddgclib/operators/multiphase_stress.py:'
                 'multiphase_stress_force',
                 'every multiphase pin. NOT the gradient of the compression '
                 'energy the EOS stores (laneP section 6, laneF 2026-12-07): '
                 'with uniform phase pressures it is 1.98 to 2.00 times that '
                 'gradient on a 2D interface vertex (3D 2/2: 1.35 to 2.44) and '
                 'zero on the first bulk row where the gradient is 0.27 to '
                 '0.32 of the interface force; over a droplet run with the '
                 'projection at the first call only its work is -0.264 E0 '
                 'against +0.093 stored (2D 3/3, connectivity kept; 3D 2/2: '
                 '-0.802 / +0.270). It is the sharp pressure jump on the '
                 'interface row, which the surface tension balances there: '
                 'the reference force of force_balance is a residual under '
                 'it (sum of magnitudes 0.083 of the Laplace force in 2D '
                 '3/3, 0.271 in 3D 2/2). Kept as the default by laneF', phases='multi'),
            _opt('energy_gradient', 'Minus the gradient of the compression '
                 'energy the per-phase EOS stores: F_i = sum_jk p_jk dV_jk / '
                 'dx_i = sum_{T contains i} P_T grad_i |T|, P_T the mean over '
                 'the vertices of T of the sub-volume weighted cell pressure '
                 '(split_method=neighbour_count only). No dual face is read; '
                 'the forces of every simplex sum to zero; a phase pressure '
                 'jump acts on the interface vertices AND on the first bulk '
                 'row on either side; flat simplices are left out. Needs '
                 'HC._simplices', 'measured-worse',
                 'ddgclib/operators/multiphase_stress.py:'
                 'pressure_force_energy_gradient',
                 'laneF 2026-12-07 (' + _LANE + 'laneF-energy-gradient-pressure.md). '
                 'EXACT: force against the central difference of sum p V 4e-13 '
                 'of the largest force in 2D and 3D, against that of the Tait '
                 'energy 4e-07 / 7e-07; all forces sum to zero (1e-12); equal '
                 'to the centred flux and to -grad(p) V_i for uniform and '
                 'linear pressure away from the wall '
                 '(ddgclib/tests/test_pressure_energy_gradient.py). BUDGET '
                 '(oscillating droplet, force balance, projection at the '
                 'first call only, diagnose_lane_p_budget.py): pressure work '
                 '+ stored energy -2.15e-05 E0 in 2D 3/3 (centred -0.171; '
                 '-1.07e-05 at half the time step) and -1.54e-04 in 3D 2/2 '
                 '(centred -0.531). ACCURACY, l2 / l2 two-fluid, centred -> '
                 'this option (arms fb_p2[_eg], fb_p1000[_eg] of '
                 'diagnose_lane_d_arms.py): 2D 3/3 cadence 2 0.05418 / '
                 '0.06441 -> 0.0462346719545105 / 0.05652153506398356, first '
                 'call only 0.04919 / 0.05883 -> 0.038134618300497275 / '
                 '0.04755633954962081; 2D 4/4 0.06172 / 0.07164 -> 0.05529 / '
                 '0.06524 and 0.05929 / 0.06879 -> 0.05025 / 0.05958 (late '
                 'error -0.094 -> -0.081 and -0.108 -> -0.097 at cadence 2: '
                 'the over-decay stays); 3D 2/2 cadence 2 0.11753 / 0.13870 '
                 '-> 0.1325080837693598 / 0.16117049773867076, first call '
                 'only 0.11811 / 0.13890 -> 0.18645 / 0.21389; 3D 3/3 '
                 'cadence 2 0.03947 / 0.04743 -> 0.058920454952627134 / '
                 '0.0725867819949445. Gate: fails check (ii) against fb_p2 '
                 'in 2D (tail deviation -0.116 against -0.093) and in 3D '
                 '(-0.177 against -0.084). WHY: the split spreads an '
                 'interface cell over both phases, so half the pressure jump '
                 'acts on the interface row and a quarter on each '
                 'neighbouring bulk row, while the surface tension acts on '
                 'the interface row: the reference force of force_balance '
                 'is 0.998 (2D) / 0.902 (3D) of the Laplace force in sum of '
                 'magnitudes (centred 0.083 / 0.271), and without the '
                 'balance the unperturbed droplet has KE max 0.208 E0 in 2D '
                 'and 1.99 in 3D (centred 0.015 / 0.85). cube_to_droplet '
                 'jump error: 2D +13.56 % (centred +6.99 %), 3D +59.46 % '
                 '(+9.86 %). 3D: a coplanar tetrahedron is a kink of the '
                 'stored energy (140 of 2540 at 2/2); the force takes the '
                 'side of its round-off determinant; leaving flat simplices '
                 'out opens the budget by 0.105 E0 (tried, removed). Not '
                 'adopted anywhere', dims=(2, 3), phases='multi'),
        ),
    ),
    MethodAxis(
        name='viscous_flux', title='Viscous flux across the dual faces',
        group='forces', default='two_point', applies_to='single',
        control='viscous_flux= on dudt_i / stress_force (dudt partial); '
                'registry operators.stress.viscous_flux_methods',
        notes='Added 2026-10-01 (laneH). Same barycentric dual faces in both '
              'values; they differ in the velocity gradient put on a face. The '
              'multiphase force hard-codes the two-point flux.',
        options=(
            _opt('two_point', 'Face gradient from the two cell values along the '
                 'edge: (mu / |d_ij|) (u_j - u_i) (d_hat . A_ij)', 'validated',
                 'ddgclib/operators/stress.py:viscous_flux',
                 'every pinned case; Poiseuille equilibrium residual 1e-13 on '
                 'the symmetric refined-square mesh (test_stress.py). laneH '
                 '2026-10-01: NOT linearly precise without a symmetric edge '
                 'stencil. Residual of a LINEAR velocity field, in units of '
                 'G Vol of the Poiseuille problem (median / max): 0.64 / 2.6 on '
                 'a jittered sheared 2D Delaunay mesh at refinement 3, 1.41 / '
                 '5.2 at refinement 4 (it grows like 1 / h), 0.20 on the '
                 'unjittered 3D builder cylinder, 0.28 / 0.84 on a jittered one '
                 '(diagnose_poiseuille.py static). Developing Poiseuille flow '
                 'on the moving mesh does not reach the profile: 2D l2 0.26 '
                 '(u_max 0.189 against 0.150; simplex_gradient 0.012), 3D 0.53 '
                 '(0.276 against 0.200; 0.057); at Re 10 the transverse '
                 'velocity grows from round-off (l2 1.0, 26 vertices outside '
                 'the walls). Its edge weight d_ij . A_ij inherited the '
                 'orientation defect of the 2D area vector until laneO '
                 '(axis area_orientation)',
                 phases='single'),
            _opt('simplex_gradient', 'Gradient of the piecewise-linear velocity '
                 'on each primal simplex, integrated over the dual faces: '
                 'F_i = mu sum_T G_T . a_iT, a_iT = -|T| grad(phi_i) (the '
                 'cotangent weights in 2D). Linearly precise on any simplicial '
                 'mesh, pairwise antisymmetric, negative semi-definite. Needs '
                 'HC._simplices', 'opt-in',
                 'ddgclib/operators/stress.py:viscous_force_simplex_gradient',
                 'laneH 2026-10-01. Residual of a linear velocity field 1e-15 '
                 'on the meshes where two_point has 0.2 to 5; equal to the '
                 'cotangent weights in 2D; momentum and dissipation tested '
                 '(test_simplex_gradient_flux.py). Presets hagen_poiseuille_2D / '
                 '_3D: the developing flow reaches the developed profile to l2 '
                 '1.09e-2 (2D shipped run: Re 10, refinement 2, 478 vertices, '
                 't = 120 s) and 1.99e-2 (3D: Re 2, refinement 2, 928 vertices, '
                 '16-sided pipe). The 2D error falls by about 3 per refinement: '
                 '1.08e-2, 3.6e-3, 1.34e-3 at refinement 1, 2, 3 on the regular '
                 'rows (t = 10 s); 3.3e-2, 1.1e-2, 3.4e-3 on the sheared rows '
                 '(t = 60 s). The nodal '
                 'residual of the exact quadratic profile is NOT small on an '
                 'irregular mesh (median 0.05 to 0.07 of G Vol: Galerkin P1, '
                 'the solution error is what converges). LIMITS: a simplex '
                 'with |T| <= 1e-3 l_min^dim is left out (flat simplices have '
                 'no gradient), which breaks linear precision at its vertices '
                 'if they are interior: none in the 2D run, in the 3D run a '
                 'flat tetrahedron of four free vertices of equal radius (a '
                 'planar rectangle between two cross-sections) in 2 of 600 '
                 'steps; a hull vertex is coupled to whatever the convex-hull '
                 'fill connects it to, so integrated vertices must not be on '
                 'the hull (PeriodicInletBufferedBC); explicit stability as '
                 'for two_point; not run with an EOS or multiphase. '
                 "2026-12-07: allowed under connectivity='periodic': the seam "
                 'simplices are read with minimum-image edge vectors '
                 '(stress._simplex_fan); on a jittered x-periodic channel the '
                 'force of every cell equals that of the same cell in the '
                 'triangulation unrolled onto three boxes to 1e-13 and a '
                 'linear field gives zero to 1e-14 (test_periodic_simplex_'
                 'gradient.py). Before, a seam cell of a linear field carried '
                 '0.048 (mu |grad u| h about 0.08) and the benchmarks/dynamic '
                 'shear wave decayed 1.54 to 1.60 times too fast. Shear-flow '
                 'cases: cases_dynamic/shear_verification (step bound: axis '
                 'viscous_dt_factor)',
                 dims=(2, 3), phases='single'),
            _opt('two_point_voronoi', 'Two-point formula on the circumcentric '
                 '(Voronoi) faces: (mu / |d_ij|) (u_j - u_i) |S^V_ij|, the '
                 'signed face summed over the simplices around the edge from '
                 'their circumcentres; pressure and parcel volumes stay '
                 'barycentric. Linearly precise on any simplicial mesh, equal '
                 'to simplex_gradient in 2D, the circumcentric diagonal Hodge '
                 'star (not P1) in 3D. A negative weight on an interior edge '
                 '(not Delaunay) is kept and warned once per connectivity; a '
                 'hull edge gets the part of its Voronoi face inside the mesh. '
                 'Needs HC._simplices', 'opt-in',
                 'ddgclib/operators/stress.py:viscous_force_two_point_voronoi',
                 '2026-12-07 (test_voronoi_viscous_flux.py): 3D weights equal '
                 'the scipy Voronoi ridge areas to 1e-9; linear field 1e-13 at '
                 'every interior vertex (also at the flat tetrahedra of the '
                 'builder cylinder, where the signed pieces vanish); 2D equals '
                 'the cotangent force to round-off. Integrated benchmark '
                 '(benchmarks/results/integrated/force_operators_dim{2,3}_'
                 '2026-12-07_voronoi.json, fig/integrated_voronoi_viscous.png): '
                 '3D linear field at most 3e-15 of the gross flux at the '
                 'interior cells of symmetric, jittered, solver-retopology and '
                 'advected meshes (3 levels), also at the 12 cells at zero-'
                 'volume tetrahedra where simplex_gradient is 6e-2 off; '
                 'quadratic field against the Voronoi cell exact on the '
                 'symmetric mesh, median 2e-2 jittered. Solution level '
                 '(cases_dynamic/viscous_decay_3D, 25 % jittered Delaunay mesh '
                 'at rest): nodal L2 error second order (1.94; simplex_gradient '
                 '2.2, two_point 0.46), 5.0e-4 at h = 1/20 (3.2e-4, 3.9e-3); '
                 'critical explicit step 0.094 to 0.20 h^2 / nu against 0.0094 '
                 'to 0.092 for simplex_gradient; 1.4 times its cost per force '
                 'evaluation. Not run on a moving mesh or periodic',
                 dims=(2, 3), phases='single'),
        ),
    ),
    MethodAxis(
        name='area_orientation', title='Sign rule of the 2D dual face vector',
        group='forces', default='primal_edge',
        control='area_orientation= on dudt_i / stress_force and '
                'multiphase_dudt_i / multiphase_stress_force (dudt partial, '
                'bound only when not the default) -> '
                'stress.dual_area_vector(orientation=); 2D only, the 3D '
                'sources and the 1D sign ignore it; operators that read '
                'dual_area_vector outside the force (density_diffusion_step, '
                'scalar_gradient_integrated, the csf_dual curvature path) '
                'always use the default. Reaches every case force since '
                'laneW (2026-10-05): the droplet, dam-break (both phases), '
                'electrolysis (+ Fritz) and shearing-plate setups build their '
                'force with SolverMethods.dudt_fn (recorded = applied)',
        notes='Added 2026-10-05 (laneO). The 2D dual face of an edge is the '
              'segment between the two dual vertices (barycentres, or '
              'barycentre and edge midpoint on the hull) the endpoints share; '
              'its normal has magnitude |segment| and the axis fixes its sign. '
              'The defect was found by laneH (2026-10-01) and left in place '
              'because the fix moves the pinned numbers of lanes L, R and P; '
              'laneO fixed it and re-pinned them.',
        options=(
            _opt('primal_edge', 'A_ij . (x_j - x_i) > 0: the normal of the dual '
                 'segment on the side of x_j. Exact for any valid pair of '
                 'triangles (A_ij . d_ij = (2/3) (|T_left| + |T_right|)) and '
                 'for a hull edge ((2/3) |T|); A_ij = -A_ji and the cell of an '
                 'interior vertex closes on every mesh',
                 'validated',
                 'ddgclib/operators/stress.py:_orient_2d',
                 'laneO 2026-10-05: on the laneH mesh (sheared 0.3, jitter 0.2, '
                 'refinement 3, reconnected) 0 of 806 vectors against their '
                 'edge, closure of every interior cell 2.8e-17, antisymmetry '
                 'exact, equal to the simplex-cache reference '
                 'simplex_area_vectors to 1e-16 (dual_midpoint: 6 flipped, '
                 'closure 0.23, linear-pressure force off by 17.6 V |g|); '
                 'also on the disk builder mesh (4 flipped at setup under '
                 'dual_midpoint) and in the periodic branch. Every 2D pin that '
                 'had a flipped vector was re-measured and re-pinned '
                 '(test_frozen_set.py, test_single_phase_remap.py, '
                 'test_material_delaunay.py, test_case_hagen_poiseuille.py '
                 'two-point arm; see the laneO log for old -> new); the droplet, '
                 'dam-break and hydrostatic pins never read a flipped vector '
                 'and are bit-identical. Tests: test_area_orientation.py, '
                 'test_simplex_gradient_flux.py (the former strict xfail)',
                 dims=(1, 2, 3)),
            _opt('dual_midpoint', 'The vector points away from x_i as seen from '
                 'the midpoint of the dual segment (the rule before laneO). '
                 'Flipped when the two triangles at the edge subtend more than '
                 '180 degrees at x_i (x_i inside the triangle of the three '
                 'other vertices): the vector then points AGAINST its edge, the '
                 'cell does not close and the pressure and viscous fluxes of '
                 'that face act backwards. Kept so that the numbers pinned '
                 'before 2026-10-05 can be reproduced',
                 'broken',
                 'ddgclib/operators/stress.py:_orient_2d',
                 'laneH 2026-10-01 (found), laneO 2026-10-05 (measured): census '
                 'of the fast suite before the fix 2341 flipped vectors of '
                 '1.17e6 2D calls in 8 tests (laneL HP2D reproducer 737 / 431, '
                 'HP2D two-point arm 354, density-diffusion pair-order test 280, '
                 'laneR bare-Delaunay instability test 272, HP2D preset pin 252 '
                 'at inlet-buffer vertices only, test_material_delaunay convex '
                 'arm 9, the xfail 6); along the runs: 2D droplet with remap, '
                 'dual_only, dam break, electrolysis, hydrostatic 2D (fixed '
                 'connectivity, remap, density diffusion): 0 flipped vectors; '
                 'bare-Delaunay 2D droplet (refinement 2, 300 steps): 454 '
                 'flipped vectors in 109 of 300 evaluations from step 168 on; '
                 'laneR bare box: 272 from step 33, the KE had doubled at step '
                 '1 already (the laneK instability does not come from it). '
                 'Reproduces every pre-laneO pin through '
                 'preset.replace(area_orientation="dual_midpoint") (tested in '
                 'test_area_orientation.py). '
                 'laneD 2026-12: the 2D droplet preset (delaunay + remap) '
                 'full run is bit-identical under both rules (l2 '
                 '0.17439096487275688): it reads no flipped vector; only its '
                 'bare-Delaunay arm does',
                 dims=(2,)),
        ),
    ),
    MethodAxis(
        name='face_closure',
        title='Sub-face whose phase is present at neither end',
        group='forces', default='renormalise', applies_to='multi',
        control='face_closure= on multiphase_dudt_i / multiphase_stress_force '
                '(dudt partial, bound by SolverMethods.dudt_fn only when not '
                'the default); every multiphase setup builds its force that '
                'way since laneW',
        notes='edge_phase_area_fractions splits a dual face between the '
              'phases by the interface TAGS (a 50/50 interface edge, a chord '
              'by the shared bulk neighbours); the force keys phase presence '
              'at the two ends on the per-phase SUB-VOLUME. The two disagree '
              'when a flip leaves an interface vertex without a bulk '
              'neighbour of one of its tagged phases (split_method='
              'neighbour_count reads a zero sub-volume there; the simplex '
              'split does not). This axis says what happens to the sub-face '
              'then.',
        options=(
            _opt('skip', 'The sub-face is dropped from both sides (symmetric, '
                 'no flux), which leaves the cell OPEN by frac * A_ij: the '
                 'absolute pressure acts on the gap, F = P0 * frac * A_ij',
                 'broken',
                 'ddgclib/operators/multiphase_stress.py:multiphase_stress_force '
                 '(the `continue` of the per-phase loop)',
                 'audit 2026-07-02 (docs_temp/audit/multiphase-momentum.md) '
                 'rated it latent: 0 firings on the clean droplet fixtures. '
                 'laneF 2026-10-05 (diagnose_sliver_ejection.py --replace '
                 'phase_ledger=volume at alpha_art 0.2): it fires at the flip '
                 'of step 1427 on the two interface vertices of the liquid toe '
                 'that lost their last bulk liquid neighbour: the 50/50 '
                 'interface-edge face between them has its liquid half '
                 'dropped at both ends, closure sum frac*A = (-9.7e-5, '
                 '-4.87e-3) m, F = 101326 Pa * 4.87e-3 = 493.6 N on 1.58e-4 '
                 'kg (|a| 3.1e6 m/s^2, |u| 394 m/s in one step). With the '
                 'snapshot ledger the same two cells carried their stranded '
                 '0.04 kg of liquid, so the air hole ejected first and this '
                 'face was the second mechanism of the same flip. '
                 'laneD 2026-12: bit-identical to renormalise on the '
                 'oscillating droplet (2D and 3D full horizons; P0 = 0 and '
                 'no vertex with a missing phase)',
                 phases='multi'),
            _opt('renormalise', 'The share of a sub-face whose phase is '
                 'present at neither end goes to the listed phases that are '
                 'present at either end (fractions renormalised to 1), so '
                 'every cell closes: sum_k frac_k A_ij = A_ij on every edge. '
                 'The function returns the fractions unchanged when nothing '
                 'is dropped, so it is bit-identical wherever skip never '
                 'fired',
                 'validated',
                 'ddgclib/operators/multiphase_stress.py:_close_fractions',
                 'laneF 2026-10-05, DEFAULT. Every fast and slow pin unchanged '
                 '(skip never fired on them), the full 2D and 3D droplet runs '
                 'reproduce their baselines, the shipped dam break is '
                 'bit-identical. With phase_ledger=volume it carries '
                 'dam_break_2D (refinement 3) at alpha_art 0.2 and 0.1 through '
                 'the horizon; with skip the alpha 0.2 run ejects at step 1427 '
                 '(|u| 394 m/s). At refinement 2 / alpha 0.1 (fast pin) skip '
                 'and renormalise differ from step 778 on (digests '
                 'f309a551f5823e64 against 9b5c0fbfcf25b88c)',
                 phases='multi'),
        ),
    ),
    MethodAxis(
        name='force_balance',
        title='Residual force of the reference state at rest',
        group='forces', default=None,
        control='SolverMethods.dudt_fn wraps the acceleration as a - '
                'v.F_ref / v.m (ddgclib.operators.force_balance.balanced_dudt); '
                'the setup calls SolverMethods.record_reference_force(HC, bV, '
                'dudt_fn, bc_set=, mps=) while the mesh is in the reference '
                'state at rest (one zero-force step of the configured '
                'integrator with dt = 0 applies the run\'s own retopology, '
                'then v.F_ref = m_i a_i is stored). Setups that call it: '
                'cases_dynamic/oscillating_droplet/src/_setup.py (the '
                'unperturbed droplet, before the perturbation is applied)',
        notes='laneQ 2026-12-07 (' + _LANE + 'laneQ-droplet-at-rest.md). A state '
              'that is an equilibrium of the continuous problem is not one '
              'of the discrete operators: its discrete force has a residual '
              'F_i^ref with the pattern of the mesh. The option integrates '
              'a_i = (F_i - F_i^ref) / m_i, so the reference state is an '
              'exact equilibrium of the scheme and the run is the DEVIATION '
              'from it. F_i^ref is a force (N) per vertex, fixed in the '
              'laboratory frame (v.F_ref; a vertex inserted later has none), '
              'recorded for every non-frozen vertex, bulk included (the fan '
              'cache leaves 6e-3 gamma R0 on bulk droplet vertices at 3D '
              'refinement 3/3). It must be recorded in the state the '
              'integrator evaluates the force in, i.e. AFTER the run\'s own '
              'retopology of the reference positions: in 3D the dual faces '
              'of the setup and of the run differ (force change 0.030 gamma '
              'R0 at 2/2 across the first retopology, 3e-14 across the '
              'second) and a reference recorded in the setup state leaves '
              'the droplet moving. '
              'record_reference_force restores the projection-cadence '
              'counter of mps, so the run starts at call 0. It is the '
              'residual of ONE state: a shape far from the reference or a '
              'changed interface vertex set is not balanced by it, and a '
              'case without a known state at rest has nothing to record. '
              'Not wired into the hydrostatic or capillary-rise setups: no '
              'case but the droplet calls record_reference_force, and '
              'SolverMethods.integrate raises when the option is set and no '
              'vertex carries v.F_ref.',
        options=(
            _opt(None, 'No correction: the discrete force as it is',
                 'validated',
                 'ddgclib/methods/_config.py:SolverMethods._balanced',
                 'Every pinned case except the 3D droplet default. On the '
                 'oscillating droplet the UNPERTURBED droplet moves under '
                 'it (laneR, laneS, laneQ; eps = 0 runs of the presets, in '
                 'units of the case amplitude eps R0 and of the free energy '
                 'E0 of the case perturbation): 3D 2/2 R_max +0.4245 / '
                 'R_min -0.9884 / KE max 1.0825 E0, 3D 3/3 R_max +0.96 '
                 '(laneR), 2D 3/3 +0.1254 / -0.1477 / 0.0151 E0. The '
                 'residual force behind it (diagnose_lane_q_rest.py '
                 'residual, the state after the first retopology): rms '
                 'radial part per interface vertex 0.0753 gamma R0 at 3D '
                 '2/2 and 0.0143 at 3/3, which is 2.9 and 2.2 times the '
                 'restoring force of the 5 % perturbation on a vertex; '
                 '0.0211 gamma in 2D at 3/3 (0.72 times) and 0.0073 at 4/4. '
                 'Its projection on the l = 2 mode is zero (1e-15: the '
                 'cube-sphere and the 2D mesh have no l = 2 harmonic), on l '
                 '= 0 it is 3 % of the surface tension sum, and the best '
                 'scalar pressure jump (3D 2/2: 8.89 Pa for 10) removes 8 % '
                 'of its rms: a pattern of the mesh (valence-4 vertices '
                 '-0.143, valence-8 +0.133, valence-6 -0.048 to +0.057 at '
                 '2/2), not an offset'),
            _opt('reference_residual', 'a_i = (F_i - F_i^ref) / m_i with '
                 'F_i^ref = the force of the reference state at rest, '
                 'recorded by the setup after the run\'s own retopology',
                 'validated',
                 'ddgclib/operators/force_balance.py:balanced_dudt, '
                 'record_reference_force; '
                 'ddgclib/methods/_config.py:SolverMethods.record_reference_force',
                 'laneQ 2026-12-07, THE 3D DROPLET DEFAULT (preset '
                 'oscillating_droplet_3D, with projection_every=2; the '
                 'default until then is oscillating_droplet_3D_unbalanced). '
                 'AT REST: the eps = 0 droplet stays within 1e-07 eps R0 in '
                 'R_max and R_min (the builder radii) with KE max below '
                 '1e-22 E0 and mass drift at most 2e-16 over the scored '
                 'horizon at 3D 2/2 and 3/3, with projection cadence 1, 2 '
                 'and 3 and without redistribution, and in 2D at 3/3 and '
                 '4/4 (acceptance 0.05 / 0.05 / 0.01 E0; '
                 'diagnose_lane_q_rest.py rest). A reference recorded in '
                 'the SETUP state instead leaves R_max +0.195 / R_min '
                 '-0.353 / 0.067 E0 at 3D 2/2. PERTURBED, 3D, shape '
                 'legendre, arms on the previous default '
                 '(diagnose_lane_d_arms.py fb*): with the every-step '
                 'projection l2 0.36324545246394424 / two-fluid '
                 '0.39359607821678594 at 2/2 and 0.38523969638626115 / '
                 '0.4161527161584767 at 3/3 (the over-decay that the bump '
                 'of the unperturbed droplet cancelled in the old pin '
                 '0.10103; laneR had 0.366 / 0.396 and 0.383 / 0.413 by '
                 'subtraction); with projection_every=2 0.11752792572331776 '
                 '/ 0.13869840170920134 at 2/2 and 0.03946970072743623 / '
                 '0.04743083076827058 at 3/3 (the previous default: 0.10103 '
                 '/ 0.09161 and 0.43832 / 0.40305), KE max 0.130 / 0.132 E0 '
                 'at 0.074 / 0.104 s (previous default 1.161 E0 at 0.011 '
                 's), regrowth 1.0000 on 1x and 2x, mass drift 2e-14. On 2x '
                 'at 2/2: 0.20525 / 0.16534. 2D (the option on the 2D '
                 'default, arm fb_p2): at rest as well, but l2 0.05418 / '
                 '0.06441 at 3/3 and 0.06172 / 0.07164 at 4/4 against the '
                 'default 0.03884 / 0.02306 and 0.03323 / 0.03970 (signed '
                 'late error -0.092 / -0.105 against +0.029 / -0.062): it '
                 'fails the 2D l2 rule on both meshes because the 2D pin is '
                 'the cancellation of +0.116 against -0.087 (laneS); NOT '
                 'the 2D default. Fast tests: '
                 'ddgclib/tests/test_force_balance.py'),
        ),
    ),
    MethodAxis(
        name='contact_line', title='Free-surface tension and contact-angle force',
        group='forces', default=None, applies_to='single',
        control='free_surface= on SolverMethods.dudt_fn (a '
                'ddgclib.operators.free_surface.FreeSurface built by the '
                'setup from gamma, theta and the wall / free / contact vertex '
                'sets); added to the stress acceleration as F / m like '
                'body_force',
        notes='laneI 2026-10-06 (' + _LANE + 'laneI-static-capillary-rise.md). '
              'The single-phase mesh has no second phase to carry a '
              'curvature stencil; surface tension and wall adhesion enter as '
              'the gradient of the capillary energy of the boundary facets '
              'of the simplex cache. The wall-normal part on a contact '
              'vertex is the wall reaction, discarded by AxialSlideBC.',
        options=(
            _opt(None, 'No free-surface tension: the free surface carries '
                 'the pressure of its open dual fan only (hydrostatic '
                 'column, dam break)', 'validated',
                 'ddgclib/methods/_config.py:SolverMethods.dudt_fn',
                 'every single-phase pin', phases='single'),
            _opt('energy_gradient', 'F_i = -d/dx_i [gamma A_free - gamma '
                 'cos(theta) A_wet] over the boundary facets: gamma '
                 '(t_next - t_prev) on a 2D surface vertex (the integrated '
                 'curvature normal), the cotangent mean-curvature normal in '
                 '3D, plus gamma cos(theta) per unit contact-line length '
                 'along the wall on a contact vertex (Young). Facets are '
                 'reread when the simplex cache changes', 'experimental',
                 'ddgclib/operators/free_surface.py:FreeSurface',
                 'laneI 2026-10-06, static capillary rise (water, r = 2 mm, '
                 'presets capillary_rise_static_2D / _3D, dual_only / '
                 'dual_only_bare). The force is the exact negative gradient '
                 'of the capillary energy to 1e-11 in 2D and 3D '
                 '(test_free_surface.py). 2D slit, refinement 2 (113 '
                 'vertices, 5 surface vertices), 300 t_ac, alpha_art 0.05: '
                 'from the flat meniscus the volume-averaged height settles '
                 'at +1.1e-4 of the compressible Young-Laplace reference '
                 '(max|u| 2.3e-6 m/s, max|a| 6.9e-8), from the pre-shaped '
                 'meniscus it creeps to +2.9e-3 (contact-line creep, max|u| '
                 '1.1e-4 still falling); refinement 3: laneI log section 4. '
                 'The discrete meniscus has its contact point 6 % below the '
                 'continuum one at refinement 2 (the first polyline edge '
                 'carries the whole contact angle). 3D octagonal tube '
                 '(refinement 1, 87 vertices), 100 t_ac: -1.1e-2 against the '
                 'force balance of the discrete cross-section (+7.1e-2 '
                 'against the round tube: the octagon has 8 % more '
                 'perimeter per area). Reconnecting arm (delaunay_material '
                 '+ conservative remap, 2D refinement 2, 300 t_ac): settles '
                 'in 40 t_ac without creep but 5.1e-2 too high (the '
                 'reconnection changes the mass budget of the band; '
                 'measured-worse for this case). Known limit: on a fixed '
                 'connectivity the slow circulation of the creeping '
                 'meniscus squeezes the cell under the apex (2D refinement '
                 '2, alpha 0.05: the interior vertex 9 um under the apex '
                 'at 250 t_ac, bursts of max|u| 1.5e-2 that die out; at refinement 3 '
                 'the same drift squeezes two interior cells and the run '
                 'blows up at 177 t_ac, while the flat start settles to '
                 '+3.0e-5 with max|a| 5.4e-8)',
                 dims=(2, 3), phases='single'),
        ),
    ),
    MethodAxis(
        name='density_diffusion', title='Gradient-corrected density diffusion',
        group='thermodynamics', default=None, kind='float', applies_to='single',
        control='density_diffusion= integrator kwarg (euler, symplectic_euler); '
                'needs pressure_model=EOS; case loops call '
                'operators.stabilisation.density_diffusion_step directly',
        notes='Added 2026-09-26. delta-SPH type mass flux on the dual faces; '
              'the cure for the checkerboard density mode that the centred '
              'pressure flux cannot see. Not available on rk45 / euler_adaptive.',
        options=(
            _opt(None, 'No density diffusion', 'validated',
                 'ddgclib/dynamic_integrators/_integrators_dynamic.py:symplectic_euler',
                 'every pinned case', phases='single'),
            _opt('delta>0', 'dm_i/dt = sum_j delta c0 |A_ij| [(rho_j - rho_i) - '
                 '1/2 (grad rho_i + grad rho_j).d_ij]: exactly mass conserving, '
                 'exactly zero on linear density fields (interior), no shear '
                 'viscosity; explicit stability delta < ~0.3 at acoustic CFL 0.4',
                 'opt-in',
                 'ddgclib/operators/stabilisation.py:density_diffusion_step',
                 'capillary_rise dynCA smoke (water R 0.5 mm, after the corner '
                 'fix): L2 0.26 -> 0.075 (delta 0.05) / 0.13 (0.1); 0.2-0.3 '
                 'over-smooth (capillary_rise_energy_grad README Section 5). '
                 'laneP: it does not cure the slow instability of the inviscid '
                 'hydrostatic column (no-slip 2D drop with the viscosity of '
                 'water exceeds c0 at 63 / 57 t_ac for delta 0.05 / 0.1, 64 '
                 'without)',
                 phases='single'),
        ),
    ),
    # ------------------------------------------------------------------
    # unresolved particles (ddgclib.dem.FluidParticleCoupler)
    # ------------------------------------------------------------------
    MethodAxis(
        name='particle_coupling', title='Fluid-particle momentum exchange',
        group='particles', default='one_way', applies_to='single',
        control='coupler= on SolverMethods.dudt_fn: two_way adds '
                'v.dem_feedback_force / v.m (the drag reaction written by '
                'FluidParticleCoupler.particle_to_fluid) to the fluid '
                'acceleration',
        notes='Added 2026-12-07 (single-phase solid + fluid manuscript, '
              'defect 2 of manuscripts/single_phase/06_gaps_and_plan/'
              'PLAN.md). The coupler writes the reaction -w_i D_p of the '
              'drag of particle p onto the vertices of the stencil its '
              'fluid velocity was interpolated from (inverse distance, '
              'sum w_i = 1), reset on every vertex each step. Order of the '
              'joint step: fluid_to_particle, particle_to_fluid, fluid '
              'step, dem_step(method="symplectic_euler"), all forces from '
              'the state at time n (ddgclib/dem/_coupling.py module '
              'docstring). Reaction on a frozen wall vertex goes to the '
              'wall. The pressure force of particle_pressure_force has no '
              'reaction (the point-particle fluid fills the particle '
              'volume). No particle-particle interaction through the fluid '
              'beyond the mesh flow (no lubrication, no near-field '
              'correction): the four-way extensions are not implemented.',
        options=(
            _opt('one_way', 'The fluid does not feel the particles: the '
                 'reaction is written but not read', 'experimental',
                 'ddgclib/methods/_config.py:SolverMethods.dudt_fn',
                 'the coupler behaviour before 2026-12-07 (then the '
                 'reaction also accumulated over the steps). No shipped '
                 'case uses the coupler one-way; drag and interpolation '
                 'unit tests in test_dem_coupling.py',
                 phases='single'),
            _opt('two_way', 'a_i = F_stress_i / m_i + g + v.dem_feedback_force '
                 '/ m_i: the drag exchange conserves fluid + particle '
                 'momentum to round-off', 'opt-in',
                 'ddgclib/methods/_config.py:SolverMethods.dudt_fn',
                 '2026-12-07. test_dem_coupling.py::TestTwoWayMomentum: '
                 'sum m_i u_i + sum m_p v_p constant to 1e-15 relative over '
                 '20 joint steps (2D box, EOS, no frozen vertex, both drag '
                 'updates); the reaction is reset each step. Case '
                 'cases_dynamic/settling_sphere (preset settling_sphere_3D)',
                 dims=(2, 3), phases='single'),
        ),
    ),
    MethodAxis(
        name='particle_drag_update', title='Drag update over one step',
        group='particles', default='explicit', applies_to='single',
        control='SolverMethods.particle_coupler -> FluidParticleCoupler('
                'drag_update=)',
        notes='Added 2026-12-07 (defect 4 of the PLAN). tau_p = m_p / c, '
              'c = 3 pi mu d (Stokes; times the Schiller-Naumann '
              'correction frozen over the step). For an unresolved '
              'particle tau_p / dt ~ 2 (rho_p / rho) (a / h)^2 is far below '
              'one, so the explicit update is unusable there.',
        options=(
            _opt('explicit', 'D = c (u_f - v) at time n, held over the step: '
                 'first order, stable only for dt < 2 tau_p (diverges as '
                 '|1 - dt / tau_p|^n)', 'experimental',
                 'ddgclib/dem/_coupling.py:FluidParticleCoupler.fluid_to_particle',
                 'test_dem_coupling.py::TestExponentialDrag (diverges at '
                 'dt = 10 tau_p); 12 % transient error at dt = tau_p / 2 '
                 '(manuscripts/single_phase/02_candidate_cases/REPORT.md '
                 'section 5)'),
            _opt('exponential', 'Closed form of m dv/dt = c (u_f - v) + F_o '
                 'with u_f and F_o = m g + F_p frozen over the step: v\' = '
                 'v_inf + (v - v_inf) exp(-dt / tau_p), v_inf = u_f + F_o / c; '
                 'the mean drag D = m (v\' - v) / dt - F_o goes to the '
                 'particle and -D to the fluid (pair momentum exact). Exact '
                 'relaxation toward a frozen fluid velocity for any dt; '
                 'contact forces are not part of F_o', 'opt-in',
                 'ddgclib/dem/_coupling.py:FluidParticleCoupler.fluid_to_particle',
                 '2026-12-07. test_dem_coupling.py::TestExponentialDrag: '
                 'single particle in a uniform stream at dt = 0.1, 1, 10 '
                 'tau_p equals u + (v0 - u) exp(-t / tau_p) to 1e-15; '
                 'TestTwoWayMomentum. Prototype: manuscripts/single_phase/'
                 '04_fluid_particle_system/src/coupled.py',
                 dims=(2, 3), phases='single'),
        ),
    ),
    MethodAxis(
        name='particle_pressure_force',
        title='Undisturbed pressure-gradient (buoyancy) force on a particle',
        group='particles', default=None, applies_to='single',
        control='SolverMethods.particle_coupler -> FluidParticleCoupler('
                'pressure_force=, body_force=)',
        notes='Added 2026-12-07 (defect 3 of the PLAN). body_force is the '
              'body force the fluid force carries (the body_force= of '
              'dudt_fn; SolverMethods.dudt_fn(coupler=) refuses a '
              'mismatch). The added-mass and Basset forces and the viscous '
              'part of the undisturbed stress are not modelled. The '
              'gradient includes the particle\'s own disturbance pressure '
              '(a self-force of relative size about (a / h)^dim-1).',
        options=(
            _opt(None, 'No pressure force: the particle feels m g only, so a '
                 'particle of fluid density sinks at g and the Stokes '
                 'settling velocity is rho_p / (rho_p - rho_f) too large',
                 'experimental',
                 'ddgclib/dem/_coupling.py:FluidParticleCoupler.fluid_to_particle',
                 'the coupler behaviour before 2026-12-07 (terminal velocity '
                 '1.67 x Stokes for glass in water, manuscripts/single_phase/'
                 '02_candidate_cases/REPORT.md section 5)'),
            _opt('pressure_gradient', 'F_p = -V_p (grad p + rho_f (g - g_f)): '
                 'grad p the least-squares gradient of the nodal pressure '
                 'over the drag stencil (exact for a linear field), g the '
                 'particle gravity, g_f the fluid body force. Fluid with '
                 'gravity: buoyancy of the hydrostatic pressure; fluid with '
                 'the reduced pressure (g_f = 0): -rho_f V_p g added here. '
                 'No reaction on the fluid', 'opt-in',
                 'ddgclib/dem/_coupling.py:pressure_gradient_at_particle',
                 '2026-12-07. test_dem_coupling.py::TestPressureForce: '
                 'F_p equals the exact surface integral -oint p n dS of a '
                 'linear pressure (1e-12); a particle of fluid density stays '
                 'at rest (|v| < 1e-12 g t) in a hydrostatic fluid and in a '
                 'reduced-pressure fluid, 2D and 3D. Case '
                 'cases_dynamic/settling_sphere',
                 dims=(2, 3), phases='single'),
        ),
    ),
    MethodAxis(
        name='particle_transfer',
        title='Weights that carry the fluid velocity to a particle and the '
              'drag reaction back',
        group='particles', default='idw', applies_to='single',
        control='SolverMethods.particle_coupler(kernel_radius=) -> '
                'FluidParticleCoupler(transfer=, kernel_radius=)',
        notes='Added 2026-12-07. The same weights w_pi interpolate u_f = '
              'sum_i w_pi u_i and spread the reaction -w_pi D_p, so the '
              'exchange conserves momentum to round-off and its power '
              '-D . (u_f - v) only dissipates. A point force on the mesh '
              'drives a flow that the particle samples again (self-induced '
              'velocity); its size is set by the width of the weights: '
              'about one mesh edge for idw, the kernel radius for kernel.',
        options=(
            _opt('idw', 'Inverse distance 1 / |x_i - x_p| over the n_nearest '
                 '(default 6) vertices, sum 1. Width about one mesh edge and '
                 'not smooth in x_p: the self-induced velocity is about '
                 '+0.95 d / h and depends on where the particle sits in its '
                 'stencil', 'experimental',
                 'ddgclib/dem/_coupling.py:_idw_stencil',
                 'the coupler behaviour before 2026-12-07. Settling sphere, '
                 'refinements 2 to 4, four places in the stencil: v_p / v_St '
                 '- 1 = A d / h + B d / L with A = 1.51 on a vertex and 0.95 '
                 'to 0.98 elsewhere, B = -1.84 to -1.98 against the continuum '
                 'wall term -1.962 (cases_dynamic/settling_sphere/results/'
                 'scaling_study.json, README section 1)'),
            _opt('kernel', 'Wendland C2 kernel W(|x_i - x_p| / R) of support '
                 'radius R (kernel_radius, a length independent of the mesh), '
                 'normalized with the dual volumes: w_i = W_i V_i / sum_j W_j '
                 'V_j. Partition of unity; for a linear field the error is the '
                 'discrete first moment of the weights (zero on a symmetric '
                 'stencil)', 'opt-in',
                 'ddgclib/dem/_coupling.py:kernel_stencil',
                 '2026-12-07. test_dem_coupling.py::TestKernelTransfer: sum w '
                 '= 1 to 1e-15, linear field exact on the symmetric stencil, '
                 'first moment 3.6e-4 R at R / h = 2.8 (2D) falling about 100 '
                 'times per halving of h; TestTwoWayMomentum with the kernel. '
                 'Settling sphere: the self-induced velocity becomes a / '
                 'a_eff plus a mesh residual, spread over three places in the '
                 'stencil 0.27 % (idw 2.2 %) at refinement 3, R = 2 h. Presets '
                 'settling_sphere_3D_kernel, falling_cloud_3D',
                 dims=(2, 3), phases='single'),
        ),
    ),
    MethodAxis(
        name='particle_self_correction',
        title='Removal of the particle\'s own disturbance from the fluid '
              'velocity it sees',
        group='particles', default=None, applies_to='single',
        control='SolverMethods.particle_coupler -> FluidParticleCoupler('
                'self_correction=)',
        notes='Added 2026-12-07. Derived, not calibrated: a force F spread '
              'with the normalized kernel W^ drives in unbounded Stokes flow '
              'a flow whose kernel average is M F, M = <1/r> / (6 pi mu), '
              '<1/r> = int int W^(x) W^(y) / |x - y| (the Oseen tensor '
              'averaged over directions is I / (6 pi mu r)); for Wendland C2 '
              '<1/r> = (1536 / 715) / R. The particle sees u_f* = u_f + M D; '
              'with D = c (u_f* - v) this is the drag coefficient c / (1 - '
              'c M) against the plain u_f, in both drag updates. The flow '
              'of the walls and of other particles is kept. Same-weight '
              'exchange unchanged (momentum to round-off, exchange power '
              '-c\' |u_f - v|^2).',
        options=(
            _opt(None, 'The particle sees the interpolated velocity, its own '
                 'disturbance included', 'experimental',
                 'ddgclib/dem/_coupling.py:FluidParticleCoupler.fluid_to_particle',
                 'the coupler behaviour before 2026-12-07'),
            _opt('regularized_stokeslet', 'u_f* = u_f + M D with the '
                 'unbounded self-mobility M of the kernel (3D, '
                 'particle_transfer=kernel); needs c M = a / a_eff < 1, '
                 'a_eff = 0.4655 R. Steady Stokes: over-corrects when the '
                 'kernel Reynolds number is not small or right after a '
                 'release', 'opt-in',
                 'ddgclib/dem/_coupling.py:kernel_self_mobility',
                 '2026-12-07. test_dem_coupling.py::TestKernelTransfer (<1/r> '
                 'by quadrature to 1e-9; terminal velocity (1 - c M) W / c '
                 'to 1e-12). Settling sphere (Re_R 3e-6), refinements 2 to 4, '
                 'R = 1.25 to 3.75 mm: within 1 % of the wall-corrected Stokes '
                 'velocity everywhere, 0.08 to 0.26 % at R >= 2 h '
                 '(refinements 3, 4); uncorrected 1.6 to 5.2 % (cases_dynamic/'
                 'settling_sphere/README.md section 2). Robinson et al. 2014 '
                 'water, Re_R = 12: -5.8 % (over-corrected)',
                 dims=(3,), phases='single'),
            _opt('regularized_oseenlet', 'As regularized_stokeslet with M '
                 'times the steady Oseen factor of the kernel at Re_R = '
                 'rho_f |F_o| R / (mu c) (slip of the drag-dominated '
                 'particle): 1 at Re_R -> 0, 0.85 at 1, 0.30 at 12.4; for '
                 'particles that outrun their disturbance', 'experimental',
                 'ddgclib/dem/_coupling.py:kernel_oseen_factor',
                 '2026-12-07. test_dem_coupling.py::TestKernelTransfer (factor '
                 'against adaptive quadrature at Re_R 12.4 to 2e-3). Robinson '
                 'et al. 2014 single particle in water at their h / d = 6, '
                 'kernel 12 d: +0.35 % +- 0.35 % against Stokes\' law (theirs '
                 '+0.2 % +- 0.8 %; uncorrected +3.0 %), -0.10 % +- 0.24 % at '
                 'h / d = 3; steady, so -2.2 % at '
                 '10 t_d (cases_dynamic/settling_sphere/robinson2014_sps.py)',
                 dims=(3,), phases='single'),
        ),
    ),
    # ------------------------------------------------------------------
    # dual geometry: resolved from the mesh, reported only
    # ------------------------------------------------------------------
    MethodAxis(
        name='dual_method', title='Dual vertex construction', group='dual geometry',
        default='barycentric', explicit=False,
        control='hard-coded compute_vd(HC, method="barycentric") in _retopologize',
        options=(
            _opt('barycentric', 'Dual vertices at simplex barycentres', 'validated',
                 'hyperct/ddg/_compute_dual.py:compute_vd'),
            _opt('circumcentric', 'Dual vertices at circumcentres (benchmarks only; '
                 'linear precision lost on jittered meshes)', 'opt-in',
                 'hyperct/ddg/_compute_dual.py:compute_vd',
                 'INTEGRATED_BENCHMARKS.md'),
        ),
    ),
    MethodAxis(
        name='dual_path', title='Dual construction path', group='dual geometry',
        default='simplex_aware', explicit=False,
        control='presence of HC._simplices (connect_and_cache_simplices at every '
                'Delaunay retopology; rebuild_simplex_cache_2d / _3d of the built '
                'connectivity in every domain builder, DomainResult.__post_init__)',
        options=(
            _opt('simplex_aware', 'Top-simplex cache drives compute_vd, '
                 'boundary_from_simplices, exact volumes', 'validated',
                 'hyperct/ddg/_retriangulation.py:connect_and_cache_simplices',
                 'commit 8321c71; test_simplex_aware_duals.py'),
            _opt('nn_walk', 'Legacy 1-skeleton (v.nn intersection) walk; ghost '
                 'K_{d+1} cliques on Delaunay meshes', 'dead',
                 'hyperct/ddg/_compute_dual.py (legacy branch)',
                 'docs/3d_simplex_aware_dual_fix.md'),
        ),
    ),
    MethodAxis(
        name='dual_volume', title='Dual cell volume source', group='dual geometry',
        default='simplex_exact', explicit=False,
        control='dim + HC._simplices + HC._vd_method + whether batch_e_star runs '
                '(stress.py:_use_exact_barycentric_volume, _retopologize step 5b)',
        options=(
            _opt('simplex_exact', 'Vol_i = (1/(d+1)) sum_{T contains i} |T| '
                 '(hyperct.ddg.simplex_dual_volumes / vertex_dual_volume)',
                 'validated',
                 'hyperct/ddg/_dual_volume.py',
                 '3D switch ON 2026-07-29 (laneA), floor re-pinned 7.274172e-05. '
                 'laneS (2026-10-01): the domain builders cache the simplices of '
                 'the connectivity they build, so SETUP reads this source too '
                 '(rectangle total 0.96875 -> 1.0, box 0.9167 -> 1.0, no volume '
                 'jump at the first retopology; test_builder_simplex_cache.py). '
                 'Shipped Hydrostatic_2D then settles (100 t_ac, |u| 3.0e-4) '
                 'instead of reaching 10 c0 at 6.9 t_ac; every pinned number is '
                 'bit-identical (the droplet meshes already carried a Delaunay '
                 'cache)'),
            _opt('fan_walk_3d', 'batch_e_star / v_star tetra fan sum; undercounts '
                 '1-4% interior, ~20% boundary', 'measured-worse',
                 'hyperct/ddg/_operators.py:batch_e_star(compute_volumes=True)',
                 'docs_temp/audit/dual-volume-3d.md. laneS: no builder mesh '
                 'reaches it any more (it gave the box builder 0.9167 of its '
                 'volume at setup); left for hand-built 3D complexes without a '
                 'simplex cache and for circumcentric duals', dims=(3,)),
            _opt('dual_cell_area_2d', 'Shoelace area of the 2D dual polygon '
                 '(circumcentric duals, or a hand-built 2D complex without a '
                 'simplex cache; builder meshes no longer reach it)', 'opt-in',
                 'hyperct/ddg/_dual_cell.py:dual_cell_area_2d',
                 'Was broken until laneS (laneK: boundary polygon without the '
                 'vertex itself, so the four corner cells were 4x too small, '
                 'rectangle total 0.96875, and a moving free-surface vertex got '
                 '1/4 of its own volume change; Hydrostatic_2D blew up with 0 '
                 'flips). FIXED in hyperct 2026-10-01: the half cell of a '
                 'boundary vertex is walked as an open chain and closed through '
                 'the vertex; it now equals the simplex rule at every vertex of '
                 'a kinked boundary to 1e-11 (hyperct test_dual_volume.py) and '
                 'the Hydrostatic loop run on it (driver variant fallback) '
                 'matches the simplex_exact run. Degenerate fans still use the '
                 'angular sort (no vertex point); circumcentric boundary cells '
                 'are not validated (laneK P14/P15)', dims=(2,)),
            _opt('interval_1d', 'Distance between the two dual vertices', 'validated',
                 'ddgclib/operators/stress.py:dual_volume', dims=(1,)),
        ),
    ),
    MethodAxis(
        name='boundary_dual_vol', title='Boundary-vertex dual volume convention',
        group='dual geometry', default='half_cell', explicit=False,
        control='dim: 3D retopology zeroes boundary dual_vol (batch_e_star path); '
                '1D/2D/periodic/setup keep the truncated half cell, and so do '
                'connectivity=dual_only_bare and delaunay_material in 3D',
        options=(
            _opt('zeroed', 'v.dual_vol = 0 on every vertex in bV after retopology',
                 'validated',
                 'ddgclib/dynamic_integrators/_integrators_dynamic.py:_retopologize step 5b',
                 'measured 2026-09-25: 3D box boundary dual_vol 0.0. laneP: '
                 'with a single-phase EOS a zero-volume wall cell reads the '
                 'reference pressure P0, which breaks any case whose wall '
                 'pressure is not P0 (hydrostatic 3D)', dims=(3,)),
            _opt('half_cell', 'Boundary vertices keep the truncated dual cell '
                 '(cache_dual_volumes path)', 'validated',
                 'ddgclib/operators/stress.py:cache_dual_volumes',
                 'measured 2026-09-25: 2D rectangle max boundary dual_vol 0.0156, '
                 'total 1.0. Also 3D under connectivity=dual_only_bare and '
                 'delaunay_material (laneP)', dims=(1, 2, 3)),
        ),
    ),
    MethodAxis(
        name='edge_area_source', title='Oriented dual face area A_ij source',
        group='dual geometry', default=None,
        control='edge_area_source= integrator kwarg, forwarded by name to '
                '_retopologize / _retopologize_multiphase / bare_dual_refresh / '
                'retopologize_material_delaunay / retopologize_periodic (laneG; '
                'no fan cache there, so e_star_cache raises, and the seam '
                'simplices are cached unwrapped), which fill HC._edge_area_cache '
                'from the chosen source and record the value on '
                'HC._edge_area_source; every reader of a dual face (stress_force, '
                'multiphase_stress_force, velocity_difference_tensor, '
                'scalar_gradient_integrated, velocity_laplacian, '
                'density_diffusion_step, the csf_dual stencil) takes the cache '
                'entry of the edge, else dual_area_vector(source=HC._edge_area_source). '
                '3D only; 1D and 2D keep their reported sources',
        notes='EXPLICIT since laneQ (2026-10-05); the 2D values stay reported. '
              'A flat tetrahedron (qhull\'s triangulated output puts 44 of them '
              'into the 2540 of the droplet mesh and 13 into a Delaunay rebuild '
              'of the refinement 2 box) has a dual face piece in its own plane, '
              'so no geometric rule can orient it: the exact sources orient it '
              'by its neighbours (combinatorial orientation of the complex), '
              'which is what closes the cells there. DEFAULT DECISION (laneQ, '
              'protocol rule 5): the exact faces are the default of '
              'hydrostatic_3D (re-pinned) and NOT of the 3D droplet presets: on '
              'the main benchmark every exact-area arm fails the better-l2-AND-'
              'tail rule because the pinned score is laneG\'s bump / over-decay '
              'cancellation (full table in the laneQ log, section 4). '
              'cases_dynamic/oscillating_droplet/diagnose_3d_edge_area_source.py '
              'runs every arm through the axis.',
        options=(
            _opt(None, 'The legacy source of the path: e_star_cache where the '
                 'retopology builds the fan cache (connectivity delaunay, '
                 'dual_only), p_ij_ring on the cache-less 3D paths '
                 '(dual_only_bare, delaunay_material, periodic, frozen, a '
                 'setup mesh); 2D shared_vd_2d / min_image_2d, 1D the interval',
                 'validated',
                 'ddgclib/dynamic_integrators/_integrators_dynamic.py:_retopologize step 5b',
                 'every pin before laneQ; bit-identical to the explicit value '
                 'it resolves to'),
            _opt('e_star_cache', '3D: cached e_star fan areas of every edge at '
                 'an interior vertex from batch_e_star(orient=True) at the last '
                 'retopology (hull vertices read the ring walk); built by '
                 'connectivity delaunay / dual_only only', 'validated',
                 'hyperct/ddg/_operators.py:batch_e_star',
                 'all 3D pins. NOT linearly precise: laneJ measured per-edge '
                 'difference to p_ij median 0.125 / max 0.625 (box), closure '
                 'residual ~1 % at every droplet interface vertex, linear-precision '
                 'error 3-25 %; it carries ~79 % of the 3D static floor '
                 'retopology excess (7.274172e-05 vs 6.2839e-05 on p_ij, frozen '
                 'floor 6.0153e-05) and part of the dynamic outward bump '
                 '(final inflation 1.87 % -> 0.82 % R0 on p_ij) - but p_ij alone '
                 'scores l2 0.28713 vs 0.24811 (laneG cancellation exposed), so '
                 'no flip. laneQ 2026-10-05 (full outer mesh, every arm a '
                 'preset.replace through this axis): the droplet keeps this '
                 'value; the A.5.b floor 7.2741338970e-05 and the full run (l2 '
                 '0.24811443136179492 / tail 0.0841737962816189) reproduce the '
                 'pins to the bit; the arms p_ij_simplex / p_ij_simplex + '
                 'redistribute_mass=False / + projection_every=2 score l2 '
                 '0.28653 / 0.32625 / 0.34581 against the cache arms 0.24811 / '
                 '0.26658 / 0.28898 (sign decomposition in the log): the exact '
                 'faces cut the early bump (q2 +0.245 -> +0.093) and halve the '
                 'final inflation (1.87 % -> 0.83 % R0), which exposes the '
                 'genuine over-decay, so no arm passes the flip rule. Retopology '
                 '407 ms against 231 ms with the exact cache on the 2/2 droplet '
                 '(batch_e_star 187 ms, the kernel 11 ms)', dims=(3,)),
            _opt('p_ij_simplex', '3D: the exact barycentric dual face of EVERY '
                 'directed edge of every vertex (hull included), cached at the '
                 'retopology by hyperct.ddg.simplex_dual_face_areas in one '
                 'vectorised pass over HC._simplices: per simplex '
                 '|T| (grad phi_j - grad phi_i) / 4 = the two '
                 'barycentric-subdivision triangles at the edge, flat '
                 'tetrahedra oriented by their neighbours; no fan walk, so no '
                 'fan-failure promotion', 'validated',
                 'hyperct/ddg/_dual_volume.py:simplex_dual_face_areas',
                 'laneQ 2026-10-05: antisymmetric to the bit, closure of every '
                 'interior cell 1.6e-16 and linear precision 2e-15 on the '
                 'droplet mesh with its 44 flat tetrahedra, hull half cells '
                 'closed against the box-face normals to 1.7e-16 (82 of the 98 '
                 'hull vertices touch a flat tetrahedron), equal to laneJ\'s '
                 'per-edge polygon to 2.1e-15 on every link and to laneT\'s '
                 'per-tetrahedron quads to 1.3e-15 on every link without a flat '
                 'tetrahedron (on the 179 of 6220 directed hull-hull links with '
                 '1 or 2 flat tetrahedra the quads\' per-piece sign rule '
                 'quad . d_ij > 0 is undefined and differs by up to 163 %); '
                 '11 ms per call on 2540 tetrahedra against 187 ms for '
                 'batch_e_star (hyperct test_dual_face_areas.py, 14 tests incl. '
                 'the lattice hull beside flat tetrahedra; '
                 'test_edge_area_source.py). Linear-pressure force on the '
                 'droplet interface cells 1e-13 V|g| (cache: up to 62, ring '
                 'walk: up to 47). DEFAULT of hydrostatic_3D (pins re-measured '
                 'and re-pinned: refinement 1 peak / KE at 40 t_ac move in '
                 'round-off only, the refinement 2 remap arm by -2.2 % / -2.6 % '
                 '= the removed hull-edge tie of laneT; 22 against 55 ms per '
                 'step). Hagen-Poiseuille 3D with pressure_flux=centred '
                 '(refinement 1, 600 steps): l2 0.056658 and radial velocity '
                 '2.5e-17 against 0.082115 / 6.3e-3 on the fan cache and '
                 '0.056561 / 1.3e-5 on the ring walk, 44 s against 58 / 152 s. '
                 'Droplet: A.5.b floor 6.2838104071e-05 (-13.6 % against the '
                 'cache, 0.36 against 0.56 s/step); full run l2 0.28653 / tail '
                 '0.08825 / R_max_end 0.010083 / mass 8.6e-14 at 0.34 s/step '
                 '(cache 0.554), NOT adopted there (flip rule, see the axis '
                 'notes). dam_break_3D smoke: the shipped preset aborts with '
                 'NaN after 17 steps on the fan cache (HEAD library too), '
                 'after 156 with the exact cache, after 91 per edge: the case '
                 'blows up on every source. laneF 2026-10-05: DEFAULT of '
                 'dam_break_3D. The fan-cache failure is its 1 % closure '
                 'defect times the absolute pressure (0.26 N on a 2e-5 kg '
                 'air cell at step 0, 1000x the body force; invisible at P0 '
                 '= 0); the step-156 / 96 failure on the exact faces was the '
                 'non-hydrostatic 3D preload (criterion against vote labels). '
                 'With the setup on the vote labels the exact faces carry the '
                 'full 793-step horizon: |u|max 0.062 m/s, |a|max 96 m/s^2 at '
                 'step 0 decaying to 0.03, KE_liq peak 4.079e-6 J, mass drift '
                 '-2.6e-15, digest 639c87c7700c2c71 (test_case_dam_break.py '
                 'smoke and full-horizon pins). '
                 'laneD 2026-12 (workstation): 3D droplet 0.2865308761198315 '
                 '/ 0.08825446497184469 against the fan cache '
                 '0.24811443122046267 / 0.08417379610321848; on the '
                 'volume-preserving IC (perturbation=legendre) 0.18995 / '
                 '0.21532 against 0.10103 / 0.15008: the exact faces score '
                 'worse on both initial shapes (they remove the early '
                 'outward error and keep the late over-decay: quarter means '
                 '+0.058, -0.032, -0.232, -0.280). laneE 2026-12-04 '
                 '(legendre is the 3D default shape and the pin since): '
                 'confirmed to the bit, 0.18994813269364044 / '
                 '0.2153162498368412 against 0.10102577175913009 / '
                 '0.1500827821684199; the fan cache stays the droplet '
                 "default. 2026-12-08, connectivity='periodic': the cache "
                 'measures the seam tetrahedra with minimum-image edge '
                 'vectors (geometry.periodic.periodic_simplex_dual_face_areas'
                 '; before, they were measured stretched across the box) and '
                 "viscous_flux='two_point' reads the minimum-image d_ij with "
                 'it (stress_force); jittered and regular x-periodic box: '
                 'every free cell closes and is linearly precise to 1e-15, '
                 'faces equal those of the triangulation unrolled onto three '
                 'boxes to 1e-15 (test_periodic_voronoi_viscous_flux.py). The '
                 'other sources keep the raw seam geometry', dims=(3,)),
            _opt('p_ij', '3D: no cache; every edge built on demand from the '
                 'tetrahedra around it (stress._dual_area_vector_3d_simplex: '
                 'the DEC p_ij polygon with ring order and face vertices read '
                 'from HC._simplices, open chain through the edge midpoint on '
                 'a hull edge). The same face as p_ij_simplex, uncached',
                 'opt-in',
                 'ddgclib/operators/stress.py:_dual_area_vector_3d_simplex',
                 'laneQ 2026-10-05: equal to the p_ij_simplex cache to '
                 'round-off on every mesh tried (test_edge_area_source.py); '
                 'replaces the heuristic face selection of p_ij_ring (laneJ '
                 'F4b) and the hull-edge tie (laneT). Same numbers as '
                 'p_ij_simplex up to the run\'s amplification of round-off '
                 '(A.5.b floor 6.2838104071e-05 in both; hydrostatic 3D '
                 'refinement 1 KE at 40 t_ac 6.2063651563e-06 in both; '
                 'Poiseuille centred arm l2 0.056612 against 0.056658; full 3D '
                 'droplet l2 0.28653087622018630 / tail 0.08825446501866843 '
                 'against 0.28653087631979274 / 0.08825446509925354), at the '
                 'cost of a per-edge Python construction: force evaluation of '
                 'the 2/2 droplet 603 ms against 70 ms (1.07 against 0.36 '
                 's/step on the A.5.b floor, 1.07 against 0.34 on the full '
                 'droplet)', dims=(3,)),
            _opt('p_ij_ring', '3D: no cache; the legacy ring walk over the '
                 'shared dual vertices with the nearest-barycentre face '
                 'heuristic (dual_area_vector before laneQ; what every '
                 'cache-less 3D path read)', 'broken',
                 'ddgclib/operators/stress.py:_dual_area_vector_3d_p_ij',
                 'test_stress.py p_ij linear-precision tests (box/ball: 1e-18). '
                 'laneJ: the face vertex is chosen as the common neighbour '
                 'nearest the midpoint of two tet barycentres; on 743 of 5193 '
                 'directed droplet edges that picks a non-face vertex, giving '
                 'the 2.6 % closure residuals laneG attributed to the pressure '
                 'side. 4.1x wall cost (2.05 vs 0.50 s/step). laneT 2026-10-02, '
                 'BOUNDARY edges: there the ring also holds the edge midpoint '
                 'and the two boundary-face barycentres, and the nearest-'
                 'barycentre rule puts an interior face barycentre next to the '
                 'midpoint whenever it is not farther than the boundary one; '
                 'on the builder lattice the two are equidistant, so round-off '
                 'decides: 30 of the 56 boundary edges at the 9 free-surface '
                 'vertices of the refinement 2 hydrostatic column are off by '
                 'up to 37 % against the per-tetrahedron sum (edges with an '
                 'interior endpoint: 1127, exact to 8e-16). A 1e-15 shift of '
                 'the interior vertices moves the KE of that column by 2e-6 '
                 'after 150 steps on FIXED connectivity (6e-12 at refinement '
                 '1, which has no such edge). Kept selectable so that laneJ\'s '
                 'p_ij arm and the pre-laneQ numbers of the cache-less paths '
                 'reproduce: laneQ measured the Poiseuille centred arm '
                 '0.05656136676066496 / radial 1.258e-05 (= laneH / laneT), '
                 'the hydrostatic_3D pins before laneQ to the bit, the A.5.b '
                 'floor 6.2838085762e-05 (laneJ 6.283858835e-05 on the lossy '
                 'mesh); 2.2 s/step on the A.5.b floor (force evaluation 1.8 s '
                 'against 0.07 s with a cache)', dims=(3,)),
            _opt('shared_vd_2d', '2D (reported, not selectable): segment between '
                 'the two dual vertices shared by v_i and v_j, oriented outward '
                 'by the axis area_orientation (A_ij . d_ij > 0 since laneO)',
                 'validated',
                 'ddgclib/operators/stress.py:dual_area_vector (2D branch)',
                 'all 2D pins (batch_e_star raises for dim != 3). DEFECT found '
                 'by laneH 2026-10-01, FIXED by laneO 2026-10-05 (axis '
                 'area_orientation; the old rule is its broken value '
                 'dual_midpoint): the vector was oriented away from x_i as seen '
                 'from the midpoint of the dual segment; when the barycentres of '
                 'the two triangles at the edge subtend more than 180 degrees at '
                 'x_i that points AGAINST the edge. On a jittered sheared '
                 'Delaunay mesh 6 of 806 vectors were flipped, the closure '
                 'residual of an interior cell 0.23 and the centred force of a '
                 'linear pressure off by up to 17.6 V |g|; oriented by '
                 'A_ij . d_ij > 0 the vector equals the simplex-cache reference '
                 '(stress.simplex_area_vectors) to 1e-14 on every mesh tried, '
                 'cells close to round-off and A_ij = -A_ji exactly '
                 '(test_area_orientation.py). Census of the fast suite before '
                 'the fix: 2341 flipped vectors of 1.17e6 2D calls in 8 tests; '
                 'the three pins that read one were re-measured and re-pinned '
                 '(laneO log, section 3), every other 2D pin and the full 2D '
                 'droplet baseline are bit-identical',
                 dims=(2,)),
            _opt('min_image_2d', '2D periodic (reported, not selectable): '
                 'minimum-image rebuild of the dual segment, sign by the axis '
                 'area_orientation', 'experimental',
                 'ddgclib/operators/stress.py:dual_area_vector (periodic branch)',
                 'd_ij is NOT min-imaged (06_known_issues). laneO 2026-10-05: '
                 'the sign defect of shared_vd_2d was here too (64 vectors '
                 'against the minimum-image edge in 10 steps of the 2D '
                 'shearing plate; fixed by the same rule), and a defect of its '
                 'own is NOT fixed: on a sheared, jittered periodic_rectangle '
                 'after retopologize_periodic the two endpoints of 62 of 886 '
                 'directed edges (61 crossing the seam) build DIFFERENT dual '
                 'segments (the common neighbours are min-imaged about x_i, so '
                 'the two sides can pick different periodic images) and 2 '
                 'return a zero vector from one side only '
                 '(test_area_orientation.py::TestPeriodicBranch). laneG '
                 '2026-10-06 re-attributed: those 64 pairs are the triangles '
                 'of that test mesh that span more than half the period (a '
                 'jittered corner vertex sits below the wall row and qhull '
                 'closes the hull with slivers from it to wall vertices up to '
                 '0.5 away), which no minimum image can represent; picking '
                 'the apexes from the simplex cache instead of v_i.nn & v_j.nn '
                 'changes nothing there (64 = 64) and the 2D shearing-plate '
                 'mesh has 0 asymmetric pairs of 1792 directed edges, so the '
                 'rule was left as it is', dims=(2,)),
        ),
    ),
    MethodAxis(
        name='boundary_rule', title='Topological boundary detection',
        group='dual geometry', default='boundary_from_simplices',
        explicit=False,
        control='HC._simplices present -> boundary_from_simplices, else HC.boundary(); '
                'dual_only carries the previous bV',
        options=(
            _opt('boundary_from_simplices', 'Faces belonging to exactly one top '
                 'simplex', 'validated', 'hyperct/ddg/_boundary.py:boundary_from_simplices'),
            _opt('HC.boundary', 'Legacy hyperct vertex-hull test', 'opt-in',
                 'hyperct/_complex.py:Complex.boundary'),
            _opt('carried_bV', 'skip_triangulation: reuse the previous (possibly '
                 'filtered) bV; 3D failed fans are promoted and stay boundary',
                 'validated',
                 'ddgclib/dynamic_integrators/_integrators_dynamic.py:_retopologize'),
        ),
    ),
    # ------------------------------------------------------------------
    # execution
    # ------------------------------------------------------------------
    MethodAxis(
        name='backend', title='batch_e_star compute backend', group='execution',
        default=None,
        control='backend= integrator kwarg, a NAME that _retopologize resolves '
                'to a hyperct backend instance (_resolve_backend, one instance '
                'per name). Only reaches the 3D batch_e_star (dual face areas '
                'of the edge-area cache); not read in 1D / 2D, and compute_vd '
                'always runs numpy',
        notes='laneH fix round 2026-10-02: until then every value but None '
              'stopped the first 3D retopology with "\'str\' object has no '
              'attribute \'batch_cross_areas\'" (the name was handed to '
              'batch_e_star, which calls methods of an instance). The axis '
              'changes who computes the cached areas, not the method: a force '
              'that does not read the cache (both fluxes simplex_gradient) is '
              'unaffected to the bit.',
        options=(
            _opt(None, 'numpy', 'validated', 'hyperct/_backend.py'),
            _opt('torch', 'PyTorch tensors, on CUDA when available, else on the '
                 'CPU. ImportError without PyTorch (no silent fallback)',
                 'opt-in', 'hyperct/_backend.py',
                 'test_gpu_backend.py (compute_vd). laneH fix round: the ddg '
                 'environment has no PyTorch, so the fast suite covers this '
                 'value by its ImportError only; run in environments with '
                 'PyTorch 2.14 / 2.10 + CUDA (RTX 4090): the three backend '
                 'tests of test_methods.py pass (edge-area cache equal to the '
                 'numpy one to rtol 1e-12), run_cluster.py --backend torch '
                 'reproduces the numpy l2 after 50 steps; with PyTorch 2.8 + '
                 'CUDA and pressure_flux=centred the GPU areas move l2 in the '
                 '16th digit after 40 steps (0.23195448845688516 against '
                 '0.2319544884568851)'),
            _opt('gpu', 'Auto-detect: PyTorch on CUDA, else PyTorch on the CPU, '
                 'else numpy', 'opt-in', 'hyperct/_backend.py',
                 'laneH fix round: test_methods.py::TestEffectiveMethods::'
                 'test_3d_backend_axis_fills_the_same_edge_area_cache; preset '
                 'hagen_poiseuille_3D with backend replaced gives the serial '
                 'result to the bit (test_case_hagen_poiseuille.py::'
                 'TestDeveloping3DBackendAxis); default of '
                 'Hagen_Poiseuile_3D/run_cluster.py'),
            _opt('multiprocessing', 'hyperct MultiprocessingBackend (owns a '
                 'pool of 2 processes; its batch_cross_areas is the numpy one, '
                 'so nothing is gained on this path)', 'experimental',
                 'hyperct/_backend.py',
                 'laneH fix round: same two tests as gpu'),
        ),
    ),
    MethodAxis(
        name='workers', title='dudt evaluation workers', group='execution',
        default=None, kind='int',
        control='workers= integrator kwarg (_compute_accel fork pool)',
        options=(
            _opt(None, 'Sequential', 'validated',
                 'ddgclib/dynamic_integrators/_integrators_dynamic.py:_compute_accel'),
            _opt('n>1', 'fork pool over dudt_fn (Linux only). Safe when the force '
                 'has no side effects (pressure_model=None); with an EOS bound '
                 'into dudt_fn the v.p / v.rho writes of _resolve_pressure happen '
                 'in the children and are LOST in the parent', 'experimental',
                 'ddgclib/dynamic_integrators/_integrators_dynamic.py:_compute_accel',
                 'audit 2026-09-25 §0.5; used by Hagen_Poiseuile 2D (20) / 3D (8), '
                 'where pressure_model is None, until laneH; both presets are '
                 'serial since (2D at about 200 vertices: 38.2 ms per step '
                 'serial against 85.5 with 20 workers) and --workers is an arm '
                 '(default 8 in Hagen_Poiseuile_3D/run_cluster.py)'),
        ),
    ),
]

AXES: dict[str, MethodAxis] = {a.name: a for a in _AXES}

# sanity: every group used is declared
for _a in _AXES:
    if _a.group not in AXIS_GROUPS:
        raise RuntimeError(f"axis {_a.name} uses undeclared group {_a.group!r}")
