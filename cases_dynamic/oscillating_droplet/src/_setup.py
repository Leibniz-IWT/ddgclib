"""Setup function for the oscillating droplet test case.

Constructs the multiphase mesh, applies initial conditions with
an ellipsoidal perturbation, and returns all objects needed to
run the simulation.  The force and the retopology function are built
by :class:`ddgclib.methods.SolverMethods` (``methods.dudt_fn`` /
``methods.retopologize_fn``), never by hand (laneW, 2026-10-05).
"""
from __future__ import annotations

import numpy as np

from ddgclib.eos import TaitMurnaghan, MultiphaseEOS
from ddgclib.multiphase import MultiphaseSystem, PhaseProperties, mass_conserving_merge
from ddgclib.initial_conditions import ZeroVelocity
from ddgclib._boundary_conditions import (
    BoundaryConditionSet, NoSlipWallBC, wall_vertex_spacing,
)
from ddgclib.geometry.domains import droplet_in_box_2d, droplet_in_box_3d
from ddgclib.methods import SolverMethods

# Default initial shape per dimension (laneE, 2026-12-04): the mode l
# itself.  In 2D that is cos(l theta); in 3D it is P_l(cos theta).
PERTURBATION_DEFAULT = {2: 'cos', 3: 'legendre'}


def setup_oscillating_droplet(
    dim: int = 2,
    R0: float = 0.01,
    epsilon: float = 0.05,
    l: int = 2,
    rho_d: float = 800.0,
    rho_o: float = 1000.0,
    mu_d: float = 0.5,
    mu_o: float = 0.1,
    gamma: float = 0.05,
    K_d: float | None = None,
    K_o: float | None = None,
    L_domain: float = 0.05,
    refinement_outer: int = 2,
    refinement_droplet: int = 3,
    P0: float = 0.0,
    distr_law: str = "sinusoidal",
    split_method: str = "neighbour_count",
    redistribute_mass: bool = True,
    box_shift: str = 'move_all',
    methods=None,
    clamp_gap: float | None = None,
    perturbation: str | None = None,
):
    """Set up oscillating droplet problem (2D or 3D).

    Parameters
    ----------
    dim : int
        Spatial dimension (2 or 3).
    R0 : float
        Equilibrium droplet radius [m].
    epsilon : float
        Relative perturbation amplitude.
    l : int
        Oscillation mode number.
    rho_d, rho_o : float
        Droplet and outer fluid densities [kg/m³].
    mu_d, mu_o : float
        Droplet and outer fluid viscosities [Pa·s].
    gamma : float
        Surface tension [N/m].
    K_d, K_o : float or None
        Bulk moduli [Pa].  If None, computed from density and sound speed.
    L_domain : float
        Half-side of outer box domain [m].
    refinement_outer, refinement_droplet : int
        Mesh refinement levels.
    P0 : float
        Reference pressure [Pa].
    distr_law : str
        Radial distribution law for droplet mesh vertices.
    split_method : {'neighbour_count', 'exact'}
        Per-phase dual-volume split policy used at every
        ``mps.refresh`` call (initial setup + the runtime
        ``_retopologize_multiphase`` partial returned in
        ``retopo_fn``).  Must be the same at setup and runtime —
        otherwise ``v.m_phase`` (set at setup from
        ``rho_d_eq * v.dual_vol_phase[1]``) goes stale on the first
        retopo when ``v.dual_vol_phase`` is recomputed under a
        different policy on an unmoved vertex.
    redistribute_mass : bool
        If True (default), per-phase mass is redistributed after each
        Delaunay reconnection so that the pre-retopo per-phase pressure
        field is preserved while total per-phase mass is conserved.
        Required for static-droplet stability — without it, 3D
        Delaunay non-uniqueness on a near-cospherical interface
        cloud reconnects ~48 cross-phase edges per step and the
        Lagrangian per-vertex ``v.m_phase`` is held against a shifting
        ``v.dual_vol_phase``, driving spurious ``rho`` and ``p_phase``
        swings (3D static-droplet A.5.b: 1.44e-3 → 7.4e-5 with this on).
    box_shift : {'move_all', 'evict'}
        How ``droplet_in_box_2d`` / ``_3d`` shift the outer box onto the
        droplet (laneB, 2026-10-05; ``ddgclib.geometry.domains.BOX_SHIFTS``).
        ``'move_all'`` (default) keeps every outer vertex; ``'evict'``
        is the lossy loop every number pinned before laneB was produced
        on (2D refinement 3: 6 of 145 outer vertices missing, 3D
        refinement 2: 3 of 189, the box corner among them).  A setup
        choice, recorded in ``params['box_shift']`` and in the ``extra``
        block of the runners' ``methods.json``, not a solver method axis.
    methods : ddgclib.methods.SolverMethods or None
        The solver configuration (a preset, normally).  ``split_method``
        and ``redistribute_mass`` are taken from it (the explicit kwargs
        above are ignored), ``dudt_fn`` is ``methods.dudt_fn(HC, mps=mps,
        pressure_model=meos)`` so the force axes of the preset
        (``curvature_path``, ``area_orientation``) are applied, and
        ``retopo_fn`` is ``methods.retopologize_fn(mps=mps)`` (laneM /
        laneW, 2026-10-05).  ``None`` builds the configuration from the
        explicit kwargs: ``SolverMethods(dim, phases='multi',
        split_method=..., redistribute_mass=...)`` (per-step Delaunay,
        no remap, the default force axes), whose partials are the ones
        this function used to build by hand (same callables, same
        keywords; ``ddgclib/tests/test_methods.py``).
    clamp_gap : float or None
        Put-down distance of the ``WallClampBC`` the setup builds when
        ``methods.wall_clamp`` is set (laneD, 2026-12; geometry, recorded
        in ``params['clamp_gap']``).  ``None`` = 0.1 of the wall vertex
        spacing, as in the dam break.  The clamp covers the six (four)
        faces of the closed box ``[-L_domain, L_domain]^dim`` and
        excludes the frozen walls ``bV``; on this case no vertex comes
        within the gap of a wall, so it is the identity (0 put-backs and
        a bit-identical score in 2D and 3D, laneD log).
        ``methods.force_balance='reference_residual'`` (laneQ, 2026-12)
        changes the order of the setup: the unperturbed droplet gets its
        Young-Laplace masses, ``methods.record_reference_force`` stores
        its residual force after the run's own first retopology
        (``v.F_ref``, subtracted by ``dudt_fn``), and the perturbation
        is applied last, as a displacement of that state
        (``params['reference_force_max']``).  The unperturbed droplet is
        then at rest under the scheme.
    perturbation : {'cos', 'legendre'} or None
        Shape of the initial deformation (laneD, 2026-12; a setup choice
        like ``box_shift``, recorded in ``params['perturbation']``, not a
        solver method axis).  ``None`` (default) is the mode ``l`` of the
        dimension, ``PERTURBATION_DEFAULT``: ``'cos'`` in 2D,
        ``'legendre'`` in 3D (laneE, 2026-12-04, the owner's decision;
        every 3D number pinned before that date was produced with
        ``'cos'`` and is reproduced by passing it).  ``'cos'``:
        ``R = R0 (1 + epsilon cos(l theta))`` in 2D and 3D.  In 2D that
        is the mode ``l``.  In 3D (theta the polar angle) it is NOT:
        ``cos(2 theta) = (4 P_2(cos theta) - 1) / 3``, i.e. the l = 2
        mode at 4/3 of the amplitude plus an l = 0 (breathing) part of
        ``-epsilon / 3`` that shrinks the droplet volume by ``epsilon``
        while its mass is that of the sphere ``R0``.  ``'legendre'``
        (3D only): ``R = R0 (1 + epsilon P_l(cos theta))``, the
        axisymmetric mode ``l`` the Rayleigh-Lamb reference describes,
        volume-preserving to first order; the apex value at theta = 0 is
        ``R0 (1 + epsilon)`` in both.

    Returns
    -------
    HC : Complex
        Simplicial complex with duals computed.
    bV : set
        Boundary vertices (outer walls).
    mps : MultiphaseSystem
        Multiphase system configuration.
    bc_set : BoundaryConditionSet
        Boundary condition container.
    dudt_fn : callable
        Acceleration function for integrators.
    retopo_fn : callable
        ``methods.retopologize_fn(mps=mps)``; the runners let
        ``methods.integrate`` build it again.
    params : dict
        All parameters for reference.
    """
    if methods is None:
        methods = SolverMethods(dim=dim, phases='multi',
                                split_method=split_method,
                                redistribute_mass=redistribute_mass)
    elif methods.dim != dim:
        raise ValueError(f"methods.dim={methods.dim} != dim={dim}")
    split_method = methods.split_method
    redistribute_mass = methods.redistribute_mass
    if perturbation is None:
        perturbation = PERTURBATION_DEFAULT.get(dim)   # bad dim raises below

    # -- Compute bulk moduli if not given --
    if K_d is None:
        c_s = max(10.0 * epsilon * R0 * 1000.0, 1.0)
        K_d = rho_d * c_s**2
    if K_o is None:
        c_s = max(10.0 * epsilon * R0 * 1000.0, 1.0)
        K_o = rho_o * c_s**2

    # -- Build multiphase system --
    eos_outer = TaitMurnaghan(rho0=rho_o, P0=P0, K=K_o, n=7.15,
                               rho_clip=(0.8, 1.2))
    eos_drop = TaitMurnaghan(rho0=rho_d, P0=P0, K=K_d, n=7.15,
                              rho_clip=(0.8, 1.2))

    mps = MultiphaseSystem(
        phases=[
            PhaseProperties(eos=eos_outer, mu=mu_o, rho0=rho_o, name="outer"),
            PhaseProperties(eos=eos_drop, mu=mu_d, rho0=rho_d, name="droplet"),
        ],
        gamma={(0, 1): gamma},
    )

    # -- Build mesh --
    if dim == 2:
        result = droplet_in_box_2d(
            R=R0, L=L_domain,
            refinement_outer=refinement_outer,
            refinement_droplet=refinement_droplet,
            distr_law=distr_law,
            box_shift=box_shift,
        )
    elif dim == 3:
        result = droplet_in_box_3d(
            R=R0, L=L_domain,
            refinement_outer=refinement_outer,
            refinement_droplet=refinement_droplet,
            distr_law=distr_law,
            box_shift=box_shift,
        )
    else:
        raise ValueError(f"dim must be 2 or 3, got {dim}")

    HC = result.HC
    bV = result.bV

    # -- Apply initial conditions --
    # Phase labelling is done by the domain builder via
    # simplex-centroid test (primal subcomplex model).  Transfer the
    # criterion function so that mps.refresh can re-label after
    # retriangulations.
    builder_mps = result.metadata['mps']
    mps.simplex_phase = builder_mps.simplex_phase
    mps._simplex_criterion_fn = builder_mps._simplex_criterion_fn

    # 1. Zero velocity
    ZeroVelocity(dim=dim).apply(HC, bV)

    # 2. Initialise all per-phase fields, split dual volumes, set
    #    per-phase mass and pressure using the new n-phase data model.
    mps.refresh(HC, dim, reset_mass=True, split_method=split_method)

    # 3. Apply ellipsoidal perturbation to interface vertices.
    #    Interface vertices (phase 1 on the circle) are moved to the
    #    perturbed radius R(theta) = R0*(1 + epsilon*cos(l*theta))
    #    ('cos') or R0*(1 + epsilon*P_l(cos(theta))) ('legendre', 3D).
    #    They keep phase=1 — they represent the deformed droplet boundary.
    #    With the axis force_balance the perturbation is applied to the
    #    REFERENCE state instead (step 6): the unperturbed droplet with
    #    its Young-Laplace masses, after the run's own first retopology
    #    (laneQ, 2026-12).
    balanced = methods.force_balance is not None
    if not balanced:
        _apply_perturbation(HC, R0, epsilon, l, dim, shape=perturbation)

        # 3b. Merge near-duplicate vertices created by perturbation
        mass_conserving_merge(HC, cdist=1e-10)

    # 4. Apply Young-Laplace equilibrium: set inner-phase mass so that
    #    the EOS pressure at the equilibrium density equals the Laplace
    #    jump.  P_d(rho_d_eq) = P_o(rho_o) + gamma * kappa.
    #    NOTE(laneG 2026-07-30): the ANALYTIC jump is kept on purpose.
    #    A discrete-consistent scalar preload (3D refine 2/2: LSQ jump
    #    9.1313 Pa / net-radial-neutral 9.7574 Pa vs analytic 10.0) was
    #    measured to have NO effect on the 3D droplet-shape drift: the
    #    l=0 preload mismatch self-corrects through the EOS +
    #    redistribution volume constraint, and the drift is a
    #    volume-neutral O(h^2) SHAPE mode at the cube-sphere special
    #    vertices (see docs_temp/debug_session/laneG-3d-inflation-gap.md
    #    par 1.2).  Do not re-try a scalar preload for that symptom.
    curvature = (dim - 1) / R0  # kappa = 1/R (2D), 2/R (3D)
    gamma_val = mps.get_gamma_pair(0, 1)
    delta_p = gamma_val * curvature
    p_outer = float(eos_outer.pressure(rho_o))
    rho_d_eq = float(eos_drop.density(p_outer + delta_p))
    for v in HC.V:
        # Adjust droplet-phase (phase 1) mass for vertices that have
        # a non-zero phase-1 dual volume.  This covers bulk phase-1
        # vertices AND interface vertices (v.phase == INTERFACE_PHASE).
        vol_d = v.dual_vol_phase[1]
        if vol_d > 1e-30:
            v.m_phase[1] = rho_d_eq * vol_d
            v.m = float(np.sum(v.m_phase))

    # 5. Final refresh: recompute pressures from the adjusted densities.
    #    reset_mass=False so the adjusted masses are preserved.  This
    #    runtime refresh labels the simplices by the vertex vote, so the
    #    axis simplex_vote applies here as in the run (laneV review
    #    2026-10-10; the default vote leaves every pin unchanged).
    mps.refresh(HC, dim, reset_mass=False, split_method=split_method,
                simplex_vote=methods.simplex_vote)

    # -- Boundary conditions --
    bc_set = BoundaryConditionSet()
    bc_set.add(NoSlipWallBC(dim=dim), result.boundary_groups['walls'])
    # laneD: impenetrability of the box walls (axis wall_clamp)
    if clamp_gap is None and methods.wall_clamp is not None:
        clamp_gap = 0.1 * wall_vertex_spacing(bV, axis=0, level=-L_domain,
                                              along=1)
    clamp = methods.wall_clamp_bc(box=[(-L_domain, L_domain)] * dim,
                                  min_gap=clamp_gap, exclude=bV)
    if clamp is not None:
        bc_set.add(clamp, None)

    # -- Acceleration and retopology functions: from the configuration --
    # (connectivity='adaptive' is exercised by
    # oscillating_droplet_2D_adaptive.py; the two upstream hyperct.remesh
    # issues that used to blow up this case were fixed 2026-07-02,
    # lane4-remesh-upstream; the pinned floor tests keep 'delaunay').
    meos = MultiphaseEOS([eos_outer, eos_drop])
    dudt_fn = methods.dudt_fn(HC, mps=mps, pressure_model=meos)
    retopo_fn = methods.retopologize_fn(mps=mps)

    # 6. force_balance: record the residual force of the unperturbed
    #    droplet (v.F_ref, subtracted by dudt_fn), then perturb.  The
    #    perturbation is then a displacement of a state that is at rest
    #    under the scheme.
    if balanced:
        params_f_ref = methods.record_reference_force(
            HC, bV, dudt_fn, bc_set=bc_set, mps=mps)
        _apply_perturbation(HC, R0, epsilon, l, dim, shape=perturbation,
                            relative=True)
        mass_conserving_merge(HC, cdist=1e-10)
        mps.refresh(HC, dim, reset_mass=False, split_method=split_method,
                    simplex_vote=methods.simplex_vote)
    else:
        params_f_ref = None

    # -- Collect params --
    params = {
        'dim': dim, 'R0': R0, 'epsilon': epsilon, 'l': l,
        'rho_d': rho_d, 'rho_o': rho_o, 'mu_d': mu_d, 'mu_o': mu_o,
        'gamma': gamma, 'K_d': K_d, 'K_o': K_o,
        'L_domain': L_domain, 'P0': P0,
        'refinement_outer': refinement_outer,
        'refinement_droplet': refinement_droplet,
        'box_shift': box_shift,
        'clamp_gap': clamp.min_gap if clamp is not None else None,
        'perturbation': perturbation,
        'reference_force_max': params_f_ref,
        'remesh_mode': 'delaunay',
        'remesh_kwargs': None,
    }

    return HC, bV, mps, bc_set, dudt_fn, retopo_fn, params


def _apply_perturbation(HC, R0: float, epsilon: float, l: int, dim: int,
                        shape: str = 'cos', relative: bool = False):
    """Move interface vertices to perturbed ellipsoidal shape.

    For mode l=2, the perturbation is:
        R(theta) = R0 * (1 + epsilon * cos(l * theta))

    where theta is the polar angle from the x-axis (2D) or z-axis (3D).
    ``shape='legendre'`` (3D): ``cos(l * theta)`` is replaced by
    ``P_l(cos(theta))`` (see ``setup_oscillating_droplet``).
    ``relative=True`` (laneQ, the ``force_balance`` start state): the
    vertex radius ``r`` of the mesh takes the place of ``R0``, so the
    perturbation is a displacement of the reference state and
    ``epsilon = 0`` moves no vertex (the builder's interface radii
    differ from ``R0`` by about 1e-9 ``R0``).
    """
    if shape not in ('cos', 'legendre'):
        raise ValueError(f"perturbation must be 'cos' or 'legendre', got "
                         f"{shape!r}")
    if shape == 'legendre' and dim != 3:
        raise ValueError("perturbation='legendre' is the 3D axisymmetric "
                         "mode; in 2D cos(l theta) is the mode already")
    for v in HC.V:
        if not getattr(v, 'is_interface', False):
            continue

        x = v.x_a[:dim].copy()
        r = np.linalg.norm(x)
        if r < 1e-30:
            continue

        # Compute angle
        if dim == 2:
            theta = np.arctan2(x[1], x[0])
        else:  # dim == 3
            theta = np.arctan2(np.sqrt(x[0]**2 + x[1]**2), x[2])

        # Perturbed radius
        if shape == 'legendre':
            ang = float(np.polynomial.legendre.legval(
                np.cos(theta), [0.0] * l + [1.0]))
        else:
            ang = np.cos(l * theta)
        R_perturbed = (r if relative else R0) * (1.0 + epsilon * ang)
        if relative and R_perturbed == r:
            continue

        # Scale position to perturbed radius
        scale = R_perturbed / r
        new_pos = x * scale

        # Pad to full coordinate array length
        full_pos = v.x_a.copy()
        full_pos[:dim] = new_pos
        HC.V.move(v, tuple(full_pos))
