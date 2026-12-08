"""Multiphase stress operators for the integrated Cauchy momentum equation.

Per-phase summed formulation
----------------------------

For every vertex ``v`` we compute a force that sums per-phase
contributions over the phases present in the vertex's dual cell::

    F_i = sum_{k in phases_present(v)} F_i^{(k)} + F_st_i

Each phase-k sub-force ``F_i^{(k)}`` uses:

- ``p_phase[k]`` on both sides of each sub-face (never mixing phases
  across a face).  If the neighbour ``v_j`` is bulk in a different
  phase (so it does not store ``p_phase[k]``), we use ``v_i.p_phase[k]``
  on the ``v_j`` end as well — this is consistent with the sub-face
  lying entirely in phase ``k`` (bulk phase of ``v_j``) with no
  phase-k neighbour to provide a reference.  See notes below.
- ``dual area vector`` ``A_ij^{(k)}`` from the phase-k sub-polygon of
  the dual cell (see :mod:`ddgclib.geometry._dual_split_2d`).
- viscosity ``μ_k`` on the phase-k sub-face, or the harmonic mean
  ``2 μ_i μ_j / (μ_i + μ_j)`` at μ-jumps on edges that straddle the
  interface (both endpoints interface, neighbour in the other phase).

Bulk vertices have ``phases_present = {v.phase}``; the sum collapses
to the current single-phase formula, so bulk physics is unchanged
from the previous own-phase-only scheme.

Surface tension remains a separate ``F_st`` force on sharp-interface
vertices — do NOT add ``γκ`` to the pressure field.  It is already
integrated over the dual edge via the Fundamental Theorem of Calculus
for the tangent vector (2D) / cotangent-weight Heron curvature on the
interface sub-mesh (3D).

Pressure-flux sub-case for bulk neighbours
------------------------------------------
For an edge (i, j) where ``v_i`` is interface and ``v_j`` is bulk
in phase ``k``, the dual face lies entirely in phase ``k`` (bulk
side).  ``v_i`` stores ``v_i.p_phase[k]`` (the outer/own phase
pressure) and ``v_j`` stores ``v_j.p = v_j.p_phase[k]`` (its own
pressure).  Both are phase-k pressures at the two ends of the face
— exactly what the face-average flux wants.  The previous
own-phase-only code read ``v_j.p_phase[own_phase]`` with
``own_phase = v_i.phase`` — wrong when ``v_j.phase != v_i.phase``
because ``v_j`` does not store a phase-``v_i.phase`` pressure.

Usage
-----
    from functools import partial
    from ddgclib.operators.multiphase_stress import multiphase_dudt_i

    dudt_fn = partial(multiphase_dudt_i, dim=2, mps=mps, HC=HC,
                      pressure_model=meos)
    symplectic_euler(HC, bV, dudt_fn, dt=1e-4, n_steps=100, ...)
"""
from __future__ import annotations

import numpy as np

from ddgclib.operators.stress import (
    dual_area_vector,
    pressure_flux,
    viscous_flux,
    _resolve_pressure,
    _simplex_fan,
)
from ddgclib.operators.curvature_2d import surface_tension_force_2d
from ddgclib.geometry._dual_split_2d import edge_phase_area_fractions


def _phases_present(v, n_phases: int) -> list[int]:
    """Return the sorted list of phases with non-zero presence at v.

    Uses ``v.interface_phases`` when available (populated by
    ``MultiphaseSystem.identify_interface``); otherwise falls back to
    ``{v.phase}``.  Guaranteed to return at least one entry.
    """
    phases = getattr(v, 'interface_phases', None)
    if phases is None or len(phases) == 0:
        return [int(v.phase)]
    return sorted(int(k) for k in phases if 0 <= int(k) < n_phases)


def _phase_present_at(v, k: int) -> bool:
    """True if phase *k* is geometrically present at ``v``.

    Presence is keyed on the per-phase dual sub-volume, never on the
    stored pressure value: a gauge pressure of exactly ``0.0`` is a
    legitimate physical value (e.g. ``TaitMurnaghan`` at ``P0=0`` with
    ``rho == rho0``), so ``p_phase[k] == 0.0`` must NOT be read as
    "phase absent" — that sentinel misread broke gauge invariance and
    pairwise momentum conservation at the case-default ``P0=0`` (see
    ``docs_temp/audit/zero-gauge-pressure.md``).  Falls back to
    "stores a phase-k entry" when no per-phase dual volume is cached.
    """
    p_phase = getattr(v, 'p_phase', None)
    if p_phase is None or k >= len(p_phase):
        return False
    dvp = getattr(v, 'dual_vol_phase', None)
    if dvp is not None and k < len(dvp):
        return float(dvp[k]) > 1e-30
    return True


def _phase_pressure(v, k: int, fallback: float = 0.0) -> float:
    """Return ``v.p_phase[k]`` if phase *k* is present at v, else fallback.

    Presence is geometric (:func:`_phase_present_at`); the stored value
    is returned even when it is exactly ``0.0`` (legitimate at gauge
    ``P0=0``).
    """
    if not _phase_present_at(v, k):
        return fallback
    return float(v.p_phase[k])


#: Rules for a sub-face whose phase is present at neither end (method
#: axis ``face_closure``), see :func:`multiphase_stress_force`.
FACE_CLOSURES = ('skip', 'renormalise')


def _close_fractions(fractions, present_i, present_j):
    """Renormalise *fractions* over the phases present at either end.

    ``present_i`` / ``present_j`` are ``k -> bool`` callables.  Returns
    *fractions* itself when every listed phase is present at one end
    (the common case, bit-identical to the old loop).  A sub-face whose
    phase is present at neither end would otherwise be dropped from
    both sides and leave the cell open by ``frac * A_ij``; its share
    goes to the listed phases that are present, or, if none is, equally
    to the phases present at either end.
    """
    keep = {k: f for k, f in fractions.items() if present_i(k) or present_j(k)}
    if len(keep) == len(fractions):
        return fractions
    total = sum(keep.values())
    if total > 0.0:
        return {k: f / total for k, f in keep.items()}
    return fractions


def _face_viscosity_for_phase(
    mps, _v_i, _v_j, k: int,
) -> float:
    """Return the viscosity on the phase-k sub-face of edge (i,j).

    Each per-phase sub-face of the dual face lies entirely within one
    phase (determined by the interface geometry splitting the dual
    cell).  The viscosity is therefore unambiguously ``μ_k`` — no
    blending or harmonic-mean approximation is needed.
    """
    return float(mps.get_mu(k))


#: Forms of the pressure part of :func:`multiphase_stress_force` (method
#: axis ``pressure_force``).
PRESSURE_FORCES = ('centred', 'energy_gradient')


def _cell_pressure(w) -> float:
    """Sub-volume weighted pressure of the dual cell of *w*,
    ``sum_k p_wk V_wk / V_w`` (0 for a cell without volume)."""
    vol = float(getattr(w, 'dual_vol', 0.0))
    if not vol > 1e-30:
        return 0.0
    return float(np.dot(w.p_phase, w.dual_vol_phase)) / vol


def pressure_force_energy_gradient(v, dim: int, HC) -> np.ndarray:
    """Pressure force on *v* as minus the gradient of the compression
    energy the per-phase equation of state stores (laneF, 2026-12,
    ``docs_temp/debug_session/laneF-energy-gradient-pressure.md``).

    The stored state is, per cell ``j`` and phase ``k``, a Lagrangian
    mass ``m_jk``, a sub-volume ``V_jk`` and ``p_jk = eos_k(m_jk /
    (c_k V_jk))`` (``c_k = mps.vol_corr[k]``, a constant of the call).
    With ``E_c = sum_jk m_jk e_k(rho_jk)``, ``de_k / drho = p_k / rho^2``::

        F_i = - dE_c / dx_i = sum_j sum_k p_jk dV_jk / dx_i

    For ``split_method='neighbour_count'`` the sub-volume is ``V_jk =
    f_jk V_j`` with a fraction that depends on the connectivity and the
    phase labels only, and ``V_j = 1 / (dim + 1) sum_{T contains j} |T|``
    is the barycentric dual volume (zero on a vertex whose cell the 3D
    retopology zeroes).  So::

        F_i = sum_{T contains i} P_T grad_i |T|,
        P_T = 1 / (dim + 1) * sum_{j in T} pbar_j,
        pbar_j = sum_k p_jk V_jk / V_j        (0 where V_j = 0)

    ``grad_i |T| = |T| grad(phi_i)`` is minus the outward area vector of
    the face of ``T`` opposite ``i`` divided by ``dim``.  Properties:

    - exact gradient of the stored energy on a fixed connectivity
      (finite differences: ``ddgclib/tests/test_pressure_energy_gradient.py``);
    - the forces of the vertices of every simplex sum to zero
      (translation invariance of ``|T|``): total momentum is conserved
      when the frozen vertices are counted with their reaction;
    - for a uniform ``pbar`` zero at every vertex whose simplices
      surround it and whose neighbours all carry volume; for a linear
      ``pbar`` equal to ``-grad(p) V_i`` there, like the centred flux on
      exact dual faces.  For a curved field the two differ at second
      order: the centred flux is not the gradient of ``E_c``;
    - a jump of the phase pressures at the interface acts on the
      interface vertices AND on the first row of bulk vertices on either
      side, because ``neighbour_count`` spreads the interface cell over
      both phases by a fixed fraction;
    - next to a zero-volume wall cell (3D) the force of a uniform
      pressure ``p`` is ``p`` times the gradient of the volume the
      interior cells cover, which is not zero: the gauge of the pressure
      enters there, as it does in ``E_c``.

    A FLAT simplex is a kink of the stored energy.  The stored volume
    is ``|T|``, so ``E_c`` has no gradient where a simplex is exactly
    flat; such a simplex contributes nothing here (``sign(0) = 0``).
    One that is flat to round-off contributes ``+-P_T area / dim`` to
    each of its vertices with the sign of its determinant: the
    one-sided derivative of the side it is on, which is what a run
    needs for the work of this force to equal the stored energy.  The
    3D cube-sphere droplet at refinement 2/2 has 140 coplanar
    tetrahedra of 2540, 96 of them at interface vertices, with
    determinants of +-1e-15 (laneF log section 6).

    No dual face is read.  Needs ``HC._simplices``.  Other values of
    ``split_method`` have other sub-volume gradients and are refused by
    ``SolverMethods``.
    """
    fan = _simplex_fan(v, HC, dim)
    if fan is None:
        return np.zeros(dim)
    verts, idx, _, _, b = fan
    pbar = np.array([_cell_pressure(w) for w in verts])
    p_sum = pbar[idx].sum(axis=1) + _cell_pressure(v)
    # grad_v |T| = |T| grad(phi_v) = -sum_k b[t, k]
    return -np.einsum('t,tc->c', p_sum, b.sum(axis=1)) / (dim + 1)


def multiphase_stress_force(
    v,
    dim: int = 3,
    mps=None,
    HC=None,
    pressure_model=None,
    curvature_path: str = 'integrated',
    area_orientation: str = 'primal_edge',
    face_closure: str = 'renormalise',
    pressure_force: str = 'centred',
) -> np.ndarray:
    """Integrated force on a dual cell with per-phase summed stress.

    ::

        F_i = sum_k F_i^{(k)} + F_st_i

    See module docstring for the full sub-force formulation.

    Parameters
    ----------
    v : vertex object
    dim : int
    mps : MultiphaseSystem
    HC : Complex
    pressure_model : callable or None
        Typically :class:`MultiphaseEOS` — updates ``v.p_phase`` in-place.
        Not called inside the per-phase loop; ``mps.refresh()`` is
        expected to have already populated ``v.p_phase``.
    area_orientation : {'primal_edge', 'dual_midpoint'}
        Sign rule of the 2D dual face vectors
        (:func:`ddgclib.operators.stress.dual_area_vector`); the method
        axis ``area_orientation``.  The ``csf_dual`` curvature path reads
        the default rule.
    face_closure : {'renormalise', 'skip'}
        What becomes of a sub-face whose phase (from the interface-tag
        rule of ``edge_phase_area_fractions``) is present at NEITHER end
        by sub-volume; the method axis ``face_closure``.  ``'skip'`` (the
        behaviour until laneF 2026-10-05) drops it from both sides: the
        cell is then open by ``frac * A_ij`` and the ABSOLUTE pressure
        acts on the gap (dam break: a 50/50 interface edge between two
        interface vertices that lost their last bulk liquid neighbour
        in one flip gives ``F = P_atm * A_ij / 2 = 494 N`` on a 1.6e-4
        kg cell).  ``'renormalise'`` gives its share to the listed phases
        present at either end (:func:`_close_fractions`), so every cell
        closes; bit-identical where nothing is dropped.
    pressure_force : {'centred', 'energy_gradient'}
        Form of the pressure part; the method axis ``pressure_force``.
        ``'centred'`` (default): the
        face-average flux of each per-phase sub-face, as described in the
        module docstring.  ``'energy_gradient'``:
        :func:`pressure_force_energy_gradient` instead (the viscous flux
        and the surface tension are unchanged).
    """
    if face_closure not in FACE_CLOSURES:
        raise ValueError(f"face_closure must be one of {FACE_CLOSURES}, "
                         f"got {face_closure!r}")
    if pressure_force not in PRESSURE_FORCES:
        raise ValueError(f"pressure_force must be one of {PRESSURE_FORCES}, "
                         f"got {pressure_force!r}")
    centred = pressure_force == 'centred'
    n_phases = mps.n_phases
    has_p_phase = hasattr(v, 'p_phase')
    is_interface_i = bool(getattr(v, 'is_interface', False))

    phases_present = _phases_present(v, n_phases)

    # Pressure references (used when a neighbour lacks phase-k pressure)
    if has_p_phase:
        p_i_by_phase = {k: float(v.p_phase[k]) for k in phases_present}
    else:
        p_fallback = _resolve_pressure(v, pressure_model, HC, dim)
        p_i_by_phase = {k: p_fallback for k in phases_present}

    u_i = v.u[:dim]
    x_i = v.x_a[:dim]

    _cache = getattr(HC, '_edge_area_cache', None)
    _vid = id(v) if _cache is not None else None

    F = np.zeros(dim)

    for v_j in v.nn:
        if _cache is not None and _vid in _cache and id(v_j) in _cache[_vid]:
            A_ij = _cache[_vid][id(v_j)]
        else:
            A_ij = dual_area_vector(v, v_j, HC, dim, area_orientation)

        delta_u = v_j.u[:dim] - u_i
        d_ij = v_j.x_a[:dim] - x_i

        # Per-edge phase fractions (sums to 1.0).  ``dim`` selects the
        # curve-adjacency rule: 2D uses two-curve-neighbour polyline,
        # 3D treats every interface neighbour as surface-adjacent.
        fractions = edge_phase_area_fractions(
            v, v_j, dim=dim, interface=HC,
        )
        if face_closure == 'renormalise':
            fractions = _close_fractions(
                fractions,
                (lambda k: _phase_present_at(v, k)) if has_p_phase
                else (lambda k: k in p_i_by_phase),
                lambda k: _phase_present_at(v_j, k),
            )

        for k, frac in fractions.items():
            # Presence at both ends is keyed on geometry (per-phase
            # dual sub-volume), never on the stored pressure value or
            # on possibly-stale interface tags, so that both endpoints
            # of a face book the SAME face pressure (F_ij = -F_ji;
            # see docs_temp/audit/multiphase-momentum.md).
            present_i = (_phase_present_at(v, k) if has_p_phase
                         else k in p_i_by_phase)
            present_j = _phase_present_at(v_j, k)
            if not present_i and not present_j:
                # No phase-k material at either end of this sub-face:
                # skip it from BOTH sides (symmetric, no spurious flux,
                # but the cell is OPEN by frac * A_ij: face_closure=
                # 'skip', laneF 2026-10-05).  Under 'renormalise' this
                # fires only when no listed phase is present at either
                # end, i.e. both cells are empty.
                continue

            A_k = frac * A_ij
            if present_i:
                p_i_k = (p_i_by_phase[k] if k in p_i_by_phase
                         else float(v.p_phase[k]))
                p_j_k = _phase_pressure(v_j, k, fallback=p_i_k)
            else:
                # Phase k absent at v but present at the neighbour:
                # mirror the one-sided extrapolation the neighbour
                # books on this face (face pressure = p_j at both
                # ends), the exact counterpart of the fallback branch
                # above.  The previous code skipped this sub-face
                # one-sidedly, breaking pairwise antisymmetry.
                p_i_k = p_j_k = float(v_j.p_phase[k])
            mu_k = _face_viscosity_for_phase(mps, v, v_j, k)

            if centred:
                F += pressure_flux(p_i_k, p_j_k, A_k)
            F += viscous_flux(mu_k, delta_u, d_ij, A_k)

    if not centred:
        F += pressure_force_energy_gradient(v, dim, HC)

    # --- Surface tension on sharp interface vertices only ---
    if is_interface_i:
        F += _interface_surface_tension(
            v, dim, mps, HC=HC, curvature_path=curvature_path,
        )

    return F


def _interface_surface_tension(
    v, dim: int, mps, HC=None, curvature_path: str = 'integrated',
) -> np.ndarray:
    """Compute surface tension force on a sharp interface vertex.

    In both 2D and 3D the surface tension force is already integrated
    over the portion of the interface inside the vertex dual cell::

        F_st_i = integral_{Gamma_i} gamma * kappa * N dS

    Parameters
    ----------
    curvature_path : {'integrated', 'csf_dual'}
        Discrete curvature stencil:

        - ``'integrated'`` (default): the FTC / cotangent-Heron form.
          3D — cotangent-weight Heron curvature restricted to the
          interface sub-mesh (``hndA_i_interface``).
          2D — Fundamental Theorem of Calculus on the tangent vector of
          the piecewise-linear interface (``surface_tension_force_2d``,
          ``F_st = gamma * (t_next - t_prev)``).  Exact for piecewise
          linear curves; on a polygon approximating a smooth interface
          the static-droplet residual converges first-order in mesh
          spacing — see plan note 2026-05-06.
        - ``'csf_dual'``: an experimental Continuum-Surface-Force form
          that aligns the curvature stencil with the dual face-area
          vector S_inner used by the per-phase pressure flux::

              F_st_csf = gamma * |Δt| / |S_inner| * S_inner

          Same magnitude as the FTC form, but the force direction is
          the dual-chord outward-normal direction rather than the
          tangent-difference direction.  Used as an A/B probe to
          quantify how much of the residual is direction-mismatch vs.
          magnitude-mismatch on irregular meshes.  Not a replacement for
          ``'integrated'`` — does not converge to ``γ κ N`` at the same
          order on smooth interfaces.  Measured worse on the droplet
          (laneM, 2026-10-05; METHODS.md axis ``curvature_path``).

        The former ``'stokes'`` value (3D conormal boundary integral of
        the interface over the barycentric dual cell) is gone: on a
        piecewise-linear surface it is the gradient of the triangle
        areas, i.e. the cotangent form, and it reproduced
        ``'integrated'`` to 1e-15 on static and moving meshes at 3.5x
        the cost (laneM).
    """
    interface_nbs = {nb for nb in v.nn if getattr(nb, 'is_interface', False)}
    if len(interface_nbs) < 2:
        return np.zeros(dim)

    phases = getattr(v, 'interface_phases', frozenset())
    if len(phases) < 2:
        return np.zeros(dim)

    phase_list = sorted(phases)
    gamma = mps.get_gamma_pair(phase_list[0], phase_list[1])
    if gamma == 0.0:
        return np.zeros(dim)

    if curvature_path == 'csf_dual':
        return _csf_dual_surface_tension(v, dim, gamma, HC, interface_nbs)

    if curvature_path != 'integrated':
        # 'stokes' (the conormal boundary integral over the barycentric
        # dual cell, 2026-05-27 to 2026-10-05) was the cotangent form to
        # round-off on static and moving meshes and was removed (laneM).
        raise ValueError(
            f"Unknown curvature_path={curvature_path!r}; "
            f"expected 'integrated' or 'csf_dual'."
        )

    if dim == 3:
        from ddgclib._curvatures_heron import hndA_i_interface
        HNdA, _C_i = hndA_i_interface(v, interface_nbs | {v}, HC=HC)
        return -gamma * HNdA[:dim]
    else:
        F = np.zeros(dim)
        F[:2] = surface_tension_force_2d(v, gamma, interface_nbs)
        return F


def _csf_dual_surface_tension(
    v, dim: int, gamma: float, HC, interface_nbs,
) -> np.ndarray:
    """Continuum-Surface-Force surface tension aligned with the dual
    face-area vector ``S_inner``.

    Constructs the same |F_st| as the ``'integrated'`` path but in the
    dual-chord outward-normal direction.  Used as an A/B diagnostic to
    quantify how much of the static-droplet residual is direction
    mismatch (S_inner not anti-parallel to t_next - t_prev on irregular
    polygons) vs magnitude mismatch (chord length ≠ R·Δθ).

    For ``γ = 0`` this returns zero exactly.  For a flat interface with
    ``γ > 0`` and ``κ = 0``, ``Δt = 0`` so this returns zero — passes
    the 2A regression guard.
    """
    if gamma == 0.0:
        return np.zeros(dim)

    if dim == 3:
        # Magnitude: |HNdA| from the cotangent-Heron stencil; direction:
        # S_inner unit vector from the dual face-area accumulation.
        from ddgclib._curvatures_heron import hndA_i_interface
        HNdA, _C_i = hndA_i_interface(v, interface_nbs | {v}, HC=HC)
        delta_t_mag = float(np.linalg.norm(HNdA[:dim]))
    else:
        from ddgclib.operators.curvature_2d import (
            integrated_curvature_normal_2d,
        )
        delta_t = integrated_curvature_normal_2d(v, interface_nbs)
        delta_t_mag = float(np.linalg.norm(delta_t))

    if delta_t_mag < 1e-30:
        return np.zeros(dim)

    # S_inner = sum over neighbours j of frac_inner(i,j) * A_ij — the
    # sum of dual-face area vectors weighted by each face's interior-side
    # phase fraction.  For a 2-phase interface vertex with phase set
    # {0, 1}, "interior side" is the higher-phase index by convention.
    from ddgclib.operators.stress import edge_area_vector
    from ddgclib.geometry._dual_split_2d import edge_phase_area_fractions
    phases = sorted(int(k) for k in getattr(v, 'interface_phases', set()))
    if len(phases) < 2:
        return np.zeros(dim)
    inner_phase = phases[-1]

    S_inner = np.zeros(dim)
    for v_j in v.nn:
        # the face the per-phase pressure flux reads (cache, else the
        # per-edge construction of the axis edge_area_source; laneQ)
        A_ij = edge_area_vector(v, v_j, HC, dim)
        fractions = edge_phase_area_fractions(v, v_j, dim=dim, interface=HC)
        if inner_phase in fractions:
            S_inner += fractions[inner_phase] * A_ij[:dim]

    s_mag = float(np.linalg.norm(S_inner))
    if s_mag < 1e-30:
        return np.zeros(dim)

    # F_st_csf = gamma * |Δt| / |S_inner| * S_inner.  This is the
    # FTC magnitude redirected along S_inner — same direction as the
    # outward normal of the dual chord (= the area vector the per-phase
    # pressure flux integrates against).
    return gamma * delta_t_mag / s_mag * S_inner


def multiphase_stress_acceleration(
    v,
    dim: int = 3,
    mps=None,
    HC=None,
    pressure_model=None,
    curvature_path: str = 'integrated',
    area_orientation: str = 'primal_edge',
    face_closure: str = 'renormalise',
    pressure_force: str = 'centred',
) -> np.ndarray:
    """Acceleration from multiphase stress: a_i = F_i / m_i."""
    F = multiphase_stress_force(v, dim=dim, mps=mps, HC=HC,
                                pressure_model=pressure_model,
                                curvature_path=curvature_path,
                                area_orientation=area_orientation,
                                face_closure=face_closure,
                                pressure_force=pressure_force)
    if v.m < 1e-30:
        return np.zeros(dim)
    return F / v.m


# Canonical alias for integrator usage
multiphase_dudt_i = multiphase_stress_acceleration


def explicit_viscous_dt(HC, mps, dim: int = 3, c_visc: float = 0.5) -> float:
    """Viscous restriction of an explicit time step on the mesh *HC*::

        dt_visc = c_visc * min_{(i,j), k} |x_j - x_i|^2 / nu_k,
        nu_k = mu_k / rho0_k

    The minimum runs over the edges and, on each edge, over the phases
    whose sub-face the two-point viscous flux of
    :func:`multiphase_stress_force` books there
    (``edge_phase_area_fractions``): a bulk edge sees its own phase, an
    edge at the interface both.  ``inf`` when no phase is viscous.

    The flux ``(mu_k / |d_ij|) (u_j - u_i) (d_hat . A_ij^(k))`` is a
    weighted graph Laplacian ``a_i = (1 / m_i) sum_j w_ij (u_j - u_i)``;
    explicit Euler in the velocity is stable for ``dt lambda_max <= 2``
    of that operator.  ``|d|^2 / nu`` on the shortest edge is the cheap
    stand-in for ``1 / lambda_max``; the constant is calibrated, not
    derived (laneS, 2026-12-06, docs_temp/debug_session/
    laneS-viscous-time-step.md: on the diagonal 2D droplet meshes 2/2 to
    5/5 the limit ``dt lambda_max = 2`` is 0.823 / 0.860 / 0.808 / 0.764
    of this number, and at 4/4 the run is stable at 0.798 and lost at
    0.829; ``c_visc = 0.5`` keeps a margin of 1.5 to 1.7 there).  The
    stand-in is conservative where the shortest edge is isolated: on the
    stitched outer 5 / droplet 4 mesh the limit sits at 11.25 of this
    number.
    Call it on the set-up mesh (duals and phase split computed) and take
    the minimum with the acoustic and capillary steps.
    """
    nu = [float(ph.mu) / float(ph.rho0) for ph in mps.phases]
    limit = float('inf')
    for v in HC.V:
        x_i = v.x_a[:dim]
        for v_j in v.nn:
            d = v_j.x_a[:dim] - x_i
            d2 = float(np.dot(d, d))
            if d2 < 1e-30:
                continue
            for k, frac in edge_phase_area_fractions(
                    v, v_j, dim=dim, interface=HC).items():
                if frac > 0.0 and nu[k] > 0.0:
                    limit = min(limit, d2 / nu[k])
    return c_visc * limit
