"""Fluid-particle coupling for DEM (unresolved point particles).

Provides drag force computation, fluid velocity interpolation at particle
centres, the undisturbed pressure-gradient (buoyancy) force and the
reaction force feedback onto mesh vertices.

The coupler interpolates the fluid velocity to the particle with weights
``w_pi`` on nearby mesh vertices: inverse distance over the ``n_nearest``
vertices (``transfer='idw'``), or a compact smooth kernel of a given
radius normalized with the dual volumes (``transfer='kernel'``,
:func:`kernel_stencil`).  The same weights carry the fluid velocity to
the particle and the drag reaction back, so the drag exchange conserves
the momentum of fluid + particles exactly (Newton III) and only
dissipates energy (the exchange power is ``-D . (u_f - v) <= 0``).

Method choices are axes of the solver method registry
(``ddgclib.methods``, group ``particles``): ``particle_coupling``
(``'one_way'`` / ``'two_way'``: whether the fluid force reads the
reaction, applied by ``SolverMethods.dudt_fn(coupler=...)``),
``particle_drag_update`` (``'explicit'`` / ``'exponential'``),
``particle_pressure_force`` (``None`` / ``'pressure_gradient'``),
``particle_transfer`` (``'idw'`` / ``'kernel'``) and
``particle_self_correction`` (``None`` / ``'regularized_stokeslet'`` /
``'regularized_oseenlet'``), the last four applied by
``SolverMethods.particle_coupler``.

Usage (one explicit step, every force from the state at time n)
--------------------------------------------------------------
::

    coupler = methods.particle_coupler(HC, ps, mu=mu, rho_f=rho_f)
    dudt_fn = methods.dudt_fn(HC, mu=mu, pressure_model=eos, coupler=coupler)

    for step in range(n_steps):
        coupler.fluid_to_particle(dt)     # drag (+ pressure force) at time n
        coupler.particle_to_fluid(dt)     # reaction, reset every step
        methods.integrate(HC, bV, dudt_fn, dt=dt, n_steps=1, ...)
        dem_step(ps, detector, model, dt=dt, dim=dim,
                 method='symplectic_euler',
                 external_forces_fn=coupler.get_external_forces_fn())

The drag impulse the particle receives in ``dem_step`` is ``dt D`` only for
``method='symplectic_euler'`` (any ``n_sub``); velocity Verlet averages
the force of the previous and the current step, so the pair exchange is
then conserved only up to ``dt (D^{n-1} - D^n) / 2`` per step.
"""

from __future__ import annotations

import functools
from typing import Optional

import numpy as np

from ddgclib.dem._particle import Particle, ParticleSystem


def _idw_stencil(
    query: np.ndarray,
    positions: np.ndarray,
    n_nearest: int,
    kdtree=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Indices of the ``n_nearest`` vertices to *query* and their
    normalized inverse-distance weights (``sum(w) == 1``)."""
    n = len(positions)
    if kdtree is not None:
        dists, indices = kdtree.query(query, k=min(n_nearest, n))
        if np.ndim(indices) == 0:
            indices = [int(indices)]
            dists = [float(dists)]
    else:
        # Brute-force fallback
        diff = positions - query[np.newaxis, :]
        all_dists = np.linalg.norm(diff, axis=1)
        k = min(n_nearest, n)
        if k >= n:
            indices = np.arange(n)
        else:
            indices = np.argpartition(all_dists, k)[:k]
        dists = all_dists[indices]

    # Inverse-distance weights
    dists = np.asarray(dists, dtype=float)
    weights = 1.0 / np.maximum(dists, 1e-30)
    weights /= weights.sum()
    return np.asarray(indices, dtype=int), weights


def wendland_c2(q: np.ndarray) -> np.ndarray:
    """Wendland C2 kernel shape ``(1 - q)^4 (1 + 4 q)`` for ``q < 1``, zero
    beyond (not normalized; smooth, positive, compact support ``q < 1``)."""
    q = np.asarray(q, dtype=float)
    return np.where(q < 1.0, (1.0 - q)**4 * (1.0 + 4.0 * q), 0.0)


# eps <1/r> of the normalized 3D Wendland C2 kernel W^ of support radius
# eps: <1/r> = int int W^(x) W^(y) / |x - y| dx dy.  Newton's shell theorem
# reduces it to polynomial integrals over q = r / eps (exact value
# 1536 / 715 = 2.14825...; a Monte Carlo sample of 4e5 pairs gives 2.152).
_WENDLAND_C2_INV_R = 1536.0 / 715.0


def kernel_self_mobility(radius: float) -> float:
    """``mu`` times the self-mobility of a force spread with the 3D
    Wendland C2 kernel of support *radius* in unbounded Stokes flow.

    A force ``F`` on the fluid with density ``F W^(x)`` (``W^`` the
    normalized kernel) drives a flow whose kernel average is
    ``u = F * kernel_self_mobility(radius) / mu``.  The Oseen tensor
    averaged over directions is ``I / (6 pi mu r)``, so the value is
    ``<1/r> / (6 pi) = 1 / (6 pi a_eff)`` with the effective radius
    ``a_eff = radius / 2.148 = 0.4655 radius``.
    """
    return _WENDLAND_C2_INV_R / (6.0 * np.pi * radius)


@functools.lru_cache(maxsize=1)
def _oseen_factor_table() -> tuple[np.ndarray, np.ndarray]:
    """``kernel_oseen_factor`` on ``Re_R = 10^-3 .. 10^3`` (Fourier
    integrals of the Wendland C2 kernel of support 1, evaluated once)."""
    x, wq = np.polynomial.legendre.leggauss(256)
    r, wq = 0.5 * (x + 1.0), 0.5 * wq
    Wr = wendland_c2(r) * r * r
    # graded near k = 0, where g(s) falls off at k ~ Re
    k = np.concatenate([np.geomspace(1e-7, 1.0, 600, endpoint=False),
                        np.linspace(1.0, 120.0, 6001)])
    # normalized Fourier transform W^(k) = int W sinc(k r) dV / int W dV
    Wk2 = ((np.sinc(np.outer(k, r) / np.pi) * Wr) @ wq / (Wr @ wq))**2
    stokes = np.trapezoid(Wk2, k) * 4.0 / 3.0
    re = np.logspace(-3.0, 3.0, 121)
    s = re[:, np.newaxis] / k[np.newaxis, :]
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        g = np.where(s < 1e-2, 4.0 / 3.0 - 4.0 / 15.0 * s**2,
                     2.0 * ((1.0 + s**2) * np.arctan(s) / s**3 - 1.0 / s**2))
    return re, np.trapezoid(Wk2 * g, k, axis=1) / stokes


def kernel_oseen_factor(re: float) -> float:
    """Ratio of the steady Oseen to the Stokes self-mobility of the 3D
    Wendland C2 kernel at the kernel Reynolds number
    ``re = rho_f |U| R / mu`` (``U`` the slip velocity, ``R`` the radius).

    The force F moving at U through fluid at rest drives, in its frame,
    ``u^(k) = (I - k k / k^2) F W^(k) / (mu k^2 - i rho_f k . U)``; the
    kernel average along F (parallel to U) is ``F / (4 pi^2 mu) int
    |W^|^2 g(s) dk``, ``g(s) = 2 [(1 + s^2) atan(s) / s^3 - 1 / s^2]``,
    ``s = rho_f |U| / (mu k)``, which is ``M`` at ``re = 0`` (``g = 4/3``).
    1 at ``re -> 0``, 0.85 at 1, 0.30 at 12.4; tabulated on ``1e-3 .. 1e3``
    and held constant beyond.
    """
    table_re, table = _oseen_factor_table()
    if re <= table_re[0]:            # linear in re towards 1 at re = 0
        return float(1.0 + (table[0] - 1.0) * max(re, 0.0) / table_re[0])
    return float(np.interp(np.log(re), np.log(table_re), table))


def kernel_stencil(
    query: np.ndarray,
    positions: np.ndarray,
    volumes: np.ndarray,
    radius: float,
    kdtree=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vertices within *radius* of *query* and their kernel weights.

    ``w_i = W(|x_i - x_p| / radius) V_i / sum_j W(|x_j - x_p| / radius) V_j``
    with the Wendland C2 shape ``W`` and the dual volume ``V_i``: a
    partition of unity (``sum(w) == 1``, a constant field is interpolated
    exactly) and a quadrature of the kernel average ``int W^ u dV``.  For a
    linear field the error is ``grad u . sum_i w_i (x_i - x_p)``, the
    discrete first moment of the weights: zero on a stencil symmetric
    about *query*, else of the size of the dual-volume quadrature error
    (see ``test_dem_coupling.py::TestKernelTransfer``), and of the size
    of the radius where the support is cut by the boundary.  Raises
    ``ValueError`` when no vertex lies inside the support.
    """
    if kdtree is not None:
        indices = np.asarray(kdtree.query_ball_point(query, radius), dtype=int)
    else:
        dist = np.linalg.norm(positions - query[np.newaxis, :], axis=1)
        indices = np.flatnonzero(dist < radius)
    q = np.linalg.norm(positions[indices] - query[np.newaxis, :],
                       axis=1) / radius
    weights = wendland_c2(q) * volumes[indices]
    keep = weights > 0.0
    indices, weights = indices[keep], weights[keep]
    if len(indices) == 0:
        raise ValueError(
            f"no vertex with a positive dual volume within the kernel radius "
            f"{radius:g} of {np.asarray(query).tolist()}: raise kernel_radius")
    return indices, weights / weights.sum()


def _nodal_pressure(v) -> float:
    return float(np.asarray(v.p).ravel()[0])


def pressure_gradient_at_particle(
    x_p: np.ndarray,
    vertices: list,
    positions: np.ndarray,
    indices: np.ndarray,
) -> np.ndarray:
    """Least-squares gradient of the nodal pressure over a vertex stencil.

    Fits ``p(x) = p_0 + g . (x - x_p)`` to the nodal pressures ``v.p`` of
    ``vertices[indices]``; exact for a linear pressure field (for example
    the hydrostatic one) on any stencil of at least ``dim + 1`` vertices
    that are not all on one hyperplane.  Raises ``ValueError`` otherwise.
    """
    dim = positions.shape[1]
    dx = positions[indices] - x_p[np.newaxis, :]
    scale = float(np.max(np.abs(dx))) or 1.0
    A = np.hstack([np.ones((len(indices), 1)), dx / scale])
    p = np.array([_nodal_pressure(vertices[i]) for i in indices])
    sol, _, rank, _ = np.linalg.lstsq(A, p, rcond=None)
    if rank < dim + 1:
        raise ValueError(
            f"pressure gradient stencil of {len(indices)} vertices is "
            f"degenerate in {dim}D (rank {rank}); raise n_nearest")
    return sol[1:] / scale


def particle_volume(p: Particle, dim: int) -> float:
    """Volume of a spherical particle (a disk of unit thickness in 2D, as
    in :meth:`Particle.sphere`)."""
    if dim == 3:
        return (4.0 / 3.0) * np.pi * p.radius**3
    return np.pi * p.radius**2


def _build_kdtree(positions: np.ndarray):
    """Build a scipy KDTree from vertex positions.

    Returns ``None`` if scipy is not available (graceful degradation).
    """
    try:
        from scipy.spatial import KDTree
        return KDTree(positions)
    except ImportError:
        return None


def interpolate_fluid_at_particle(
    p: Particle,
    vertices: list,
    positions: np.ndarray,
    dim: int,
    n_nearest: int = 6,
    kdtree=None,
) -> tuple[np.ndarray, float]:
    """Interpolate fluid velocity and pressure at particle centre.

    Uses inverse-distance-weighted (IDW) interpolation from the
    ``n_nearest`` mesh vertices.

    Parameters
    ----------
    p : Particle
        The DEM particle whose centre is the query point.
    vertices : list
        All mesh vertex objects (must have ``.x_a``, ``.u``, ``.p``).
    positions : np.ndarray
        Shape ``(N, dim)`` array of vertex positions (precomputed).
    dim : int
        Spatial dimension.
    n_nearest : int
        Number of neighbours for IDW interpolation.
    kdtree : scipy.spatial.KDTree or None
        Pre-built KDTree (if ``None``, brute-force nearest-neighbour).

    Returns
    -------
    u_fluid : np.ndarray
        Interpolated fluid velocity at particle centre, shape ``(dim,)``.
    p_fluid : float
        Interpolated fluid pressure at particle centre.
    """
    indices, weights = _idw_stencil(p.x_a[:dim], positions, n_nearest, kdtree)

    u_fluid = np.zeros(dim)
    p_fluid = 0.0
    for w, idx in zip(weights, indices):
        v = vertices[idx]
        u_fluid += w * np.asarray(v.u[:dim], dtype=float)
        p_fluid += w * _nodal_pressure(v)

    return u_fluid, p_fluid


def apply_particle_feedback(
    force: np.ndarray,
    p: Particle,
    vertices: list,
    positions: np.ndarray,
    dim: int,
    n_nearest: int = 6,
    kdtree=None,
) -> None:
    """Distribute a reaction force from a particle back onto mesh vertices.

    Uses the same IDW weighting as :func:`interpolate_fluid_at_particle`
    so that momentum is conserved (action = −reaction).

    Parameters
    ----------
    force : np.ndarray
        The reaction force to distribute (typically ``-F_drag``).
    p : Particle
        The particle sourcing the reaction.
    vertices : list
        Mesh vertex objects (must have ``.force`` or we add to ``.u``
        via direct force attribute).
    positions : np.ndarray
        Shape ``(N, dim)`` vertex positions.
    dim : int
    n_nearest : int
    kdtree : scipy.spatial.KDTree or None
    """
    indices, weights = _idw_stencil(p.x_a[:dim], positions, n_nearest, kdtree)

    for w, idx in zip(weights, indices):
        v = vertices[idx]
        # Add feedback force as acceleration impulse on fluid vertex
        f_share = w * force
        if hasattr(v, "dem_feedback_force"):
            v.dem_feedback_force[:dim] += f_share[:dim]
        else:
            v.dem_feedback_force = np.zeros(dim)
            v.dem_feedback_force[:dim] = f_share[:dim]


def _stokes_drag(
    u_rel: np.ndarray, R: float, mu: float
) -> np.ndarray:
    """Stokes drag: ``F = 6 * pi * mu * R * u_rel``."""
    return 6.0 * np.pi * mu * R * u_rel


def _schiller_naumann_drag(
    u_rel: np.ndarray, R: float, mu: float, rho_f: float
) -> np.ndarray:
    """Schiller-Naumann drag correlation.

    ::

        F = 6 * pi * mu * R * u_rel * (1 + 0.15 * Re^0.687)

    Valid for ``Re < 800``.
    """
    u_mag = float(np.linalg.norm(u_rel))
    Re = rho_f * u_mag * (2.0 * R) / max(mu, 1e-30)
    correction = 1.0 + 0.15 * Re**0.687
    return 6.0 * np.pi * mu * R * u_rel * correction


class FluidParticleCoupler:
    """Coupling between the fluid mesh and unresolved DEM particles.

    Per particle and step, :meth:`fluid_to_particle` computes from the
    state at time n

    - the drag ``D = c (u_f - v)``, ``c = 3 pi mu d`` (Stokes) times the
      Schiller-Naumann correction, with ``u_f`` the IDW interpolated fluid
      velocity (``drag_update='explicit'``); or the mean drag of the
      closed-form relaxation of ``m dv/dt = c (u_f - v) + F_o`` with
      ``u_f`` and ``F_o = m g + F_p`` held over the step
      (``drag_update='exponential'``)::

          v' = v_inf + (v - v_inf) exp(-dt / tau_p),  v_inf = u_f + F_o / c,
          tau_p = m / c,   D = m (v' - v) / dt - F_o,

      exact for any ``dt`` (the explicit update diverges for
      ``dt > 2 tau_p``);
    - with ``pressure_force='pressure_gradient'``, the force of the
      undisturbed fluid pressure on the particle volume ``V_p``::

          F_p = -V_p (grad p + rho_f (g - g_f)),

      ``grad p`` the least-squares gradient of the nodal pressure over the
      drag stencil (:func:`pressure_gradient_at_particle`), ``g`` the
      particle gravity ``ps.gravity`` and ``g_f`` the body force the fluid
      carries (*body_force*).  When the fluid carries gravity
      (``g_f = g``) this is ``-V_p grad p``, the buoyancy of the
      hydrostatic pressure; when it carries the reduced pressure
      (``g_f = 0``) the hydrostatic part ``-rho_f V_p g`` is added here.

    The weights ``w_i`` are inverse distance over the ``n_nearest``
    vertices (``transfer='idw'``) or the dual-volume normalized Wendland
    C2 kernel of support *kernel_radius* (``transfer='kernel'``,
    :func:`kernel_stencil`).  With ``self_correction=
    'regularized_stokeslet'`` (3D, kernel only) the particle sees the fluid
    velocity without its own disturbance, ``u_f* = u_f + M D`` with the
    unbounded self-mobility ``M`` of the kernel
    (:func:`kernel_self_mobility`).  Since ``D = c (u_f* - v)`` this is
    the drag coefficient ``c' = c / (1 - c M)`` against the plain ``u_f``,
    used in both drag updates; ``c M = a / a_eff`` must be below one.
    ``self_correction='regularized_oseenlet'`` scales ``M`` by the steady
    Oseen factor of the kernel at the kernel Reynolds number of the slip
    (:func:`kernel_oseen_factor`), for particles that outrun their
    disturbance.

    :meth:`particle_to_fluid` writes the reaction ``-w_i D`` of the drag
    onto the stencil vertices (``v.dem_feedback_force``, reset on every
    vertex at each call).  The pressure force has no reaction on the fluid:
    the point-particle fluid fills the particle volume, and ``F_p`` is the
    weight of that fluid, so the walls carry the true total weight.
    Whether the fluid reads the reaction (two-way) is the method axis
    ``particle_coupling``, applied by ``SolverMethods.dudt_fn(coupler=)``.

    Parameters
    ----------
    HC : Complex
        The hyperct simplicial complex (fluid mesh).
    ps : ParticleSystem
        The DEM particle system.
    dim : int
        Spatial dimension.
    drag_model : str
        ``"stokes"`` or ``"schiller_naumann"``.
    mu : float
        Dynamic viscosity [Pa.s].
    rho_f : float
        Fluid density [kg/m^3].
    n_nearest : int
        Number of nearest vertices for IDW interpolation.
    drag_update : str
        ``"explicit"`` (default) or ``"exponential"`` (method axis
        ``particle_drag_update``).
    pressure_force : str or None
        ``None`` (default: no buoyancy) or ``"pressure_gradient"`` (method
        axis ``particle_pressure_force``).
    body_force : array-like or None
        Body force per unit mass that the fluid force carries (the
        ``body_force`` of ``SolverMethods.dudt_fn``); ``None`` = none.
        Read by the pressure force only.
    transfer : str
        ``"idw"`` (default) or ``"kernel"`` (method axis
        ``particle_transfer``).
    kernel_radius : float or None
        Support radius of the kernel, required by ``transfer="kernel"``.
        It is a length of its own, not tied to the mesh edge.
    self_correction : str or None
        ``None`` (default), ``"regularized_stokeslet"`` or
        ``"regularized_oseenlet"`` (method axis
        ``particle_self_correction``).
    """

    def __init__(
        self,
        HC,
        ps: ParticleSystem,
        dim: int = 3,
        drag_model: str = "stokes",
        mu: float = 8.9e-4,
        rho_f: float = 1000.0,
        n_nearest: int = 6,
        drag_update: str = "explicit",
        pressure_force: Optional[str] = None,
        body_force=None,
        transfer: str = "idw",
        kernel_radius: Optional[float] = None,
        self_correction: Optional[str] = None,
    ):
        self.HC = HC
        self.ps = ps
        self.dim = dim
        self.mu = mu
        self.rho_f = rho_f
        self.n_nearest = n_nearest

        if drag_model == "stokes":
            self._drag_fn = _stokes_drag
        elif drag_model == "schiller_naumann":
            self._drag_fn = _schiller_naumann_drag
        else:
            raise ValueError(
                f"Unknown drag model {drag_model!r}. "
                f"Available: 'stokes', 'schiller_naumann'"
            )
        self._drag_model = drag_model

        if drag_update not in ("explicit", "exponential"):
            raise ValueError(
                f"Unknown drag update {drag_update!r}. "
                f"Available: 'explicit', 'exponential'"
            )
        self.drag_update = drag_update
        if pressure_force not in (None, "pressure_gradient"):
            raise ValueError(
                f"Unknown pressure force {pressure_force!r}. "
                f"Available: None, 'pressure_gradient'"
            )
        if pressure_force is not None and n_nearest < dim + 1:
            raise ValueError(
                f"pressure_force needs n_nearest >= dim + 1 = {dim + 1}")
        self.pressure_force = pressure_force
        self.body_force = (np.zeros(dim) if body_force is None
                           else np.asarray(body_force, dtype=float))
        if self.body_force.shape != (dim,):
            raise ValueError(f"body_force must have {dim} components")
        if transfer not in ("idw", "kernel"):
            raise ValueError(f"Unknown transfer {transfer!r}. "
                             f"Available: 'idw', 'kernel'")
        if (transfer == "kernel") != (kernel_radius is not None):
            raise ValueError("transfer='kernel' needs kernel_radius > 0, and "
                             "kernel_radius applies to it only")
        if kernel_radius is not None and not kernel_radius > 0:
            raise ValueError("kernel_radius must be > 0")
        if self_correction not in (None, "regularized_stokeslet",
                                   "regularized_oseenlet"):
            raise ValueError(f"Unknown self correction {self_correction!r}. "
                             f"Available: None, 'regularized_stokeslet', "
                             f"'regularized_oseenlet'")
        if self_correction is not None and (transfer != "kernel" or dim != 3):
            raise ValueError(
                f"self_correction={self_correction!r} needs "
                "transfer='kernel' in 3D (the unbounded self-mobility of the "
                "inverse-distance stencil is not known; 2D Stokes flow has "
                "none)")
        self.transfer = transfer
        self.kernel_radius = kernel_radius
        self.self_correction = self_correction
        self._self_mobility = (kernel_self_mobility(kernel_radius) / mu
                               if self_correction is not None else 0.0)

        # Per-particle forces of the last fluid_to_particle call, the
        # stencil (vertex indices, weights) they were computed on and the
        # vertex list the indices refer to.
        self._drag_forces: dict[int, np.ndarray] = {}
        self._pressure_forces: dict[int, np.ndarray] = {}
        self._stencils: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._stencil_vertices: Optional[list] = None

        # Cached mesh data (call cache_mesh_data() for fixed meshes)
        self._cached_vertices: Optional[list] = None
        self._cached_positions: Optional[np.ndarray] = None
        self._cached_kdtree = None

    def cache_mesh_data(self) -> None:
        """Pre-compute and cache vertex list, positions, and KDTree.

        Call once after mesh setup for fixed (non-moving) meshes.  Avoids
        rebuilding these data structures every coupling step.
        """
        self._cached_vertices, self._cached_positions = (
            self._get_vertices_and_positions()
        )
        self._cached_kdtree = _build_kdtree(self._cached_positions)

    def invalidate_cache(self) -> None:
        """Clear cached mesh data (call after mesh topology changes)."""
        self._cached_vertices = None
        self._cached_positions = None
        self._cached_kdtree = None

    def _get_vertices_and_positions(self) -> tuple[list, np.ndarray]:
        """Extract vertex list and position array from the fluid mesh."""
        vertices = list(self.HC.V)
        dim = self.dim
        positions = np.array([v.x_a[:dim] for v in vertices])
        return vertices, positions

    @property
    def drag_forces(self) -> dict[int, np.ndarray]:
        """Drag ``D`` per particle id of the last :meth:`fluid_to_particle`
        (the mean drag over the step for ``drag_update='exponential'``)."""
        return self._drag_forces

    @property
    def pressure_forces(self) -> dict[int, np.ndarray]:
        """Pressure-gradient force ``F_p`` per particle id (empty when
        ``pressure_force`` is None)."""
        return self._pressure_forces

    def _drag_coefficient(self, u_rel: np.ndarray, R: float) -> float:
        """Linear drag coefficient ``c`` with ``D = c u_rel`` (the
        Schiller-Naumann correction frozen at the current ``|u_rel|``)."""
        c = 6.0 * np.pi * self.mu * R
        if self._drag_model == "schiller_naumann":
            Re = (self.rho_f * float(np.linalg.norm(u_rel)) * (2.0 * R)
                  / max(self.mu, 1e-30))
            c *= 1.0 + 0.15 * Re**0.687
        return c

    def _stencil(self, x_p: np.ndarray, positions: np.ndarray,
                 volumes: Optional[np.ndarray],
                 kdtree) -> tuple[np.ndarray, np.ndarray]:
        """Vertex indices and transfer weights of the particle at *x_p*."""
        if self.transfer == "kernel":
            return kernel_stencil(x_p, positions, volumes,
                                  self.kernel_radius, kdtree)
        return _idw_stencil(x_p, positions, self.n_nearest, kdtree)

    def _self_correction_factor(self, u_rel: np.ndarray, R: float,
                                F_o: np.ndarray) -> float:
        """``c' / c = 1 / (1 - c M)`` of the self correction (1 without),
        with the Schiller-Naumann factor of *c* frozen at *u_rel*.  For
        ``'regularized_oseenlet'`` ``M`` is scaled by
        :func:`kernel_oseen_factor` at the kernel Reynolds number of the
        slip ``|F_o| / c`` (the slip against the undisturbed fluid in the
        drag-dominated limit, ``F_o = m g + F_p``)."""
        if self.self_correction is None:
            return 1.0
        c = self._drag_coefficient(u_rel, R)
        cM = c * self._self_mobility
        if self.self_correction == "regularized_oseenlet":
            slip = float(np.linalg.norm(F_o)) / c
            cM *= kernel_oseen_factor(
                self.rho_f * slip * self.kernel_radius / self.mu)
        if not cM < 1.0:
            raise ValueError(
                f"self correction needs c M = a / a_eff < 1, got {cM:.3g}: "
                f"the kernel radius {self.kernel_radius:g} is too small for "
                f"a particle of radius {R:g}")
        return 1.0 / (1.0 - cM)

    def interpolated_fluid_velocity(self, p: Particle) -> np.ndarray:
        """``u_f(x_p) = sum_i w_pi u_i`` with the coupler's own transfer
        weights on the current state (without the self correction)."""
        vertices, positions = self._get_vertices_and_positions()
        volumes = (np.array([float(getattr(v, 'dual_vol', 0.0))
                             for v in vertices])
                   if self.transfer == "kernel" else None)
        indices, weights = self._stencil(p.x_a[:self.dim], positions,
                                         volumes, _build_kdtree(positions))
        return sum(w * np.asarray(vertices[i].u[:self.dim], dtype=float)
                   for w, i in zip(weights, indices))

    def fluid_to_particle(self, dt: float) -> None:
        """Drag (and pressure force) on every particle from the current
        state; stored for :meth:`get_external_forces_fn` and
        :meth:`particle_to_fluid`.

        Call at the start of the joint step, before the fluid and the DEM
        step (see the module docstring).
        """
        if self._cached_vertices is not None:
            vertices = self._cached_vertices
            positions = self._cached_positions
            kdtree = self._cached_kdtree
        else:
            vertices, positions = self._get_vertices_and_positions()
            kdtree = _build_kdtree(positions)

        self._drag_forces.clear()
        self._pressure_forces.clear()
        self._stencils.clear()
        self._stencil_vertices = vertices

        if len(vertices) == 0:
            return

        dim = self.dim
        g = np.asarray(self.ps.gravity, dtype=float)[:dim]
        # dual volumes of the current duals (never cached: they change
        # with every dual refresh)
        volumes = (np.array([float(getattr(v, 'dual_vol', 0.0))
                             for v in vertices])
                   if self.transfer == "kernel" else None)
        for p in self.ps.particles:
            if p.boundary:
                continue

            x_p = p.x_a[:dim]
            indices, weights = self._stencil(x_p, positions, volumes, kdtree)
            u_fluid = np.zeros(dim)
            for w, idx in zip(weights, indices):
                u_fluid += w * np.asarray(vertices[idx].u[:dim], dtype=float)

            u_rel = u_fluid - p.u[:dim]

            F_p = np.zeros(dim)
            if self.pressure_force == "pressure_gradient":
                grad_p = pressure_gradient_at_particle(
                    x_p, vertices, positions, indices)
                F_p = -particle_volume(p, dim) * (
                    grad_p + self.rho_f * (g - self.body_force))
                self._pressure_forces[p.id] = F_p
            F_o = p.m * g + F_p

            if self._drag_model == "stokes":
                F_drag = self._drag_fn(u_rel, p.radius, self.mu)
            else:
                F_drag = self._drag_fn(u_rel, p.radius, self.mu, self.rho_f)
            # self correction: drag coefficient c' = c / (1 - c M)
            boost = self._self_correction_factor(u_rel, p.radius, F_o)
            F_drag = boost * F_drag

            if self.drag_update == "exponential":
                c = boost * self._drag_coefficient(u_rel, p.radius)
                v_inf = u_fluid + F_o / c
                relax = -np.expm1(-dt * c / p.m)   # 1 - exp(-dt / tau_p)
                F_drag = (p.m / dt) * relax * (v_inf - p.u[:dim]) - F_o

            # Store for feedback phase and for get_external_forces_fn()
            self._drag_forces[p.id] = F_drag
            self._stencils[p.id] = (indices, weights)

    def particle_to_fluid(self, dt: float) -> None:
        """Write the drag reaction onto the mesh vertices.

        Every vertex's ``dem_feedback_force`` is reset to zero, then
        particle p adds ``-w_i D_p`` to the vertices of the stencil its
        drag was computed on (Newton III with the interpolation weights,
        ``sum_i w_i = 1``).  The fluid reads it only with
        ``particle_coupling='two_way'``.  Call after
        :meth:`fluid_to_particle` and before the fluid step.
        """
        vertices = self._stencil_vertices
        if vertices is None:
            vertices = list(self.HC.V)
        dim = self.dim
        for v in vertices:
            v.dem_feedback_force = np.zeros(dim)
        for pid, F_drag in self._drag_forces.items():
            indices, weights = self._stencils[pid]
            for w, idx in zip(weights, indices):
                vertices[idx].dem_feedback_force -= w * F_drag

    def get_external_forces_fn(self):
        """Return a callable ``fn(ps)`` for use as ``external_forces_fn``.

        This allows the coupler to be plugged into ``dem_step()`` directly.
        The returned function applies the stored drag and pressure forces.
        """
        def _apply_drag(ps: ParticleSystem) -> None:
            for p in ps.particles:
                if p.id in self._drag_forces:
                    p.force[:self.dim] += self._drag_forces[p.id]
                if p.id in self._pressure_forces:
                    p.force[:self.dim] += self._pressure_forces[p.id]

        return _apply_drag
