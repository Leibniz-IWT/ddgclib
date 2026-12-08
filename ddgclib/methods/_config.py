"""``SolverMethods``: one explicit, validated, serialisable record of every
method choice a dynamic run makes, plus builders that turn it into the
objects the integrators consume.

Design rule
-----------
This is a NAMING + PLUMBING + RECORDING layer.  The builders produce
exactly the ``functools.partial`` objects and integrator kwargs the case
runners built by hand before (see ``ddgclib/tests/test_methods.py`` for
the bit-identity proofs), so no pinned baseline moves.  Choices that the
operator layer still makes implicitly (by dimension, by cache presence)
are not changed here; :func:`ddgclib.methods.effective_methods` resolves
and records them.

Methods vs. geometry / physics
------------------------------
Fields of :class:`SolverMethods` are METHOD choices only.  Geometry and
physics objects (``HC``, ``mps``, ``domain_bounds``, ``mu``, the EOS, a
custom retopology callable, a ``boundary_filter``) are passed to the
builders at build time.

Typical use in a case runner (the setup takes the config and builds the
force with :meth:`SolverMethods.dudt_fn` and its retopology function with
:meth:`SolverMethods.retopologize_fn`, so every axis of the preset is
applied, not only recorded)::

    from ddgclib.methods import PRESETS, record_methods

    methods = PRESETS['oscillating_droplet_2D']
    HC, bV, mps, bc_set, dudt_fn, _, params = setup_oscillating_droplet(
        dim=2, ..., methods=methods)
    t_final = methods.integrate(HC, bV, dudt_fn, dt=dt, n_steps=n_steps,
                                bc_set=bc_set, callback=callback, mps=mps)
    record_methods('results/methods.json', methods, HC,
                   extra={'dt': dt, 'n_steps': n_steps})
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, fields, replace
from functools import partial
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ddgclib.methods._axes import AXES, MethodOption

__all__ = ['SolverMethods']

# Fields that are only meaningful for the multiphase pipeline.  For a
# single-phase config they must stay at their defaults.
_MULTI_ONLY = ('projection_every', 'split_method', 'curvature_path',
               'phase_ledger', 'face_closure', 'simplex_vote',
               'pressure_force')

# Connectivity values whose retopology function runs the multiphase
# redistribution block (so remap / projection_every can apply).
_RECONNECTING = ('delaunay', 'adaptive', 'delaunay_material', 'periodic')

# Connectivity values for which frozen_set='membership' is implemented:
# bV is rebuilt from the hull of a NEW connectivity inside _retopologize
# (or retopologize_periodic, laneG) and nothing else creates, moves or
# removes wall vertices.  'adaptive' also rebuilds the hull but is
# excluded: hyperct.remesh splits wall edges into vertices that are not
# members and collapses / smooths members that are off the hull
# (measured, laneL fix round 1).
_HULL_REBUILDING = ('delaunay', 'periodic')

# Connectivity values whose retopology function applies the 3D axis
# edge_area_source (laneQ; 'periodic' since laneG), and the subset that
# builds the batch_e_star fan cache ('e_star_cache').
_EDGE_AREA_CONNECTIVITIES = ('delaunay', 'dual_only', 'dual_only_bare',
                             'delaunay_material', 'periodic')
_FAN_CACHE_CONNECTIVITIES = ('delaunay', 'dual_only')

# Axes of the unresolved-particle coupler (ddgclib.dem.FluidParticleCoupler).
_PARTICLE_AXES = ('particle_coupling', 'particle_drag_update',
                  'particle_pressure_force', 'particle_transfer',
                  'particle_self_correction')


@dataclass(frozen=True)
class SolverMethods:
    """Every explicit method choice of a dynamic run.

    One field per explicit axis in :data:`ddgclib.methods.AXES`.  See
    that registry (or ``METHODS.md``) for the allowed values, their
    status and evidence.  Construction validates the combination and
    raises ``ValueError`` for combinations the code would otherwise
    silently ignore (e.g. a conservative remap under ``dual_only``).
    """

    dim: int
    phases: str = 'single'
    integrator: str = 'symplectic_euler'
    connectivity: str = 'delaunay'
    remap: str | None = None
    remap_unchanged: str = 'keep'
    delaunay_ties: str | None = None
    frozen_set: str = 'hull'
    wall_clamp: str | None = None
    projection_every: int = 1
    redistribute_mass: bool = False
    split_method: str = 'neighbour_count'
    phase_ledger: str = 'volume'
    simplex_vote: str = 'bulk_majority'
    curvature_path: str = 'integrated'
    face_closure: str = 'renormalise'
    pressure_flux: str = 'centred'
    pressure_force: str = 'centred'
    viscous_flux: str = 'two_point'
    area_orientation: str = 'primal_edge'
    force_balance: str | None = None
    edge_area_source: str | None = None
    density_diffusion: float | None = None
    viscous_dt_factor: float | None = None
    contact_line: str | None = None
    particle_coupling: str = 'one_way'
    particle_drag_update: str = 'explicit'
    particle_pressure_force: str | None = None
    particle_transfer: str = 'idw'
    particle_self_correction: str | None = None
    displacement_eps: float | None = None
    merge_cdist: float | None = None
    merge_method: str = 'merge_all'
    remesh_kwargs: dict[str, Any] | None = None
    periodic_axes: tuple[int, ...] | None = None
    backend: str | None = None
    workers: int | None = None
    label: str = ''
    notes: str = ''

    # ------------------------------------------------------------------
    # validation
    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        if self.dim not in (1, 2, 3):
            raise ValueError(f"dim must be 1, 2 or 3, got {self.dim!r}")
        self._check_choice('phases', self.phases)
        self._check_choice('integrator', self.integrator)
        self._check_choice('connectivity', self.connectivity)
        self._check_choice('remap', self.remap)
        self._check_choice('remap_unchanged', self.remap_unchanged)
        self._check_choice('delaunay_ties', self.delaunay_ties)
        self._check_choice('frozen_set', self.frozen_set)
        self._check_choice('wall_clamp', self.wall_clamp)
        self._check_choice('merge_method', self.merge_method)
        self._check_choice('split_method', self.split_method)
        self._check_choice('simplex_vote', self.simplex_vote)
        self._check_choice('phase_ledger', self.phase_ledger)
        self._check_choice('curvature_path', self.curvature_path)
        self._check_choice('face_closure', self.face_closure)
        self._check_choice('pressure_flux', self.pressure_flux)
        self._check_choice('pressure_force', self.pressure_force)
        self._check_choice('viscous_flux', self.viscous_flux)
        self._check_choice('area_orientation', self.area_orientation)
        self._check_choice('force_balance', self.force_balance)
        self._check_choice('backend', self.backend)
        for name in _PARTICLE_AXES:
            self._check_choice(name, getattr(self, name))
            if getattr(self, name) != AXES[name].default and (
                    self.phases != 'single'):
                # 2026-12-07: the coupler is tested on the single-phase
                # force only (the settling-sphere case).
                raise ValueError(
                    f"{name}={getattr(self, name)!r} is implemented for "
                    "phases='single' only")
        if self.particle_self_correction is not None and (
                self.particle_transfer != 'kernel' or self.dim != 3):
            raise ValueError(
                "particle_self_correction='regularized_stokeslet' needs "
                "particle_transfer='kernel' and dim=3 (the self-mobility is "
                "that of the kernel in unbounded 3D Stokes flow)")

        if self.edge_area_source is not None:
            # 3D axis (laneQ): the retopology that runs must be one that
            # applies it, and the fan cache exists only where it is built.
            if self.dim != 3:
                raise ValueError(
                    "edge_area_source is a 3D axis (2D reads the shared dual "
                    "vertices, 1D the interval): leave it None")
            self._check_choice('edge_area_source', self.edge_area_source)
            if self.connectivity not in _EDGE_AREA_CONNECTIVITIES:
                raise ValueError(
                    f"edge_area_source is not applied by connectivity="
                    f"{self.connectivity!r} ('frozen' never rebuilds the "
                    "duals, 'custom' does not forward it, 'adaptive' is "
                    "2D only); it "
                    f"is implemented for {_EDGE_AREA_CONNECTIVITIES}")
            if (self.edge_area_source == 'e_star_cache'
                    and self.connectivity not in _FAN_CACHE_CONNECTIVITIES):
                raise ValueError(
                    "edge_area_source='e_star_cache' is built by the "
                    f"retopology of connectivity {_FAN_CACHE_CONNECTIVITIES} "
                    f"only; {self.connectivity!r} builds no fan cache: use "
                    "'p_ij_simplex', 'p_ij' or 'p_ij_ring'")
            if (self.backend is not None
                    and self.edge_area_source != 'e_star_cache'):
                raise ValueError(
                    "backend only reaches the batch_e_star fan cache "
                    f"(edge_area_source='e_star_cache'); "
                    f"{self.edge_area_source!r} is computed by numpy")

        if self.density_diffusion is not None and not self.density_diffusion > 0:
            raise ValueError("density_diffusion must be None or > 0")
        if self.viscous_dt_factor is not None:
            # 2026-12-07: the bound is the stiffness diagonal of the
            # simplex-gradient flux, read by symplectic_euler only
            if not self.viscous_dt_factor > 0:
                raise ValueError("viscous_dt_factor must be None or > 0")
            if (self.phases != 'single'
                    or self.viscous_flux not in ('simplex_gradient',
                                                 'two_point_voronoi')
                    or self.integrator != 'symplectic_euler'):
                raise ValueError(
                    "viscous_dt_factor bounds the step by the stiffness of "
                    "viscous_flux='simplex_gradient' or 'two_point_voronoi' "
                    "(phases='single') and is applied by "
                    "integrator='symplectic_euler' only")
        if self.contact_line is not None:
            # laneI: the free-surface energy gradient is a single-phase
            # operator on the boundary facets of the simplex cache.
            if self.phases != 'single':
                raise ValueError("contact_line applies to phases='single' "
                                 "only (the multiphase force carries its "
                                 "own curvature_path)")
            self._check_choice('contact_line', self.contact_line)
        if self.phases == 'film':
            # laneX: a surface mesh has no dual mesh, so only the two
            # connectivity values that never call compute_vd apply, and
            # none of the bulk-only axes.
            if self.connectivity not in ('frozen', 'custom'):
                raise ValueError(
                    "phases='film' (a surface mesh) needs connectivity="
                    "'frozen' or 'custom' (every other retopology runs "
                    "Delaunay / compute_vd on a volumetric complex)")
            if self.redistribute_mass:
                raise ValueError("phases='film' has no dual volumes to "
                                 "redistribute mass over")
            for name in ('pressure_flux', 'viscous_flux'):
                if getattr(self, name) != AXES[name].default:
                    raise ValueError(f"{name} applies to phases='single' only "
                                     "(the film force has no bulk flux)")
            if self.density_diffusion is not None:
                raise ValueError("density_diffusion applies to phases='single' only")
            if self.contact_line is not None:
                raise ValueError("contact_line applies to phases='single' only")
        if self.phases == 'multi':
            if self.pressure_flux != AXES['pressure_flux'].default:
                raise ValueError("pressure_flux applies to phases='single' only "
                                 "(the multiphase force has its own axis, "
                                 "pressure_force)")
            if (self.pressure_force == 'energy_gradient'
                    and self.split_method != 'neighbour_count'):
                # laneF 2026-12: the force is the gradient of the
                # sub-volumes of ONE split.
                raise ValueError(
                    "pressure_force='energy_gradient' is the gradient of the "
                    "sub-volumes of split_method='neighbour_count' only "
                    f"(got {self.split_method!r})")
            if self.viscous_flux != AXES['viscous_flux'].default:
                raise ValueError("viscous_flux applies to phases='single' only "
                                 "(the multiphase force hard-codes the two-point flux)")
            if self.density_diffusion is not None:
                raise ValueError("density_diffusion applies to phases='single' only")
        # 2026-12-07: viscous_flux='simplex_gradient' reads the seam
        # simplices with minimum-image edge vectors (stress._simplex_fan,
        # test_periodic_simplex_gradient.py), and so does
        # 'two_point_voronoi' (2026-12-08, test_periodic_voronoi_viscous_
        # flux.py); the two pressure values below are not tested on the
        # periodic path
        if self.connectivity == 'periodic' and (
                self.pressure_flux == 'simplex_gradient'
                or self.pressure_force == 'energy_gradient'):
            raise ValueError(
                "pressure_flux='simplex_gradient' and "
                "pressure_force='energy_gradient' are not available under "
                "connectivity='periodic' (not tested on the seam simplices, "
                "laneP)")
        if self.density_diffusion is not None and self.integrator not in (
                'euler', 'symplectic_euler'):
            raise ValueError("density_diffusion is only implemented on the "
                             "euler / symplectic_euler integrators")

        if not isinstance(self.projection_every, int) or isinstance(
                self.projection_every, bool) or self.projection_every < 1:
            raise ValueError(
                f"projection_every must be an int >= 1, got "
                f"{self.projection_every!r}")
        if self.displacement_eps is not None and not self.displacement_eps > 0:
            raise ValueError("displacement_eps must be None or > 0")
        if self.merge_cdist is not None and not self.merge_cdist > 0:
            raise ValueError("merge_cdist must be None or > 0")
        if self.merge_method != AXES['merge_method'].default:
            # laneV: the merge runs in _retopologize step 0 only, i.e. when
            # merge_cdist is set and the Delaunay / adaptive rebuild runs.
            if self.merge_cdist is None:
                raise ValueError(
                    f"merge_method={self.merge_method!r} is the merge of "
                    "merge_cdist: set merge_cdist > 0")
            if self.connectivity not in ('delaunay', 'adaptive'):
                raise ValueError(
                    f"merge_method={self.merge_method!r} is applied by "
                    "_retopologize before a Delaunay / adaptive rebuild "
                    f"only, not under connectivity={self.connectivity!r}")
        if self.remap_unchanged != AXES['remap_unchanged'].default and (
                self.phases != 'single' or self.remap != 'conservative'):
            # laneV-review: read by the single-phase conservative remap only.
            raise ValueError(
                f"remap_unchanged={self.remap_unchanged!r} is read by the "
                "single-phase conservative remap only (phases='single', "
                "remap='conservative')")
        if (self.delaunay_ties is not None
                and self.connectivity != 'delaunay_material'):
            # lane H: read by retopologize_material_delaunay only.
            raise ValueError(
                f"delaunay_ties={self.delaunay_ties!r} is read by "
                "connectivity='delaunay_material' only "
                f"(got {self.connectivity!r}): leave it None")
        if self.simplex_vote != AXES['simplex_vote'].default and (
                self.connectivity in ('frozen', 'custom', 'dual_only_bare',
                                      'delaunay_material')):
            # laneV review 2026-10-10: the vote is applied by the two
            # multiphase retopology functions only; these connectivities
            # never call them, so the record would not be the run.
            raise ValueError(
                f"simplex_vote={self.simplex_vote!r} is applied by the "
                "multiphase retopology (_retopologize_multiphase / "
                "retopologize_multiphase_periodic), which connectivity="
                f"{self.connectivity!r} does not run")
        if self.workers is not None and (
                not isinstance(self.workers, int) or self.workers < 1):
            raise ValueError("workers must be None or an int >= 1")
        if self.remesh_kwargs is not None and self.connectivity != 'adaptive':
            raise ValueError(
                "remesh_kwargs only applies to connectivity='adaptive'")

        multi = self.phases == 'multi'
        if not multi:
            for name in _MULTI_ONLY:
                default = AXES[name].default
                if getattr(self, name) != default:
                    raise ValueError(
                        f"{name}={getattr(self, name)!r} applies to "
                        f"phases='multi' only (single-phase keeps "
                        f"{default!r})")

        if self.connectivity == 'adaptive' and self.dim != 2:
            raise ValueError("connectivity='adaptive' is 2D only "
                             "(hyperct.remesh has no 3D operations)")
        if self.connectivity == 'periodic':
            if not self.periodic_axes:
                raise ValueError("connectivity='periodic' needs periodic_axes "
                                 "(domain_bounds is passed at build time)")
            if any(a not in range(self.dim) for a in self.periodic_axes):
                raise ValueError(f"periodic_axes {self.periodic_axes!r} "
                                 f"outside range({self.dim})")
        elif self.periodic_axes is not None:
            raise ValueError("periodic_axes requires connectivity='periodic'")

        if self.connectivity == 'dual_only_bare':
            # The bare refresh never touches masses, pressures or the
            # split policy: make every such request an error, not a no-op.
            if self.redistribute_mass:
                raise ValueError("connectivity='dual_only_bare' never "
                                 "redistributes mass (redistribute_mass must "
                                 "be False)")
            if self.split_method != AXES['split_method'].default:
                raise ValueError("connectivity='dual_only_bare' re-splits with "
                                 "the default split_method only")

        if self.connectivity == 'delaunay_material':
            # One retopology function, single phase only; it has no merge
            # step and offers redistribution only as part of the remap.
            if multi:
                raise ValueError("connectivity='delaunay_material' is "
                                 "single-phase only")
            if self.merge_cdist is not None:
                raise ValueError("merge_cdist is not applied by "
                                 "connectivity='delaunay_material'")
            if self.backend is not None:
                raise ValueError("backend is not applied by "
                                 "connectivity='delaunay_material' (its "
                                 "dual refresh is numpy only)")
            if self.redistribute_mass and self.remap != 'conservative':
                raise ValueError(
                    "connectivity='delaunay_material' redistributes mass "
                    "only as part of remap='conservative' (redistribution "
                    "against the stale v.p is a measured DO-NOT, laneK)")

        if (self.frozen_set == 'membership'
                and self.connectivity not in _HULL_REBUILDING):
            raise ValueError(
                f"frozen_set='membership' is not applied under "
                f"connectivity={self.connectivity!r}: it is implemented for "
                f"{' and '.join(_HULL_REBUILDING)} only. 'dual_only', "
                f"'dual_only_bare' and 'frozen' never rebuild the hull, so "
                f"their bV is persistent already; 'adaptive' creates wall "
                f"vertices that are not members and remeshes members that "
                f"are off the hull")

        if (self.phase_ledger != AXES['phase_ledger'].default
                and not self.redistribute_mass):
            raise ValueError(
                f"phase_ledger={self.phase_ledger!r} is applied inside the "
                "per-phase redistribution: it requires "
                "redistribute_mass=True")

        if self.remap == 'conservative':
            if not self.redistribute_mass:
                raise ValueError("remap='conservative' requires "
                                 "redistribute_mass=True")
            # 2026-12-08: the single-phase remap also runs around the
            # periodic rebuild (_retopologize, reconnection_conservation)
            if self.connectivity not in _RECONNECTING:
                raise ValueError(
                    f"remap='conservative' is a silent no-op under "
                    f"connectivity={self.connectivity!r}; use 'delaunay', "
                    f"'adaptive' or 'delaunay_material', or set remap=None")
        if self.remap == 'volume':
            # 2026-12-08 (cases_dynamic/reconnection_conservation): masses
            # kept, the EOS volume carried through the rebuild by
            # _retopologize (Delaunay and periodic paths only)
            if multi:
                raise ValueError("remap='volume' is implemented for "
                                 "phases='single' only")
            if self.redistribute_mass:
                raise ValueError("remap='volume' keeps every mass: set "
                                 "redistribute_mass=False")
            if self.connectivity not in ('delaunay', 'periodic'):
                raise ValueError(
                    "remap='volume' is applied by _retopologize on "
                    "connectivity 'delaunay' or 'periodic' only, not "
                    f"{self.connectivity!r}")
        if self.projection_every > 1:
            if not self.redistribute_mass:
                raise ValueError("projection_every > 1 requires "
                                 "redistribute_mass=True")
            if self.connectivity in _RECONNECTING and self.remap != 'conservative':
                raise ValueError(
                    "projection_every > 1 under bare reconnection re-opens "
                    "the lane-5 KE pump; it needs remap='conservative' or "
                    "connectivity='dual_only'")
            if self.connectivity not in _RECONNECTING + ('dual_only',):
                raise ValueError("projection_every > 1 needs a retopology "
                                 "path that runs the redistribution block "
                                 "(delaunay, adaptive or dual_only)")

        self._warn_broken()

    def _check_choice(self, axis: str, value: Any) -> None:
        ax = AXES[axis]
        try:
            opt = ax.option(value)
        except KeyError as e:
            raise ValueError(str(e)) from None
        if ax.applies_to == 'multi' and self.phases != 'multi':
            return  # inert default on a single-phase config
        if self.dim not in opt.dims:
            raise ValueError(
                f"{axis}={value!r} is not available in {self.dim}D "
                f"(dims: {opt.dims})")

    def _warn_broken(self) -> None:
        for name, value in self.explicit_items():
            opt = self._option(name, value)
            if opt is not None and opt.status == 'broken':
                warnings.warn(
                    f"SolverMethods: {name}={value!r} has status 'broken': "
                    f"{opt.evidence}", UserWarning, stacklevel=3)

    def _warn_single_phase_eos(self) -> None:
        """Measured-unstable single-phase + EOS combinations (lane K,
        docs_temp/debug_session/laneK-single-phase-eos-instability.md).
        Warnings, not errors: a lane may re-try them on purpose."""
        # dim 1: the 'delaunay' rebuild is the sorted chain, which cannot
        # flip (laneP: equal to a loop that never reconnects up to the
        # summation order of the force, 3e-17 in u after 128 steps).  Until
        # laneP this warning was also raised in 1D.
        if (self.dim > 1 and self.connectivity in _RECONNECTING
                and self.remap != 'conservative'):
            warnings.warn(
                f"SolverMethods: single-phase connectivity="
                f"{self.connectivity!r} with an EOS in dudt_fn and no remap is "
                "measured UNSTABLE (laneK: a Delaunay flip changes a dual "
                "volume by 33-100 %, read as 3e4-5e4 Pa of compression; blows "
                "up at any CFL / c_s / n, with or without redistribute_mass). "
                "Use remap='conservative' with redistribute_mass=True, or "
                "connectivity='dual_only'.", UserWarning, stacklevel=3)
        if self.integrator == 'euler':
            warnings.warn(
                "SolverMethods: integrator='euler' with an EOS grows at "
                "CFL 0.25 even on fixed connectivity (laneK); use "
                "'symplectic_euler'.", UserWarning, stacklevel=3)

    # ------------------------------------------------------------------
    # introspection
    # ------------------------------------------------------------------
    def explicit_items(self) -> list[tuple[str, Any]]:
        """(field, value) for every explicit axis, in registry order."""
        return [(a.name, getattr(self, a.name)) for a in AXES.values()
                if a.explicit and hasattr(self, a.name)]

    @staticmethod
    def _option(axis: str, value: Any) -> MethodOption | None:
        ax = AXES[axis]
        try:
            return ax.option(value)
        except KeyError:
            pass
        # numeric axes: pick the "N>1"/"eps>0" style option
        if ax.kind in ('int', 'float') and value is not None:
            for o in ax.options:
                if isinstance(o.key, str):
                    return o
        return None

    def status_of(self, axis: str) -> str:
        """Registry status of this config's value on *axis*."""
        opt = self._option(axis, getattr(self, axis))
        return opt.status if opt is not None else 'unknown'

    def describe(self) -> str:
        """Human-readable summary (one line per explicit axis)."""
        lines = [f"SolverMethods {self.label or ''}".rstrip()]
        lines.append(f"  {'dim':<18} = {self.dim!r}")
        for name, value in self.explicit_items():
            ax = AXES[name]
            if ax.applies_to == 'multi' and self.phases != 'multi':
                continue
            opt = self._option(name, value)
            status = opt.status if opt else ''
            summary = opt.summary if opt else ''
            lines.append(f"  {name:<18} = {value!r:<18} [{status}] {summary}")
        if self.notes:
            lines.append(f"  notes: {self.notes}")
        return '\n'.join(lines)

    # ------------------------------------------------------------------
    # serialisation
    # ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, tuple):
                v = list(v)
            d[f.name] = v
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> 'SolverMethods':
        d = dict(d)
        if d.get('periodic_axes') is not None:
            d['periodic_axes'] = tuple(d['periodic_axes'])
        return cls(**d)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + '\n')

    @classmethod
    def from_json(cls, path: str | Path) -> 'SolverMethods':
        return cls.from_dict(json.loads(Path(path).read_text()))

    def replace(self, **changes: Any) -> 'SolverMethods':
        """Copy with some fields changed (re-validated)."""
        return replace(self, **changes)

    # ------------------------------------------------------------------
    # builders (must stay bit-identical to the hand-written case code)
    # ------------------------------------------------------------------
    def retopologize_fn(self, mps=None, custom: Callable | None = None,
                        domain_bounds=None):
        """Value for the integrators' ``retopologize_fn`` kwarg.

        - ``'frozen'``          -> ``False``
        - ``'custom'``          -> *custom* (required)
        - ``'dual_only_bare'``  -> ``partial(bare_dual_refresh, mps=mps)``
        - ``'delaunay_material'``-> ``retopologize_material_delaunay`` (a
          partial binding ``retopo_remap`` when the remap is on)
        - ``'periodic'`` + multi-> ``partial(retopologize_multiphase_periodic, ...)``
          (*domain_bounds* required; ``retopo_remap`` / ``projection_every``
          / ``frozen_set`` / ``phase_ledger`` bound like the Delaunay
          partial when not the default, laneG)
        - single-phase + remap  -> ``partial(_retopologize, retopo_remap=...)``
          (the integrator forwards its retopology kwargs to it by name)
        - other single-phase    -> ``None`` (library default ``_retopologize``;
          the policy is carried by :meth:`integrator_kwargs`)
        - other multiphase      -> ``partial(_retopologize_multiphase, ...)``
          with exactly the keywords the case runners bind by hand.

        ``frozen_set='membership'`` adds ``frozen_set=`` to the single-phase
        or multiphase partial (a single-phase config then always gets a
        ``partial(_retopologize, ...)``); the default ``'hull'`` binds
        nothing, so the objects above are unchanged.  Likewise a
        non-default ``phase_ledger`` adds ``phase_ledger=`` to the two
        multiphase partials that redistribute, a non-default
        ``simplex_vote`` adds ``simplex_vote=`` to both multiphase
        partials and a non-default ``merge_method`` adds
        ``merge_method=`` to the Delaunay partials (laneV).
        """
        if self.connectivity == 'frozen':
            return False
        if self.connectivity == 'custom':
            if custom is None:
                raise ValueError("connectivity='custom' needs a callable "
                                 "(pass custom=...)")
            return custom
        if custom is not None:
            raise ValueError("custom retopologize_fn given but connectivity "
                             f"is {self.connectivity!r}, not 'custom'")
        if self.connectivity == 'dual_only_bare':
            from ddgclib.methods._retopo import bare_dual_refresh
            return partial(bare_dual_refresh, mps=mps)
        if self.connectivity == 'delaunay_material':
            from ddgclib.methods._retopo import retopologize_material_delaunay
            kw_m: dict[str, Any] = {}
            if self.remap is not None:
                kw_m['retopo_remap'] = self.remap
            if self.remap_unchanged != AXES['remap_unchanged'].default:
                kw_m['remap_unchanged'] = self.remap_unchanged
            if self.delaunay_ties is not None:
                kw_m['delaunay_ties'] = self.delaunay_ties
            if not kw_m:
                return retopologize_material_delaunay
            return partial(retopologize_material_delaunay, **kw_m)
        membership = self.frozen_set != AXES['frozen_set'].default
        ledger = self.phase_ledger != AXES['phase_ledger'].default
        vote = self.simplex_vote != AXES['simplex_vote'].default
        merge = self.merge_method != AXES['merge_method'].default
        if self.phases == 'single':
            if self.remap is None and not membership and not merge:
                return None
            from ddgclib.dynamic_integrators._integrators_dynamic import (
                _retopologize,
            )
            kw_s: dict[str, Any] = {}
            if self.remap is not None:
                kw_s['retopo_remap'] = self.remap
            if self.remap_unchanged != AXES['remap_unchanged'].default:
                kw_s['remap_unchanged'] = self.remap_unchanged
            if membership:
                kw_s['frozen_set'] = self.frozen_set
            if merge:
                kw_s['merge_method'] = self.merge_method
            return partial(_retopologize, **kw_s)
        if mps is None:
            raise ValueError("multiphase configs need mps=MultiphaseSystem")
        if self.connectivity == 'periodic':
            if domain_bounds is None:
                raise ValueError("periodic multiphase needs domain_bounds=")
            from ddgclib.methods._retopo import retopologize_multiphase_periodic
            kw_p: dict[str, Any] = dict(
                mps=mps,
                periodic_axes=list(self.periodic_axes),
                domain_bounds=[tuple(b) for b in domain_bounds],
                split_method=self.split_method,
                redistribute_mass=self.redistribute_mass,
            )
            if ledger:
                kw_p['phase_ledger'] = self.phase_ledger
            if membership:
                kw_p['frozen_set'] = self.frozen_set
            if self.remap is not None:
                kw_p['retopo_remap'] = self.remap
            if self.projection_every != 1:
                kw_p['projection_every'] = self.projection_every
            if vote:
                kw_p['simplex_vote'] = self.simplex_vote
            return partial(retopologize_multiphase_periodic, **kw_p)
        from ddgclib.dynamic_integrators._integrators_dynamic import (
            _retopologize_multiphase,
        )
        kw: dict[str, Any] = dict(
            mps=mps,
            split_method=self.split_method,
            redistribute_mass=self.redistribute_mass,
        )
        if self.connectivity == 'dual_only':
            kw['skip_triangulation'] = True
        if self.remap is not None:
            kw['retopo_remap'] = self.remap
        if self.projection_every != 1:
            kw['projection_every'] = self.projection_every
        if membership:
            kw['frozen_set'] = self.frozen_set
        if ledger:
            kw['phase_ledger'] = self.phase_ledger
        if vote:
            kw['simplex_vote'] = self.simplex_vote
        if merge:
            kw['merge_method'] = self.merge_method
        return partial(_retopologize_multiphase, **kw)

    def wall_clamp_bc(self, planes=None, *, box=None, axes=None,
                      min_gap: float, exclude=None):
        """The :class:`ddgclib._boundary_conditions.WallClampBC` of the
        axis ``wall_clamp`` (laneV), or ``None`` when the axis is None
        (the setup then adds nothing to its ``bc_set``).

        *planes* is ``[(axis, level, direction), ...]``; *box* with
        optional *axes* builds both faces of each axis of ``[(lo, hi),
        ...]`` instead.  *exclude* is the frozen set (``bV``), *min_gap*
        the put-down distance from the wall (required: 0 puts the vertex
        ON the wall line, the measured DO-NOT of laneV 2.1; the setups use
        0.1 of the wall vertex spacing): geometry, not method, so the
        setup records them in ``record_methods(extra=)`` as ``clamp_gap``.
        """
        if self.wall_clamp is None:
            return None
        if not min_gap > 0.0:
            raise ValueError(
                f"min_gap={min_gap!r}: the put-down gap must be > 0 (gap 0 "
                "lands the vertex on the wall line as a hull vertex with an "
                "open half cell, laneV log section 2.1)")
        if (planes is None) == (box is None):
            raise ValueError("wall_clamp_bc needs planes= or box=")
        from ddgclib._boundary_conditions import WallClampBC
        if box is not None:
            return WallClampBC.box(box, axes=axes, min_gap=min_gap,
                                   exclude=exclude)
        return WallClampBC(planes, min_gap=min_gap, exclude=exclude)

    def integrator_kwargs(self, mps=None, custom: Callable | None = None,
                          boundary_filter: Callable | None = None,
                          pressure_model=None,
                          domain_bounds=None) -> dict[str, Any]:
        """Retopology / execution kwargs for the integrator call.

        *pressure_model* is only consumed by single-phase mass
        redistribution (the force operator gets its own copy through
        :meth:`dudt_fn`).  Multiphase redistribution reads the per-phase
        EOS from *mps*.  *domain_bounds* is required for
        ``connectivity='periodic'``.
        """
        kw: dict[str, Any] = {
            'retopologize_fn': self.retopologize_fn(
                mps=mps, custom=custom, domain_bounds=domain_bounds),
            'skip_triangulation': self.connectivity == 'dual_only',
            'remesh_mode': 'adaptive' if self.connectivity == 'adaptive'
                           else 'delaunay',
            'remesh_kwargs': self.remesh_kwargs,
            'merge_cdist': self.merge_cdist,
            'displacement_eps': self.displacement_eps,
            'backend': self.backend,
            'workers': self.workers,
            'boundary_filter': boundary_filter,
            # 3D dual face source (laneQ): forwarded by name to every
            # retopology function that applies it; None = the path's legacy
            'edge_area_source': self.edge_area_source,
        }
        if self.connectivity == 'periodic' and self.phases == 'single':
            if domain_bounds is None:
                raise ValueError("connectivity='periodic' needs domain_bounds=")
            kw['periodic_axes'] = list(self.periodic_axes)
            kw['domain_bounds'] = [tuple(b) for b in domain_bounds]
        if self.phases == 'single':
            if self.redistribute_mass and pressure_model is None:
                raise ValueError("single-phase redistribute_mass=True needs "
                                 "pressure_model=EOS")
            kw['redistribute_mass'] = self.redistribute_mass
            kw['pressure_model'] = pressure_model
            if self.density_diffusion is not None:
                if not hasattr(pressure_model, 'sound_speed'):
                    raise ValueError("density_diffusion needs pressure_model=EOS")
                kw['density_diffusion'] = self.density_diffusion
        return kw

    def dudt_fn(self, HC, *, mu: float | None = None, mps=None,
                pressure_model=None,
                body_force: Any = None, free_surface=None,
                gamma: float | None = None,
                damping: float = 0.0, coupler=None) -> Callable:
        """Acceleration function bound the canonical way.

        single-phase: ``partial(dudt_i, dim, mu, HC, pressure_model
        [, pressure_flux][, viscous_flux][, area_orientation])``
        multiphase:   ``partial(multiphase_dudt_i, dim, mps, HC,
        pressure_model[, curvature_path][, area_orientation]
        [, face_closure][, pressure_force])``
        film:         ``partial(surface_tension_acceleration, gamma,
        damping, dim, HC)`` (laneX; *gamma* required, the velocity
        damping is the film's only dissipation)

        *body_force* (per unit mass, e.g. ``[0, -9.81]``) wraps the
        result as ``a + g`` exactly like the dam-break setup does.
        *free_surface* (a :class:`ddgclib.operators.free_surface
        .FreeSurface`, required by and only by
        ``contact_line='energy_gradient'``) adds its force as
        ``F / m`` (laneI).
        ``force_balance='reference_residual'`` wraps the result (body
        force included) as ``a - v.F_ref / v.m``
        (:func:`ddgclib.operators.force_balance.balanced_dudt`); the
        setup records ``v.F_ref`` with :meth:`record_reference_force`.
        *coupler* (the :class:`ddgclib.dem.FluidParticleCoupler` of
        :meth:`particle_coupler`, required by
        ``particle_coupling='two_way'``): two-way adds the drag reaction
        as ``v.dem_feedback_force / v.m``; one-way reads nothing.  A
        coupler with a pressure force must carry the same *body_force*.
        """
        self._check_coupler(HC, coupler, body_force)
        if (self.contact_line is not None) != (free_surface is not None):
            raise ValueError(
                "contact_line='energy_gradient' needs free_surface=FreeSurface"
                if free_surface is None else
                "free_surface given but contact_line is None: set "
                "contact_line='energy_gradient' so the force is recorded")
        if self.phases != 'film' and gamma is not None:
            raise ValueError("gamma= is the film force's coefficient "
                             "(phases='film'); the bulk models carry gamma "
                             "in mps / the FreeSurface")
        if self.phases == 'film':
            if gamma is None:
                raise ValueError("film dudt_fn needs gamma=")
            if mu is not None or mps is not None or pressure_model is not None:
                raise ValueError("phases='film' has no viscous flux, "
                                 "MultiphaseSystem or EOS: pass gamma= and "
                                 "damping= only")
            from ddgclib.operators.surface_tension import (
                surface_tension_acceleration,
            )
            fn: Callable = partial(surface_tension_acceleration, gamma=gamma,
                                   damping=damping, dim=self.dim, HC=HC)
        elif self.phases == 'single':
            if mu is None:
                raise ValueError("single-phase dudt_fn needs mu=")
            if pressure_model is not None:
                self._warn_single_phase_eos()
            from ddgclib.operators.stress import dudt_i
            kw_s: dict[str, Any] = dict(dim=self.dim, mu=mu, HC=HC,
                                        pressure_model=pressure_model)
            if self.pressure_flux != AXES['pressure_flux'].default:
                if (self.pressure_flux == 'acoustic-riemann'
                        and not hasattr(pressure_model, 'sound_speed')):
                    raise ValueError(f"pressure_flux={self.pressure_flux!r} "
                                     "needs pressure_model=EOS")
                kw_s['pressure_flux'] = self.pressure_flux
            if self.viscous_flux != AXES['viscous_flux'].default:
                kw_s['viscous_flux'] = self.viscous_flux
            if self.area_orientation != AXES['area_orientation'].default:
                kw_s['area_orientation'] = self.area_orientation
            fn = partial(dudt_i, **kw_s)
        else:
            if mps is None:
                raise ValueError("multiphase dudt_fn needs mps=")
            from ddgclib.operators.multiphase_stress import multiphase_dudt_i
            kw: dict[str, Any] = dict(dim=self.dim, mps=mps, HC=HC,
                                      pressure_model=pressure_model)
            if self.curvature_path != 'integrated':
                kw['curvature_path'] = self.curvature_path
            if self.area_orientation != AXES['area_orientation'].default:
                kw['area_orientation'] = self.area_orientation
            if self.face_closure != AXES['face_closure'].default:
                kw['face_closure'] = self.face_closure
            if self.pressure_force != AXES['pressure_force'].default:
                kw['pressure_force'] = self.pressure_force
            fn = partial(multiphase_dudt_i, **kw)
        if body_force is None and free_surface is None:
            return self._balanced(self._particle_feedback(fn, coupler))
        _stress_fn = fn
        if free_surface is not None:
            _surface = free_surface.force

            def fn(v):
                return _stress_fn(v) + _surface(v) / v.m

            fn.stress_fn = _stress_fn            # type: ignore[attr-defined]
            fn.free_surface = free_surface       # type: ignore[attr-defined]
            if body_force is None:
                return self._balanced(self._particle_feedback(fn, coupler))
        g_vec = np.asarray(body_force, dtype=float)
        if g_vec.shape != (self.dim,):
            raise ValueError(f"body_force must have exactly {self.dim} "
                             f"components, got shape {g_vec.shape}")
        _inner = fn

        def dudt_with_body_force(v):
            return _inner(v) + g_vec

        dudt_with_body_force.stress_fn = _stress_fn  # type: ignore[attr-defined]
        dudt_with_body_force.body_force = g_vec     # type: ignore[attr-defined]
        if free_surface is not None:
            dudt_with_body_force.free_surface = free_surface  # type: ignore[attr-defined]
        return self._balanced(
            self._particle_feedback(dudt_with_body_force, coupler))

    def particle_coupler(self, HC, ps, *, mu: float, rho_f: float,
                         drag_model: str = 'stokes', n_nearest: int = 6,
                         body_force: Any = None,
                         kernel_radius: float | None = None):
        """The :class:`ddgclib.dem.FluidParticleCoupler` of this config:
        axes ``particle_drag_update``, ``particle_pressure_force``,
        ``particle_transfer`` and ``particle_self_correction``.
        *body_force* is the body force per unit mass the fluid force
        carries (the ``body_force=`` given to :meth:`dudt_fn`; ``None``
        when the fluid carries the reduced pressure).  *kernel_radius*
        (a length, required by and only by ``particle_transfer=
        'kernel'``) is the support radius of the transfer kernel;
        *n_nearest* applies to ``'idw'``."""
        from ddgclib.dem._coupling import FluidParticleCoupler
        return FluidParticleCoupler(
            HC, ps, dim=self.dim, drag_model=drag_model, mu=mu, rho_f=rho_f,
            n_nearest=n_nearest, drag_update=self.particle_drag_update,
            pressure_force=self.particle_pressure_force,
            body_force=body_force, transfer=self.particle_transfer,
            kernel_radius=kernel_radius,
            self_correction=self.particle_self_correction)

    def _check_coupler(self, HC, coupler, body_force) -> None:
        """The coupler handed to :meth:`dudt_fn` must be the one this
        config builds, on this complex, with the fluid's body force."""
        if coupler is None:
            if self.particle_coupling == 'two_way':
                raise ValueError(
                    "particle_coupling='two_way' needs coupler= (build it "
                    "with methods.particle_coupler(HC, ps, ...))")
            return
        if coupler.HC is not HC:
            raise ValueError("the coupler is bound to a different complex")
        if (coupler.drag_update != self.particle_drag_update
                or coupler.pressure_force != self.particle_pressure_force
                or coupler.transfer != self.particle_transfer
                or coupler.self_correction != self.particle_self_correction):
            raise ValueError(
                f"coupler (drag_update={coupler.drag_update!r}, "
                f"pressure_force={coupler.pressure_force!r}, transfer="
                f"{coupler.transfer!r}, self_correction="
                f"{coupler.self_correction!r}) was not built by "
                f"this config (particle_drag_update="
                f"{self.particle_drag_update!r}, particle_pressure_force="
                f"{self.particle_pressure_force!r}, particle_transfer="
                f"{self.particle_transfer!r}, particle_self_correction="
                f"{self.particle_self_correction!r}): use "
                "methods.particle_coupler(...)")
        g_f = (np.zeros(self.dim) if body_force is None
               else np.asarray(body_force, dtype=float))
        if (coupler.pressure_force is not None
                and not np.array_equal(coupler.body_force, g_f)):
            raise ValueError(
                f"the coupler's body_force {coupler.body_force.tolist()} is "
                f"not the fluid's {g_f.tolist()}: the pressure force would "
                "count the hydrostatic buoyancy twice or not at all")

    def _particle_feedback(self, fn: Callable, coupler) -> Callable:
        """*fn* itself, or *fn* plus the drag reaction of the coupler
        ``v.dem_feedback_force / v.m`` (axis particle_coupling)."""
        if self.particle_coupling != 'two_way':
            return fn
        dim = self.dim

        def dudt_two_way(v):
            fb = getattr(v, 'dem_feedback_force', None)
            a = fn(v)
            return a if fb is None else a + fb[:dim] / v.m

        for attr in ('stress_fn', 'body_force', 'free_surface'):
            if hasattr(fn, attr):
                setattr(dudt_two_way, attr, getattr(fn, attr))
        dudt_two_way.coupler = coupler           # type: ignore[attr-defined]
        return dudt_two_way

    def _balanced(self, fn: Callable) -> Callable:
        """*fn* itself, or its well-balanced wrapper (axis force_balance)."""
        if self.force_balance is None:
            return fn
        from ddgclib.operators.force_balance import balanced_dudt
        return balanced_dudt(fn, self.dim)

    def record_reference_force(self, HC, bV, dudt_fn, *, bc_set=None,
                               mps=None, **integrate_kw: Any) -> float:
        """Record the residual force of the state *HC* is in as the
        reference of ``force_balance='reference_residual'``.

        Call it in the setup while the mesh is in the reference state at
        rest (the unperturbed droplet), with the *dudt_fn* of
        :meth:`dudt_fn` and the arguments the run passes to
        :meth:`integrate`.  One step of the configured integrator with
        zero force and ``dt = 0`` applies the run's own retopology first
        (duals, per-phase split, redistribution: the state the first
        force evaluation of the run sees; in 3D the dual faces of the
        setup and of the run differ, laneQ 2026-12); no vertex moves.
        The unbalanced force of that state is then stored as
        ``v.F_ref``.  Returns the largest ``|F_ref|``; a no-op returning
        0.0 when the axis is ``None``.
        """
        if self.force_balance is None:
            return 0.0
        from ddgclib.operators.force_balance import record_reference_force
        dim = self.dim
        # the reference step must not use up a call of the projection
        # cadence (the counter lives on mps): the run starts at call 0
        idx = getattr(mps, '_projection_call_idx', None)
        self.integrate(HC, bV, lambda v: np.zeros(dim), dt=0.0, n_steps=1,
                       bc_set=bc_set, mps=mps, _reference_step=True,
                       **integrate_kw)
        if idx is not None:
            mps._projection_call_idx = idx
        elif hasattr(mps, '_projection_call_idx'):
            del mps._projection_call_idx
        return record_reference_force(HC, bV, dudt_fn.unbalanced, dim)

    def integrate(self, HC, bV, dudt_fn, *, dt: float,
                  n_steps: int | None = None, t_end: float | None = None,
                  bc_set=None, callback: Callable | None = None,
                  mps=None, custom: Callable | None = None,
                  boundary_filter: Callable | None = None,
                  pressure_model=None, domain_bounds=None,
                  mu: float | None = None,
                  **extra: Any) -> float:
        """Run the configured integrator; returns the final time.

        *extra* is forwarded verbatim (``save_every``, ``rtol``,
        ``velocity_only``, extra ``dudt_fn`` kwargs, ...).  Fixed-step
        integrators need *n_steps*; ``euler_adaptive`` needs *t_end*
        (its *dt* is ``dt_initial``).  With ``viscous_dt_factor`` set,
        *dt* is the largest step, every step is bounded by the stiffness
        of the current mesh (viscosity *mu*, required then and only
        then) and the run ends at *t_end* (*n_steps* is not read).
        """
        import ddgclib.dynamic_integrators as _di
        fn = getattr(_di, self.integrator)
        # laneQ 2026-12: a force balance without a recorded reference
        # would be the identity; the setup has to record it first
        reference_step = extra.pop('_reference_step', False)
        if self.force_balance is not None and not reference_step:
            from ddgclib.operators.force_balance import REFERENCE_FORCE_ATTR
            if not any(hasattr(v, REFERENCE_FORCE_ATTR) for v in HC.V):
                raise ValueError(
                    f"force_balance={self.force_balance!r} but no vertex "
                    "carries a reference force: the setup must call "
                    "methods.record_reference_force(HC, bV, dudt_fn, ...) "
                    "in the reference state at rest (or run the "
                    "configuration .replace(force_balance=None))")
        kw = self.integrator_kwargs(mps=mps, custom=custom,
                                    boundary_filter=boundary_filter,
                                    pressure_model=pressure_model,
                                    domain_bounds=domain_bounds)
        kw.update(extra)
        # laneV review 2026-10-10: the clamp is applied by the bc_set the
        # setup built, not by this call, so the axis must match it or the
        # methods.json record would not be the run.
        from ddgclib._boundary_conditions import WallClampBC
        has_clamp = bc_set is not None and bc_set.has(WallClampBC)
        if (self.wall_clamp is not None) != has_clamp:
            if has_clamp:
                raise ValueError(
                    "the bc_set carries a WallClampBC but wall_clamp is None: "
                    "set wall_clamp='project' so the clamp is recorded")
            raise ValueError(
                f"wall_clamp={self.wall_clamp!r} but the bc_set has no "
                "WallClampBC: the setup must add methods.wall_clamp_bc(...) "
                "to it (or run the configuration .replace(wall_clamp=None))")
        if (mu is not None) != (self.viscous_dt_factor is not None):
            raise ValueError(
                "mu= is read by the step bound of viscous_dt_factor and "
                "needed by it (the force carries its own mu in dudt_fn)")
        if self.integrator == 'euler_adaptive':
            if t_end is None:
                raise ValueError("euler_adaptive needs t_end=")
            return fn(HC, bV, dudt_fn, dt_initial=dt, t_end=t_end,
                      dim=self.dim, callback=callback, bc_set=bc_set, **kw)
        if self.viscous_dt_factor is not None:
            if t_end is None:
                raise ValueError("viscous_dt_factor needs t_end= (the step "
                                 "follows the mesh, n_steps is not read)")
            from ddgclib.operators.time_step import simplex_viscous_dt
            dt_kw: dict[str, Any] = dict(dim=self.dim, mu=mu,
                                         c_visc=self.viscous_dt_factor)
            if self.viscous_flux != 'simplex_gradient':
                dt_kw['viscous_flux'] = self.viscous_flux
            kw['dt_fn'] = partial(simplex_viscous_dt, **dt_kw)
            kw['t_end'] = t_end
        elif n_steps is None:
            raise ValueError(f"{self.integrator} needs n_steps=")
        return fn(HC, bV, dudt_fn, dt=dt, n_steps=n_steps, dim=self.dim,
                  callback=callback, bc_set=bc_set, **kw)
