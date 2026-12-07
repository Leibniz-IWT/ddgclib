"""Well-balanced force: the residual force of a reference state at rest,
recorded once and subtracted (method axis ``force_balance``).

A state that is an equilibrium of the continuous problem (a spherical
droplet with the Young-Laplace jump, a hydrostatic column) is in general
NOT an equilibrium of the discrete operators: the discrete force of that
state has a residual ``F_i^ref`` of the size of the truncation error,
with the pattern of the mesh.  The oscillating droplet (laneQ, 2026-12,
``docs_temp/debug_session/laneQ-droplet-at-rest.md``): on the cube-sphere
at refinement 2/2 the residual is 0.065 gamma R0 per interface vertex
(rms), 2.5 times the restoring force of the 5 % perturbation that the
case measures, with no projection on the l = 2 mode; the unperturbed
droplet moves by +0.42 / -0.99 of the perturbation amplitude.

``force_balance='reference_residual'`` makes the reference state an exact
equilibrium of the scheme::

    a_i = ( F_i(x, u, p) - F_i^ref ) / m_i,      F_i^ref = F_i(reference state)

``F_i^ref`` is a force (N), fixed in the laboratory frame and carried on
the vertex as ``v.F_ref``; a vertex without the attribute (inserted
later) gets no correction.  The scheme then integrates the DEVIATION from
the reference state; the truncation error of the reference state no
longer drives a flow, the truncation error of the deviation is unchanged.
It is the residual of ONE state: a shape far from the reference (large
deformation, a changed interface vertex set) is not balanced by it.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

__all__ = ['REFERENCE_FORCE_ATTR', 'balanced_dudt', 'record_reference_force']

REFERENCE_FORCE_ATTR = 'F_ref'


def balanced_dudt(dudt_fn: Callable, dim: int) -> Callable:
    """``a_i - F_i^ref / m_i`` around *dudt_fn* (``v.F_ref`` read at call
    time, so the reference can be recorded after this wrapper is built).
    The wrapped function stays reachable as ``.unbalanced``."""

    def dudt_balanced(v, **kw):
        a = dudt_fn(v, **kw)
        F_ref = getattr(v, REFERENCE_FORCE_ATTR, None)
        if F_ref is None or v.m < 1e-30:
            return a
        a = np.array(a, dtype=float)
        a[:dim] -= F_ref / v.m
        return a

    dudt_balanced.unbalanced = dudt_fn          # type: ignore[attr-defined]
    for name in ('stress_fn', 'body_force', 'free_surface'):
        if hasattr(dudt_fn, name):
            setattr(dudt_balanced, name, getattr(dudt_fn, name))
    return dudt_balanced


def record_reference_force(HC, bV, dudt_fn: Callable, dim: int) -> float:
    """Store ``v.F_ref = m_i * dudt_fn(v)`` on every vertex of *HC* that
    is not in *bV* (zero on the frozen ones) and return the largest
    ``|F_ref|``.  *dudt_fn* is the UNBALANCED force; the mesh must be in
    the state the integrator evaluates the force in, i.e. after the run's
    own retopology of the reference positions
    (:meth:`ddgclib.methods.SolverMethods.record_reference_force` does
    both)."""
    forces = {}
    for v in HC.V:
        if v in bV:
            forces[v] = np.zeros(dim)
        else:
            forces[v] = float(v.m) * np.asarray(dudt_fn(v), dtype=float)[:dim]
    f_max = 0.0
    for v, F in forces.items():
        setattr(v, REFERENCE_FORCE_ATTR, F)
        f_max = max(f_max, float(np.linalg.norm(F)))
    return f_max
