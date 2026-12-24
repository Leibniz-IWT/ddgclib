"""Mean-flow relaxation of the drop towards its equilibrium shape.

The Adams-Bashforth scheme of
``ddgclib.mean_flow_integrators._integrators_mean_flow`` (which the
pinned-bubble case uses) hard-wires ``ddgclib._bubble.get_forces``,
whose contact-line force is zeroed; this is the same scheme driven by
:func:`cases_mean_flow.spreading_drop.forces.drop_forces` instead:

* every step the mesh is remeshed with ``ddgclib._bubble.remesh``
  (merge short edges, split long ones, flip bad diagonals), which
  keeps the contact-line vertices on the substrate;
* the vertex positions are advanced with the two-step Adams-Bashforth
  update (the first step is Euler);
* a step that would move any vertex further than ``maxMove`` is
  rejected and retried with half the step size, exactly as in the
  library integrator;
* the contact-line vertices are re-pinned to ``z = 0`` after every
  move (their vertical force is the substrate reaction).
"""
from __future__ import annotations

import numpy as np

from ddgclib._bubble import remesh

from cases_mean_flow.spreading_drop.forces import (
    contact_angle, drop_energy, drop_forces,
)
from cases_mean_flow.spreading_drop.mesh import mesh_statistics

__all__ = ['relax']


def _pin(HC, bV):
    """Hold the contact line on the substrate ``z = 0``."""
    for v in list(bV):
        if abs(v.x_a[2]) > 1e-14:
            HC.V.move(v, (v.x_a[0], v.x_a[1], 0.0))
    bV.clear()
    for v in HC.V:
        if abs(v.x_a[2]) < 1e-9 * max(1.0, max(w.x_a[2] for w in HC.V)):
            bV.add(v)


def relax(HC, bV, params, nSteps, stepSize, minEdge=-1, maxEdge=-1,
          maxMove=-1, logEvery=10, verbose=True, tol=None):
    """Relax the drop; returns the history of the run as a list of dicts.

    A step that would move a vertex further than ``maxMove`` has that
    one displacement clipped to ``maxMove`` (the library integrator
    halves the global step size instead, which stalls the fast
    contact-line motion of a spreading drop).
    """
    forcePrev = {}
    history = []
    for step in range(1, int(nSteps) + 1):
        if minEdge > 0:
            remesh(HC, minEdge, maxEdge, bV)
            _pin(HC, bV)
        forceDict, maxForce, diag = drop_forces(HC, bV, params)
        if tol is not None and maxForce < tol:
            if verbose:
                print(f'  step {step}: converged, maxForce {maxForce:.2e} '
                      f'< tol {tol:.1e}', flush=True)
            row = dict(step=step)
            row.update(diag)
            row.update(mesh_statistics(HC, bV))
            row.update(energy=drop_energy(HC, bV, params)['total'],
                       contactAng=contact_angle(HC, bV))
            history.append(row)
            break
        for v in list(HC.V):
            if v.x not in forceDict:
                continue
            F = forceDict[v.x]
            if v.x in forcePrev:
                d = stepSize * (1.5 * F - 0.5 * forcePrev[v.x])
            else:
                d = stepSize * F
            if maxMove > 0:
                nd = float(np.linalg.norm(d))
                if nd > maxMove:
                    d *= maxMove / nd
            x_new = tuple(v.x_a + d)
            if v in bV:
                x_new = (x_new[0], x_new[1], 0.0)
            forcePrev[x_new] = F
            if v in bV:
                bV.remove(v)
                HC.V.move(v, x_new)
                bV.add(v)
            else:
                HC.V.move(v, x_new)
        if step % logEvery == 0 or step == 1:
            stats = mesh_statistics(HC, bV)
            energy = drop_energy(HC, bV, params)
            row = dict(step=step)
            row.update(diag)
            row.update(stats)
            row.update(energy=energy['total'],
                       contactAng=contact_angle(HC, bV))
            history.append(row)
            if verbose:
                print(f'  step {step:4d}: V={stats["volume"]:.4f} '
                      f'Rf={stats["RadFoot"]:.4f} h={stats["height"]:.4f} '
                      f'theta={row["contactAng"]:.3f} '
                      f'E={energy["total"]:.5f} maxF={maxForce:.2e}',
                      flush=True)
    return history
