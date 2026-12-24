"""Forces on the vertices of a spreading (sessile) drop, and its energy.

Relationship to the other force routines of the library
-------------------------------------------------------
Three routines already do parts of this; what each part of
``drop_forces`` takes from them:

======================  ==========================================  ======
term                    routine                                     shared
======================  ==========================================  ======
surface tension         ``ddgclib._curvatures_heron.hndA_i``       call
                        (identically ``-dA/dx_v``; the same
                        quantity ``FreeSurface.force`` gets from
                        ``facet_area_gradient`` over its facets)
oriented-facet pressure ``ddgclib._bubble.get_forces`` (the        code
                        ``for vn1 in v.nn: for vn2 in v.nn`` loop
                        with the away-from-the-axis area flip and
                        the /2 /3 sharing) - copied, with the
                        liquid moved from outside (bubble) to
                        inside (drop)
volume constraint       ``ddgclib._bubble.get_forces``:             code
                        ``targetPressure (targetVol/V)**5``; here
                        the exponent is ``params['polytropic']``
wetting (Young) force   ``ddgclib.operators.free_surface``:         call
                        ``FreeSurface.force`` adds
                        ``gamma cos(theta) dA_wet/dx_v``; here the
                        same ``facet_area_gradient`` is summed over
                        a fan triangulation of the wetted disk,
                        because the surface mesh has no wall facets
mesh volume / area      ``ddgclib.geometry._volume``                call
                        ``triangle_prism_volume``
======================  ==========================================  ======

``ddgclib._bubble.get_forces`` cannot be reused directly: it hard-wires
the pinned contact line (``force *= 0`` on the boundary vertices), it
puts the liquid *outside* the interface, and the mean-flow integrator
imports it by name, so a case-local routine is needed for a spreading
drop.  ``FreeSurface`` cannot be used as a class either: it reads its
facets from ``HC._simplices``, the top-simplex cache of a volume mesh
(``oriented_boundary(simplices, dim)`` with tetrahedra), and the
mean-flow drop is a surface mesh without one.

The drop is the open surface mesh of ``mesh.py``: its boundary is the
contact line on the substrate ``z = 0`` and the vertices of that
boundary are allowed to *slide* on the substrate (a moving contact
line), unlike the pinned bubble of ``cases_mean_flow/bubble`` whose
``ddgclib._bubble.get_forces`` zeroes the whole contact-line force.

Three contributions, all written as ``-dE/dx_v`` of the capillary
energy ``E = gamma A_free - gamma cos(theta_e) A_wet`` plus the
pressure / gravity work (the liquid is incompressible, so the volume
is held by the polytropic pressure law of the bubble case):

surface tension
    ``-gamma HNdA_i`` with ``HNdA_i`` the Heronian integrated
    mean-curvature normal of ``ddgclib._curvatures_heron`` (identical
    to ``-dA_free/dx_v``, including at the contact line, where it is
    the line tension along the surface).

pressure
    the interior pressure ``p = p_apex + rho g (z_top - z)`` on every
    triangle of the surface, shared between its three vertices.  The
    hydrostatic part is the weight of the liquid; ``p_apex`` is the
    Lagrange multiplier of the volume constraint,
    ``targetPressure (targetVol / V)**k``.

wetting (Young) force
    ``+gamma cos(theta_e) dA_wet/dx_v`` on the contact-line vertices.
    ``A_wet`` is the wetted area, i.e. the disk enclosed by the contact
    line; it is triangulated as a fan from the axis point, so the
    gradient is ``facet_area_gradient`` of
    :mod:`ddgclib.operators.free_surface` summed over the two fan
    triangles at the vertex — the same Young term the ``FreeSurface``
    operator puts on a contact vertex, and independent of the fan
    origin.  A contact angle below ``pi/2`` pulls the line outward
    (spreading), above ``pi/2`` inward.

The vertical part of the force on a contact-line vertex is the
substrate reaction and is discarded: the vertex slides on ``z = 0``.
At equilibrium the remaining in-plane part vanishes exactly when the
surface meets the substrate at ``theta_e`` (Young's law), which is what
sets the contact radius.
"""
from __future__ import annotations

import numpy as np

from ddgclib._curvatures_heron import hndA_i
from ddgclib.geometry._volume import cross_prod, triangle_prism_volume
from ddgclib.operators.free_surface import facet_area_gradient

__all__ = ['young_forces', 'drop_forces', 'drop_energy', 'wetted_area',
           'prism_moment', 'contact_angle']


def young_forces(bV, gamma, theta_e, origin=None):
    """Young force ``gamma cos(theta_e) dA_wet/dx_v`` on contact vertices.

    ``bV`` is the contact line; the wetted disk is fan-triangulated
    from *origin* (the axis point of the substrate by default), which
    needs the contact line to be star-shaped about it.
    """
    if origin is None:
        origin = np.zeros(3)
    order = sorted(bV, key=lambda v: np.arctan2(v.x_a[1], v.x_a[0]))
    F = {v: np.zeros(3) for v in order}
    n = len(order)
    if n < 3:
        return F
    cos_t = gamma * np.cos(theta_e)
    for i, v in enumerate(order):
        pts = [np.array(origin, dtype=float), v.x_a]
        for w in (order[(i - 1) % n], order[(i + 1) % n]):
            # fan triangle (origin, v, w): d|T|/dv
            F[v] += cos_t * facet_area_gradient(np.array(pts + [w.x_a]), 1)
    return F


def wetted_area(bV, origin=None):
    """Area of the substrate wetted by the drop (the fan of *bV*)."""
    if origin is None:
        origin = np.zeros(3)
    order = sorted(bV, key=lambda v: np.arctan2(v.x_a[1], v.x_a[0]))
    O = np.array(origin, dtype=float)
    n = len(order)
    if n < 3:
        return 0.0
    return sum(0.5 * np.abs(np.cross(order[i].x_a - O,
                                     order[(i + 1) % n].x_a - O)[2])
                for i in range(n))


def prism_moment(HC):
    """``(integral of z dV, volume)`` of the drop, exactly.

    Each surface triangle spans a vertical prism down to the substrate
    ``z = 0``; ``int z dV`` over a prism whose roof is the linear
    function ``z`` over the projected triangle is
    ``A_proj (z1^2 + z2^2 + z3^2 + z1 z2 + z2 z3 + z3 z1) / 6``.
    """
    moment = 0.0
    volume = 0.0
    seen = set()
    for v in HC.V:
        for vn1 in v.nn:
            for vn2 in v.nn:
                if vn2 is vn1 or vn2 not in vn1.nn:
                    continue
                key = frozenset((v, vn1, vn2))
                if key in seen:
                    continue
                seen.add(key)
                e1 = vn1.x_a - v.x_a
                e2 = vn2.x_a - v.x_a
                area_vec = 0.5 * cross_prod(e1, e2)
                if area_vec[2] < 0.0:
                    area_vec = -area_vec
                zs = (v.x_a[2], vn1.x_a[2], vn2.x_a[2])
                quad = (zs[0] ** 2 + zs[1] ** 2 + zs[2] ** 2
                        + zs[0] * zs[1] + zs[1] * zs[2] + zs[2] * zs[0])
                moment += area_vec[2] * quad / 12.0
                volume += area_vec[2] * sum(zs) / 3.0
    return moment, volume


def drop_forces(HC, bV, params):
    """Forces on every vertex; returns ``(forceDict, maxForce, diag)``.

    ``forceDict`` is keyed by the vertex position tuple (as in
    ``ddgclib._bubble.get_forces``); ``diag`` holds the volume, the
    apex pressure and the mesh statistics of the step.
    """
    gamma = params['gamma']
    rho = params['density']
    g = params['gravity']
    theta_e = params['contactAng']
    volume, area, _ = triangle_prism_volume(HC)
    if not volume == volume or volume <= 0.0:
        raise ValueError(f'the drop volume is not a number: {volume}')
    p_apex = params['targetPressure'] * \
        (params['targetVol'] / volume) ** params.get('polytropic', 5.0)
    z_top = max(v.x_a[2] for v in HC.V)
    young = young_forces(bV, gamma, theta_e)
    forceDict = {}
    maxForce = 0.0
    for v in HC.V:
        force = -gamma * hndA_i(v, HC=HC)[0]
        for vn1 in v.nn:                      # pressure on the adjacent
            for vn2 in v.nn:                   # triangles, shared by 3
                if vn2 not in vn1.nn:          # vertices and counted
                    continue                   # twice per (vn1, vn2)
                triArea = 0.5 * cross_prod(vn1.x_a - v.x_a, vn2.x_a - v.x_a)
                centroid = (v.x_a + vn1.x_a + vn2.x_a) / 3.0
                # orient the area vector away from the drop
                if sum(triArea[:3] * centroid[:3]) < 0.0:
                    triArea = -triArea
                p = p_apex + rho * g * (z_top - centroid[2])
                force += triArea * p / 2.0 / 3.0
        if v in bV:
            force += young[v]
            force[2] = 0.0                    # slide on the substrate
        maxForce = max(maxForce, float(np.linalg.norm(force)))
        forceDict[v.x] = force
    diag = dict(volume=volume, area=area, p_apex=p_apex, z_top=z_top,
                maxForce=maxForce)
    return forceDict, maxForce, diag


def drop_energy(HC, bV, params):
    """Capillary + gravitational + pressure-work energy of the drop [J].

    The stationary point of this functional is the equilibrium the
    force routine drives the mesh to.  The pressure term is the work of
    the constrained pressure, ``d/dV [p_apex(V) V] - p_apex(V)``, i.e.
    ``targetPressure targetVol**k V**(1-k) / (k - 1)``; it decreases
    with the volume, so the drop gains energy by expanding against
    ``p_apex`` and the volume is held at ``targetVol``.
    """
    gamma = params['gamma']
    rho = params['density']
    g = params['gravity']
    theta_e = params['contactAng']
    k = params.get('polytropic', 5.0)
    volume, area, _ = triangle_prism_volume(HC)
    moment, _ = prism_moment(HC)
    p_apex = params['targetPressure'] * (params['targetVol'] / volume) ** k
    interface = gamma * area
    wetting = -gamma * np.cos(theta_e) * wetted_area(bV)
    gravity = rho * g * moment
    pressure = (params['targetPressure'] * params['targetVol'] ** k
                * volume ** (1.0 - k) / (k - 1.0))
    return dict(total=interface + wetting + gravity + pressure,
                interface=interface, wetting=wetting, gravity=gravity,
                pressure=pressure, volume=volume, area=area, p_apex=p_apex)


def contact_angle(HC, bV):
    """Contact angle of the surface at the contact line [rad].

    For every contact-line vertex the meridian profile ``r(z)`` is
    fitted with a quadratic through the vertex (``z = 0``) and its
    surface neighbours within two rings; the tangent of that fit at the
    substrate,

        theta = atan2(1, -dr/dz) at z = 0,

    is the angle through the liquid: ``pi/2`` for a vertical tangent,
    more than ``pi/2`` for an overhanging rim.  The mean over the
    contact line is returned.
    """
    angles = []
    for v in bV:
        pts = [(v.x_a[2], np.hypot(v.x_a[0], v.x_a[1]))]
        ring = [v]
        for _ in range(2):
            ring = [w for u in ring for w in u.nn]
            for w in ring:
                if w in bV:
                    continue
                p = (w.x_a[2], np.hypot(w.x_a[0], w.x_a[1]))
                if p[0] > 1e-12 and p not in pts:
                    pts.append(p)
        pts = np.array(sorted(set(pts)))
        if len(pts) < 3:
            continue
        # fit r(z) - r(0); the linear coefficient is dr/dz at z = 0
        dr_dz = np.polyfit(pts[:, 0], pts[:, 1] - pts[0, 1], 2)[1]
        angles.append(np.arctan2(1.0, -dr_dz))
    return float(np.mean(angles)) if angles else float('nan')
