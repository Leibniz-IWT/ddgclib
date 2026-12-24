"""Axisymmetric reference solution for the sessile (spreading) drop.

The Young-Laplace equation of a drop of density ``rho`` sitting on a
flat substrate in a gas, written with the arc length ``s``, the tangent
angle ``psi`` (measured from the substrate plane, through the liquid)
and ``z`` the depth *below the apex*:

    dr/ds =  cos(psi)
    dz/ds =  sin(psi)
    dpsi/ds = 2 + Bo z - sin(psi)/r        Bo = rho g RadTop**2 / gamma

which is the equation ``ddgclib._bubble.AdamsBashforthProfile``
integrates for a *bubble* (a light phase under a heavy one) with the
sign of ``Bo`` flipped: for a drop the hydrostatic pressure grows
towards the substrate, so the curvature is largest at the rim and the
top is flat (a puddle) at large ``Bo``.

The integration starts at the apex (``r = z = psi = 0``, curvature
``2 / RadTop``) and stops when ``psi`` reaches the contact angle
``theta_e``; the contact radius, the height and the volume follow.  The
3D simulations are validated against these profiles.
"""
from __future__ import annotations

import numpy as np

__all__ = ['profile_arc_length', 'profile_distance', 'sessile_profile', 'sessile_drop',
           'spherical_cap_volume',
           'spherical_cap_radius', 'contact_angle_from_cap']


def sessile_profile(Bo, theta_e, RadTop=1.0, ds=None, nMax=400_000):
    """Young-Laplace profile of a sessile drop.

    Parameters
    ----------
    Bo : float
        Bond number ``rho g RadTop**2 / gamma``.
    theta_e : float
        Contact angle through the liquid [rad].
    RadTop : float
        Radius of curvature at the apex [m].
    ds : float, optional
        Arc-length step, in units of ``RadTop``.  The default is small
        enough that the Euler integration of the reference is accurate
        to ~2e-4 relative (checked against ``scipy.integrate.solve_ivp``
        at rtol=1e-11); ``ds = 1e-3``, the step of
        ``ddgclib._bubble.AdamsBashforthProfile``, leaves a 1.2e-3
        error in the contact radius, which is the size of the mesh
        errors this case is validated against.

    Returns
    -------
    dict with the dimensionless arrays ``r``, ``z`` (depth below the
    apex), ``psi`` and the physical values ``RadFoot`` (contact
    radius), ``height``, ``volume`` and ``apexPressure`` ``=
    2 gamma / RadTop``.
    """
    Bo = float(Bo)
    theta_e = float(theta_e)
    if not 0.0 < theta_e < np.pi:
        raise ValueError(f'contact angle must be in (0, pi), got {theta_e}')
    if Bo < 0.0:
        raise ValueError(f'Bond number must be >= 0, got {Bo}')
    if ds is None:
        ds = 1e-4 * min(1.0 / max(Bo, 1.0), 1.0)
    r = z = psi = 0.0
    volume = 0.0
    rs, zs, psis = [0.0], [0.0], [0.0]
    for _ in range(int(nMax)):
        r += ds * np.cos(psi)
        dz = ds * np.sin(psi)
        z += dz
        volume += np.pi * r * r * dz
        # sin(psi) / r is 0 / 0 at the apex only; r > 0 after the first
        # step, exactly as in ddgclib._bubble.AdamsBashforthProfile.
        psi += ds * (2.0 + Bo * z - np.sin(psi) / r)
        rs.append(r)
        zs.append(z)
        psis.append(psi)
        if psi >= theta_e:
            break
    else:
        raise ValueError(f'profile did not reach theta={theta_e} '
                         f'(Bo={Bo}); is the drop pinching off?')
    # the last step overshoots theta_e: linearly interpolate back to it
    if len(psis) > 1 and psis[-1] > theta_e:
        w = (theta_e - psis[-2]) / (psis[-1] - psis[-2])
        rs[-1] = rs[-2] + w * (rs[-1] - rs[-2])
        zs[-1] = zs[-2] + w * (zs[-1] - zs[-2])
        psis[-1] = theta_e
    return dict(r=np.array(rs) * RadTop, z=np.array(zs) * RadTop,
                psi=np.array(psis), RadFoot=rs[-1] * RadTop,
                height=zs[-1] * RadTop, volume=volume * RadTop ** 3,
                RadTop=RadTop, Bo=Bo, theta_e=theta_e)


def sessile_drop(Bo, theta_e, volume=None, RadTop=1.0, **kw):
    """Sessile drop of a given volume (or a given apex radius).

    With ``volume`` given the apex radius that produces it is solved in
    closed form (the profile scales as ``RadTop`` and the volume as
    ``RadTop**3``).
    """
    if volume is None:
        return sessile_profile(Bo, theta_e, RadTop=RadTop, **kw)
    probe = sessile_profile(Bo, theta_e, RadTop=1.0, **kw)
    RadTop = (float(volume) / probe['volume']) ** (1.0 / 3.0)
    out = sessile_profile(Bo, theta_e, RadTop=RadTop, **kw)
    out['target_volume'] = float(volume)
    return out


def spherical_cap_volume(RadSphere, theta):
    """Volume of a spherical cap of polar half-angle *theta*."""
    c = np.cos(theta)
    return np.pi * RadSphere ** 3 * (2.0 - 3.0 * c + c ** 3) / 3.0


def spherical_cap_radius(volume, theta):
    """Sphere radius of a cap of volume *volume* and half-angle *theta*."""
    return (3.0 * volume / (np.pi * (2.0 - 3.0 * np.cos(theta)
                                     + np.cos(theta) ** 3))) ** (1.0 / 3.0)


def contact_angle_from_cap(volume, RadFoot):
    """Inside contact angle of a spherical cap of volume and foot radius.

    Same iteration as ``ddgclib.geometry._volume
    .spherical_cap_contact_angle``.
    """
    height = RadFoot
    for _ in range(200):
        height = height * 0.9 + 0.1 * 6.0 * volume / np.pi \
            / (3.0 * RadFoot ** 2 + height ** 2)
    RadSphere = (RadFoot ** 2 + height ** 2) / 2.0 / height
    return np.arctan2(RadFoot, RadSphere - height), RadSphere, height


def profile_arc_length(profile):
    """Arc length of a profile dict of :func:`sessile_profile`."""
    r, z = profile['r'], profile['height'] - profile['z']
    return float(np.sum(np.hypot(np.diff(r), np.diff(z))))


def profile_distance(r, z, profile):
    """Distance of the points ``(r, z)`` from a profile curve.

    The profile is the polyline of ``profile['r']`` against
    ``height - z`` (z measured from the substrate); the distance of
    every point to the nearest segment is returned, together with its
    RMS, which is the figure of merit of the validation.
    """
    pr = np.asarray(profile['r'], dtype=float)
    pz = np.asarray(profile['height'] - profile['z'], dtype=float)
    r = np.atleast_1d(np.asarray(r, dtype=float))
    z = np.atleast_1d(np.asarray(z, dtype=float))
    best = np.full(len(r), np.inf)
    for i in range(len(pr) - 1):
        a = np.array([pr[i], pz[i]])
        b = np.array([pr[i + 1], pz[i + 1]])
        d = b - a
        L2 = float(d @ d)
        t = np.clip(((np.stack([r, z], 1) - a) @ d) / max(L2, 1e-30), 0, 1)
        proj = a + t[:, None] * d
        best = np.minimum(best, np.linalg.norm(np.stack([r, z], 1) - proj,
                                               axis=1))
    return best, float(np.sqrt(np.mean(best ** 2)))
