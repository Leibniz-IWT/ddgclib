"""Single-phase remaps around a reconnection (2026-12-08,
cases_dynamic/reconnection_conservation).

- ``retopo_remap='volume'``: masses untouched, the EOS volume
  ``v.dual_vol`` is continuous through the rebuild (Delaunay and periodic
  paths), the offsets sum to zero, an unchanged connectivity is the
  identity.
- ``retopo_remap='conservative'`` on the periodic path: the pressure is
  continuous through the rebuild up to the uniform offset of the mass
  rescale, total mass exact.
- ``density_diffusion_step`` reads seam edges with the minimum image
  (translation invariance on the periodic square).
- ``SolverMethods`` validation of the new values.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from ddgclib.dynamic_integrators._integrators_dynamic import _retopologize
from ddgclib.eos import TaitMurnaghan
from ddgclib.methods import SolverMethods
from ddgclib.operators.mass_redistribution import (
    connectivity_dual_volumes, connectivity_edges, snapshot_pressure_fresh,
)

RHO0 = 1.0
EOS = TaitMurnaghan(rho0=RHO0, P0=0.0, K=100.0, n=1.0, rho_clip=None)
BOUNDS = [(0.0, 1.0), (0.0, 1.0)]


def _field(X: np.ndarray) -> np.ndarray:
    """Divergence-free, zero on the walls of the unit square."""
    x, y = X[..., 0], X[..., 1]
    return np.stack([np.sin(np.pi * x) ** 2 * np.sin(2 * np.pi * y),
                     -np.sin(2 * np.pi * x) * np.sin(np.pi * y) ** 2], -1)


def _box(n: int = 8, seed: int = 1) -> tuple[Any, set, dict]:
    from hyperct import Complex
    rng = np.random.default_rng(seed)
    g = np.linspace(0.0, 1.0, n + 1)
    X = np.stack(np.meshgrid(g, g, indexing='ij'), -1).reshape(-1, 2)
    free = (X > 1e-12) & (X < 1.0 - 1e-12)
    X += free * rng.uniform(-0.25 / n, 0.25 / n, size=X.shape)
    HC = Complex(2, domain=BOUNDS)
    for x in X:
        v = HC.V[tuple(float(c) for c in x)]
        v.u = np.zeros(2)
        v.p = 0.0
    bV = {v for v in HC.V
          if np.any(np.abs(v.x_a) < 1e-12) or np.any(np.abs(v.x_a - 1) < 1e-12)}
    _retopologize(HC, bV, 2)
    return HC, bV, {}


def _periodic(n: int = 8, seed: int = 1) -> tuple[Any, set, dict]:
    from hyperct import Complex
    from ddgclib.geometry.periodic import retopologize_periodic
    rng = np.random.default_rng(seed)
    g = (np.arange(n) + 0.5) / n
    X = np.stack(np.meshgrid(g, g, indexing='ij'), -1).reshape(-1, 2)
    X = np.mod(X + rng.uniform(-0.25 / n, 0.25 / n, size=X.shape), 1.0)
    HC = Complex(2, domain=BOUNDS)
    for x in X:
        v = HC.V[tuple(float(c) for c in x)]
        v.u = np.zeros(2)
        v.p = 0.0
    bV: set = set()
    retopologize_periodic(HC, bV, 2, [0, 1], BOUNDS)
    return HC, bV, dict(periodic_axes=[0, 1], domain_bounds=BOUNDS)


def _masses(HC: Any) -> None:
    for v in HC.V:
        v.m = RHO0 * v.dual_vol * (1.0 + 0.01 * np.sin(7.0 * v.x_a[0]))


def _move(HC: Any, bV: set, tau: float) -> None:
    """Move the free vertices along the field (TG cell on the periodic
    square, whose field need not vanish anywhere)."""
    for v in [w for w in HC.V if w not in bV]:
        x = np.asarray(v.x_a[:2], dtype=float)
        f = _field(x) if bV else np.array(
            [np.sin(2 * np.pi * x[0]) * np.cos(2 * np.pi * x[1]),
             -np.cos(2 * np.pi * x[0]) * np.sin(2 * np.pi * x[1])])
        HC.V.move(v, tuple(x + tau * f))


@pytest.mark.parametrize('build', [_box, _periodic], ids=['delaunay', 'periodic'])
class TestVolumeCarry:
    def test_eos_volume_continuous_masses_untouched(self, build: Any) -> None:
        HC, bV, kw = build()
        _masses(HC)
        m0 = {id(v): v.m for v in HC.V}
        changed = 0
        for _ in range(6):
            _move(HC, bV, 0.02)
            pre = connectivity_dual_volumes(HC, 2)
            for v in HC.V:
                pre[id(v)] += getattr(v, 'dual_vol_offset', 0.0)
            e_old = connectivity_edges(HC)
            _retopologize(HC, bV, 2, retopo_remap='volume', **kw)
            changed += len(e_old ^ connectivity_edges(HC))
            for v in HC.V:
                assert v.m == m0[id(v)]
                assert v.dual_vol == pytest.approx(pre[id(v)], rel=1e-12,
                                                   abs=1e-15)
        assert changed > 0, 'the motion must reconnect the mesh'
        geo = connectivity_dual_volumes(HC, 2)
        assert sum(v.dual_vol for v in HC.V) == pytest.approx(
            sum(geo.values()), rel=1e-13)
        assert sum(getattr(v, 'dual_vol_offset', 0.0)
                   for v in HC.V) == pytest.approx(0.0, abs=1e-14)
        assert any(getattr(v, 'dual_vol_offset', 0.0) != 0.0 for v in HC.V)

    def test_unchanged_connectivity_is_identity(self, build: Any) -> None:
        HC, bV, kw = build()
        _masses(HC)
        _move(HC, bV, 0.02)
        _retopologize(HC, bV, 2, retopo_remap='volume', **kw)
        before = {id(v): (v.dual_vol, getattr(v, 'dual_vol_offset', 0.0))
                  for v in HC.V}
        _retopologize(HC, bV, 2, retopo_remap='volume', **kw)
        for v in HC.V:
            assert (v.dual_vol, getattr(v, 'dual_vol_offset', 0.0)) == \
                pytest.approx(before[id(v)], rel=1e-14, abs=1e-17)

    def test_default_has_no_offset(self, build: Any) -> None:
        HC, bV, kw = build()
        _masses(HC)
        _move(HC, bV, 0.05)
        _retopologize(HC, bV, 2, **kw)
        geo = connectivity_dual_volumes(HC, 2)
        for v in HC.V:
            assert not hasattr(v, 'dual_vol_offset')
            assert v.dual_vol == pytest.approx(geo[id(v)], rel=1e-14)


def test_volume_excludes_redistribution() -> None:
    HC, bV, _ = _box()
    _masses(HC)
    with pytest.raises(ValueError, match='keeps every mass'):
        _retopologize(HC, bV, 2, retopo_remap='volume',
                      redistribute_mass=True, pressure_model=EOS)


def test_conservative_remap_on_the_periodic_path() -> None:
    HC, bV, kw = _periodic()
    _masses(HC)
    M0 = sum(v.m for v in HC.V)
    changed = 0
    for _ in range(6):
        _move(HC, bV, 0.02)
        p_pre = snapshot_pressure_fresh(HC, 2, EOS)
        e_old = connectivity_edges(HC)
        _retopologize(HC, bV, 2, retopo_remap='conservative',
                      redistribute_mass=True, pressure_model=EOS, **kw)
        changed += len(e_old ^ connectivity_edges(HC))
        p_post = np.array([float(EOS.pressure(v.m / v.dual_vol)) for v in HC.V])
        p0 = np.array([p_pre[id(v)] for v in HC.V])
        # the exact mass rescale multiplies every density by one factor s
        # (linear EOS: rho = rho0 (1 + p / K))
        s = (p_post + EOS.K) / (p0 + EOS.K)
        assert np.ptp(s) < 1e-12
        assert abs(s[0] - 1.0) < 1e-2
        assert sum(v.m for v in HC.V) == pytest.approx(M0, rel=1e-14)
    assert changed > 0


def test_density_diffusion_seam_translation_invariant() -> None:
    """The same mesh shifted by a non-lattice vector (periodic rebuild)
    must exchange the same masses: seam edges read with the minimum
    image."""
    from ddgclib.geometry.periodic import retopologize_periodic
    from ddgclib.operators.stabilisation import density_diffusion_step
    dms = []
    for shift in (0.0, 0.37):
        HC, bV, _ = _periodic(seed=3)
        _masses(HC)
        if shift:
            for v in list(HC.V):
                HC.V.move(v, tuple(np.mod(v.x_a[:2] + [shift, 0.61 * shift],
                                          1.0)))
            retopologize_periodic(HC, bV, 2, [0, 1], BOUNDS)
        verts = sorted(HC.V, key=lambda v: v.m)       # masses are unique
        m = np.array([v.m for v in verts])
        density_diffusion_step(HC, verts, 0.1, 10.0, 1e-3, dim=2)
        dms.append(np.array([v.m for v in verts]) - m)
    assert np.abs(dms[0]).max() > 0.0
    assert np.abs(dms[1] - dms[0]).max() < 1e-9 * np.abs(dms[0]).max()


class TestRegistry:
    def test_volume_validation(self) -> None:
        base = dict(dim=2, phases='single')
        SolverMethods(**base, remap='volume')
        SolverMethods(**base, remap='volume', connectivity='periodic',
                      periodic_axes=(0, 1))
        with pytest.raises(ValueError, match='redistribute_mass=False'):
            SolverMethods(**base, remap='volume', redistribute_mass=True)
        with pytest.raises(ValueError, match="'delaunay' or 'periodic'"):
            SolverMethods(**base, remap='volume', connectivity='dual_only')
        with pytest.raises(ValueError, match="phases='single'"):
            SolverMethods(dim=2, phases='multi', remap='volume')

    def test_volume_partial(self) -> None:
        fn = SolverMethods(dim=2, remap='volume').retopologize_fn()
        assert fn.func is _retopologize
        assert fn.keywords == {'retopo_remap': 'volume'}

    def test_conservative_periodic_single_phase_allowed(self) -> None:
        m = SolverMethods(dim=2, connectivity='periodic', periodic_axes=(0, 1),
                          remap='conservative', redistribute_mass=True)
        assert m.retopologize_fn().keywords == {'retopo_remap': 'conservative'}
