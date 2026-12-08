"""3D branch of ``ddgclib.analytical.interpolant_l2_error`` (2026-12-07,
used by cases_dynamic/viscous_decay_3D)."""
from math import factorial

import numpy as np
import pytest

from ddgclib.analytical import interpolant_l2_error
from ddgclib.analytical._integrated_comparison import _TET_RULE_5
from ddgclib.dynamic_integrators._integrators_dynamic import _retopologize
from ddgclib.geometry.domains import box


def test_tet_rule_is_degree_5():
    """sum_q w_q lam_q^alpha = 6 alpha! / (|alpha| + 3)! for |alpha| <= 5
    (the integral over a unit-volume tetrahedron)."""
    lam, w = _TET_RULE_5
    assert w.sum() == pytest.approx(1.0, abs=1e-15)
    for a in range(6):
        for b in range(6 - a):
            for c in range(6 - a - b):
                for d in range(6 - a - b - c):
                    exact = (6.0 * factorial(a) * factorial(b) * factorial(c)
                             * factorial(d) / factorial(a + b + c + d + 3))
                    rule = float(np.sum(w * lam[:, 0] ** a * lam[:, 1] ** b
                                        * lam[:, 2] ** c * lam[:, 3] ** d))
                    assert rule == pytest.approx(exact, rel=1e-13)


def test_nodal_values_of_a_linear_field_and_an_offset():
    res = box(Lx=1.0, Ly=1.0, Lz=1.0, refinement=1)
    HC, bV = res.HC, res.bV
    _retopologize(HC, bV, 3)
    g = np.array([1.0, -2.0, 0.5])

    def f(X):
        return X @ g + 0.3

    assert interpolant_l2_error(HC, f, lambda v: f(v.x_a[None, :])[0],
                                dim=3) < 1e-14
    assert interpolant_l2_error(HC, f, lambda v: f(v.x_a[None, :])[0] + 1.0,
                                dim=3) == pytest.approx(1.0, rel=1e-13)
