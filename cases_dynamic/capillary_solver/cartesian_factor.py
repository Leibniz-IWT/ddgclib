"""Solve the unchanged Cartesian mixed matrix using a pressure preconditioner.

The diagonal velocity inverse is used only inside the preconditioner. Each
accepted solution satisfies the original mixed system, including the full
capillary and viscous matrices. The direct fallback solves that same system.
"""
import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla


class CartesianMixedFactor:
    def __init__(self, system, velocity_count):
        self.system = system
        self.A = system.tocsr()
        self.abs_A = abs(self.A)
        self.n = velocity_count
        self.G = self.A[:self.n, self.n:]
        self.C = self.A[self.n:, :self.n]
        self.diagonal = self.A.diagonal()[:self.n]
        self.direct = None
        self.schur = None
        self.fallback_solves = self.schur_solves = self.gmres_solves = 0
        if np.any(self.diagonal <= 0) or not np.isfinite(self.diagonal).all():
            return
        self.invdiag = 1/self.diagonal
        S = (self.C @ sparse.diags(self.invdiag) @ self.G - self.A[self.n:, self.n:]).tocsc()
        S.eliminate_zeros()
        try:
            self.schur = spla.splu(S, permc_spec='MMD_AT_PLUS_A')
        except RuntimeError:
            # An unsuitable preconditioner never alters the governing matrix.
            pass

    def _precondition(self, b):
        u = self.invdiag*b[:self.n]
        p = self.schur.solve(self.C@u-b[self.n:])
        return np.concatenate((u-self.invdiag*(self.G@p), p))

    def _accurate(self, x, b, residual):
        if not np.isfinite(x).all() or not np.isfinite(residual).all():
            return False
        scale = self.abs_A@abs(x)+abs(b)
        return bool(np.all(abs(residual) <= 1e-13*scale))

    def solve(self, b):
        if b.ndim == 2:
            return np.column_stack([self.solve(col) for col in b.T])
        if self.schur is not None and self.direct is None:
            x = self._precondition(b)
            for _ in range(12):
                residual = b-self.A@x
                if self._accurate(x, b, residual):
                    self.schur_solves += 1
                    return x
                if not np.isfinite(residual).all():
                    break
                x += self._precondition(residual)
            # Solve the original matrix, using the approximate Schur inverse
            # for Krylov search only. Check the original componentwise error
            # explicitly; GMRES's global norm alone is insufficient here.
            M = spla.LinearOperator(self.A.shape, matvec=self._precondition, dtype=float)
            x, _ = spla.gmres(self.A, b, M=M, x0=self._precondition(b),
                             rtol=1e-11, atol=0., restart=24, maxiter=2)
            for _ in range(4):
                residual = b-self.A@x
                if self._accurate(x, b, residual):
                    self.gmres_solves += 1
                    return x
                if not np.isfinite(residual).all():
                    break
                x += self._precondition(residual)
        if self.direct is None:
            self.direct = spla.splu(self.system)
        self.fallback_solves += 1
        return self.direct.solve(b)


class CachedCartesianLU:
    """Use a previous LU for residual refinement of the current mixed system."""

    def __init__(self):
        self.factor = None
        self.shape = None

    def __call__(self, system, velocity_count):
        return _CachedCartesianFactor(system, self)


class _CachedCartesianFactor(CartesianMixedFactor):
    def __init__(self, system, cache):
        self.system = system
        self.A = system.tocsr()
        self.abs_A = abs(self.A)
        self.cache = cache
        self.previous_factor = cache.factor if cache.shape == self.A.shape else None
        self.direct = None
        self.fallback_solves = 0
        self.cached_lu_solves = 0
        self.fresh_factorizations = 0

    def solve(self, b):
        if b.ndim == 2:
            return np.column_stack([self.solve(column) for column in b.T])
        if self.direct is not None:
            return self.direct.solve(b)
        if self.previous_factor is not None:
            x = self.previous_factor.solve(b)
            for _ in range(8):
                residual = b-self.A@x
                if self._accurate(x, b, residual):
                    self.cached_lu_solves += 1
                    return x
                if not np.isfinite(residual).all():
                    break
                x += self.previous_factor.solve(residual)
            self.fallback_solves += 1
        self.direct = sparse.linalg.splu(self.system)
        self.fresh_factorizations += 1
        self.cache.factor = self.direct
        self.cache.shape = self.A.shape
        return self.direct.solve(b)
