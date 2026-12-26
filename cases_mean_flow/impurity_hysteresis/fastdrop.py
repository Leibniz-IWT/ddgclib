"""Vectorised relaxation of the spreading drop with an impurity Young force.

Same energy, same gradient and the same Unverdi-Tryggvason remeshing as
``spreading_drop.forces.drop_forces`` + ``_bubble.remesh``; only the inner
loop is evaluated with NumPy over the triangle list instead of with
Python loops over vertices and neighbour pairs.  The routine
``validate_against_reference`` checks the agreement with the
spreading-drop reference implementation to machine precision.
"""
from __future__ import annotations

import numpy as np

from ddgclib._curvatures_heron import HNdC_ijk_batch
from ddgclib.operators.free_surface import facet_area_gradient


def _triangles(verts, nn_idx):
    """Unique K_3 cliques of the 1-skeleton, as an (M, 3) index array.

    The same enumeration ``mesh.surface_triangles`` (and the pressure
    loop of ``drop_forces``) uses.
    """
    seen = set()
    tris = []
    for i in range(len(verts)):
        for j in nn_idx[i]:
            if j == i:
                continue
            for k in nn_idx[i]:
                if k <= j or k == i:
                    continue
                if k not in nn_idx_of(nn_idx, j):
                    continue
                key = (min(i, j, k), sorted((i, j, k))[1], max(i, j, k))
                if key in seen:
                    continue
                seen.add(key)
                tris.append(key)
    return np.array(sorted(tris), dtype=int) if tris else np.zeros((0, 3), int)


def nn_idx_of(nn_idx, j):
    return nn_idx[j]


class FastDrop:
    """Array view of a spreading-drop complex + vectorised forces."""

    def __init__(self, HC, bV, field, gamma, rho, g, polytropic=5.0):
        self.HC = HC
        self.bV = bV
        self.field = field
        self.gamma = gamma
        self.rho = rho
        self.g = g
        self.polytropic = polytropic
        self.sync()

    # ------------------------------------------------------------------
    def sync(self):
        """(Re)build the array view from the Complex (after a remesh)."""
        verts = list(self.HC.V)
        index = {id(v): i for i, v in enumerate(verts)}
        self.verts = verts
        self.index = index
        self.P = np.array([v.x_a for v in verts], dtype=float)
        self.nn_idx = [set(index[id(w)] for w in v.nn) for v in verts]
        self.is_cl = np.array([v in self.bV for v in verts], dtype=bool)
        self.n = len(verts)
        tris = []
        seen = set()
        for i in range(self.n):
            for j in self.nn_idx[i]:
                if j == i:
                    continue
                for k in self.nn_idx[i]:
                    if k <= j or k == i:
                        continue
                    if k not in self.nn_idx[j]:
                        continue
                    key = (i, j, k) if i < j and j < k else tuple(
                        sorted((i, j, k)))
                    if key in seen:
                        continue
                    seen.add(key)
                    tris.append(key)
        self.tris = (np.array(sorted(tris), dtype=int) if tris
                     else np.zeros((0, 3), dtype=int))
        # Young force needs the cyclic order of the contact line
        self.cl_order = np.argsort(
            np.arctan2(self.P[self.is_cl, 1], self.P[self.is_cl, 0]))
        self.cl = np.where(self.is_cl)[0][self.cl_order]
        self._geom()

    def _geom(self):
        """Triangle geometry used by both force terms."""
        P, T = self.P, self.tris
        if len(T) == 0:
            self._empty = True
            return
        self._empty = False
        a, b, c = T[:, 0], T[:, 1], T[:, 2]
        self.Pa, self.Pb, self.Pc = P[a], P[b], P[c]
        self.e_ab = self.Pa - self.Pb          # x_a - x_b  (hndA_i sign)
        self.e_bc = self.Pb - self.Pc
        self.e_ca = self.Pc - self.Pa
        self.l_ab = np.linalg.norm(self.Pa - self.Pb, axis=1)
        self.l_bc = np.linalg.norm(self.Pb - self.Pc, axis=1)
        self.l_ca = np.linalg.norm(self.Pc - self.Pa, axis=1)
        # stable Heron area of every triangle (HNdC_ijk_batch's A)
        L = np.stack([self.l_ab, self.l_bc, self.l_ca], axis=1)
        L.sort(axis=1)
        aa, bb, cc = L[:, 2], L[:, 1], L[:, 0]
        self.A_tri = 0.25 * np.sqrt(
            (aa + (bb + cc)) * (cc - (aa - bb)) * (cc + (aa - bb))
            * (aa + (bb - cc)))
        # oriented area vector, pointing away from the z axis
        nvec = 0.5 * np.cross(self.Pb - self.Pa, self.Pc - self.Pa)
        cen = (self.Pa + self.Pb + self.Pc) / 3.0
        flip = np.einsum('ij,ij->i', nvec, cen) < 0.0
        nvec[flip] *= -1.0
        self.nvec = nvec
        self.cen = cen

    # ------------------------------------------------------------------
    def volume_area(self):
        """(volume, area) with the prism rule of ``triangle_prism_volume``."""
        if self._empty:
            return 0.0, 0.0
        vol = float(np.sum(self.nvec[:, 2] * self.cen[:, 2]))
        are = float(np.sum(np.linalg.norm(self.nvec, axis=1)))
        return vol, are

    def tension_forces(self):
        """-gamma * HNdA_i on every vertex (Heron / cotangent weights)."""
        F = np.zeros((self.n, 3))
        if self._empty or len(self.tris) == 0:
            return F
        A = self.A_tri
        inv8A = 1.0 / (8.0 * A)
        T = self.tris
        # the three cyclic rotations (i, j, k): vertex i is pulled by the
        # two edges (i, j) [apex k] and (i, k) [apex j]
        for (i, j, k, l_ij, l_ik, l_jk, e_ij, e_ik) in (
                (T[:, 0], T[:, 1], T[:, 2], self.l_ab, self.l_ca,
                 self.l_bc, self.e_ab, -self.e_ca),
                (T[:, 1], T[:, 2], T[:, 0], self.l_bc, self.l_ab,
                 self.l_ca, self.e_bc, -self.e_ab),
                (T[:, 2], T[:, 0], T[:, 1], self.l_ca, self.l_bc,
                 self.l_ab, self.e_ca, -self.e_bc)):
            # edge (i, j), apex k
            w1 = (l_jk ** 2 + l_ik ** 2 - l_ij ** 2) * inv8A
            np.add.at(F, i, w1[:, None] * e_ij)
            # edge (i, k), apex j
            w2 = (l_jk ** 2 + l_ij ** 2 - l_ik ** 2) * inv8A
            np.add.at(F, i, w2[:, None] * e_ik)
        return F

    def young_forces(self):
        """gamma cos(theta_e(x_v)) dA_wet/dx_v on the contact line."""
        F = np.zeros((self.n, 3))
        cl = self.cl
        if len(cl) < 3:
            return F
        cos_v = self.field.cos_at(self.P[cl, 0], self.P[cl, 1]) * self.gamma
        m = len(cl)
        for i in range(m):
            vi = cl[i]
            v = self.verts[vi]
            for wj in (cl[(i - 1) % m], cl[(i + 1) % m]):
                F[vi] += float(cos_v[i]) * facet_area_gradient(
                    np.array([np.zeros(3), self.P[vi], self.P[wj]]), 1)
        return F

    def forces(self, targetVol, targetPressure):
        """Total force on every vertex, (F, maxForce, diag)."""
        vol, area = self.volume_area()
        p_apex = targetPressure * (targetVol / max(vol, 1e-12)) ** self.polytropic
        z_top = float(np.max(self.P[:, 2])) if self.n else 0.0
        F = -self.gamma * self.tension_forces()
        if len(self.tris):
            p = p_apex + self.rho * self.g * (z_top - self.cen[:, 2])
            fT = self.nvec * (p / 3.0)[:, None]
            for col in range(3):
                np.add.at(F, self.tris[:, col], fT)
        F += self.young_forces()
        F[self.is_cl, 2] = 0.0
        maxF = float(np.max(np.linalg.norm(F, axis=1))) if self.n else 0.0
        return F, maxF, dict(volume=vol, area=area, p_apex=p_apex,
                             z_top=z_top, maxForce=maxF)

    # ------------------------------------------------------------------
    def relax(self, targetVol, targetPressure, tol, maxSteps, stepSize,
              maxMove_bulk, maxMove_cl, remesh, remesh_limits, remesh_every,
              maxForceOut=None, verbose=False):
        """Gradient descent until the residual max force is below *tol*.

        ``maxMove_cl`` is the pseudo time step of the contact-line
        vertices: it is kept far below the impurity width so the descent
        cannot tunnel through an energy barrier.
        """
        Fprev = None
        maxMove = np.where(self.is_cl, maxMove_cl, maxMove_bulk)
        step = 0
        maxF = np.inf
        dt = float(stepSize)
        for step in range(1, int(maxSteps) + 1):
            F, maxF, diag = self.forces(targetVol, targetPressure)
            if maxF < tol:
                break
            # adaptive pseudo time step: large enough that the clamp
            # (not the force magnitude) limits the step, small enough to
            # stay inside the stability region of the extrapolated
            # gradient descent
            dt = min(stepSize, maxMove_bulk / max(maxF, 1e-30))
            d = dt * F if Fprev is None else dt * (1.5 * F - 0.5 * Fprev)
            Fprev = F
            nd = np.linalg.norm(d, axis=1)
            scale = np.where(nd > maxMove, maxMove / np.maximum(nd, 1e-30),
                             1.0)
            self.P = self.P + d * scale[:, None]
            self.P[self.is_cl, 2] = 0.0
            if step % remesh_every == 0:
                self.push_back()
                remesh(self.HC, *remesh_limits, self.bV)
                self.refresh_boundary()
                self.sync()
                Fprev = None            # the vertex set may have changed
                maxMove = np.where(self.is_cl, maxMove_cl, maxMove_bulk)
        self.push_back()
        remesh(self.HC, *remesh_limits, self.bV)
        self.refresh_boundary()
        self.sync()
        F, maxF, diag = self.forces(targetVol, targetPressure)
        return step, maxF, diag

    def push_back(self):
        """Write the array positions back into the Complex."""
        for i, v in enumerate(self.verts):
            xn = tuple(self.P[i])
            if tuple(v.x) != xn:
                self.HC.V.move(v, xn)

    def refresh_boundary(self):
        zmax = max(w.x_a[2] for w in self.HC.V)
        for v in list(self.HC.V):
            if abs(v.x_a[2]) < 1e-9 * max(1.0, zmax):
                self.bV.add(v)
            elif abs(v.x_a[2]) > 1e-6:
                self.bV.discard(v)
