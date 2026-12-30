"""Raw signed spatial mode observer on actual flat tetrahedral boundary faces.

This observer does not change any state or fit the time history. Reference
solid-angle weights are fixed; current coordinates and volume determine the
reported coefficients. The raw coefficient and initial-normalized display
must remain distinct in any comparison.
"""
import numpy as np
from scipy.special import eval_legendre
from scipy.spatial import ConvexHull


def triangle_quadrature(order=10):
    if isinstance(order, bool) or int(order) != order or order < 1:
        raise ValueError('Positive integer quadrature order required')
    x, w = np.polynomial.legendre.leggauss(order)
    x = (x+1)/2
    w = w/2
    u, v = np.meshgrid(x, x, indexing='ij')
    wu, wv = np.meshgrid(w, w, indexing='ij')
    xi = u.ravel()
    eta = ((1-u)*v).ravel()
    return np.column_stack((1-xi-eta, xi, eta)), (wu*wv*(1-u)).ravel()


class P1SurfaceObserver:
    def __init__(self, qref, faces, order=10, maxdegree=8):
        self.faces = np.asarray(faces, dtype=int)
        self.order = int(order)
        self.maxdegree = int(maxdegree)
        self.barycentric, self.gauss_weights = triangle_quadrature(order)
        reference = np.asarray(qref)[self.faces]
        self.reference_points = np.einsum('qa,fai->fqi', self.barycentric, reference)
        normal = np.cross(reference[:, 1]-reference[:, 0], reference[:, 2]-reference[:, 0])
        radii = np.linalg.norm(self.reference_points, axis=2)
        self.fixed_weights = (self.gauss_weights[None, :]
            * np.einsum('fqi,fi->fq', self.reference_points, normal)/radii**3)
        if np.any(self.fixed_weights <= 0) or not np.isfinite(self.fixed_weights).all():
            raise ValueError('Outward star-shaped reference boundary required')
        self.surface_indices = np.unique(self.faces)
        directions = qref/np.maximum(np.linalg.norm(qref, axis=1)[:, None], np.finfo(float).tiny)
        tri = directions[self.faces]
        patch = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1)/2
        weights = np.zeros(len(qref))
        for k in range(3):
            np.add.at(weights, self.faces[:, k], patch/3)
        self.nodal_weights = weights[self.surface_indices]

    def coefficients(self, q, volume):
        if not np.isfinite(volume) or volume <= 0:
            raise ValueError('Positive current tetrahedral volume required')
        points = np.einsum('qa,fai->fqi', self.barycentric, np.asarray(q)[self.faces]).reshape(-1, 3)
        return self._fit(points, self.fixed_weights.ravel(), volume)

    def nodal_coefficients(self, q, volume):
        return self._fit(np.asarray(q)[self.surface_indices], self.nodal_weights, volume)

    def _fit(self, points, weights, volume):
        radii = np.linalg.norm(points, axis=1)
        if np.any(radii <= 0):
            raise ValueError('Boundary crosses observation origin')
        mu = points[:, 2]/radii
        req = (3*volume/(4*np.pi))**(1/3)
        design = np.column_stack([eval_legendre(l, mu) for l in range(self.maxdegree+1)])
        w = np.sqrt(weights)
        return np.linalg.lstsq(w[:, None]*design, w*(radii/req-1), rcond=None)[0]



class ProjectedAreaObserver:
    """Measure a triangulated surface and its silhouette in the x-z plane."""

    def __init__(self, release, reference, faces, surface):
        self.faces = faces
        self.surface = surface
        self.release_area = ConvexHull(release[surface][:, (0, 2)]).volume
        self.reference_area = ConvexHull(reference[surface][:, (0, 2)]).volume

    def measure(self, q):
        points = q[self.surface]
        hull = ConvexHull(points[:, (0, 2)])
        tri = q[self.faces]
        normal = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        area = .5*float(np.linalg.norm(normal, axis=1).sum())
        return points, hull, dict(
            projected_area_m2=hull.volume, area_over_release_area=hull.volume/self.release_area,
            area_departure_over_release_area=(hull.volume-self.reference_area)/self.release_area,
            convexity_surface_area_relative_defect=max(0., 1-ConvexHull(points).area/area))
