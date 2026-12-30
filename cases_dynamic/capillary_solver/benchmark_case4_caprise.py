#!/usr/bin/env python3
"""Standalone water Caprise, adapted from case_thinfilmbridge's component kernel.

    python -B benchmark_case4_caprise.py --out-dir /path/outside/capillary_solver/run
    python -B benchmark_case4_caprise.py --final-time-s .0001 --cpus 4 --out-dir /tmp/caprise_check
    python -B benchmark_case4_caprise.py --geometry-blend --out-dir /tmp/caprise_geometry
    python -B benchmark_case4_caprise.py --mesh-study --cpus 3 --out-dir /tmp/caprise_mesh_study

Keep this file next to pressure_mini.py, time_integral.py, force_cox.py,
force_heron_vectorized.py, force_viscous.py, force_constraint.py, mesh_remeshing.py and time_step_control.py.
The shared sibling sources and public NumPy/SciPy supply the numerical kernels:
    python -m pip install numpy scipy
Tube geometry and transport are defined here; time_step_control.py controls timesteps.
Keep benchmark_data.py and data/ alongside the driver for the publication
release surfaces. The mesh study also uses the references and Matplotlib.
Results must go outside capillary_solver.

Default: water R=.65mm, rho997kg/m3, mu.0011Pa.s, gamma.0728N/m,
36sectors,14axiallayers,10meniscusrings; 0to1s, at most4CPUs.
Primary momentum uses consistent P1 mass by default, with a lumped option.
The default Cox stage uses the contact-ring mass and an implicit predictor.
Use --explicit-cox for the accepted old contact velocity or --cox-time-weight 1
for the solved new velocity. These overrides leave --blend-mode unchanged.
Pressure-only MINI and exact axisymmetry are used when the assembled Cox force
is nonzero. The retained
Caprise full-cosine contact force, harmonic ALE, raw Galerkin advection and
at-rest incoming reservoir momentum are tube-specific. Fnum is separate from
physical FHeron and from raw ALE/inlet transport; no sphere/Reynolds closure
or closed-volume correction is installed. See run active_model_disclosure.json
for all active physical/numerical/empirical terms, constraints and corrections.

The liquid starts at rest. The 2 degree Cox lower angle, 1e-18 kg native
mass floor, pressure pin and D1/D2 same-time remap corrections remain explicit.
This case uses the current native CAP pressure-MINI Schur, not the older
general Caprise beta-scaled bubble Schur; historical bitwise equality is not
claimed. Source digests in results are provenance only, never compatibility
requirements. No scientific schedule is created or needed.

The unused primary pressure-bubble diagnostic is computed exactly on first
field access, as in referenceV3. It is never used as physical bubble history.
"""
from __future__ import annotations

import os
import sys
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True


"""Standalone water R=0.65mm tube mesh and original angle diagnostic.

Geometry and material initialization are copied from the named water baseline.
Only TubeMesh.move_and_remap and all numerical advance/FVM/driver code are
excluded: the case driver owns its actual mesh/history transport. All required
geometry functions are readable Python here, with no private imports, source
files, expected-version hashes or runtime loaders.

The liquid and incoming reservoir are initially at rest. The 1.1 um initial
height lower bound,1e-18kg mass floor and2degree Cox lower angle are retained
native initialization/numerical choices, not new trajectory corrections.
"""

import math
from types import SimpleNamespace
"""Unmodified geometry/measurement functions copied from the named water baseline."""
import numpy as np
pflush = print
FORCE_ACUTE_INSIDE_THETA_WETTING = True  # Water equilibrium angle 9.99 degrees, as in original.

def check_finite(name, arr, extra=''):
    a = np.asarray(arr)
    if np.all(np.isfinite(a)):
        return
    idx = np.argwhere(~np.isfinite(a))
    i0 = tuple(idx[0])
    val = a[i0]
    pflush(f"[FATAL] non-finite in {name}{(' ' + extra if extra else '')}: first idx={i0}, val={val}")
    raise FloatingPointError(f'non-finite in {name}')

def safe_row_norms(X, eps=1e-300):
    """
    Overflow-safe row norms:
      ||x|| = s * sqrt(sum((x/s)^2)), with s = max(|x_i|).
    """
    X = np.asarray(X, dtype=float)
    if X.size == 0:
        return (np.zeros((0,), float), np.zeros((0,), float))
    A = np.abs(X)
    s = np.max(A, axis=1)
    s_safe = np.maximum(s, eps)
    Y = X / s_safe[:, None]
    with np.errstate(over='ignore', invalid='ignore', divide='ignore', under='ignore'):
        n = s_safe * np.sqrt(np.sum(Y * Y, axis=1))
    return (n, s)

def jurin_height(R_tube, sigma, rho, g, theta_s_deg):
    theta_s = np.deg2rad(float(theta_s_deg))
    return float(2.0 * sigma * np.cos(theta_s) / max(rho * g * R_tube, 1e-30))

def _enclosed_volume_PL(xyz, faces, r0=None, signed=False):
    xyz = np.asarray(xyz, float)
    faces = np.asarray(faces, int)
    if faces.size == 0:
        return 0.0
    if r0 is None:
        r0 = np.mean(xyz, axis=0)
    a = xyz[faces[:, 0]] - r0
    b = xyz[faces[:, 1]] - r0
    c = xyz[faces[:, 2]] - r0
    V = np.einsum('ij,ij->i', a, np.cross(b, c)) / 6.0
    Vsum = float(np.sum(V))
    return float(Vsum if signed else abs(Vsum))

def meniscus_ring_parameter(ir, n_men_r, mode='uniform', exponent=1.0):
    """
    Parametric location of interior meniscus rings from contact line (0) to apex (1).
    Larger exponent > 1 clusters rings near the contact line when mode='toward_contact_line'.
    """
    if n_men_r <= 0:
        raise ValueError('n_men_r must be positive')
    s = float(ir) / float(n_men_r)
    s = float(np.clip(s, 0.0, 1.0))
    exponent = float(max(exponent, 1e-12))
    if mode == 'uniform':
        return s
    if mode == 'toward_contact_line':
        return float(s ** exponent)
    if mode == 'toward_apex':
        return float(1.0 - (1.0 - s) ** exponent)
    raise ValueError(f'Unknown meniscus ring clustering mode: {mode}')

def cap_params_from_contact_angle(R, z_bottom, h_init, theta):
    z_contact = z_bottom + h_init
    theta = float(theta)
    c = float(np.cos(theta))
    s = float(np.sin(theta))
    eps = 1e-12
    c_abs = max(abs(c), eps)
    Rs = float(R / c_abs)
    alpha_c = float(np.arcsin(np.clip(R / Rs, 0.0, 1.0)))
    concave = theta <= 0.5 * np.pi
    if concave:
        zc = float(z_contact + Rs * s)
        z_apex = float(zc - Rs)
    else:
        zc = float(z_contact - Rs * s)
        z_apex = float(zc + Rs)
    return (Rs, zc, alpha_c, z_apex, concave)

def spherical_cap_ring(alpha, Rs, zc, n_theta, concave):
    r = Rs * np.sin(alpha)
    z = zc - Rs * np.cos(alpha) if concave else zc + Rs * np.cos(alpha)
    pts = np.zeros((n_theta, 3), float)
    for it in range(n_theta):
        ang = 2 * np.pi * it / n_theta
        pts[it, 0] = r * np.cos(ang)
        pts[it, 1] = r * np.sin(ang)
        pts[it, 2] = z
    return pts

def build_closed_surface_topology(R, z_bottom, h_init, n_theta, n_z_cyl, n_men_r, theta_init, men_ring_cluster_mode='uniform', men_ring_cluster_exp=1.0):
    Rs, zc, alpha_c, z_apex, concave = cap_params_from_contact_angle(R, z_bottom, h_init, theta_init)
    z_contact = z_bottom + h_init
    xyz = []
    v_bottom_center = len(xyz)
    xyz.append([0.0, 0.0, z_bottom])
    bottom_ring = []
    for it in range(n_theta):
        ang = 2 * np.pi * it / n_theta
        bottom_ring.append(len(xyz))
        xyz.append([R * np.cos(ang), R * np.sin(ang), z_bottom])
    cyl_rings = {}
    for iz in range(1, n_z_cyl + 1):
        s = iz / n_z_cyl
        z = z_bottom + s * (z_contact - z_bottom)
        ring = []
        for it in range(n_theta):
            ang = 2 * np.pi * it / n_theta
            ring.append(len(xyz))
            xyz.append([R * np.cos(ang), R * np.sin(ang), z])
        cyl_rings[iz] = ring
    contact_ring = cyl_rings[n_z_cyl]
    v_apex = len(xyz)
    xyz.append([0.0, 0.0, z_apex])
    men_rings = {}
    for ir in range(1, n_men_r):
        t = meniscus_ring_parameter(ir, n_men_r, mode=men_ring_cluster_mode, exponent=men_ring_cluster_exp)
        alpha = (1.0 - t) * alpha_c + t * 0.0
        pts = spherical_cap_ring(alpha, Rs, zc, n_theta, concave)
        ring = []
        for it in range(n_theta):
            ring.append(len(xyz))
            xyz.append(pts[it].tolist())
        men_rings[ir] = ring
    xyz = np.asarray(xyz, float)
    faces = []
    face_group = []

    def itp(it):
        return (it + 1) % n_theta
    for it in range(n_theta):
        i1 = bottom_ring[it]
        i2 = bottom_ring[itp(it)]
        faces.append((v_bottom_center, i2, i1))
        face_group.append(2)

    def ring_id(iz):
        return bottom_ring if iz == 0 else cyl_rings[iz]
    for iz in range(1, n_z_cyl + 1):
        r0 = ring_id(iz - 1)
        r1 = ring_id(iz)
        for it in range(n_theta):
            a = r0[it]
            b = r0[itp(it)]
            c = r1[it]
            d = r1[itp(it)]
            faces.append((a, b, d))
            face_group.append(1)
            faces.append((a, d, c))
            face_group.append(1)

    def men_ring(ir):
        if ir == 0:
            return contact_ring
        return men_rings[ir]
    for ir in range(0, n_men_r - 1):
        r0 = men_ring(ir)
        r1 = men_ring(ir + 1)
        for it in range(n_theta):
            a = r0[it]
            b = r0[itp(it)]
            c = r1[it]
            d = r1[itp(it)]
            faces.append((a, c, d))
            face_group.append(0)
            faces.append((a, d, b))
            face_group.append(0)
    last = men_ring(n_men_r - 1)
    for it in range(n_theta):
        a = last[it]
        b = last[itp(it)]
        faces.append((a, v_apex, b))
        face_group.append(0)
    faces = np.asarray(faces, dtype=int)
    face_group = np.asarray(face_group, dtype=int)
    groups = {'bottom_center': v_bottom_center, 'bottom_ring': bottom_ring, 'cyl_rings': cyl_rings, 'contact_ring': contact_ring, 'men_rings': men_rings, 'apex': v_apex, 'n_theta': n_theta, 'n_z_cyl': n_z_cyl, 'n_men_r': n_men_r, 'z_bottom': float(z_bottom), 'R': float(R), 'men_ring_cluster_mode': men_ring_cluster_mode, 'men_ring_cluster_exp': float(men_ring_cluster_exp)}
    return (xyz, faces, face_group, groups)

def fit_axisymmetric_spherical_cap_angle_deg(xyz, meniscus_vids, R_tube):
    meniscus_vids = np.asarray(meniscus_vids, dtype=int)
    if meniscus_vids.size < 3:
        return (float('nan'), float('nan'), float('nan'), float('nan'))
    pts = np.asarray(xyz[meniscus_vids], float)
    r = np.linalg.norm(pts[:, :2], axis=1)
    z = pts[:, 2]
    A = np.column_stack((2.0 * z, np.ones_like(z)))
    b = r * r + z * z
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return (float('nan'), float('nan'), float('nan'), float('nan'))
    zc = float(sol[0])
    c0 = float(sol[1])
    Rs2 = float(c0 + zc * zc)
    if (not np.isfinite(Rs2)) or Rs2 <= 0.0:
        return (float('nan'), float('nan'), float('nan'), float('nan'))
    Rs = float(np.sqrt(Rs2))
    if (not np.isfinite(Rs)) or Rs <= 0.0 or Rs < float(R_tube):
        return (float('nan'), Rs, zc, float('nan'))
    rho = np.sqrt(r * r + (z - zc) * (z - zc))
    rms = float(np.sqrt(np.mean((rho - Rs) ** 2)))
    theta_deg = float(np.degrees(np.arccos(np.clip(float(R_tube) / Rs, -1.0, 1.0))))
    if FORCE_ACUTE_INSIDE_THETA_WETTING:
        theta_deg = float(min(theta_deg, 180.0 - theta_deg))
    return (theta_deg, Rs, zc, rms)


geom = SimpleNamespace(
    build_closed_surface_topology=build_closed_surface_topology,
    jurin_height=jurin_height,
    fit_axisymmetric_spherical_cap_angle_deg=fit_axisymmetric_spherical_cap_angle_deg,
)

R_TUBE = 0.00065
RHO0 = 997.0
SIGMA = 0.0728
MU_BULK = 0.0011
G = 9.81
GRAVITY_FORCE_DENSITY_N_M3 = (0., 0., -RHO0 * G)
N_THETA = 36
N_MEN_R = 10
N_Z_CYL = 14
MEN_RING_CLUSTER_EXP = 2.2
THETA_INIT_DEG = 89.99
THETA_EQ_DEG = 9.99
THETA_DRIVE_MIN_DEG = 2.0
SLIP_LENGTH = 2e-9
MACRO_LENGTH = 0.001
W0_EXT = 1e-12
H_INIT = max(1.1e-6, geom.jurin_height(R_TUBE, SIGMA, RHO0, G, THETA_EQ_DEG)
             * np.sqrt(W0_EXT))
MASS_FLOOR_KG = 1e-18

class TubeMesh:
    """Extrude the exact original triangulated meniscus into conforming tets."""
    def __init__(self, axial_layers=N_Z_CYL, sectors=N_THETA, meniscus_rings=N_MEN_R):
        if axial_layers < 1 or sectors < 3 or meniscus_rings < 2:
            raise ValueError('A tube mesh needs at least one layer, three sectors, and two meniscus rings')
        xyz, faces, groups, _ = geom.build_closed_surface_topology(
            R=R_TUBE, z_bottom=0., h_init=H_INIT, n_theta=sectors,
            n_z_cyl=axial_layers, n_men_r=meniscus_rings,
            theta_init=np.deg2rad(THETA_INIT_DEG),
            men_ring_cluster_mode="toward_contact_line",
            men_ring_cluster_exp=MEN_RING_CLUSTER_EXP)
        free_faces = faces[groups == 0]
        surface_ids = np.unique(free_faces)
        renumber = np.full(len(xyz), -1, int)
        renumber[surface_ids] = np.arange(len(surface_ids))
        self.surface_initial = xyz[surface_ids].copy()
        # Use the same release coordinates on every host. Platform libm
        # implementations can round the azimuthal coordinates differently.
        if (sectors, axial_layers, meniscus_rings) in STUDY_MESH_LEVELS.values():
            mesh_key = f'Caprise_{sectors}_{axial_layers}_{meniscus_rings}'
            saved = publication_mesh(mesh_key)['surface_m']
            if saved.shape != self.surface_initial.shape or not np.allclose(
                    saved, self.surface_initial, rtol=0., atol=8*np.spacing(R_TUBE)):
                raise ValueError(f'Generated tube surface differs from {mesh_key}')
            self.surface_initial = saved
        self.surface_faces_local = renumber[free_faces]
        self.n_surface = len(surface_ids)
        self.layers = int(axial_layers)
        self.sectors = int(sectors)
        self.meniscus_rings = int(meniscus_rings)
        self.s = np.linspace(0., 1., self.layers + 1)
        n = self.n_surface
        self.top = np.arange(self.layers*n, (self.layers+1)*n)
        self.bottom = np.arange(n)
        self.faces = self.surface_faces_local + self.layers*n
        tri = np.sort(self.surface_faces_local, axis=1)
        a, b, c = tri.T
        prism = np.concatenate((np.column_stack((a,b,c,c+n)),
                                np.column_stack((a,b,b+n,c+n)),
                                np.column_stack((a,a+n,b+n,c+n))))
        self.tets = np.concatenate([prism + iz*n for iz in range(self.layers)])
        self.points = self.rebuild(self.surface_initial[:, 2])
        negative = self.signed_volumes(self.points) < 0
        self.tets[negative, :2] = self.tets[negative, 1::-1]
        radii = np.hypot(self.points[:,0], self.points[:,1])
        wall = np.isclose(radii, R_TUBE, atol=1e-13, rtol=0.)
        is_top = np.zeros(len(self.points), bool)
        is_top[self.top] = True
        self.contact = np.flatnonzero(wall & is_top)
        self.constrained = np.flatnonzero(wall & ~is_top)
        self.constraint_mask = wall & ~is_top
        # Retain the original fixed radial meniscus coordinates. This is a
        # velocity-space constraint, with a separately reported reaction.
        self.tangents = np.zeros_like(self.points)
        self.tangents[self.top, 2] = 1.
        self.edges = np.unique(np.sort(np.concatenate([
            self.tets[:, [i,j]] for i in range(4) for j in range(i+1,4)]),axis=1),axis=0)
        self.velocity = np.zeros_like(self.points)
        self.initial_volume = float(np.sum(self.signed_volumes(self.points)))

    def rebuild(self, top_z):
        points = np.tile(self.surface_initial, (self.layers+1, 1))
        points[:,2] = (self.s[:,None] * np.asarray(top_z)[None,:]).ravel()
        return points

    def signed_volumes(self, points):
        p = points[self.tets]
        return np.einsum("ij,ij->i", p[:,1]-p[:,0],
                         np.cross(p[:,2]-p[:,0],p[:,3]-p[:,0])) / 6.

    def masses(self, points):
        volumes = self.signed_volumes(points)
        if not np.all(volumes > 0.):
            raise FloatingPointError("Nonpositive tetra volume")
        raw = np.bincount(self.tets.ravel(),
                          weights=np.repeat(RHO0*volumes/4.,4),minlength=len(points))
        return np.maximum(raw,MASS_FLOOR_KG), volumes, raw


    def observables(self, points):
        volume = float(np.sum(self.signed_volumes(points)))
        angle = geom.fit_axisymmetric_spherical_cap_angle_deg(
            points, self.top, R_TUBE)[0]
        return volume/(np.pi*R_TUBE**2), float(angle), volume


def dynamic_angle(speed):
    # Same water lower-angle floor; the Case175 no-ceiling full-cosine law.
    cube = np.deg2rad(THETA_EQ_DEG)**3 + 9*MU_BULK*float(speed)/SIGMA*math.log(MACRO_LENGTH/SLIP_LENGTH)
    return float(np.cbrt(max(cube,np.deg2rad(THETA_DRIVE_MIN_DEG)**3)))



from scipy import sparse


if __package__:
    from .time_integral import frozen_cotangent_surface_tension_stiffness as cotangent_surface_tension_stiffness
else:
    from time_integral import frozen_cotangent_surface_tension_stiffness as cotangent_surface_tension_stiffness


"""ALE interior extension with prescribed physical boundary displacement.

This changes computational interior coordinates, never the solved physical
boundary trace. It retains connectivity during each physical step; the common
D1/D2 remesher owns all subsequent topology/history changes.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


def geometry(q, cells):
    x = q[cells]
    a, b, c = x[:, 1]-x[:, 0], x[:, 2]-x[:, 0], x[:, 3]-x[:, 0]
    signed = np.einsum('ei,ei->e', a, np.cross(b, c))/6
    gs = np.stack((np.cross(b,c), np.cross(c,a), np.cross(a,b)), axis=1)/(6*signed[:,None,None])
    return abs(signed), np.concatenate((-gs.sum(axis=1, keepdims=True), gs), axis=1)


def geometry_constraint_basis(q,cells,groups,radial_groups=None):
    """Free interior geometry basis respecting declared rotational/column orbits."""
    Q=sparse.coo_matrix(groups)
    Qr=Q if radial_groups is None else sparse.coo_matrix(radial_groups)
    used=np.zeros(len(q),dtype=bool);used[np.unique(cells)]=True
    r=np.hypot(q[:,0],q[:,1])
    er=np.divide(q[:,:2],r[:,None],out=np.zeros((len(q),2)),where=r[:,None]>0)
    rows=np.r_[3*Qr.row,3*Qr.row+1,3*Q.row+2]
    cols=np.r_[Qr.col,Qr.col,Q.col+Qr.shape[1]]
    data=np.r_[Qr.data*er[Qr.row,0]*used[Qr.row],Qr.data*er[Qr.row,1]*used[Qr.row],Q.data*used[Q.row]]
    S=sparse.coo_matrix((data,(rows,cols)),shape=(3*len(q),Qr.shape[1]+Q.shape[1])).tocsc()
    active=np.flatnonzero(np.asarray(abs(S).sum(axis=0)).ravel()>0)
    S=S[:,active]
    boundary=np.unique(_boundary(np.asarray(cells,np.int64).tobytes(),len(cells)))
    bd=(3*boundary[:,None]+np.arange(3)).ravel()
    fixed=np.flatnonzero(np.asarray(abs(S[bd]).sum(axis=0)).ravel()>0)
    return S[:,np.setdiff1d(np.arange(S.shape[1]),fixed)]


class HarmonicExtension:
    def __init__(self, q, cells, groups=None, radial_groups=None):
        self.q, self.cells = np.asarray(q), np.asarray(cells)
        all_faces = _boundary(np.asarray(cells, np.int64).tobytes(), len(cells))
        self.boundary = np.unique(all_faces)
        self.free = np.setdiff1d(np.unique(cells), self.boundary)
        V, g = geometry(q, cells)
        local = V[:,None,None]*np.einsum('eia,eja->eij', g, g)
        rows = np.broadcast_to(cells[:,:,None], local.shape).ravel()
        cols = np.broadcast_to(cells[:,None,:], local.shape).ravel()
        L = sparse.coo_matrix((local.ravel(), (rows,cols)),shape=(len(q),len(q))).tocsc()
        self.axisymmetric = groups is not None
        if not self.axisymmetric:
            self.coupling = L[self.free][:, self.boundary].tocsc()
            self.factor = splu(L[self.free][:, self.free].tocsc()) if len(self.free) else None
        else:
            # Geometry must obey the same rotational symmetry as the physical
            # boundary adapter. Unconstrained 3-D smoothing can split ring
            # coordinates and spuriously change the next constraint grouping.
            Q=sparse.coo_matrix(groups)
            Qr=Q if radial_groups is None else sparse.coo_matrix(radial_groups)
            used=np.zeros(len(q),dtype=bool);used[np.unique(cells)]=True
            r=np.hypot(q[:,0],q[:,1])
            er=np.divide(q[:,:2],r[:,None],out=np.zeros((len(q),2)),where=r[:,None]>0)
            rows=np.r_[3*Qr.row,3*Qr.row+1,3*Q.row+2]
            cols=np.r_[Qr.col,Qr.col,Q.col+Qr.shape[1]]
            data=np.r_[Qr.data*er[Qr.row,0]*used[Qr.row],Qr.data*er[Qr.row,1]*used[Qr.row],Q.data*used[Q.row]]
            S=sparse.coo_matrix((data,(rows,cols)),shape=(3*len(q),Qr.shape[1]+Q.shape[1])).tocsc()
            active=np.flatnonzero(np.asarray(abs(S).sum(axis=0)).ravel()>0)
            S=S[:,active]
            bd=(3*self.boundary[:,None]+np.arange(3)).ravel()
            Sb=S[bd]
            fixed=np.flatnonzero(np.asarray(abs(Sb).sum(axis=0)).ravel()>0)
            free=np.setdiff1d(np.arange(S.shape[1]),fixed)
            self.Sfixed,self.Sfree=S[:,fixed],S[:,free]
            self.Sb=Sb[:,fixed]
            self.trace_factor=splu((self.Sb.T@self.Sb).tocsc())
            K=sparse.kron(L,sparse.eye(3),format='csc')
            self.coupling=(self.Sfree.T@K@self.Sfixed).tocsc()
            self.factor=splu((self.Sfree.T@K@self.Sfree).tocsc()) if len(free) else None

    def displacement(self, boundary_displacement):
        if self.axisymmetric:
            values=np.asarray(boundary_displacement)[self.boundary].ravel()
            fixed=self.trace_factor.solve(np.asarray(self.Sb.T@values).ravel())
            d=np.asarray(self.Sfixed@fixed).ravel()
            if self.factor is not None:
                d+=np.asarray(self.Sfree@self.factor.solve(-self.coupling@fixed)).ravel()
            d=d.reshape(self.q.shape)
            d[self.boundary]=np.asarray(boundary_displacement)[self.boundary]
            return d
        d = np.zeros_like(self.q)
        d[self.boundary] = np.asarray(boundary_displacement)[self.boundary]
        if self.factor is not None:
            d[self.free] = self.factor.solve(-self.coupling@d[self.boundary])
        return d

    def endpoint(self, boundary_displacement):
        return self.q+self.displacement(boundary_displacement)


"""Tube-specific driver for the unchanged standalone pressure-MINI/Blend kernel.

This section is concatenated after the original water geometry and the copied
generic capillary/harmonic-extension helpers by build_case_caprise.py.
"""

import argparse
import copy
import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
from functools import wraps

from scipy import sparse
from scipy.sparse.linalg import lsqr

CASE_FILE = Path(__file__).resolve()
CASE_DIRECTORY = CASE_FILE.parent
COMPONENT_NAMES = ('pressure_mini', 'time_integral', 'force_cox',
                   'force_heron_vectorized', 'force_viscous', 'force_constraint',
                   'mesh_remeshing', 'time_step_control')
MAXIMUM_DT_S = 1e-3
CAPRISE_LADDER_SCALE = 1e-3
EXPLICIT_SAFETY = 0.9
EXPLICIT_MIN_DT_S = 1e-10
RELEASE = 'quiescent_liquid'
_COMPONENTS = {}
_CALLS = {}


class _DeferredBubble:
    """Exact V3 diagnostic deferral; this field never drives the primary."""
    def __init__(self, function, points, tets, pressure, options):
        self.function = function
        self.points = np.array(points, copy=True)
        self.tets = np.array(tets, copy=True)
        self.pressure = np.array(pressure, copy=True)
        self.options = copy.deepcopy(options)
        self.result = None

    def evaluate(self):
        if self.result is None:
            self.result = self.function(self.points, self.tets, self.pressure, **self.options)
            _CALLS['pressure_bubble_evaluated'] = _CALLS.get('pressure_bubble_evaluated', 0) + 1
            self.points = self.tets = self.pressure = self.options = None
        return self.result


def _install_deferred_primary_bubbles(ti, pressure):
    """Retain the exact public diagnostic on first access, as in V3."""
    native_result = ti.PressureProjectionResult
    native_bubble = pressure.tetra_mini_bubble_velocity

    class DeferredPressureProjectionResult(native_result):
        @property
        def mini_bubble_velocity_m_s(self):
            value = self._deferred_bubble_value
            return value.evaluate() if isinstance(value, _DeferredBubble) else value

        @mini_bubble_velocity_m_s.setter
        def mini_bubble_velocity_m_s(self, value):
            object.__setattr__(self, '_deferred_bubble_value', value)

    def defer(points, tets, pressure_pa, **options):
        _CALLS['pressure_bubble_deferred'] = _CALLS.get('pressure_bubble_deferred', 0) + 1
        return _DeferredBubble(native_bubble, points, tets, pressure_pa, options)

    ti.PressureProjectionResult = DeferredPressureProjectionResult
    ti.tetra_mini_bubble_velocity = defer


class _SynchronousExecutor:
    def submit(self, function, *args, **kwargs):
        from concurrent.futures import Future
        future = Future()
        try:
            future.set_result(function(*args, **kwargs))
        except BaseException as error:
            future.set_exception(error)
        return future

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _counted(name, function):
    @wraps(function)
    def call(*args, **kwargs):
        _CALLS[name] = _CALLS.get(name, 0) + 1
        return function(*args, **kwargs)
    return call


def load_components():
    """Load only ordinary sibling Python files; no private source lookup."""
    if _COMPONENTS:
        return _COMPONENTS
    for name in COMPONENT_NAMES:
        spec = importlib.util.spec_from_file_location(
            '_caprise_component_' + name, CASE_DIRECTORY / (name + '.py'))
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _COMPONENTS[name] = module
    p, ti, vf, cf = (_COMPONENTS[n] for n in
                    ('pressure_mini', 'time_integral', 'force_viscous', 'force_constraint'))
    # These are the same direct component bindings as case_thinfilmbridge.
    # The time kernel remains the public function with its own complete body.
    ti._tet_shape_gradients = _counted('pressure_shape_gradients', p._tet_shape_gradients)
    ti.tet_vertex_divergence_matrix = _counted('pressure_divergence', p.tet_vertex_divergence_matrix)
    ti.tetra_mini_pressure_stabilization_matrix = _counted('pressure_MINI', p.tetra_mini_pressure_stabilization_matrix)
    ti.tetra_pressure_stabilization_matrix = _counted('pressure_stabilization', p.tetra_pressure_stabilization_matrix)
    ti._exact_axisymmetric_pressure_transform = _counted('pressure_basis', p._exact_axisymmetric_pressure_transform)
    ti._exact_axisymmetric_velocity_transform = _counted('constraint_velocity_basis', cf.axisymmetric_velocity_transform)
    ti.tetra_viscous_stiffness_matrix = _counted('viscous_matrix', vf.tetra_viscous_stiffness_matrix)
    ti.implicit_tetra_stokes_acceleration_pressure = _counted(
        'Blend_time_integral', ti.implicit_tetra_stokes_acceleration_pressure)
    _COMPONENTS['force_cox'].solve_implicit_fcox = _counted('implicit_Cox', _COMPONENTS['force_cox'].solve_implicit_fcox)
    _COMPONENTS['force_heron_vectorized'].compute_fheron = _counted('vectorized_Heron', _COMPONENTS['force_heron_vectorized'].compute_fheron)
    _install_deferred_primary_bubbles(ti, p)
    return _COMPONENTS


@dataclass
class State:
    time: float
    q: np.ndarray
    u: np.ndarray
    bubble: np.ndarray
    tets: np.ndarray
    faces: np.ndarray


def _boundary(cells_bytes, count):
    """Complete topological boundary, independent of the free-surface patch."""
    cells = np.frombuffer(cells_bytes, dtype=np.int64).reshape(count, 4)
    faces = np.concatenate((cells[:, [0, 1, 2]], cells[:, [0, 1, 3]],
                            cells[:, [0, 2, 3]], cells[:, [1, 2, 3]]))
    canonical = np.sort(faces, axis=1)
    _, index, multiplicity = np.unique(canonical, axis=0, return_index=True, return_counts=True)
    return faces[index[multiplicity == 1]]


def maximum(a):
    return float(np.max(np.abs(a), initial=0.))


def _csr_arrays(name, matrix):
    matrix = sparse.csr_matrix(matrix)
    return {name + '_data': matrix.data.copy(), name + '_indices': matrix.indices.copy(),
            name + '_indptr': matrix.indptr.copy(), name + '_shape': np.asarray(matrix.shape)}


if __package__:
    from .benchmark_data import BenchmarkStudy, _json_default, publication_mesh, write_json
else:
    from benchmark_data import BenchmarkStudy, _json_default, publication_mesh, write_json


def _file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TubeCase:
    """Water meniscus, fixed cylindrical wall and at-rest open reservoir."""
    def __init__(self, components, sectors=N_THETA, axial_layers=N_Z_CYL, meniscus_rings=N_MEN_R,
                 mass_discretization='consistent'):
        self.components = components
        self.ti = components['time_integral']
        self.mesh = TubeMesh(sectors=sectors, axial_layers=axial_layers, meniscus_rings=meniscus_rings)
        self.mass_discretization = mass_discretization
        if mass_discretization not in ('lumped', 'consistent'):
            raise ValueError('Choose lumped or consistent P1 mass')
        m = self.mesh
        self.contact = m.contact[np.argsort(np.arctan2(m.points[m.contact, 1], m.points[m.contact, 0]))]
        self.top_lateral_dofs = (3 * m.top[:, None] + np.arange(2)).ravel()
        self.cartesian_constraint_mask = np.repeat(m.constraint_mask[:, None], 3, axis=1)
        self.cartesian_constraint_mask[m.top, :2] = True
        self.top_lateral_constraints = sparse.csr_matrix(
            (np.ones(len(self.top_lateral_dofs)),
             (np.arange(len(self.top_lateral_dofs)), self.top_lateral_dofs)),
            shape=(len(self.top_lateral_dofs), m.points.size))
        self.inlet_faces = m.surface_faces_local.copy()
        self.speed = math.sqrt(SIGMA/(RHO0*R_TUBE))
        self.initial = State(0., m.points.copy(), m.velocity.copy(),
                             np.zeros((len(m.tets), 3)), m.tets.copy(), m.faces.copy())
        a, b = .059715871789770, .470142064105115
        d, e = .797426985353087, .101286507323456
        self.tri_q = np.array([[1/3]*3, [a,b,b], [b,a,b], [b,b,a], [d,e,e], [e,d,e], [e,e,d]])
        self.tri_w = np.array([.225] + [.132394152788506]*3 + [.125939180544827]*3)

    def transforms(self, q, axisymmetric=True):
        fixed = self.ti.constrained_dof_mask(len(q), self.mesh.constraint_mask)
        if not axisymmetric:
            fixed[self.top_lateral_dofs] = True
            free = np.flatnonzero(~fixed)
            T = sparse.csr_matrix((np.ones(len(free)), (free, np.arange(len(free)))),
                                  shape=(q.size, len(free)))
            return T, None
        return self.ti._exact_axisymmetric_transforms(
            q, fixed, tangent_vertex_directions=self.mesh.tangents,
            tolerance_m=1e-13)[:2]

    def consistent_mass(self, cells, volumes, raw_mass):
        if __package__:
            from .velocity_remap_and_mass import scalar_mass_from_volumes
        else:
            from velocity_remap_and_mass import scalar_mass_from_volumes
        mass = scalar_mass_from_volumes(len(raw_mass), cells, RHO0*volumes)
        floor = np.maximum(MASS_FLOOR_KG-raw_mass, 0.)
        return ((mass+mass.T)*.5+sparse.diags(floor)).tocsr()

    @staticmethod
    def material_edges(faces):
        pairs = np.concatenate((faces[:, [0,1]], faces[:, [1,2]], faces[:, [2,0]]))
        return np.unique(np.sort(pairs, axis=1), axis=0)

    def contact_law(self):
        tangents = np.broadcast_to([0., 0., 1.], (len(self.contact), 3))
        return tangents, dict(
            surface_tension_n_m=SIGMA, theta_eq_rad=np.deg2rad(THETA_EQ_DEG),
            viscosity_pa_s=MU_BULK, macro_length_m=MACRO_LENGTH,
            slip_length_m=SLIP_LENGTH, min_angle_rad=np.deg2rad(THETA_DRIVE_MIN_DEG),
            max_angle_rad=float('inf'), force_law='full_cosine')

    def release_acceleration(self):
        """Assemble the same free-surface, gravity and at-rest contact loads."""
        state = self.initial
        masses, volumes, raw = self.mesh.masses(state.q)
        mass = (self.consistent_mass(state.tets, volumes, raw)
                if self.mass_discretization == 'consistent' else None)
        result = self.components['force_heron_vectorized'].compute_fheron(
            state.q, state.faces, SIGMA)
        forces = (result[0] if isinstance(result, tuple) else result).copy()
        forces[:, 2] -= masses*G
        tangents, law = self.contact_law()
        forces[self.contact] += self.components['force_cox'].compute_fcox(
            points_m=state.q[self.contact], velocities_m_s=state.u[self.contact],
            line_direction=tangents, slide_direction=tangents, **law)[0]
        return self.ti.release_acceleration_from_rest(
            points=state.q, tets=state.tets, velocities_m_s=state.u,
            external_forces_n=forces, masses_kg=masses, consistent_p1_mass_kg=mass,
            gravity_force_density_n_m3=GRAVITY_FORCE_DENSITY_N_M3,
            constrained_vertices=self.mesh.constraint_mask,
            tangent_vertex_directions=self.mesh.tangents, axisymmetry_tolerance_m=1e-13)

    def explicit_rates(self, state):
        q, cells = state.q, state.tets
        volumes = geometry(q, cells)[0]
        raw = np.bincount(cells.ravel(), weights=np.repeat(RHO0 * volumes / 4., 4), minlength=len(q))
        nodal = (self.consistent_mass(cells, volumes, raw) if self.mass_discretization == 'consistent'
                 else sparse.diags(np.maximum(raw, MASS_FLOOR_KG), format='csr'))
        basis, pressure = self.transforms(q)
        mass = sparse.kron(nodal, sparse.eye(3), format='csr')
        viscous = self.ti.tetra_viscous_stiffness_matrix(q, cells, MU_BULK, viscous_form='symmetric_gradient')
        capillary = cotangent_surface_tension_stiffness(q, state.faces, SIGMA)
        control = self.components['time_step_control']
        rate, omega = control.explicit_mesh_rates(mass, viscous, capillary, basis)
        return rate, omega, basis.shape[1], pressure.shape[1]

    def preparation(self, state, axisymmetric=True):
        q, cells = state.q, state.tets
        T, Q = self.transforms(q, axisymmetric)
        extension = HarmonicExtension(q, cells, groups=Q)
        height = float(q[self.contact, 2].mean())
        wall = np.isclose(np.hypot(q[:, 0], q[:, 1]), R_TUBE, atol=1e-13, rtol=0.)
        faces = self.inlet_faces
        tri = q[faces]
        area = np.linalg.norm(np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]), axis=1)/2
        rows = np.broadcast_to(faces[:,:,None], (len(faces),3,3)).ravel()
        cols = np.broadcast_to(faces[:,None,:], (len(faces),3,3)).ravel()
        V, g = geometry(q, cells)
        allx = q[cells]
        signed = np.einsum('ei,ei->e', allx[:,1]-allx[:,0], np.cross(allx[:,2]-allx[:,0], allx[:,3]-allx[:,0]))/6
        if np.any(signed <= 0):
            raise FloatingPointError('Nonpositive assembly tetrahedron')
        raw_mass = np.bincount(cells.ravel(), weights=np.repeat(RHO0*V/4., 4), minlength=len(q))
        masses = np.maximum(raw_mass, MASS_FLOOR_KG)

        def motion(u, dt):
            d = np.zeros_like(q)
            d[self.mesh.top, 2] = u[self.mesh.top, 2]
            d[wall, 2] = q[wall, 2]/height*float(u[self.contact, 2].mean())
            if not axisymmetric:
                d[self.mesh.top, 2] = u[self.mesh.top, 2]
            d[self.mesh.bottom] = 0.
            mesh_velocity = extension.displacement(d)
            new = q+dt*mesh_velocity
            if np.any(new[self.mesh.top, 2] <= 0):
                raise FloatingPointError('Meniscus crossed reservoir inlet')
            return new, mesh_velocity

        def transport(u, W):
            # Exact P1 Galerkin rho*((u-W).grad)u. Integral Ni*Nk is
            # V*(1+delta_ik)/20. No upwind/FVM donor or median dual is used.
            relative = (u-W)[cells]
            test_integral = relative.sum(axis=1)[:,None,:] + relative
            local = RHO0*V[:,None,None]/20.*np.einsum('eia,eja->eij', test_integral, g)
            cr = np.broadcast_to(cells[:,:,None], local.shape).ravel()
            cc = np.broadcast_to(cells[:,None,:], local.shape).ravel()
            scalar = sparse.coo_matrix((local.ravel(), (cr,cc)), shape=(len(q),len(q))).tocsr()
            C = sparse.kron(scalar, sparse.eye(3), format='csr')
            incoming = np.maximum((u[faces,2]-W[faces,2]) @ self.tri_q.T, 0.)
            inlet_local = RHO0*area[:,None,None]*np.einsum(
                'fq,q,qi,qj->fij', incoming, self.tri_w, self.tri_q, self.tri_q)
            inlet_scalar = sparse.coo_matrix((inlet_local.ravel(), (rows,cols)), shape=(len(q),len(q))).tocsr()
            inlet = sparse.kron(inlet_scalar, sparse.eye(3), format='csr')
            return C, inlet

        return T, Q, masses, raw_mass, V, g, motion, transport

    def observe(self, state):
        x = state.q[state.tets]
        volume = float(np.einsum('ei,ei->e', x[:,1]-x[:,0], np.cross(x[:,2]-x[:,0],x[:,3]-x[:,0])).sum()/6)
        angle, radius, center, residual = geom.fit_axisymmetric_spherical_cap_angle_deg(state.q, self.mesh.top, R_TUBE)
        return dict(time_s=state.time, bulk_height_m=volume/(np.pi*R_TUBE**2),
                    contact_height_m=float(state.q[self.contact,2].mean()),
                    fitted_angle_deg=float(angle), volume_m3=volume,
                    cap_fit_radius_m=float(radius), cap_fit_center_z_m=float(center),
                    cap_fit_residual_m=float(residual))

    def remesh(self, state, axisymmetric=True):
        remap = self.components['mesh_remeshing']
        _, Q = self.transforms(state.q, axisymmetric)
        S = geometry_constraint_basis(state.q, state.tets, Q) if axisymmetric else None

        def orbit_check(old, new_q, new_tets):
            group = Q.tocsr().indices
            for coordinate in (np.hypot(new_q[:,0],new_q[:,1]), new_q[:,2]):
                low = np.full(Q.shape[1],np.inf); high = np.full(Q.shape[1],-np.inf)
                np.minimum.at(low,group,coordinate); np.maximum.at(high,group,coordinate)
                tolerance = 256*np.finfo(float).eps*np.maximum(np.maximum(abs(low),abs(high)),1e-15)
                if np.any(high-low > tolerance):
                    raise FloatingPointError('Mesh candidate breaks axisymmetric geometry orbits')

        def history_check(old, new):
            basis = self.transforms(new.q, axisymmetric)[0]
            fitted = basis @ lsqr(basis,new.u.ravel(),atol=1e-13,btol=1e-13)[0]
            if maximum(fitted-new.u.ravel()) > 1e-10*max(maximum(new.u),1e-12):
                raise FloatingPointError('Transferred history violates wall/axisymmetric constraints')

        return remap.remesh(state, RHO0, self.speed,
            remesh_constraints=lambda candidate:self.transforms(candidate.q, axisymmetric)[0],
            remesh_geometry_basis=S, validate_remesh_geometry=orbit_check if axisymmetric else None,
            validate_remesh=history_check, state_factory=State)


def solve_step(case, state, h, pool, *, blend_mode='adaptive', blend_fixed_weight=None,
               geometry_blend=True, viscous_history=None, cox_time_weight='adaptive'):
    settings = dict(blend_mode=blend_mode, blend_fixed_weight=blend_fixed_weight,
                    geometry_blend=geometry_blend, viscous_history=viscous_history,
                    cox_time_weight=cox_time_weight)
    result = _solve_trial(case, state, h, pool, cox_active=True, **settings)
    if result[2]['cox_force_active']:
        return result
    # An exactly zero assembled force uses the Cartesian P1 pressure solve.
    return _solve_trial(case, state, h, pool, cox_active=False, **settings)


def _solve_trial(case, state, h, pool, *, cox_active, blend_mode, blend_fixed_weight,
                 geometry_blend, viscous_history, cox_time_weight=None):
    """Current raw-ALE fixed point; native same-matrix Cox and Blend solves.

    The old generic relative1e-12 action/force gate is deliberately absent.
    Iteration convergence uses the retained velocity/ALE field tolerance and
    the native absolute-floor Fma tolerance on actual transport-load mismatch.
    """
    started = time.monotonic()
    case._last_trial_snapshot = None
    q, cells = state.q, state.tets
    ti, cox, heron, constraints = (case.components[n] for n in
                                  ('time_integral','force_cox','force_heron_vectorized','force_constraint'))
    future_H = pool.submit(heron.compute_fheron, q, state.faces, SIGMA)
    future_K = pool.submit(cotangent_surface_tension_stiffness, q, state.faces, SIGMA)
    T, _, masses, raw_mass, volumes, _, motion, transport = case.preparation(state, cox_active)
    mass_matrix = case.consistent_mass(cells, volumes, raw_mass) if case.mass_discretization == 'consistent' else None
    H, Kg = future_H.result(), future_K.result()
    if isinstance(H, tuple):
        H = H[0]
    body = np.zeros_like(q); body[:,2] = -masses*G
    base_forces = H + body
    if mass_matrix is None:
        weighted_mass = np.repeat(masses,3)
        reduced_mass = np.asarray(T.power(2).T @ weighted_mass).ravel()
        old_reduced = np.asarray(T.T @ (weighted_mass*state.u.ravel())).ravel()/reduced_mass
    else:
        mass_full = sparse.kron(mass_matrix, sparse.eye(3), format='csr')
        _, old_reduced = ti.project_consistent_mass_history(mass_full, T, state.u.ravel())
    projected_old = np.asarray(T @ old_reduced).reshape(q.shape)
    guess = projected_old.copy()
    cache = {}
    tangents, cox_parameters = case.contact_law()
    # Freeze just the contact load for this trial, including all ALE iterations.
    # The momentum projection and the velocity used for motion are unchanged.
    if cox_active and cox_time_weight == 0.:
        old_force, _, old_speed = cox.compute_fcox(
            points_m=q[case.contact], velocities_m_s=state.u[case.contact],
            line_direction=tangents, slide_direction=tangents, **cox_parameters)
        base_forces[case.contact] += old_force
    for iteration in range(1,51):
        old_guess = guess.copy()
        _, used_W = motion(guess,h)
        used_C, used_inlet = transport(guess, used_W)
        native_arguments = dict(ti.CASE175_BLEND_DEFAULTS)
        native_arguments.update(
            points=q, tets=cells, velocities_m_s=state.u,
            external_forces_n=base_forces, masses_kg=masses,
            gravity_force_density_n_m3=GRAVITY_FORCE_DENSITY_N_M3,
            viscosity_pa_s=MU_BULK, dt_s=h,
            constrained_vertices=case.mesh.constraint_mask,
            tangent_vertex_directions=case.mesh.tangents,
            enforce_exact_axisymmetry=cox_active, axisymmetry_tolerance_m=1e-13,
            pressure_stabilization_method='mini' if cox_active else 'p1',
            additional_stiffness_n_s_m=h*Kg,
            physical_velocity_operator_n_s_m=used_C+used_inlet,
            blend_mode=blend_mode, blend_fixed_weight=blend_fixed_weight,
            blend_density_kg_m3=RHO0, blend_viscous_history=viscous_history,
            linear_system_cache=cache)
        if mass_matrix is not None:
            native_arguments['consistent_p1_mass_kg'] = mass_matrix
            if not cox_active:
                native_arguments['constrained_vertices'] = case.cartesian_constraint_mask
        elif not cox_active:
            native_arguments.update(linear_velocity_constraints=case.top_lateral_constraints,
                                    linear_velocity_constraint_rhs_m_s=np.zeros(len(case.top_lateral_dofs)))
        if geometry_blend:
            native_arguments.update(blend_characteristic_length_m=R_TUBE,
                                    blend_surface_tension_n_m=SIGMA)
        # The public convenience wrapper additionally copies a stable
        # snapshot. This loop uses the actual live cache, so call its exact
        # native kernel with the identical declared defaults and arguments.
        native = ti.implicit_tetra_stokes_acceleration_pressure(**native_arguments)
        blend_decision = cache['blend_policy_decision']
        beta = float(blend_decision['blend_beta_gamma'])
        old = cache['implicit_acceleration_snapshot']['implicit_projected_old_velocity_m_s']
        relaxation = {}
        if cox_time_weight == 'adaptive':
            cox_weight = 'adaptive' if cox_active else 0.
        else:
            cox_weight = float(blend_decision['blend_weight'] if cox_time_weight is None else cox_time_weight)
        if cox_active and cox_time_weight == 0.:
            saved_old = cache['implicit_acceleration_snapshot']['implicit_old_velocity_m_s']
            check_force = cox.compute_fcox(
                points_m=q[case.contact], velocities_m_s=saved_old[case.contact],
                line_direction=tangents, slide_direction=tangents, **cox_parameters)[0]
            coupled = dict(solver_used_cox_force_n=old_force, solver_used_total_forces_n=base_forces,
                           root_speed_m_s=float(old_speed.mean()),
                           postsolve_speed_residual_m_s=abs(float(saved_old[case.contact, 2].mean()-old_speed.mean())),
                           postsolve_cox_force_difference_n=check_force-old_force)
        elif cox_active:
            coupled = cox.solve_implicit_fcox(
                points_m=q[case.contact], contact_indices=case.contact, tangents=tangents,
                base_forces_n=base_forces, projected_old_velocity_m_s=old,
                blend_weight=cox_weight, contact_inertia=cache.get('contact_inertia'), dt_s=h,
                solve_forces=cache['solve_updated_external_forces'],
                velocity_from_result=lambda value:value[0],
                solve_velocity_increment=cache['solve_velocity_increment'],
                mass_supply_contact_reaction_enabled=False, **cox_parameters)
            native = coupled['solve_result']
            cox_weight = coupled['cox_time_weight']
            relaxation = coupled['cox_relaxation']
        else:
            cox_stage = state.u if cox_time_weight == 0. else (1. - cox_weight) * old + cox_weight * native[0]
            zero_force = np.zeros_like(tangents)
            coupled = dict(solver_used_cox_force_n=zero_force, solver_used_total_forces_n=base_forces,
                           root_speed_m_s=float(cox_stage[case.contact, 2].mean()),
                           postsolve_speed_residual_m_s=0.,
                           postsolve_cox_force_difference_n=zero_force)
        # Release the trial-only callbacks that reference the factorization and cache.
        for key in ('solve_updated_external_forces','solve_velocity_increment','solve_velocity_increments'):
            cache.pop(key,None)
        u = native[0]
        archived_cox_force = np.zeros_like(q)
        archived_cox_force[case.contact] = coupled['solver_used_cox_force_n']
        cache['implicit_acceleration_snapshot'].update(
            {k:np.asarray(v) for k,v in relaxation.items()})
        case._last_trial_snapshot = dict(cache['implicit_acceleration_snapshot'],
            assembly_time_s=np.asarray(state.time),requested_end_time_s=np.asarray(state.time+h),
            caprise_cox_time_weight=np.asarray(cox_weight),
            caprise_cox_stage_speed_m_s=np.asarray(coupled['root_speed_m_s']),
            pressure_pa=native[1].pressure_pa,
            faces=state.faces.copy(),
            top_ids=case.mesh.top,contact_ids=case.contact,
            caprise_transport_coefficient_velocity_m_s=old_guess.copy(),
            caprise_transport_coefficient_mesh_velocity_m_s=used_W.copy(),
            force_Heron_uN=H*1e6,force_gravity_uN=body*1e6,
            force_Cox_uN=archived_cox_force*1e6,
            force_Cauchy_uN=native[2].cauchy_force_n*1e6,
            force_pressure_uN=native[1].pressure_force_n*1e6,
            **_csr_arrays('caprise_raw_ALE_operator',used_C),
            **_csr_arrays('caprise_inlet_operator',used_inlet))
        actual_endpoint, actual_W = motion(u,h)
        actual_C, actual_inlet = transport(u,actual_W)
        physical_force_difference = -np.asarray((actual_C+actual_inlet-used_C-used_inlet) @ u.ravel()).reshape(q.shape)
        transport_force_mismatch = maximum(T.T @ physical_force_difference.ravel())
        snapshot = cache['implicit_acceleration_snapshot']
        acceleration = snapshot['implicit_nodal_acceleration_in_constraint_space_m_s2']
        physical_forces = (coupled['solver_used_total_forces_n']
                           + native[2].cauchy_force_n + native[1].pressure_force_n
                           - np.asarray((used_C+used_inlet) @ u.ravel()).reshape(q.shape))
        numerical_forces = -beta*h*np.asarray(Kg @ u.ravel()).reshape(q.shape)
        physical_force_scale = max(maximum(T.T @ physical_forces.ravel()),
                                   maximum(T.T @ numerical_forces.ravel()),1e-30)
        nonlinear_tolerance = max(5e-12,5e-9*physical_force_scale)
        field_error = max(maximum(u-old_guess), maximum(actual_W-used_W))
        field_tolerance = max(1e-12,1e-8*max(maximum(u),1e-12))
        if field_error <= field_tolerance and transport_force_mismatch <= nonlinear_tolerance:
            break
        guess = u.copy()
    else:
        raise FloatingPointError('Current raw-ALE iteration exhausted: '
                                 f'field={field_error:g}, transport load={transport_force_mismatch:g}N')
    if not cox_active:
        required_force = cox.compute_fcox(
            points_m=q[case.contact], velocities_m_s=cox_stage[case.contact],
            line_direction=tangents, slide_direction=tangents, **cox_parameters)[0]
        if np.any(required_force != 0.):
            raise FloatingPointError('Zero Cox force is inconsistent with the Cartesian trial')
    x = actual_endpoint[cells]
    signed = np.einsum('ei,ei->e',x[:,1]-x[:,0],np.cross(x[:,2]-x[:,0],x[:,3]-x[:,0]))/6
    if not np.all(np.isfinite(actual_endpoint)) or np.any(signed <= 0):
        raise FloatingPointError('Transport produced nonpositive tetrahedron')
    material = case.material_edges(state.faces)
    dt_module = case.components['time_step_control']
    strain = dt_module.trial_edge_strain(q, material, u, h)
    strain_limit = dt_module.DeformationTimestepController.strain_limit
    if strain > strain_limit:
        raise FloatingPointError(f'Material edge strain {strain:g} exceeds {strain_limit:g}')
    motion_residual = maximum(actual_endpoint[case.mesh.top]-q[case.mesh.top]-h*u[case.mesh.top])
    if motion_residual > 1e-14:
        raise FloatingPointError('Meniscus displacement differs from solved velocity')
    snapshot = dict(cache['implicit_acceleration_snapshot'])
    acceleration = snapshot['implicit_nodal_acceleration_in_constraint_space_m_s2']
    stage_velocity = snapshot['blend_force_evaluation_velocity_m_s']
    Fcox = np.zeros_like(q); Fcox[case.contact] = coupled['solver_used_cox_force_n']
    Fcauchy, Fpressure = native[2].cauchy_force_n, native[1].pressure_force_n
    Fnum = -beta*h*np.asarray(Kg @ u.ravel()).reshape(q.shape)
    Fale = -np.asarray(used_C @ u.ravel()).reshape(q.shape)
    Finlet = -np.asarray(used_inlet @ u.ravel()).reshape(q.shape)
    total = H+body+Fcox+Fcauchy+Fpressure+Fnum+Fale+Finlet
    reaction = constraints.recover_fconstrain(
        masses, acceleration, total, T, old_velocity_m_s=state.u,
        projected_old_velocity_m_s=snapshot['implicit_projected_old_velocity_m_s'],dt_s=h,
        nodal_mass_matrix_kg=mass_matrix)
    generalized_residual = reaction.generalized_balance_residual_n
    physical_total = H+body+Fcox+Fcauchy+Fpressure+Fale+Finlet
    balance_tolerance = max(5e-12,5e-9*max(
        maximum(T.T @ physical_total.ravel()),maximum(T.T @ Fnum.ravel()),1e-30))
    if maximum(generalized_residual) > balance_tolerance:
        raise FloatingPointError(f'Native Fma momentum residual {maximum(generalized_residual):g}N exceeds {balance_tolerance:g}N')
    angular = lambda value: np.divide(q[:,0]*value[:,1]-q[:,1]*value[:,0],np.hypot(q[:,0],q[:,1]),out=np.zeros(len(q)),where=np.hypot(q[:,0],q[:,1])>0)
    angular_u = maximum(angular(u))
    if cox_active and angular_u > 1e-10:
        raise FloatingPointError('Accepted velocity has nonzero angular component')
    full_forces = {'Heron':H,'gravity':body,'Cox':Fcox,'Cauchy':Fcauchy,
                   'pressure':Fpressure,'Fnum':Fnum,'raw_ALE':Fale,'reservoir_inlet':Finlet,
                   'constraint_reaction':reaction.constraint_force_n,
                   'constraint_admissible_residual':reaction.admissible_residual_n,
                   'constraint_history_projection':reaction.history_projection_force_n}
    snapshot.update(
        time_s=np.asarray(state.time+h),assembly_time_s=np.asarray(state.time),
        caprise_cox_time_weight=np.asarray(cox_weight),
        caprise_cox_stage_speed_m_s=np.asarray(coupled['root_speed_m_s']),
        caprise_cox_force_active=np.asarray(np.any(Fcox != 0.)),
        caprise_pressure_mini=np.asarray(cox_active),caprise_exact_axisymmetry=np.asarray(cox_active),
        q=actual_endpoint.copy(),u=u.copy(),tets=cells.copy(),faces=state.faces.copy(),
        bubble=np.zeros((len(cells),3)),pressure_pa=native[1].pressure_pa.copy(),
        top_ids=case.mesh.top.copy(),contact_ids=case.contact.copy(),
        raw_physical_nodal_mass_kg=raw_mass,caprise_mesh_velocity_m_s=actual_W,
        caprise_transport_coefficient_velocity_m_s=old_guess,
        caprise_transport_coefficient_mesh_velocity_m_s=used_W,
        caprise_constraint_reaction_uN=reaction.constraint_force_n*1e6,
        caprise_constraint_admissible_residual_uN=reaction.admissible_residual_n*1e6,
        caprise_generalized_force_balance_residual_uN=generalized_residual*1e6,
        caprise_postsolve_recomputed_Cox_difference_uN=coupled['postsolve_cox_force_difference_n']*1e6,
        **_csr_arrays('caprise_raw_ALE_operator',used_C),
        **_csr_arrays('caprise_inlet_operator',used_inlet),
        **{'force_'+name+'_uN':array*1e6 for name,array in full_forces.items()})
    diagnostics = dict(
        beta=beta,physical_h_s=h,material_edge_strain_increment=strain,
        cox_force_active=bool(np.any(Fcox != 0.)),Cox_force_linf_uN=maximum(Fcox)*1e6,
        pressure_mini=cox_active,exact_axisymmetry=cox_active,
        current_transport_iterations=iteration,current_transport_field_error_m_s=field_error,
        current_transport_field_tolerance_m_s=field_tolerance,
        current_transport_load_mismatch_n=transport_force_mismatch,
        current_transport_native_Fma_tolerance_n=nonlinear_tolerance,
        fma_generalized_balance_residual_uN=maximum(generalized_residual)*1e6,
        fma_tolerance_uN=balance_tolerance*1e6,
        surface_force_to_motion_residual_m=motion_residual,
        contact_speed_from_solver_m_s=float(u[case.contact,2].mean()),
        Cox_root_stage_speed_m_s=coupled['root_speed_m_s'],Cox_time_weight=cox_weight,
        Cox_postsolve_stage_speed_residual_m_s=coupled['postsolve_speed_residual_m_s'],
        Cox_postsolve_force_difference_uN=maximum(coupled['postsolve_cox_force_difference_n'])*1e6,
        axisymmetric_preprojection_total_force_theta_uN=maximum(angular(total))*1e6,
        axisymmetric_velocity_theta_m_s=angular_u,
        nodal_mass_floor_active_count=int(np.count_nonzero(raw_mass<MASS_FLOOR_KG)),
        ignored_legacy_auxiliary_bubble_linf_m_s=maximum(state.bubble),
        physical_bubble_history_advanced=False,step_elapsed_wall_s=time.monotonic()-started,
        **cache['blend_policy_decision'], **relaxation)
    if blend_mode == 'adaptive':
        numerical_power, viscous_power = dt_module.capillary_and_viscous_power(u, Fnum, q, cells, MU_BULK)
        diagnostics.update(capillary_correction_power_w=numerical_power, physical_viscous_power_w=viscous_power)
        snapshot.update(capillary_correction_power_w=np.asarray(numerical_power),
                        physical_viscous_power_w=np.asarray(viscous_power))
    new = State(state.time+h,actual_endpoint.copy(),u.copy(),np.zeros((len(cells),3)),cells.copy(),state.faces.copy())
    return new, snapshot, diagnostics


def active_model(case, cpus, geometry_blend=True, cox_time_weight='adaptive', fixed_timestep_s=None):
    disclosure = dict(
        geometry='R=0.65mm cylindrical water column, moving triangulated top meniscus, open fixed bottom',
        axisymmetry_rule='Exact ring-meridional projection when assembled Cox is nonzero; Cartesian velocity and pressure at zero Cox',
        velocity_space='Fixed lateral top and no-slip wetted wall constraints in both branches',
        mass=('Consistent P1 rho*V*(1+delta_ij)/20 per tetrahedron, reassembled on the old geometry. '
              'Use T.T M T and the M-orthogonal history projection. A diagonal increment retains '
              'the native nodal row-sum floor of 1e-18 kg.' if case.mass_discretization == 'consistent' else
              'Lumped P1 rho*V/4, retained numerical floor1e-18kg, active count stored'),
        pressure='Pressure-only MINI for nonzero Cox traction, stabilized P1 at zero Cox. '
                 'Both stabilize p-rho*g*z and retain full p in momentum and regularization.',
        integration='Exact CAP time_integral Blend acceleration kernel',
        capillary='Exact vectorized FHeron=-gamma*HNdA, separate unchanged frozen-cotangent Fnum=-beta*h*Kgamma*u1',
        contact_force='Existing Caprise full-cosine gamma*cos(theta_dynamic)*dl*ez; not an additional unbalanced-Young load',
        Cox='theta_dynamic=cbrt(max(theta_eq^3+9*mu*U/gamma*ln(L/slip),2degree^3)); no upper angle/speed or mass-supply cap',
        cox_time_weight=cox_time_weight,
        cox_time_weight_source=('Blend stiffness weight' if cox_time_weight is None else
                                'Cox relaxation from constrained ring mass and implicit predictor, quartic dt/tau' if cox_time_weight == 'adaptive'
                                else 'fixed Cox-only override'),
        cox_time_integration=('Explicit Cox evaluated on the old ring at the accepted nodal velocity u_n, fixed during ALE iteration.'
                              if cox_time_weight == 0. else
                              'Evaluate Cox at (1-w)*projected_old_speed + w*new_speed on the old contact ring. A positive stage mobility uses the same-matrix scalar balance with 80 bisections for an interior root.'),
        transport='Raw exact P1 Galerkin rho*((u-W).grad)u, unweighted implicit physical operator, current-field fixed point',
        reservoir='At-rest incoming weak donor using retained positive7point sign-split quadrature; natural outgoing trace',
        body='Volume gravity rho*g, no duplicate hydrostatic surface load',
        mesh_motion='Retained harmonic interior ALE with exact top solved displacement, fixed inlet, axial wall redistribution',
        remesh='CAP mesh_remeshing full-boundary trace/K/P/L L2 history transfer, constrained rotational geometry orbits; checks every .001s; auxiliary returned bubbles stored but not physical primary history',
        timestep='time_step_control.py deformation controller initialized from the constrained release acceleration, ladder scale .001, 1 ms maximum, 15% strain limit and 5% growth threshold',
        initial_state=dict(height_m=H_INIT,velocity_m_s=maximum(case.initial.u),velocity_source=RELEASE,
                           initial_angle_deg=THETA_INIT_DEG,sectors=case.mesh.sectors,
                           axial_layers=case.mesh.layers,meniscus_rings=case.mesh.meniscus_rings),
        empirical_terms='Cox contact-line law with prescribed angle and length scales. Zero initial velocity at all nodes.',
        numerical_terms='Fnum, pressure relative regularization1e-12 with absolute1e-30, massfloor, constraint-history projection, same-time D1/D2 remap corrections, geometry/strain/timestep gates',
        unused_primary_bubble_diagnostic='Exact public pressure helper retained and evaluated once only if its field is accessed; not used in primary momentum/transport',
        sphere_or_Reynolds_film_closure=False,physical_inertia_weight=1.,
        cpus=cpus,BLAS_threads=1,old_case_folders_read=False,scientific_schedules_used=False,
        historical_reference='Completed pressure-MINI Caprise used a different beta-scaled bubble Schur. This native CAP kernel is not claimed bitwise equivalent to that trajectory.')
    if fixed_timestep_s is not None:
        disclosure.update(timestep='Prescribed timestep with output/end clipping and native trial checks',
                          fixed_timestep_s=fixed_timestep_s)
    if geometry_blend:
        disclosure.update(
            integration='Shared time_integral Blend with tube-radius geometry weights, the discrete viscosity floor and three clean steps before decreases',
            capillary='Exact vectorized FHeron=-gamma*HNdA; Fnum=-theta_gamma*dt*Kgamma*u1 with the shared discrete capillary floor',
            blend_characteristic_length_m=R_TUBE)
    return disclosure


def run_case(*,out_dir=None,final_time_s=1.,cpus=4,sectors=N_THETA,axial_layers=N_Z_CYL,
             blend_mode='adaptive',blend_fixed_weight=None,log_every=25,geometry_blend=True,
             cox_time_weight='adaptive',meniscus_rings=N_MEN_R,mass_discretization='consistent',fixed_timestep_s=None):
    if not 1<=int(cpus)<=4:
        raise ValueError('CPU budget must be between1and4')
    if not math.isfinite(final_time_s) or not 0<final_time_s<=1.:
        raise ValueError('Caprise benchmark horizon must be in(0,1]s')
    if cox_time_weight not in (None, 'adaptive', 0., 1.):
        raise ValueError('Choose the adaptive Cox weight, 0 (old velocity), or 1 (new velocity)')
    if fixed_timestep_s is not None and (not math.isfinite(fixed_timestep_s) or not 0<fixed_timestep_s<=MAXIMUM_DT_S):
        raise ValueError('A prescribed timestep must be positive and within the Caprise maximum')
    if log_every < 1:
        raise ValueError('The progress cadence must be positive')
    out = Path(out_dir).expanduser().resolve() if out_dir else Path.home()/'.cache/capillary_solver/caprise/runs'/datetime.now().strftime('%Y%m%d_%H%M%S')
    if out == CASE_DIRECTORY or CASE_DIRECTORY in out.parents:
        raise ValueError('Keep capillary_solver source-only: choose output outside its directory')
    out.mkdir(parents=True,exist_ok=False)
    for name in ('mesh_states','rejected_force_trials','source_freeze'):
        (out/name).mkdir()
    components = load_components()
    case = TubeCase(components,sectors=sectors,axial_layers=axial_layers,meniscus_rings=meniscus_rings,
                    mass_discretization=mass_discretization)
    state = case.initial
    control = components['time_step_control']
    progress_guard = control.BenchmarkProgress(final_time_s)
    limit_explicit = blend_mode == 'explicit' and fixed_timestep_s is None
    if np.any(state.u):
        raise ValueError('The Caprise release requires a stationary liquid')
    if fixed_timestep_s is None:
        controller = control.DeformationTimestepController.from_release(
            state.q, case.material_edges(state.faces), state.u, case.release_acceleration(),
            maximum_dt_s=MAXIMUM_DT_S, ladder_scale=CAPRISE_LADDER_SCALE,
            minimum_dt_s=EXPLICIT_MIN_DT_S if limit_explicit else None)
        startup = controller.release
    else:
        controller = control.DeformationTimestepController(
            fixed_timestep_s, MAXIMUM_DT_S, fixed_timestep_s=fixed_timestep_s)
        startup = dict(method='fixed_override', fixed_timestep_s=fixed_timestep_s)
    def step_limits():
        if not limit_explicit:
            return {}
        rate, omega, _, _ = case.explicit_rates(state)
        return dict(explicit_viscous_rate_s_inv=rate, explicit_capillary_frequency_s_inv=omega,
                    explicit_ceiling_s=EXPLICIT_SAFETY * control.explicit_kick_drift_ceiling(rate, omega))
    limits = step_limits()
    next_snapshot=.01
    controller.propose(state.time, next_snapshot, final_time_s,
                       capillary_ceiling_s=limits.get('explicit_ceiling_s', math.inf))
    viscous_history = (components['time_integral'].ViscousBlendHistory()
                       if geometry_blend and blend_mode == 'adaptive' else None)
    source_files = [CASE_FILE, CASE_DIRECTORY/'benchmark_data.py']
    source_files.extend(Path(components[n].__file__) for n in COMPONENT_NAMES)
    if mass_discretization == 'consistent':
        source_files.append(CASE_DIRECTORY/'velocity_remap_and_mass.py')
    manifest=[]
    for path in source_files:
        target=out/'source_freeze'/path.name
        shutil.copyfile(path,target)
        manifest.append(dict(source=str(path),archive=str(target),sha256=_file_digest(path)))
    write_json(out/'source_manifest.json',manifest)
    power_ceiling = 1.0 if blend_mode == 'adaptive' else None
    disclosure = active_model(case,int(cpus),geometry_blend,cox_time_weight, fixed_timestep_s)
    disclosure['capillary_power_ceiling_factor'] = power_ceiling
    disclosure.update(timestep_startup=startup, initial_dt_s=controller.dt_s,
                      automatic_stop_policy=progress_guard.policy())
    if limit_explicit:
        disclosure.update(timestep='Deformation controller with the current constrained viscous and capillary kick-drift ceiling, rounded down on the 1-2-5 ladder. Strain and transport checks still apply.',
                          explicit_safety_factor=EXPLICIT_SAFETY, minimum_dt_s=EXPLICIT_MIN_DT_S,
                          release_limit=limits, initial_dt_s=controller.dt_s)
    write_json(out/'active_model_disclosure.json', disclosure)
    meta=dict(case='Caprise',solver_name='case_caprise',status='running',requested_horizon_s=final_time_s,
              automatic_stop_policy=progress_guard.policy(), automatic_stop=None,
              cpu_budget_total=int(cpus),BLAS_threads=1,old_results_reused=False,
              blend_mode=blend_mode,cox_time_weight=cox_time_weight,mass_discretization=mass_discretization,
              initial_vertices=len(state.q),initial_tetrahedra=len(state.tets),
              velocity_source=RELEASE, initial_speed_m_s=maximum(state.u),
              explicit_safety_factor=EXPLICIT_SAFETY if limit_explicit else None,
              minimum_ladder_step_s=min(controller.levels_s),
              source_files=[str(p) for p in source_files],
              pressure_mini_and_axisymmetry='assembled_Cox_force_nonzero',
              timestep_controller='time_step_control.DeformationTimestepController',
              capillary_power_ceiling_factor=power_ceiling,
              initial_dt_s=controller.dt_s,timestep_startup=startup,
              maximum_dt_s=controller.maximum_dt_s,fixed_timestep_s=fixed_timestep_s,
              exact_native_Blend_kernel=True,scientific_schedules_used=False)
    step=rejected=attempt=remesh_trials=remesh_commits=0
    next_remesh=.001
    started=time.monotonic();stop=[];last_snapshot=None;last_diag={}
    previous_handlers={}
    def handle(signum,frame):stop.append(signum)
    for signum in (signal.SIGINT,signal.SIGTERM):
        previous_handlers[signum]=signal.signal(signum,handle)
    def progress():
        meta.update(completed_time_s=state.time,accepted_steps=step,rejected_intervals=rejected,
                    attempted_intervals=attempt,elapsed_wall_s=time.monotonic()-started,
                    remesh_trials=remesh_trials,remesh_commits=remesh_commits,
                    proposed_h_s=controller.dt_s,clean_steps=controller.clean_steps,direct_component_calls=dict(_CALLS),
                    last_diagnostics=last_diag)
        write_json(out/'live_progress.json',meta)
    def archive_state(name,snapshot=None):
        arrays=dict(time_s=np.asarray(state.time),q=state.q,u=state.u,bubble=state.bubble,tets=state.tets,faces=state.faces)
        if snapshot is not None:
            arrays.update(snapshot)
            # Post-remesh state is separate from the actual pre-remesh primary.
            arrays.update(accepted_state_q=state.q,accepted_state_u=state.u,accepted_state_bubble=state.bubble,accepted_state_tets=state.tets)
        np.savez_compressed(out/'mesh_states'/name,**arrays)
    archive_state('step_00000000.npz')
    write_json(out/'meta.json',meta)
    executor = ThreadPoolExecutor(max_workers=int(cpus)-1) if int(cpus)>1 else _SynchronousExecutor()
    with executor as pool, \
            (out/'scalars.jsonl').open('w') as scalars, \
            (out/'attempts.jsonl').open('w') as attempts, \
            (out/'remaps.jsonl').open('w') as maps:
        scalars.write(json.dumps(dict(step=0,**case.observe(state)),default=_json_default)+'\n');scalars.flush()
        try:
            while state.time < final_time_s-8*np.spacing(final_time_s):
                if stop:
                    meta['status']='interrupted_after_complete_step';break
                if next_snapshot-state.time <= 64*np.spacing(max(abs(state.time),abs(next_snapshot),np.finfo(float).tiny)):
                    next_snapshot=(round(next_snapshot/.01)+1)*.01;continue
                if limits is None:
                    limits = step_limits()
                h=controller.propose(state.time,next_snapshot,final_time_s,
                                     capillary_ceiling_s=limits.get('explicit_ceiling_s', math.inf))
                if h<=0 or state.time+h==state.time:
                    raise RuntimeError('Physical timestep cannot advance the floating clock')
                attempt+=1
                record=dict(attempt=attempt,start_time_s=state.time,physical_h_s=h,**limits)
                try:
                    candidate,snapshot,diag=solve_step(case,state,h,pool,blend_mode=blend_mode,
                        blend_fixed_weight=blend_fixed_weight,geometry_blend=geometry_blend,
                        viscous_history=viscous_history,cox_time_weight=cox_time_weight)
                    powers = None
                    if power_ceiling is not None:
                        case._last_trial_snapshot = snapshot
                        powers = (diag['blend_beta_gamma'], diag['capillary_correction_power_w'],
                                  diag['physical_viscous_power_w'])
                    controller.accept(diag['material_edge_strain_increment'], capillary_power=powers)
                except (FloatingPointError,RuntimeError,ValueError) as exc:
                    rejected+=1;retry=controller.reject()
                    if viscous_history is not None:
                        viscous_history.reject()
                    if getattr(case,'_last_trial_snapshot',None) is not None:
                        np.savez_compressed(out/'rejected_force_trials'/f'attempt_{attempt:08d}.npz',
                            rejection_reason=np.asarray(str(exc)),**case._last_trial_snapshot)
                    record.update(accepted=False,reason=str(exc),retry_available=retry,next_physical_h_s=controller.dt_s)
                    attempts.write(json.dumps(record,default=_json_default)+'\n');attempts.flush();progress()
                    if rejected<=10 or rejected%100==0:
                        print(f'[reject] Caprise t={state.time:.12g} h={h:g}: {exc}',flush=True)
                    if not retry:
                        if fixed_timestep_s is not None:
                            raise RuntimeError(f'Prescribed timestep rejected at {state.time:g} s: {exc}') from exc
                        raise RuntimeError(f'Minimum strain-ladder timestep exhausted at{state.time:g}s:{exc}') from exc
                    continue
                state=candidate;step+=1;last_snapshot=snapshot;last_diag=diag
                limits = None
                if viscous_history is not None:
                    viscous_history.accept(diag)
                record.update(accepted=True,end_time_s=state.time,next_physical_h_s=controller.dt_s,**diag)
                attempts.write(json.dumps(record,default=_json_default)+'\n');attempts.flush()
                scalars.write(json.dumps(dict(step=step,**case.observe(state),**diag),default=_json_default)+'\n');scalars.flush()
                if state.time >= next_remesh-8*np.spacing(next_remesh):
                    state,events=case.remesh(state,diag['exact_axisymmetry'])
                    remesh_trials+=len(events)
                    remesh_commits+=sum(event['accepted'] for event in events)
                    for event in events:
                        maps.write(json.dumps(event,default=_json_default)+'\n')
                    maps.flush();next_remesh=state.time+.001
                decision = None
                if state.time < final_time_s-8*np.spacing(final_time_s):
                    decision = progress_guard.after_accept(step, state.time, time.monotonic()-started)
                if decision:
                    meta.update(status='automatic_stop', automatic_stop=decision)
                if decision or (limit_explicit and step % 250 == 0):
                    # Keep one rolling checkpoint even during very short startup steps.
                    with (out/'checkpoint.pending').open('wb') as checkpoint:
                        np.savez(checkpoint, time_s=state.time, step=step, q=state.q, u=state.u,
                                 tets=state.tets, faces=state.faces, bubble=state.bubble,
                                 attempted=attempt, rejected=rejected, next_dt_s=controller.dt_s,
                                 clean_steps=controller.clean_steps, next_remesh_s=next_remesh,
                                 next_snapshot_s=next_snapshot, remesh_commits=remesh_commits,
                                 remesh_trials=remesh_trials)
                    (out/'checkpoint.pending').replace(out/'checkpoint.npz')
                if decision or step<=10 or state.time>=next_snapshot-8*np.spacing(next_snapshot) or state.time>=final_time_s-8*np.spacing(final_time_s):
                    archive_state(f'step_{step:08d}.npz',snapshot)
                if (os.environ.get('CAPILLARY_SUITE_OUTPUT') and
                        step in (10, 250, 2500, 25000, 250000)):
                    from plot_droplet_runs import write_progress_panels
                    write_progress_panels(out)
                if state.time>=next_snapshot-8*np.spacing(next_snapshot):
                    next_snapshot=(round(next_snapshot/.01)+1)*.01
                progress()
                if decision:
                    print(f"[partial] Caprise {decision['reason']}", flush=True)
                    break
                if step<=4 or step%log_every==0:
                    print(f'[progress] Caprise t={state.time:.12g}/{final_time_s:g}s steps={step} rejects={rejected} h={h:g} beta={diag["beta"]:.6g} elapsed={time.monotonic()-started:.1f}s',flush=True)
            if not stop and meta['status']=='running':
                meta['status']='complete'
        except Exception as exc:
            meta.update(status='failed',error=str(exc),traceback=traceback.format_exc())
            raise
        finally:
            progress();meta['final_observables']=case.observe(state)
            write_json(out/'meta.json',meta)
            write_json(out/'component_calls.json',dict(_CALLS))
            arrays = {} if last_snapshot is None else dict(last_snapshot)
            arrays.update(time_s=state.time,q=state.q,u=state.u,bubble=state.bubble,tets=state.tets,faces=state.faces)
            np.savez_compressed(out/'final.npz',**arrays)
            for signum,handler in previous_handlers.items():
                signal.signal(signum,handler)
    return meta


STUDY_MESH_LEVELS = {'coarse': (18, 7, 5), 'fine': (N_THETA, N_Z_CYL, N_MEN_R)}
STUDY_RUNS = (
    ('fine', 'fine', 'adaptive'),
    ('fine_implicit', 'fine', 'implicit'),
    ('fine_explicit', 'fine', 'explicit'),
    ('coarse', 'coarse', 'adaptive'),
)


def _read_json(path):
    return json.loads(path.read_text())


def _study_release_mesh(level, mass_discretization='consistent'):
    sectors, layers, rings = STUDY_MESH_LEVELS[level]
    case = TubeCase(load_components(), sectors=sectors, axial_layers=layers,
                    meniscus_rings=rings, mass_discretization=mass_discretization)
    state = case.initial
    q, cells = state.q, state.tets
    masses, volumes, raw_mass = case.mesh.masses(q)
    control = case.components['time_step_control']
    viscous_rate, capillary_rate, n_u, n_p = case.explicit_rates(state)
    combined_limit = control.explicit_kick_drift_ceiling(viscous_rate, capillary_rate)
    return dict(sectors=sectors, axial_layers=layers, meniscus_rings=rings, nodes=len(q), tetrahedra=len(cells),
                velocity_dofs=n_u, pressure_dofs=n_p, minimum_raw_nodal_mass_kg=float(raw_mass.min()),
                minimum_used_nodal_mass_kg=float(masses.min()), volume_m3=case.mesh.initial_volume,
                viscous_rate_s_inv=viscous_rate, capillary_rate_s_inv=capillary_rate,
                explicit_viscous_limit_s=2/viscous_rate, explicit_capillary_limit_s=2/capillary_rate,
                explicit_combined_release_estimate_s=combined_limit)


def _prepare_study(out, horizon, cpus, mass_discretization='consistent', *, execution_source=None,
                   cox_time_weight='adaptive'):
    if __package__:
        from .benchmark_data import BenchmarkData
    else:
        from benchmark_data import BenchmarkData

    out.mkdir(parents=True, exist_ok=False)
    source = out/'execution_source'
    if execution_source is None:
        source.mkdir()
        for path in CASE_DIRECTORY.glob('*.py'):
            shutil.copyfile(path, source/path.name)
        shutil.copytree(CASE_DIRECTORY/'data', source/'data')
    else:
        shutil.copytree(execution_source, source)
    data = BenchmarkData.load('Caprise')
    mesh = TubeMesh()
    initial = data.config['initial']
    if (initial['velocity_source'] != RELEASE or initial['axial_speed_m_s'] != 0.
            or not np.array_equal(data.arrays['velocity_m_s'], mesh.velocity)
            or not np.array_equal(data.arrays['points_m'], mesh.points)
            or not np.array_equal(data.arrays['tetrahedra'], mesh.tets)
            or not np.array_equal(data.arrays['free_surface_triangles'], mesh.faces)):
        raise ValueError('Caprise release state disagrees with the packaged inputs')
    data.freeze(out)
    meshes = {level: _study_release_mesh(level, mass_discretization) for level in STUDY_MESH_LEVELS}
    study = dict(status='running', horizon_s=horizon, cpus=cpus, solver_threads_per_run=1,
                 automatic_stop_policy=load_components()['time_step_control'].BenchmarkProgress.policy(),
                 mass_discretization=mass_discretization, meshes=meshes, cox_time_weight=cox_time_weight,
                 frozen_release_surface=True,
                 timestep_startup='edge_deformation', maximum_timestep_s=MAXIMUM_DT_S,
                 time_policy='Shared deformation controller with retries, a 1x adaptive power ceiling and a mesh-dependent explicit kick-drift ceiling',
                 capillary_power_ceiling_factor=1.0,
                 velocity_source=RELEASE, initial_speed_m_s=0.,
                 explicit_safety_factor=EXPLICIT_SAFETY, explicit_minimum_timestep_s=EXPLICIT_MIN_DT_S)
    write_json(out/'mesh_study.json',study)
    for name, grid in meshes.items():
        print(f'Caprise {name}: {grid["nodes"]:,} vertices, {grid["tetrahedra"]:,} cells, '
              f'explicit release estimate {grid["explicit_combined_release_estimate_s"]*1e9:.3g} ns',flush=True)
    return study


def _study_run_name(study, name):
    return study.get('explicit_comparison_run',name) if name=='fine_explicit' else name


def _run_study_case(out, study, name, level, mode):
    name = _study_run_name(study,name)
    folder = out/name
    if not folder.exists():
        if __package__:
            from .benchmark_data import frozen_case_driver
        else:
            from benchmark_data import frozen_case_driver

        grid = study['meshes'][level]
        driver = frozen_case_driver(out/'execution_source', 'Caprise')
        command = [sys.executable, '-B', str(driver), '--cpus', '1',
                   '--out-dir', str(folder), '--sectors', str(grid['sectors']), '--axial-layers', str(grid['axial_layers']),
                   '--meniscus-rings', str(grid['meniscus_rings']),
                   '--mass-discretization', study['mass_discretization'],
                   '--blend-mode', mode, '--cox-time-weight', str(study['cox_time_weight']), '--log-every', '100',
                   '--final-time-s', repr(study['horizon_s'])]
        fixed = study.get('explicit_comparison_timestep_s') if mode == 'explicit' else None
        if fixed is not None:
            command.extend(('--fixed-timestep-s', repr(fixed)))
        print(f'Starting Caprise {name}',flush=True)
        with (out/f'{name}.log').open('x') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
    meta = _read_json(folder/'meta.json')
    if meta['status'] == 'complete':
        print(f'Completed Caprise {name}',flush=True)
    elif meta['status'] == 'automatic_stop':
        print(f"Partial Caprise {name} at {meta['completed_time_s']:.12g} s, {meta['automatic_stop']['reason']}",flush=True)
    elif (mode == 'explicit' and meta['status'] == 'failed' and any(
          reason in meta.get('error','') for reason in ('Minimum strain-ladder timestep exhausted',
                                                       'Prescribed timestep rejected'))):
        print(f'Stopped Caprise {name} at {meta["completed_time_s"]:.12g} s: {meta["error"]}',flush=True)
    else:
        raise RuntimeError(f'Caprise {name} stopped unexpectedly. See {out/f"{name}.log"}')
    return meta


def _read_study_trace(out, name, level, mode, study):
    path = out/_study_run_name(study,name)
    meta = _read_json(path/'meta.json')
    grid = study['meshes'][level]
    if (meta['mass_discretization'] != study['mass_discretization'] or meta['cox_time_weight'] != study['cox_time_weight']
            or meta['cpu_budget_total'] != 1 or meta['blend_mode'] != mode
            or meta['initial_vertices'] != grid['nodes'] or meta['initial_tetrahedra'] != grid['tetrahedra']
            or meta['fixed_timestep_s'] != (study.get('explicit_comparison_timestep_s') if mode=='explicit' else None)
            or meta['requested_horizon_s'] != study['horizon_s']):
        raise ValueError(f'Caprise {name} used incompatible settings')
    if study.get('velocity_source') == RELEASE:
        if meta.get('velocity_source') != RELEASE or meta.get('initial_speed_m_s') != 0.:
            raise ValueError(f'Caprise {name} has a different release condition')
        with np.load(path/'mesh_states'/'step_00000000.npz') as released:
            if np.any(released['u']):
                raise ValueError(f'Caprise {name} has a nonzero release velocity')
    if meta['status'] == 'complete':
        if not math.isclose(meta['completed_time_s'], study['horizon_s'], abs_tol=0., rel_tol=2e-15):
            raise ValueError(f'Caprise {name} ended before the requested horizon')
    elif meta['status'] != 'automatic_stop' and (mode != 'explicit' or meta['status'] != 'failed'):
        raise ValueError(f'Caprise {name} did not complete')
    for record in _read_json(path/'source_manifest.json'):
        original = out/'execution_source'/Path(record['source']).name
        if _file_digest(original) != record['sha256'] or _file_digest(Path(record['archive'])) != record['sha256']:
            raise ValueError(f'Caprise {name} used a different solver source')
    rows = [json.loads(line) for line in (path/'scalars.jsonl').read_text().splitlines()]
    if len(rows) != meta['accepted_steps']+1 or rows[-1]['time_s'] != meta['completed_time_s']:
        raise ValueError(f'Caprise {name} is missing accepted scalar output')
    if meta['status'] == 'automatic_stop':
        guard = load_components()['time_step_control'].BenchmarkProgress
        if meta['automatic_stop_policy'] != guard.policy() or meta['automatic_stop_policy'] != study['automatic_stop_policy']:
            raise ValueError(f'Caprise {name} has a different stopping rule')
        guard.verify_stop(meta['automatic_stop'], study['horizon_s'], (r['time_s'] for r in rows[1:]))
    for row in rows[1:]:
        if mode in ('explicit','implicit'):
            expected = 0. if mode == 'explicit' else 1.
            if row['blend_theta_mu'] != expected or row['blend_beta_gamma'] != expected:
                raise ValueError(f'Caprise {name} used unexpected fixed weights')
        expected_cox = study['cox_time_weight']
        if expected_cox == 'adaptive':
            if not row['cox_force_active']:
                expected_cox = 0.
            elif row['cox_implicit_fallback']:
                expected_cox = 1.
            else:
                z = row['physical_h_s'] * row['cox_relaxation_rate_s_inv']
                expected_cox = 1./(1.+(1./z)**4) if z>1 else z**4/(1.+z**4)
        if row['Cox_time_weight'] != expected_cox:
            raise ValueError(f'Caprise {name} used a different Cox time weight from the study')
    return meta, np.array([(r['time_s'],r['bulk_height_m']*1e3,r['fitted_angle_deg']) for r in rows])


def _plot_study_results(out, study):
    if __package__:
        from .benchmark_data import BenchmarkData
        from .plot_droplet_runs import NEATPLOT_STYLE, plt
    else:
        from benchmark_data import BenchmarkData
        from plot_droplet_runs import NEATPLOT_STYLE, plt

    data = BenchmarkData.load('Caprise', out/'input_freeze')
    ref_height = np.array([(t,y) for _,_,t,y in data.reference])
    with (data.root/'Caprise/reference_contact_angle.csv').open(newline='') as stream:
        ref_angle = np.array([(float(r['time_s']),float(r['contact_angle_deg'])) for r in csv.DictReader(stream)])
    results = {name: _read_study_trace(out,name,level,mode,study) for name,level,mode in STUDY_RUNS}
    positive_traces = {name: trace[trace[:,0] > 0] for name, (_, trace) in results.items()}
    first_time_ms = min(trace[0,0] for trace in positive_traces.values() if len(trace))*1e3
    x_limits = (first_time_ms/1.35, study['horizon_s']*1e3)
    styles = {'coarse': ('#ba543d', ':'), 'fine': ('#147d80', '-'),
              'fine_explicit': ('#ba543d', ':'), 'fine_implicit': ('#8060b7', '-.')}
    explicit = results['fine_explicit'][0]
    explicit_label = 'Explicit'
    if explicit['status'] != 'complete':
        explicit_label += f' (stopped at {explicit["completed_time_s"]*1e6:.3g} µs)'
    groups = {'mesh': [('coarse',f'Coarse ({study["meshes"]["coarse"]["nodes"]:,} vertices)'),
                       ('fine',f'Fine ({study["meshes"]["fine"]["nodes"]:,} vertices)')],
              'fine_mode': [('fine','Adaptive'),('fine_explicit',explicit_label),('fine_implicit','Implicit')]}
    observables = (('height', ref_height, 'Volume-equivalent rise (mm)'),
                   ('contact_angle', ref_angle, 'Apparent contact angle (°)'))
    plots = {}
    with plt.style.context(NEATPLOT_STYLE):
        for group, curves in groups.items():
            for idx, (observable, reference, ylabel) in enumerate(observables, start=1):
                plot_name = f'{group}_{observable}'
                figure = out/f'Caprise_{plot_name}_comparison_neatplot.png'
                fig, ax = plt.subplots()
                for name, label in curves:
                    color, line = styles[name]
                    if name != 'fine_explicit' and results[name][0]['status'] != 'complete':
                        label += ' (partial)'
                    trace = positive_traces[name]
                    single_point = len(trace) == 1
                    ax.plot(trace[:,0]*1e3,trace[:,idx],color=color,linestyle=line,lw=1.,label=label,
                            marker='o' if single_point else None,markersize=3.5,zorder=4 if single_point else 2)
                visible = reference[(reference[:,0] > 0) & (reference[:,0] <= study['horizon_s'])]
                ax.plot(visible[:,0]*1e3,visible[:,1],'.',color='0.2',markersize=3,label='Experiment')
                ax.set(xlabel='Time since release (ms)',ylabel=ylabel,xscale='log',xlim=x_limits)
                ax.legend(loc='lower center',bbox_to_anchor=(0.5,1.015),ncol=2)
                fig.savefig(figure)
                plt.close(fig)
                plots[plot_name] = figure.name
                print(figure,flush=True)

    metrics = {}
    for name, (meta, trace) in results.items():
        matches = {}
        for i, (metric, reference) in enumerate((('height_rmse_mm',ref_height),('angle_rmse_deg',ref_angle)),1):
            overlap = reference[reference[:,0] <= trace[-1,0]]
            matches[metric] = (float(np.sqrt(np.mean((np.interp(overlap[:,0],trace[:,0],trace[:,i])-overlap[:,1])**2)))
                               if len(overlap) else None)
        metrics[name] = dict(status=meta['status'], completed_time_s=meta['completed_time_s'],
                             accepted_steps=meta['accepted_steps'],rejected_intervals=meta['rejected_intervals'],
                             remesh_commits=meta['remesh_commits'], final_observables=meta['final_observables'],
                             automatic_stop=meta.get('automatic_stop'), error=meta.get('error'), **matches)
    full = all(row['status']=='complete' for row in metrics.values())
    study.update(status='complete' if full else 'finished_with_partial_runs',
                 results=metrics,figures=plots,plot_time_axis=dict(scale='log',limits_ms=x_limits))
    write_json(out/'mesh_study.json',study)
    return tuple(out/figure for figure in plots.values())


def prepare_publication_study(out, source, *, cox_time_weight='adaptive', cox_comparisons=()):
    study = _prepare_study(out, 1., 1, execution_source=source, cox_time_weight=cox_time_weight)
    weights = {name: weight for name, level, weight in cox_comparisons}
    study['cox_by_run'] = {**dict.fromkeys((job[0] for job in STUDY_RUNS), cox_time_weight), **weights}
    write_json(out/'mesh_study.json',study)
    jobs = STUDY_RUNS + tuple((name, level, 'adaptive') for name, level, weight in cox_comparisons)

    def run(name, level, mode):
        settings = dict(study, cox_time_weight=study['cox_by_run'][name])
        result = _run_study_case(out, settings, name, level, mode)
        if result.get('timestep_startup',{}).get('method') != 'edge_deformation':
            raise ValueError(f'Caprise {name} did not use automatic startup')
        if name in weights or result['status']=='automatic_stop':
            _read_study_trace(out, name, level, mode, settings)
        if result['status'] == 'failed':
            return dict(result, status='explicit_stability_stop')
        return result

    def plot():
        return _plot_study_results(out, study)

    return BenchmarkStudy('Caprise', out, jobs, run, plot)


def _add_cox_options(parser, default='adaptive'):
    cox = parser.add_mutually_exclusive_group()
    cox.add_argument('--cox-time-weight',type=lambda x: x if x=='adaptive' else float(x),choices=(0.,1.,'adaptive'),
                     default=default,help='Choose old velocity (0), new velocity (1), or the mass-based adaptive Cox stage.')
    cox.add_argument('--explicit-cox',dest='cox_time_weight',action='store_const',const=0.,
                     help='Evaluate only the Cox force at u_n (same as --cox-time-weight 0).')


def _mesh_study_main(argv=None):
    parser = argparse.ArgumentParser(description='Run the Caprise consistent-mass mesh and blending comparisons')
    parser.add_argument('--mesh-study',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--out-dir',type=Path,required=True)
    parser.add_argument('--cpus',type=int,choices=(1,2,3,4),default=3)
    parser.add_argument('--mass-discretization',choices=('lumped','consistent'),default='consistent')
    parser.add_argument('--final-time-s',type=float,default=1.)
    _add_cox_options(parser, default='adaptive')
    args = parser.parse_args(argv)
    if not 0<args.final_time_s<=1.:
        parser.error('Choose a horizon in (0,1] s')
    out = args.out_dir.expanduser().resolve()
    plan = out/'mesh_study.json'
    study = (_read_json(plan) if plan.is_file()
             else _prepare_study(out,args.final_time_s,args.cpus,args.mass_discretization,
                                 cox_time_weight=args.cox_time_weight))
    if study['cox_time_weight'] != args.cox_time_weight:
        parser.error('Match the Cox time weight already frozen in the study')
    if study['mass_discretization'] != args.mass_discretization:
        parser.error('Match the mass discretization already frozen in the study')
    if study['horizon_s'] != args.final_time_s:
        parser.error('Match the horizon already frozen in the study')
    study.update(cpus=args.cpus)
    with ThreadPoolExecutor(max_workers=args.cpus) as pool:
        completed = [pool.submit(_run_study_case, out, study, *run) for run in STUDY_RUNS]
        for task in completed:
            task.result()
    _plot_study_results(out,study)
    return 0 if study['status']=='complete' else 2


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if '--mesh-study' in argv:
        return _mesh_study_main(argv)
    parser=argparse.ArgumentParser(description='Standalone water Caprise using Thinfilmbridge Blend',
                                   epilog='Use --mesh-study --out-dir PATH for the four-case comparison.')
    parser.add_argument('--out-dir',default=None)
    parser.add_argument('--final-time-s',type=float,default=1.)
    parser.add_argument('--cpus',type=int,default=4)
    parser.add_argument('--sectors',type=int,default=N_THETA)
    parser.add_argument('--axial-layers',type=int,default=N_Z_CYL)
    parser.add_argument('--meniscus-rings',type=int,default=N_MEN_R)
    parser.add_argument('--mass-discretization',choices=('lumped','consistent'),default='consistent')
    parser.add_argument('--fixed-timestep-s',type=float)
    parser.add_argument('--blend-mode',choices=('adaptive','explicit','implicit','fixed'),default='adaptive')
    parser.add_argument('--blend-fixed-weight',type=float,default=None)
    _add_cox_options(parser)
    parser.add_argument('--geometry-blend',action=argparse.BooleanOptionalAction,default=True,
                        help='Use separate adaptive weights based on the tube radius (default)')
    parser.add_argument('--log-every',type=int,default=25)
    args=parser.parse_args(argv)
    result=run_case(**vars(args))
    print(json.dumps(result,indent=2,default=_json_default))
    return {'complete': 0, 'automatic_stop': 2}.get(result['status'], 1)


if __name__=='__main__':
    raise SystemExit(main())
