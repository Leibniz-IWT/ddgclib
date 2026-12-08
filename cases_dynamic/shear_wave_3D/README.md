# 3D shear wave on a moving, periodic mesh: three viscous fluxes

RESULTS_PLACEHOLDER

## Problem

$$
\frac{\partial \mathbf{u}}{\partial t} = \nu \nabla^2 \mathbf{u},\qquad
\mathbf{u}(\mathbf{x},t) = U\,\sin(\pi y)\,\sin(\pi z)\,e^{-\lambda t}\,\mathbf{e}_x,\qquad
\lambda = 2\nu\pi^2 ,
$$

in the box $0 \le x < 1$ (periodic), $0 \le y, z \le 1$, with no-slip walls at
rest at $y, z = 0, 1$. The field is divergence-free, $\mathbf{u}\cdot\nabla\mathbf{u} = 0$
and the pressure is uniform, so this is an exact solution of the Navier-Stokes
equations and the viscous force is the only force. $\nu = 0.01$, $\rho = 1$,
$U = 0.5$, $t_\mathrm{end} = 1/\lambda$ (one e-fold). It is the 3D extension of
`cases_dynamic/shear_verification/shear_wave_2D.py` and the mode of
`cases_dynamic/viscous_decay_3D` (which runs on a mesh at rest with Dirichlet
data on the whole hull).

Each free vertex $i$ is a fluid parcel of fixed mass $m_i = \rho\,\mathrm{Vol}_i$
(barycentric dual cell at set-up) with nodal velocity $\mathbf{u}_i$:

$$
\frac{d\mathbf{x}_i}{dt} = \mathbf{u}_i,\qquad
m_i\frac{d\mathbf{u}_i}{dt} = \mu \sum_j w_{ij}\,(\mathbf{u}_j - \mathbf{u}_i).
$$

The mesh moves with the fluid. Every free vertex is advected in $x$ (the
centre plane travels about 1.6 box lengths by $t_\mathrm{end}$, the walls stay),
and the periodic Delaunay triangulation is rebuilt every step
(`connectivity='periodic'`, `ddgclib/geometry/periodic.py`). The arms differ only
in the edge weight $w_{ij}$:

| arm | registry value | $w_{ij}$ | time step |
| --- | --- | --- | --- |
| Voronoi two-point (preset `shear_wave_3D`) | `viscous_flux='two_point_voronoi'` | $\lvert S^V_{ij}\rvert/\lvert\mathbf{d}_{ij}\rvert$, signed Voronoi face | `viscous_dt_factor=0.5`, cap $0.02\,h^2/\nu$ |
| cotangent / P1 | `viscous_flux='simplex_gradient'` | $-\sum_{T\ni i,j}\lvert T\rvert\,\nabla\phi_i\cdot\nabla\phi_j$ | `viscous_dt_factor=0.5`, cap $0.02\,h^2/\nu$ |
| barycentric two-point | `viscous_flux='two_point'`, `edge_area_source='p_ij_simplex'` | $\hat{\mathbf{d}}_{ij}\cdot\mathbf{A}_{ij}/\lvert\mathbf{d}_{ij}\rvert$, exact barycentric face | fixed, $0.02\,h^2/\nu$ (no bound exists) |

$\mathbf{d}_{ij} = \mathbf{x}_j - \mathbf{x}_i$ (minimum image across the seam),
$\phi_i$ the hat function of vertex $i$, $\mathbf{A}_{ij}$ the area vector of
the barycentric dual face. `viscous_dt_factor=c` takes every step as
$\min(0.02\,h^2/\nu,\ c\,\min_i m_i/K_{ii})$ on the current mesh.

Initial meshes: `regular`, a tensor grid of $n$ cells per unit length
($h = 1/n$), and `jittered`, the same grid with every free vertex moved by a
uniform random offset of up to $0.25\,h$ per coordinate (seed 42). The regular
grid starts with flat tetrahedra (cospherical cubes); the motion removes them
after the first step.

## Measures

Errors use nodal values and exact integrals:

$$
E(t) = \Bigl(\tfrac{1}{\lvert\Omega\rvert}\int_\Omega (u_h - u_x)^2\,dV\Bigr)^{1/2}\Big/U,\qquad
E_\mathrm{nodal}(t) = \Bigl(\tfrac{1}{\lvert\Omega\rvert}\int_\Omega \bigl(\textstyle\sum_k e_k\phi_k\bigr)^2 dV\Bigr)^{1/2},
$$

$u_h = \sum_k u_{x,k}\phi_k$ the piecewise-linear interpolant of the nodal $x$
velocity on the current tetrahedra and $e_k = u_{x,k}/U - u_x(\mathbf{x}_k,t)/U$.
Both integrals use the degree-5 tetrahedron rule of
`ddgclib.analytical.interpolant_l2_error(dim=3)` with the seam tetrahedra
unwrapped. $E$ contains the interpolation error of the field; its floor
`E_interp` (the same norm for exact nodal values) is recorded. $E_\mathrm{nodal}$
is the error of the scheme alone. Scores are the largest value over 20 samples
at $t > 0$, taken on the rebuilt mesh.

On every rebuilt mesh (the one the next force sees), over the tetrahedra with
at least one free vertex: the number of flat tetrahedra
($\lvert T\rvert \le 10^{-10}\,l_\mathrm{min}^3$, left out of the Voronoi weights),
of thin ones ($\le 10^{-3}\,l_\mathrm{min}^3$, left out of the cotangent force),
the smallest quality $6\sqrt2\,\lvert T\rvert/l_\mathrm{rms}^3$ (1 for a regular
tetrahedron), and the negative Voronoi and cotangent weights at the free
vertices (below $-10^{-10}\sum_j\lvert w_{ij}\rvert$). At $t/t_\mathrm{end} = 0,
0.25, 0.5, 0.75, 0.95$ the critical explicit step of the arm on that mesh,
$\Delta t_\mathrm{crit} = 2/\lambda_\mathrm{max}(\mathbf{M}^{-1/2}\mathbf{K}\mathbf{M}^{-1/2})$, with $\mathbf{K}$
read from the solver force by unit probes and $\mathbf{M} = \mathrm{diag}(m_i)$.
Wall time is split into the force evaluations, the retopology (Delaunay
rebuild, duals, face cache) and the rest (step bound, update); the statistics
above are timed separately and excluded.

## Run

```bash
# repository root, conda env ddg
python cases_dynamic/shear_wave_3D/shear_wave_3D.py --levels 4 6 8 12 --workers 6 --history 6
python cases_dynamic/shear_wave_3D/shear_wave_3D.py --plot-only           # figure from runs.csv
python -m ddgclib.scripts.view_polyscope --snapshots \
    cases_dynamic/shear_wave_3D/results/shear_wave_3D/moving_regular_n6_voronoi/snapshots/
```

Options: `--meshes regular jittered`, `--fluxes voronoi cotangent two_point`,
`--motions moving rest` (rest: $U = 10^{-9}$, the vertices stay put),
`--t-end`, `--tag`. Outputs in `results/shear_wave_3D<tag>/`: `runs.csv` (one row
per run), `series.csv` (error samples), `mesh_stats.csv` (every rebuilt mesh),
`stability.csv`, `command.json` and one `methods.json` per run. Figure:
`fig/shear_wave_3D<tag>_moving.{png,pdf}`. There is no animation; replay the
snapshots with polyscope.
