# Decay of a 3D shear mode: solution error of three viscous fluxes

**Result (measured 2026-12-07).** The two-point viscous flux on Voronoi faces
converges at second order in the nodal error, like the cotangent form (orders
1.94 and 2.2 between $h = 1/16$ and $1/20$). The mesh is a 3D Delaunay mesh whose
interior vertices are jittered by up to 25 % of $h$. The default two-point flux on
barycentric faces does not converge: its nodal error stalls near $4\times10^{-3}$
(order 0.46). From $n = 8$ on, the Voronoi form allows an explicit step 5 to 10
times larger than the cotangent form, whose stiffness has negative weights at
sliver tetrahedra (Figure 1).

![Error and stable step against h](fig/viscous_decay_3D.png)

**Figure 1.** Left and middle: error at $t_\mathrm{end} = 1/\lambda$ against the mesh
spacing $h$, for the semi-discrete solution of each arm (lines, filled markers,
exact in time) and for the solver runs (hollow markers, symplectic Euler). Left:
the nodal error $E_\mathrm{nodal}$. Middle: the field error $E$, with its floor
for exact nodal values (black dotted). Right: the critical explicit step. Notice
the orange line: the barycentric two-point flux flattens out, the other two
follow $h^2$.

| arm | $E_\mathrm{nodal}$, $n = 20$ | order, $n = 16 \to 20$ | $E$, $n = 20$ (floor $8.6\times10^{-4}$) | $\Delta t_\mathrm{crit}\nu/h^2$, $n = 4 \to 20$ | negative weights, $n = 20$ | µs per vertex |
| --- | --- | --- | --- | --- | --- | --- |
| two-point, barycentric | $3.9\times10^{-3}$ | 0.46 | $3.4\times10^{-3}$ | 0.31 to 0.23 | 0 of 97146 | 78 |
| cotangent / P1 | $3.2\times10^{-4}$ | 2.20 | $8.7\times10^{-4}$ | 0.092 to 0.0094 | 32828 of 97146 | 122 |
| two-point, Voronoi | $5.0\times10^{-4}$ | 1.94 | $5.4\times10^{-4}$ | 0.20 to 0.094 | 0 of 97146 | 170 |

Columns 2 to 4 are semi-discrete (no time error). Negative weights are counted
over the stiffness entries between free vertices ($K_{ij} > 0$, both directions).
Every arm has $\lambda_\mathrm{min} > 0$ (0.26 to 0.33), so each is stable below its
$\Delta t_\mathrm{crit}$.

- **Solver runs** (symplectic Euler, $n = 4$ to 16) agree with the semi-discrete
  values up to the time error. At $n = 16$: Voronoi $6.8\times10^{-4}$ against
  $7.7\times10^{-4}$ (step $0.02\,h^2/\nu$), cotangent $5.25\times10^{-4}$ against
  $5.27\times10^{-4}$ (step $0.009\,h^2/\nu$, set by its stability), barycentric
  two-point $4.29\times10^{-3}$ against $4.37\times10^{-3}$. No transverse velocity
  appears (`cross_max` = 0).
- **Cost of a run.** One force evaluation of the Voronoi form costs 1.4 times the
  cotangent form and 2.2 times the barycentric two-point form. A step at
  $n = 16$ is dominated by the retopology (2.59 s Voronoi, 2.49 s cotangent,
  2.23 s barycentric). The Voronoi run to $t_\mathrm{end}$ needed 649 steps, the
  cotangent run 1425 (28 against 59 min).
- **Step bound of `viscous_dt_factor`.** With $c = 1$ the bound is 0.53 to 0.63 of
  $\Delta t_\mathrm{crit}$ for the Voronoi form (safe). For the cotangent form it is
  0.78 to 1.11: at $n \ge 12$ the bound with $c = 1$ exceeds the critical step, as
  the negative weights void its Gershgorin argument. The shipped presets use
  $c = 0.5$.
- **Interpretation (inferred).** The cotangent stiffness of a sliver tetrahedron
  grows like the cotangent of its dihedral angles. The Voronoi weight of an edge
  stays bounded by the circumradius, which is finite for a Delaunay sliver. The
  field error $E$ of the Voronoi form lies below the floor of exact nodal values,
  so its nodal error partly cancels the interpolation error. That is measured, the
  reason is not established.
- **Limits.** One mesh family (25 % jitter of a tensor grid, one seed), mesh at
  rest, Dirichlet data on the hull, the lowest mode only, one viscosity. Not run:
  a moving mesh, periodic boundaries, a forced steady flow.

## Problem

$$
\frac{\partial \mathbf{u}}{\partial t} = \nu \nabla^2 \mathbf{u},\qquad
\mathbf{u}(\mathbf{x},t) = U\,\sin(\pi y)\,\sin(\pi z)\,e^{-\lambda t}\,\mathbf{e}_x,\qquad
\lambda = 2\nu\pi^2 ,
$$

in the unit box, with the exact velocity imposed on every hull vertex at every
step (Dirichlet) and constant pressure. The field is divergence-free, so the
diffusion form $\mu\nabla^2\mathbf{u}$ is the whole Navier-Stokes viscous force.
$\nu = 0.01$, $\rho = 1$, $t_\mathrm{end} = 1/\lambda$ (one e-fold).

Each free vertex $i$ (a fluid parcel of fixed mass $m_i = \rho\,\mathrm{Vol}_i$,
$\mathrm{Vol}_i$ its barycentric dual cell) obeys
$m_i\,\mathrm{d}\mathbf{u}_i/\mathrm{d}t = \mu \sum_j w_{ij}(\mathbf{u}_j - \mathbf{u}_i)$
with the edge weights $w_{ij}$ of the arm:

| arm | registry value | $w_{ij}$ |
| --- | --- | --- |
| two-point, barycentric faces | `viscous_flux='two_point'` (solver default) | $\hat{\mathbf{d}}_{ij}\cdot\mathbf{A}_{ij}/\lvert\mathbf{d}_{ij}\rvert$, exact barycentric faces |
| cotangent / P1 | `viscous_flux='simplex_gradient'` | $-\sum_{T\ni i,j}\lvert T\rvert\,\nabla\phi_i\cdot\nabla\phi_j$ |
| two-point, Voronoi faces | `viscous_flux='two_point_voronoi'` (preset) | $\lvert S^V_{ij}\rvert/\lvert\mathbf{d}_{ij}\rvert$, signed Voronoi face |

$\mathbf{d}_{ij} = \mathbf{x}_j - \mathbf{x}_i$, $\mathbf{A}_{ij}$ the area vector of
the barycentric dual face, $\phi_i$ the hat function of vertex $i$, $S^V_{ij}$ the
Voronoi face of the edge summed from the circumcentres of the tetrahedra around it.

Mesh: tensor grid of $n^3$ cells with $h = 1/n$ (analysis at $n = 4, 6, 8, 12, 16, 20$,
solver runs at $n = 4$ to 16). The interior
vertices are moved by a uniform random offset of at most $0.25\,h$ per coordinate
(seed 42) and connected by the integrators' Delaunay retopology every step
(`connectivity='delaunay'`, `edge_area_source='p_ij_simplex'`). Velocity scale
$U = 10^{-9}$: the vertices move by less than $10^{-8}h$, so the mesh stays a
jittered Delaunay mesh at rest and the test isolates the spatial operator (the
"rest" arm of `cases_dynamic/shear_verification`). The problem is linear, all
errors are divided by $U$.

## Error norms (nodal values, integrated)

$$
E(t) = \Bigl(\tfrac{1}{\lvert\Omega\rvert}\int_\Omega (u_h - u_x)^2\,\mathrm{d}V\Bigr)^{1/2}\Big/ U,
\qquad
E_\mathrm{nodal}(t) = \Bigl(\tfrac{1}{\lvert\Omega\rvert}\int_\Omega \bigl(\textstyle\sum_k e_k\phi_k\bigr)^2\,\mathrm{d}V\Bigr)^{1/2},
$$

$u_h = \sum_k u_{x,k}\phi_k$ the piecewise-linear interpolant of the nodal $x$
velocity on the current tetrahedra and $e_k = u_{x,k}/U - u_x(\mathbf{x}_k,t)$ the
nodal error. Both integrals use the degree-5 tetrahedron rule of
`ddgclib.analytical.interpolant_l2_error` (`dim=3`). $E$ contains the
interpolation error of the field. Its floor `E_interp` (the same norm for exact
nodal values) is recorded. $E_\mathrm{nodal}$ is the error of the scheme alone.

## Analysis of each arm: stiffness, stability, spatial error, cost

$\mathbf{K}$ is the stiffness of the arm, $F_i = -\sum_j K_{ij} u_j$, read from the
solver's force with unit probes (free block $\mathbf{K}_{II}$, coupling to the hull
$\mathbf{K}_{IB}$), and $\mathbf{M} = \mathrm{diag}(m_i)$.

- **Stability.** Forward Euler in the velocity (symplectic Euler at rest) is
  stable for $\Delta t \le \Delta t_\mathrm{crit} = 2/\lambda_\mathrm{max}(\mathbf{M}^{-1}\mathbf{K}_{II})$
  when $\lambda_\mathrm{min} \ge 0$. `dt_bound_c1` is the bound of
  `SolverMethods(viscous_dt_factor=1)` (`ddgclib/operators/time_step.py`).
- **Spatial error alone.** The semi-discrete system
  $\mathbf{M}\,\dot{\mathbf{u}}_I = -\mathbf{K}_{II}\mathbf{u}_I - \mathbf{K}_{IB}\mathbf{u}_B(t)$,
  with the exact hull values $\mathbf{u}_B(t)$, is integrated exactly in time
  (`scipy.sparse.linalg.expm_multiply`). Its errors `E_semi`, `E_nodal_semi` have
  no time error.
- **Cost.** Wall time of one force evaluation (`stress_force`) per free vertex.

## Solver runs

The solver (symplectic Euler, Delaunay retopology every step) runs each arm at
its own step $\Delta t = \min(0.02\,h^2/\nu,\ 0.5\,\Delta t_\mathrm{crit})$, so the
solver runs carry a time error of first order in $\Delta t$ that differs between
arms. A run that would need more than 3000 steps is skipped and listed in
`command.json`.

## Run

```bash
# repository root, conda env ddg; about 40 min on 6 cores
python cases_dynamic/viscous_decay_3D/viscous_decay_3D.py --levels 4 6 8 12 16 20 \
    --run-levels 4 6 8 12 16 --workers 6 --history 6
# figure from the stored CSV files
python cases_dynamic/viscous_decay_3D/viscous_decay_3D.py --plot-only
# replay the snapshots of the Voronoi arm at n = 6
python -m ddgclib.scripts.view_polyscope --snapshots cases_dynamic/viscous_decay_3D/results/viscous_decay_3D/n6_voronoi/snapshots/
```

Outputs: `results/viscous_decay_3D<tag>/` holds `analysis.csv` (one row per level
and arm: stability, semi-discrete errors, cost), `runs.csv` (solver runs),
`series.csv` (error samples of the runs), `command.json` and one `methods.json`
per run (`n<level>_<arm>/`). Figure: `fig/viscous_decay_3D<tag>.{png,pdf}`. There
is no animation: the mesh is at rest and the field only decays.

The folders `results/viscous_decay_3D_smoke*` and `_dthalf` and the figures
`fig/viscous_decay_3D_smoke*` come from smoke tests of an earlier version of
this script (one step shared by all arms) and can be deleted.
