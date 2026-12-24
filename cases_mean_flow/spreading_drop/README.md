# Spreading drop (sessile drop with a moving contact line)

`cases_mean_flow/bubble/run_bubble.py` finds the shape of a *pinned*
bubble: its contact line is fixed (in `ddgclib._bubble.get_forces` the
whole contact-line force is zeroed, `force *= 0`).  This directory is
the counterpart for a **spreading drop**: a drop of the target volume
sits on a flat substrate, its contact line is free to slide on the
substrate and is held at a prescribed equilibrium contact angle
`theta_e` (e.g. `pi/4`) by the Young (wetting) force.  The mean-flow
relaxation then finds the discrete Young-Laplace equilibrium of
surface tension, the volume constraint and gravity, i.e. the shape of
the spreading drop.

## Running it

```bash
python cases_mean_flow/spreading_drop/run_spreading_drop.py \
    --bo 0.4 --theta 0.7854 --out figs/run          # one drop
python cases_mean_flow/spreading_drop/run_validation.py            # sweep + validation
```

Parameters (mirrors of the bubble case): `--bo` the Bond number
`rho g RadTop^2 / gamma`, `--theta` the contact angle through the
liquid [rad], `--radtop` the apex radius of curvature (the length
scale, `gamma = gravity = RadTop = 1`), `--edge` the mesh resolution,
`--steps` the relaxation steps and `--theta-init` the contact angle of
the initial spherical cap (the default starts from the cap that has
the target volume *and* the target apex curvature, like the bubble
case; `--theta-init 1.5708` starts from a hemisphere and lets the
contact line run out to `theta_e`).

## Physics

The drop is an open surface mesh (a 2-manifold in 3D) whose boundary is
the contact line on the substrate `z = 0`, the same topology as the
bubble case.  Every force is written as `-dE/dx_v` of

```
E = gamma A_free - gamma cos(theta_e) A_wet + rho g int_V z dV + p_apex(V) V
```

* **surface tension** `-gamma HNdA_i` (`ddgclib._curvatures_heron`),
  which is the exact `-dA_free/dx_v` of the triangulated surface,
  including at the contact line, where it is the line tension along
  the surface;
* **pressure** `p_apex + rho g (z_top - z)` on every surface triangle,
  with `p_apex = targetPressure (targetVol / V)^5` the polytropic
  volume constraint of the bubble case (the liquid is incompressible,
  so this is the Lagrange multiplier of the volume);
* **Young force** `gamma cos(theta_e) dA_wet/dx_v` on the contact-line
  vertices: the wetted area is triangulated as a fan from the axis, so
  the gradient is `facet_area_gradient` of
  `ddgclib/operators/free_surface.py` summed over the two fan triangles
  at each vertex - triangulation independent, and exactly the Young
  term that module's `FreeSurface` operator puts on a contact vertex.
  `theta_e < pi/2` pulls the line outward (spreading), `theta_e > pi/2`
  inward.

The vertical part of the force on a contact-line vertex is the
substrate reaction and is discarded (`F_z = 0`), so the line slides on
`z = 0`.  At equilibrium the in-plane part vanishes exactly when the
surface meets the substrate at `theta_e` (Young's law), which is what
sets the contact radius.

### What is shared with the other force routines

`forces.py` calls the library for the tension (`hndA_i`), the mesh
volume/area (`triangle_prism_volume`) and the Young term
(`facet_area_gradient`); the oriented-facet pressure loop, the polytropic
volume constraint and the contact-line treatment are re-implementations
of `ddgclib._bubble.get_forces` (which pins the contact line with
`force *= 0` and puts the liquid outside the interface) - see the table
in the `forces.py` docstring for the term-by-term mapping.  If
`_bubble.get_forces` ever grows a sliding / sessile mode, this case
should switch to it.

`FreeSurface` itself cannot be used directly here: it reads its facets
from `HC._simplices`, the top-simplex cache of a *volume* mesh (its
`refresh` calls `oriented_boundary(simplices, dim)` with `dim = 3`,
i.e. tetrahedra).  The mean-flow drop is a surface mesh without a
simplex cache, so the case takes the Young term from the same module
(`facet_area_gradient`, the gradient of a facet area) instead of the
class, and gets the surface tension from the Heronian curvature, which
is the identical algebraic quantity.

The relaxation (`relax.py`) is the Adams-Bashforth scheme of
`ddgclib.mean_flow_integrators` driven by these forces, with the mesh
remeshed by `ddgclib._bubble.remesh` every step and the contact line
re-pinned to `z = 0`; a step that would move a vertex further than
`maxMove` has that displacement clipped (the library halves the global
step size instead, which stalls the fast contact-line motion of a
spreading drop).

## Files

| file | content |
| --- | --- |
| `axisymmetric.py` | Young-Laplace ODE of the sessile drop (the reference solution), profile distance / arc length helpers |
| `mesh.py` | graded spherical-cap meshes and meshes spun from an axisymmetric profile, mesh statistics |
| `forces.py` | the forces above, the energy, the Young force, the contact-angle measurement |
| `relax.py` | the mean-flow relaxation (Adams-Bashforth + remesh) |
| `run_spreading_drop.py` | one run (parameters, IC, relaxation, report) |
| `run_validation.py` | the sweep over Bond numbers and contact angles, the error table and the mesh-convergence study |
| `plotting.py` | the figures |
| `figs/` | output of `run_validation.py` |

## Validation

`run_validation.py` relaxes the drop for `Bo` in {0.1, 0.4, 1.0} and
`theta_e` in {pi/4, pi/2, 3 pi/4} and compares the 3D mesh with the
axisymmetric Young-Laplace profile of the same Bond number, contact
angle and volume: `profiles_grid.png` overlays the meridian profiles,
`errors.png` / `summary.csv` list the relative errors of the contact
radius, the height, the volume, the contact angle and the RMS distance
of the mesh from the reference curve, and `convergence.png` shows those
errors falling with the edge length (they are `O(h)`, the discretisation
of a curved surface by a polyhedron with a contact line on it).

Results (`figs/summary.csv`, Bo in {0.1, 0.4, 1.0}, `theta_e` in
{45, 90, 135} deg): the contact angle the equilibrium sets matches
`theta_e` to 0.01-0.15 deg for `theta_e <= pi/2`, the volume is held by
the polytropic law to better than 0.05 %, and the contact radius, the
height and the whole profile follow the axisymmetric solution to
0.1-0.8 %.  The obtuse drops (`theta_e = 3 pi/4`) are *not* converged at
the default 400 steps (residual force ~2e-3, errors of a few per cent):
their relaxation is much slower, and they need more steps and a finer
mesh.  `figs/obtuse_convergence.png` is the follow-up study of exactly
that: with 20 polar rings and a stop at `maxForce < 1.5e-4` (which the
error - residual relation above puts at ~0.5 %) the 135-degree drops
settle to well under 1 %, and starting from the axisymmetric profile
(`theta_init='axisymmetric'`, which removes the long spreading
transient and so isolates the mesh error) a 26-ring mesh (1329
vertices) reaches **0.15 %** in the contact radius (0.06 % in height,
0.07 % in volume, 0.7 deg in the contact angle, 0.07 % profile RMS)
in 101 steps / 3 minutes.

### Mesh convergence: caveat

`convergence.png` plots the errors against the edge length at 8 / 12 /
16 polar rings.  Two artefacts of the first version of that figure are
fixed: `cap_mesh` rounds a `target_edge` up to a power-of-two ring count
(so "11 and 16 rings" were the same mesh), and the axisymmetric
reference itself carried a 1.2e-3 error from its Euler step (now
`ds = 1e-4`, checked against `scipy.integrate.solve_ivp` at rtol 1e-11).

The remaining errors do **not** fall like `O(h)`: they plateau at
0.3-0.4 %, because they are set by the *relaxation residual*, not by the
mesh.  The final shape error is proportional to the residual force
(`delta R_f / R_f ~ 15-36 x maxForce`, measured on the sweep, where the
same mesh run to different residuals gives 0.13 % at `maxForce 3.5e-5`
but 0.84 % at `5.3e-4`), and the contact-line vertices are the soft
ones.  Driving `maxForce` from 1e-4 down to 1e-6 with this
Adams-Bashforth relaxation takes thousands of steps; a proper
demonstration of the spatial order needs an energy minimiser
(`scipy.optimize.minimize` on `drop_energy`, whose gradient is exactly
`-drop_forces`, in the spirit of `ddgclib._bubble.grad_energy`) instead
of the fixed-step relaxation.  That is the one open item of the
validation.

### Cost of an accurate simulation

Measured on one core of the development sandbox (the force evaluation
is pure Python over the mesh; it scales with the vertex count):
~0.26 s/step at 305 vertices, ~0.4 s/step at 433, ~0.8 s/step at
~1100, ~1.8 s/step at 1329.  The stop tolerance sets the accuracy:
`maxForce <= 1.5e-4` gives ~0.5 % in the contact radius.

| run | mesh | steps | wall clock | contact-radius error |
| --- | --- | --- | --- | --- |
| `theta_e = 45 deg`, Bo = 0.4 (cap IC) | 16 rings, 689 v | 400 | ~2.5 min | 0.18 % |
| `theta_e = 135 deg`, Bo = 0.4 (cap IC, spreading transient) | 20 rings, ~1100 v | ~1500-2000 | ~20-30 min | <1 % |
| `theta_e = 135 deg`, Bo = 0.4 (axisymmetric IC) | 12 rings, 305 v | 1200 | 5 min | 0.86 % |
| `theta_e = 135 deg`, Bo = 0.4 (axisymmetric IC) | 26 rings, 1329 v | 101 | 3 min | **0.15 %** |

For ~0.1 % everywhere the residual must be driven to ~3e-6 (about
twice as many steps) on a ~2500-vertex mesh: ~3.5 s/step, i.e. of the
order of an hour - or use an energy minimiser on `drop_energy`
(gradient = `-drop_forces`) instead of the fixed-step relaxation.
