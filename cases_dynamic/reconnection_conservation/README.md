# Reconnection conservation: parcels that keep their mass through a Delaunay rebuild

When the vertices keep their masses through a rebuild, the rebuild conserves
total mass, momentum, angular momentum and kinetic energy exactly, but the
barycentric dual volume of every parcel at a flip jumps by about 17 % (2D) or
4 % (3D) at every mesh spacing. The equation of state reads that jump as
compression, and a weakly compressible run with this setting is unstable.
Carrying the equation-of-state volume through the rebuild instead of the
geometric volume (new registry value `remap='volume'`) keeps every parcel mass
and conserves mass, momentum and energy through every rebuild, with the same
velocity error as the conservative remap, which exchanges mass between parcels.
Measured 2026-12-08.

DYNAMIC_PLACEHOLDER

## Model

Parcel i is a primal vertex with fixed mass m_i, nodal velocity u_i and the
barycentric dual cell of volume

    V_i = (1/(d+1)) sum_{T contains i} |T|.

The pressure is the linear Tait law of sound speed c (n = 1, P0 = 0, no clip),

    p_i = rho0 c^2 (rho_i / rho0 - 1),   rho_i = m_i / V_i,

and the stored (internal) energy is E_int = sum_i m_i e(rho_i) with
e(rho) = (c^2) [ln(rho / rho0) + rho0 / rho - 1], so that de/drho = p / rho^2.
On a fixed connectivity the pressure force F_p,i = -sum_j (p_i + p_j) A_ij / 2
is the exact gradient of -E_int, so kinetic plus stored energy changes only by
the viscous power and the time discretization. A rebuild changes the
connectivity at fixed positions and therefore V_i.

## 1. Inventory: what a single-phase rebuild does to m_i, u_i and p_i

Read from the code, checked where marked. "Exactly kept" means the attribute
is not written.

| Registry setting (single phase) | Parcel mass m_i | Velocity u_i | Pressure p_i = EOS(m_i / V_i) |
|---|---|---|---|
| `connectivity='delaunay'`, `remap=None` (default) | exactly kept (measured: bitwise) | kept | jumps with V_i |
| `connectivity='periodic'`, `remap=None` | kept; positions wrapped by one period. A vertex lying exactly on an upper periodic face with a lower-face twin is deleted (`retopologize_periodic`, merge of the upper-face duplicates; builder meshes only) | kept | jumps |
| `connectivity='delaunay_material'`, `remap=None` | kept; simplices outside the material boundary are dropped | kept | jumps |
| `dual_only`, `dual_only_bare`, `frozen` | kept, no reconnection | kept | continuous (`frozen`: never refreshed) |
| `remap='conservative'` (+ `redistribute_mass=True`) | re-targeted at every rebuild that changes the edge set: m_i = s rho(p_i^pre) V_i^new on every vertex with V_i > 0, walls included, s one global factor (`mass_redistribution.py:redistribute_mass_single_phase`) | kept, so momentum and kinetic energy change by sum dm_i u_i and sum dm_i u_i^2 / 2 | continuous up to the common factor s |
| `remap_unchanged='reconstruct'` | re-targeted at every rebuild, also an unchanged one | kept | as above |
| `redistribute_mass=True`, `remap=None` | re-targeted at every call to the stale pressure of the last force evaluation, interior only (measured DO-NOT, laneK). On the periodic path silently not applied | kept | pinned to the stale value |
| `remap='volume'` (new, 2026-12-08) | exactly kept | kept | continuous: the EOS volume is carried (Section 4) |
| `connectivity='adaptive'` (`hyperct/remesh/_operations_2d.py`) | a local flip moves mass from the two vertices that lose dual area to the two that gain it; a split creates a parcel from mass fractions; a collapse adds masses | mass-weighted: momentum kept, kinetic energy not increased | continuous at a flip |
| `merge_cdist` with `merge_method='merge_all'` | the merged vertex is dropped with its mass and momentum | lost | |
| `merge_method='mass_conserving'` | survivor gets the summed mass | mass-weighted | averaged |
| `density_diffusion=delta` (every step, not the rebuild) | exchanged between neighbours, total kept | kept, so momentum changes | smoothed |
| inlet / outlet BCs, `wall_clamp` | parcels added / removed; the clamp zeroes the wall-normal velocity | | |
| 3D `_retopologize`: frozen hull vertices | kept, but `v.dual_vol` is set to 0, so their EOS pressure is P0 whatever their mass | | |

**Per-parcel mass is exactly invariant** under `remap=None` or
`remap='volume'` on the `delaunay`, `periodic`, `delaunay_material`,
`dual_only*` and `frozen` paths, with no `merge_cdist`, no
`density_diffusion` and no inlet or outlet. The dynamic runs verify it: the
largest change of any parcel mass is exactly 0.0 in every `kept` and `volume`
run.

## 2. Static flip test: the jump of one rebuild

![static](fig/static_flip_jumps.png)

*Figure 1. Median jump over the parcels of the flipped simplices (interior
parcels; masses reset to uniform density before every rebuild). (a) Dual volume:
the barycentric volume jumps by 17 % in 2D and 4.4 % in 3D at every h, the
Voronoi volume does not jump. (b) Pressure acceleration |dF_p,i| / m_i in units
of c^2: proportional to 1/h. (c) Viscous force jump relative to the cotangent
force of the parcel. (d) At one mesh (2D h = 1/32, 3D h = 1/8) against the
largest displacement per increment s: the barycentric jump does not depend on
s, the Voronoi volume jump falls like s^2 or faster and the Voronoi viscous
force jump like s (2D) or s^2 (3D), so both vanish when the flip is detected
at the cocircular instant.*

Set-up (`static_flip.py`, measured). Jittered box, hull frozen, moved along
the divergence-free field f = (sin^2(pi x) sin(2 pi y), -sin(2 pi x) sin^2(pi y))
(times sin^2(pi z), u_z = 0 in 3D) in 60 increments of at most s h, no force
integration. Before every rebuild the masses are set to rho0 V_i on the old
connectivity; the rebuild (`_retopologize`, the library's Delaunay path) is
then measured at the same positions. 2D h = 1/8 to 1/64 (326 flips), 3D
h = 1/4 to 1/10 (1022 removed edges).

What the rebuild conserves, with the masses kept (every rebuild, every mesh):
total mass, momentum, angular momentum and kinetic energy change by exactly
0.0, and the total dual volume by at most 3e-16. What jumps, at the interior
parcels of a flip:

| quantity | 2D | 3D | order in h |
|---|---|---|---|
| median abs(dV_i) / V_i | 0.17 (one triangle of six: 1/6) | 0.044 | h^0 |
| median abs(dp_i) / (rho0 c^2) | 0.17 | 0.044 | h^0 |
| median abs(dF_p,i) / (m_i c^2), times h | 0.075 | 0.014 | h^-1 |
| stored energy per flip, / (rho0 c^2 h^d) | +0.07 (always positive) | +0.010 per removed edge | h^d |
| viscous force jump / viscous force: cotangent | 1e-4 to 5e-4, proportional to s | 0.23 to 0.37, independent of s | |
| two-point, barycentric faces | 0.3 to 2.9, growing as 1/h | 0.03 to 0.09 | |
| two-point, Voronoi faces | equal to cotangent | 6e-7 to 2e-6, about s^2 | |

The stored energy rises at every rebuild because E_int is convex in V_i and
the pre-rebuild state was at uniform density: a flip is an energy source
whose size does not shrink with h relative to the energy of the parcel. The
conservative remap applied to the same rebuilds (what-if) moves 0.34 parcel
masses per changed edge in 2D (0.10 to 0.14 in 3D), changes the total momentum by
0.030, 0.0075, 0.0015 and 0.0003 parcel momenta per flip from h = 1/8 to
1/64 (second order), and keeps total mass to 4e-15.

The Voronoi result is the known property used by Hess and Springel (2010):
an edge flips exactly when its Voronoi face has zero area, so Voronoi cell
volumes are continuous in the positions, while the volume of the contiguous
Delaunay cell (here 1/(d+1) of it) is not (`manuscripts/single_phase/lit/
hess2010.txt`, page 3, lines 181-200).

DYNAMIC_SECTION

## Run

    conda run -n ddg python cases_dynamic/reconnection_conservation/static_flip.py --lag-sweep   # ~15 min, 6 workers
    conda run -n ddg python cases_dynamic/reconnection_conservation/taylor_green_2D.py          # ~1.5 h, 6 workers
    conda run -n ddg python cases_dynamic/reconnection_conservation/taylor_green_2D.py --floor  # interpolation floors
    conda run -n ddg python cases_dynamic/reconnection_conservation/plot_results.py

Options: `static_flip.py --dims 2 --levels 8 16 --n-inc 20`;
`taylor_green_2D.py --only base n16 --arms kept volume --t-end 0.1 --n 16`.
Presets: `reconnection_static_2D`, `reconnection_static_3D`,
`reconnection_tg_2D` (the arms are `replace()`s of it, `ARMS` in the runner).
Every run writes `methods.json`.

Outputs: `results/static_flip/{increments,parcels,summary}.csv`,
`results/taylor_green/runs.{csv,json}` and per run `steps.csv`, `samples.csv`,
`mass_change_rel.txt`, `methods.json`; figures in `fig/`. Snapshots and
animations are not recorded (the quantities of interest are integrals);
`python -m ddgclib.scripts.view_polyscope --snapshots <dir>` replays a run
recorded with `StateHistory`.

Tests: `ddgclib/tests/test_reconnection_remap.py` (library),
`ddgclib/tests/test_case_runners_smoke.py::test_reconnection_*` (runners).
