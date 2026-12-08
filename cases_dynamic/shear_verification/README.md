# Shear verification: three viscous flows on a moving mesh

All three flows converge at second order down to 32 cells per channel height
H, on a mesh at rest and on a mesh that moves with the fluid and is
retriangulated every step (measured 2026-12-07, figures
`fig/<case>_convergence.png`). They use the cotangent viscous flux
(`viscous_flux='simplex_gradient'`) on an x-periodic channel and a time step
taken from the current mesh (`viscous_dt_factor=0.5`).

## Model

Fluid parcels i with fixed mass m_i and nodal velocity u_i obey

    dx_i/dt = u_i,    m_i du_i/dt = F_v,i,
    F_v,i = -mu sum_T |T| grad(phi_i) . grad(u_h)     (cotangent, P1 form)

with u_h the piecewise-linear interpolant of the nodal values on the current
triangulation T. The pressure is uniform, so only the viscous force acts.

| Case file | Flow | Exact solution |
|---|---|---|
| `shear_wave_2D.py` | decaying shear wave | u_x = U sin(k y) exp(-nu k^2 t) |
| `couette_startup_2D.py` | plate started impulsively | Fourier series |
| `stokes_second_2D.py` | oscillating plate | damped traveling wave, depth sqrt(2 nu / omega) |

## Error norm

    E = max_t sqrt( (1/|Omega|) int_Omega (u_h - u_exact)^2 dV ) / U

The integral is evaluated exactly for u_h with a degree-5 rule
(`ddgclib.analytical.interpolant_l2_error`). It is an integrated norm of nodal
values. It includes the interpolation error between vertices: the interpolant
of the exact solution alone gives 2.0e-4, 1.4e-4 and 1.2e-3 at H/32 for the
three cases.

## Results (max E, see `results/<case>/runs.csv`)

| Case, mesh | H/4 | H/8 | H/16 | H/32 | Order, finest pair |
|---|---|---|---|---|---|
| Shear wave, moving | 2.2e-2 | 3.4e-3 | 9.3e-4 | 2.3e-4 | 2.0 |
| Shear wave, at rest | 2.3e-2 | 5.4e-3 | 1.4e-3 | 3.7e-4 | 1.95 |
| Couette, moving | 2.3e-2 | 5.9e-3 | 1.4e-3 | 3.6e-4 | 1.9 |
| Couette, at rest | 3.1e-2 | 8.1e-3 | 2.0e-3 | 5.2e-4 | 1.9 |
| Stokes second, moving | 8.0e-2 | 2.1e-2 | 8.0e-3 | 1.9e-3 | 2.1 |
| Stokes second, at rest | 6.8e-2 | 3.1e-2 | 9.0e-3 | 2.6e-3 | 1.8 |

The Stokes case is dominated by interpolation error, because the penetration
depth is resolved by only 3.2 cells at H/32. A finer mesh or a thicker layer
would separate the two errors.

## Run

    conda run -n ddg python cases_dynamic/shear_verification/shear_wave_2D.py
    conda run -n ddg python cases_dynamic/shear_verification/couette_startup_2D.py
    conda run -n ddg python cases_dynamic/shear_verification/stokes_second_2D.py

Options: `--refinements 2 3 4 5`, `--arms moving rest`, `--workers N`,
`--history REF` (snapshots and animation of one refinement), `--tag NAME`.
Presets: `shear_wave_2D`, `couette_startup_2D`, `stokes_second_2D` in
`ddgclib.methods.PRESETS`. Each run writes `methods.json`.

`diagnose_benchmark_shear_wave.py` explains why the older x-periodic shear wave
of `benchmarks/dynamic` did not converge: a seam bug of the cotangent flux
(fixed), and for the two-point flux the barycentric face error.

Folders ending in `_dbg` or `_dbg2` under `results/` and `fig/` are debug runs
and can be deleted.
