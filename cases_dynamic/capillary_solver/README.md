# Force-driven solver of capillary flows

**Adaptive explicit–implicit blending for viscosity, surface tension and moving contact lines**

This directory contains the Python sources, release data, material settings, reference data and plot routines for five benchmarks. The default launcher prepares **30 distinct simulations**. Several comparisons deliberately test very slow explicit time integration. A recorded early stop preserves a partial trajectory.

## 1. Reproduce the study

### Install

Copy the whole `capillary_solver` directory, including `data/`. Work from inside it. Use a fresh 64-bit **CPython 3.13** environment to install the tested public dependencies. The parent directory must be writable for the default output location. On Linux, Gmsh may require the system OpenGL and GLU libraries. On Debian or Ubuntu the corresponding packages include `libgl1` and `libglu1-mesa`.

```sh
cd capillary_solver
python3.13 -m venv ../capillary-env
. ../capillary-env/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -B run_benchmark.py --check
```

On Windows, use `py -3.13 -m venv ..\capillary-env` and activate it with `..\capillary-env\Scripts\Activate.ps1` in PowerShell. Use the same three Python commands after activation.

The installation check verifies the input checksums and all three bridge mesh sizes, prepares the 30-run plan, runs a short adaptive trajectory on the coarse mesh of **each** benchmark, and writes separate weight and timestep PNGs. Its output belongs to `installation_check/`. The five short trajectories do not count as publication runs.

### Run all 30 configurations

```sh
python -B run_benchmark.py --cpus 3
```

The launcher prints the output path. By default it creates a fresh directory under `../capillary_solver_output/`. To choose another location, append `--out-dir ../my-results` with a new directory name. Use `--cpus 1`, `2` or `3` to limit simultaneous single-threaded workers. Keep the default Cox setting for all 30 configurations. The optional fixed Cox overrides select a separate 20-run study.

The installation uses public packages from PyPI and a pinned [ddgclib revision](https://github.com/Leibniz-IWT/ddgclib/tree/8321c714e4d36ade458d2fdbef651476bf9eb362). The benchmark path uses the installed libraries and the files in this directory. No previous simulation, local checkout, presentation or external input directory is needed. The solver uses NumPy and SciPy for assembly and solution, HyperCT and ddgclib for the droplet surface operator, Gmsh and Triangle for meshing, and Matplotlib and Pillow for PNG output and checks. The NeatPlot style is defined directly in `plot_droplet_runs.py`. `requirements.txt` also includes PyAMG for the optional preconditioner.

### Where to find the results

By default, the launcher creates `capillary_solver_output/` alongside `capillary_solver/`. Each launch of the full suite gets its own timestamped folder, preserving previous results. Open **`Benchmark_results_NeatPlot/`** for the comparison figures.

```text
capillary_solver_output/
└── publication_<timestamp>/
    ├── case1/                       # Inviscid degree-two droplet
    ├── case2/                       # AlCu10 droplet
    ├── case3/                       # Copper droplet
    ├── case4/                       # Capillary rise
    ├── case5/                       # Thin-film bridge formation
    ├── Benchmark_results_NeatPlot/
    │   └── *.png                    # Comparison figures
    ├── solver_source_freeze/
    ├── source_manifest.json
    ├── suite_plan.json
    ├── suite_status.json
    └── environment.json
```

The case folders contain individual run PNGs, numerical histories and saved states. The launcher generates each comparison as soon as the required runs finish or stop. Check `suite_status.json` for progress, partial trajectories and plotting errors.

### Run matrix

| Benchmark and driver | Adaptive viscosity and capillarity | Additional comparisons | Target | Runs |
|---|---|---|---:|---:|
| Inviscid degree-two droplet · `benchmark_case1_d1.py` | Coarse, medium, fine | Medium explicit and implicit | 50 ms | 5 |
| AlCu10 · `benchmark_case2_Fahimi2024.py` | Coarse, fine | Fine explicit and implicit | 6.82 ms | 4 |
| Copper · `benchmark_case3_Fahimi2023.py` | Coarse, fine | Fine explicit and implicit | 17.2 ms | 4 |
| Capillary rise · `benchmark_case4_caprise.py` | Coarse and fine, each with three Cox treatments | Fine explicit and implicit viscosity and capillarity with adaptive Cox | 1 s | 8 |
| Thin-film bridge · `benchmark_case5_thinfilmbridge.py` | Coarse, medium and fine, each with three Cox treatments | None | 3500 s | 9 |

**Read the run names carefully.** A bare mesh name uses adaptive blending. In `fine_explicit` and `fine_implicit`, both viscosity and capillarity switch together. In `fine_cox_explicit` and `fine_cox_implicit`, viscosity and capillarity remain adaptive and only the contact-line velocity stage changes. The same suffixes apply on other meshes. There is no contact-line force on a free droplet.

## 2. Numerical method

### 2.1 Discrete governing equations

The liquid is incompressible and Newtonian. The unknowns are the acceleration in the admissible velocity space and the new pressure. The solver uses linear tetrahedral fields and a moving triangulated free surface. The droplets use material motion. Capillary rise uses an arbitrary Lagrangian–Eulerian (ALE) mesh. The bridge advances a single connected liquid domain with a moving free surface, meridional redistribution and a rebuilt volume mesh.

Let $h=\Delta t$, let $i$ index a node, and let $n$ denote the accepted geometry used to assemble a trial. The projected old velocity is $\bar{\mathbf u}^{n}$. The columns of $\mathbf T$ span admissible velocity increments, and $\mathbf Q$ maps reduced pressure to nodal pressure. With homogeneous prescribed velocities,

$$
\mathbf u^{n+1}=\bar{\mathbf u}^{n}+h\mathbf T\mathbf a_r,\qquad
\mathbf p^{n+1}=\mathbf Q\mathbf p_{\mathrm{red}}^{n+1}.
\tag{2-1}
$$

The physical force sum contains the five loads below, with zero contributions where a mechanism is absent. The full nodal momentum balance includes the numerical and transport terms and the constraint reaction.

$$
\begin{aligned}
(\mathbf M\mathbf T\mathbf a_r)_i&=\mathbf F_{\mathrm{tot},i},\\
\mathbf F_{\mathrm{tot},i}
&=\mathbf F_{\mathrm{Heron},i}^{n}+\mathbf F_{g,i}^{n}
+\mathbf F_{\mathrm{Cox},i}(U_\star)
+\mathbf F_{\mathrm{Cauchy},i}+\mathbf F_{\mathrm{pressure},i}^{n+1}\\
&\quad+\mathbf F_{\mathrm{num},i}^{n+1}
+\mathbf F_{\mathrm{transport},i}^{n+1}+\mathbf R_{\mathrm{constraint},i}.
\end{aligned}
\tag{2-2}
$$

All 30 configurations use the consistent $P_1$ mass matrix. A tetrahedron $e$ of volume $V_e$ contributes $M_{ij}^{e}=\rho V_e(1+\delta_{ij})/20$ per Cartesian component. The body load uses the row sums $m_i$. The contact-flow drivers retain a numerical nodal mass floor of $10^{-18}$ kg. The solver also supports lumped inertia for separate studies.

### 2.2 Five physical forces

**Surface tension.** The force is the negative first variation of the free-surface energy. On a triangulated surface its edge form uses the [cotangent weights of Pinkall and Polthier (1993)](https://doi.org/10.1080/10586458.1993.10504266). The droplets evaluate the native Heron operator on HyperCT vertex stars. The contact-flow drivers use the vectorized form. For edge $ij$, $\alpha_{f,ij}$ is the opposite angle in face $f$.

$$
\mathbf F_{\mathrm{Heron},i}^{n}=-\sum_j w_{ij}^{n}(\mathbf x_i^{n}-\mathbf x_j^{n}),
\qquad w_{ij}^{n}=\frac{\gamma}{2}\sum_{f\supset ij}\cot\alpha_{f,ij}^{n}.
\tag{2-3}
$$

**Gravity.** The nodal body force is $\mathbf F_{g,i}^{n}=m_i\mathbf g$. The droplet calculations use a free-fall frame with $\mathbf g=\mathbf 0$.

**Contact line.** The model uses the cubic law associated with [Voinov (1976)](https://doi.org/10.1007/BF01012963) and [Cox (1986)](https://doi.org/10.1017/S0022112086000332). Angles in the calculation are in radians. The advancing tangent $\hat{\mathbf t}_i$ follows the tube wall or the sphere. The nodal length $\ell_i$ is half the sum of the adjacent contact-line edge lengths. With $\Lambda=\ln(L_{\mathrm{Cox}}/\ell_{\mathrm{slip}})$,

$$
\theta_d^3=\max\!\left(\theta_{\min}^3,\theta_e^3+
9\frac{\mu U_\star}{\gamma}\Lambda\right),\qquad
\mathbf F_{\mathrm{Cox},i}=\gamma\ell_i\cos\theta_d\,\hat{\mathbf t}_i .
\tag{2-4}
$$

The full cosine traction is applied once. The stage speed is defined in Section 2.5. The benchmark settings impose no upper angle or contact-speed cap.

**Viscosity.** The symmetric velocity gradient gives the element Cauchy stress. With shape functions $N_i$,

$$
\begin{aligned}
\mathbf u_\mu&=(1-\theta_\mu)\bar{\mathbf u}^{n}+\theta_\mu\mathbf u^{n+1},\\
\boldsymbol\tau_e&=\mu_e(\nabla\mathbf u_\mu+\nabla\mathbf u_\mu^{\mathsf T})_e,\\
\mathbf F_{\mathrm{Cauchy},i}&=-\sum_{e\ni i}V_e\boldsymbol\tau_e\nabla N_i
=-(\mathbf K_\mu\mathbf u_\mu)_i.
\end{aligned}
\tag{2-5}
$$

**Pressure.** With the solver's sign convention,

$$
B_{i,j\alpha}=\int_\Omega N_i\,\partial_\alpha N_j\,dV,\qquad
\mathbf F_{\mathrm{pressure},i}^{n+1}=-(\mathbf B^{\mathsf T}\mathbf p^{n+1})_i .
\tag{2-6}
$$

With the pressure sign convention above, the hydrostatic reference at node $i$ is $p_{h,i}=-\rho\,\mathbf g\cdot\mathbf x_i^n$. For downward gravity of magnitude $g$ this gives $p_{h,i}=\rho g z_i^n$. The coupled continuity equation is

$$
\mathbf Q^{\mathsf T}\mathbf B\mathbf u^{n+1} =
\mathbf Q^{\mathsf T}\left[\mathbf S(\mathbf p^{n+1}-\mathbf p_h)
+\varepsilon\mathbf p^{n+1}\right].
$$

For capillary rise and bridge formation, the solver rebuilds the reference on the assembly mesh for the release solve and every trial. It adds $-\mathbf Q^{\mathsf T}\mathbf S\mathbf p_h$ to the continuity right-hand side. Gravity enters momentum once through the nodal body force. The pressure force and the small regularization term use the full pressure. The reconstructed interior velocity bubble uses the pressure difference. For zero gravity the reference vanishes. Runs made before this correction used the full pressure in stabilization and require a fresh integration for comparison.

The bridge and the tube with active contact traction use pressure stabilization from the linear velocity element enriched by an interior bubble with linear pressure, the **MINI element** of [Arnold, Brezzi and Fortin (1984)](https://doi.org/10.1007/BF02576171). The bubble contribution is condensed into the pressure block. The primary momentum history uses the nodal velocity. With zero assembled Cox traction the tube selects stabilized $P_1$ pressure. For the closed droplets the stabilization coefficient is zero. Pressure regularization uses $10^{-12}$ times a diagonal Schur scale with an absolute floor of $10^{-30}$.

### 2.3 Numerical capillary correction

The solver freezes the surface stiffness on geometry $n$ and applies it to the new velocity. This is a linear numerical correction related to the semi-implicit surface treatment of [Hysing (2006)](https://doi.org/10.1002/fld.1147).

$$
\mathbf F_{\mathrm{num},i}^{n+1}
=-\theta_\gamma h\sum_j w_{ij}^{n}(\mathbf u_i^{n+1}-\mathbf u_j^{n+1}).
\tag{2-7}
$$

The sum defines $(\mathbf K_\gamma^n\mathbf u^{n+1})_i$. The stored name for $\theta_\gamma$ is `blend_beta_gamma`. Even at $\theta_\gamma=1$, the Heron force uses the old geometry. The label *implicit* refers to the velocity-dependent correction.

### 2.4 Transport

Only capillary rise includes this bulk ALE and inlet momentum operator. Let $\mathbf w$ be the mesh velocity, $\mathbf v=\mathbf u-\mathbf w$ the current relative velocity iterate and $\mathbf n$ the outward inlet normal. Componentwise,

$$
\begin{aligned}
(C_{\mathrm{ALE}})_{ij}&=\int_\Omega \rho N_i\,\mathbf v\cdot\nabla N_j\,dV,\\
(C_{\mathrm{inlet}})_{ij}&=\int_{\Gamma_{\mathrm{in}}}\rho N_iN_j\max(-\mathbf v\cdot\mathbf n,0)\,dA,\\
\mathbf F_{\mathrm{transport},i}^{n+1}&=-[(\mathbf C_{\mathrm{ALE}}+\mathbf C_{\mathrm{inlet}})\mathbf u^{n+1}]_i.
\end{aligned}
\tag{2-8}
$$

Incoming fluid is at rest. The inlet uses sign-split seven-point face quadrature. Outflow uses the interior trace. The fixed-point iteration updates transport and harmonic mesh motion. The bridge uses no Reynolds-film closure or bulk ALE momentum operator.

### 2.5 Adaptive explicit–implicit blending

The following weights are numerical choices of this solver. Set $L$ to the equivalent drop radius, tube radius or current bridge contact-ring radius, respectively. Define the quartic function $b(z)=z^4/(1+z^4)$.

$$
\tau_\mu=\frac{\rho L^2}{\mu},\qquad
\tau_\gamma=\sqrt{\frac{\rho L^3}{\gamma}},\qquad
\theta_{\mu,0}=b(h/\tau_\mu),\qquad
\theta_{\gamma,0}=b(h/\tau_\gamma).
\tag{2-9}
$$

For zero viscosity, $h/\tau_\mu=0$. The geometry weights are subject to discrete lower bounds. With $\lambda_\mu$ the bound on the viscous decay rate and $\Omega_\gamma^2$ the bound on squared capillary frequency,

$$
\begin{aligned}
\theta_{\mu,\mathrm{target}}&=\max\left(\theta_{\mu,0},\,0,\,1-\frac{1}{h\lambda_\mu}\right),\\
\theta_\gamma&=\max\left(\theta_{\gamma,0},\,0,\,\frac12-\frac{2}{h^2\Omega_\gamma^2}\right).
\end{aligned}
\tag{2-10}
$$

A zero rate contributes no floor. The code bounds each operator by the maximum absolute row sum of $\mathbf D^{-1/2}\mathbf K\mathbf D^{-1/2}$, where $\mathbf D$ contains repeated nodal mass sums. For consistent linear tetrahedral mass, it multiplies the bound by five. On an unconstrained Cartesian drop, a Cholesky test can certify a tighter capillary bound just below $4/h^2$. Viscous increases apply immediately. Before decreasing $\theta_\mu$, the controller holds the last accepted weight through three clean requests for a lower value. Rejection resets this counter. The explicit and implicit comparison modes prescribe both weights as zero and one, respectively.

**Cox relaxation.** Let $U^n$ and $U^{n+1}$ denote the old and new tangential ring speeds in the contact calculation. The force is evaluated at

$$
U_\star=(1-\theta_{\mathrm{Cox}})U^n+\theta_{\mathrm{Cox}}U^{n+1}.
\tag{2-11}
$$

The explicit and implicit comparisons set $\theta_{\mathrm{Cox}}$ to zero and one. For the adaptive treatment, the solver first predicts the speed with the implicit scalar contact balance on the current mixed operator. Let $\theta_p$ be its predicted angle, $\ell=\sum_i\ell_i$, and $\mathbf c$ the reduced functional mapping velocity to length-weighted tangential speed. The effective mass uses the kinematically constrained inertia $\mathbf M_r=\mathbf T^{\mathsf T}\mathbf M\mathbf T$. The linearization of the ring traction gives

$$
\begin{aligned}
m_{\mathrm{eff}}&=(\mathbf c^{\mathsf T}\mathbf M_r^{-1}\mathbf c)^{-1},&
d_{\mathrm{Cox}}&=3\mu\ell\Lambda\frac{\sin\theta_p}{\theta_p^2},\\
\tau_{\mathrm{Cox}}&=\frac{m_{\mathrm{eff}}}{d_{\mathrm{Cox}}},&
\theta_{\mathrm{Cox}}&=b(h\,d_{\mathrm{Cox}}/m_{\mathrm{eff}}).
\end{aligned}
\tag{2-12}
$$

This relaxation time describes the local decay of a small ring-speed perturbation with geometry and other loads held fixed. A clamped angle has zero local slope, giving zero weight. For positive $\mu\Lambda$ an unclamped zero angle or angle at least $\pi$ selects the implicit fallback. These branches can produce abrupt changes even though $b$ is continuous. The pressure and other forces remain in the coupled solve. The ring mass is used to choose the Cox stage.

### 2.6 Constraints and coupled solve

The velocity basis enforces prescribed wall motion, the admissible contact tangent and, where selected, ring symmetry. The reaction satisfies $\mathbf T^{\mathsf T}\mathbf R_{\mathrm{constraint}}=\mathbf 0$. For one assembled iteration define
$\mathbf C=\mathbf C_{\mathrm{ALE}}+\mathbf C_{\mathrm{inlet}}$ in the tube and $\mathbf C=\mathbf 0$ in the other cases. Let $\mathbf f=\mathbf F_{\mathrm{Heron}}^n+\mathbf F_g^n+\mathbf F_{\mathrm{Cox}}(U_\star)$, with the nodal vectors stacked. Substitution of Eq. (2-1) gives

$$
\begin{bmatrix}
\mathbf T^{\mathsf T}
(\mathbf M+h\theta_\mu\mathbf K_\mu+h^2\theta_\gamma\mathbf K_\gamma^n+h\mathbf C)
\mathbf T & \mathbf T^{\mathsf T}\mathbf B^{\mathsf T}\mathbf Q\\
h\mathbf Q^{\mathsf T}\mathbf B\mathbf T &
-\mathbf Q^{\mathsf T}(\mathbf S+\varepsilon\mathbf I)\mathbf Q
\end{bmatrix}
\begin{bmatrix}\mathbf a_r\\\mathbf p_{\mathrm{red}}^{n+1}\end{bmatrix}
=
\begin{bmatrix}
\mathbf T^{\mathsf T}\!\left[\mathbf f-
(\mathbf K_\mu+h\theta_\gamma\mathbf K_\gamma^n+\mathbf C)\bar{\mathbf u}^n\right]\\
-\mathbf Q^{\mathsf T}\mathbf B\bar{\mathbf u}^n-\mathbf Q^{\mathsf T}\mathbf S\mathbf p_h
\end{bmatrix}.
\tag{2-13}
$$

Both viscous stages contribute to the old-velocity term. Their coefficients sum to one. The solver enforces constraints through $\mathbf T$ before updating velocity and mesh position. The full-space reaction can be recovered afterward from the momentum residual. The tube's transport-inclusive force diagnostic includes the ALE and inlet loads as well as the five physical forces. The complete balance also includes the numerical correction and reaction.

### 2.7 Time integration and mesh updates

- **Droplets.** The same release-based grid is used for all meshes and modes of a given droplet. The code evaluates the largest generalized capillary eigenvalue on each starting mesh. It bounds the capillary weight by $10^{-6}$ with the discrete floor inactive. For viscous droplets it additionally enforces $h^2\omega_{\max}^2+2h\lambda_{\max}\leq4$ at release. The common step is the largest permitted subdivision of the output interval within the configured bounds and 90% of the smallest release ceiling. The resulting grids were 12.5 µs for D1 and 5 µs for each Fahimi comparison. The solver advances material positions with $\mathbf x^{n+1}=\mathbf x^n+h\mathbf u^{n+1}$. It checks the signed volume along the path and monitored edge deformation. When mesh quality requires a change, `mesh_remeshing.py` and `velocity_remap_and_mass.py` handle the geometry and velocity transfer at fixed physical time.
- **Tube and bridge.** A constrained acceleration solve at rest supplies the release estimate. For each monitored edge $ij$, the first trial satisfies $h\|\Delta\mathbf u_{ij}\|+h^2\|\Delta\mathbf a_{ij}\|\leq0.05\|\Delta\mathbf x_{ij}\|$. The controller rounds down to the allowed 1–2–5 ladder. Subsequent trials use the solved relative velocities. The maximum accepted edge increment $h\|\Delta\mathbf u_{ij}\|/\|\Delta\mathbf x_{ij}\|$ is 0.15 in the tube and 0.2 on the bridge meridian. A failed trial reduces the step and retries the previous accepted state. After two clean steps the controller can increase the step if the increment is below 0.05. Snapshot times and the final horizon can shorten a step. The tube has a 1 ms maximum and the bridge a 1 s maximum. The explicit viscosity and capillarity tube comparison also uses a current-mesh kick–drift bound with safety factor 0.9.
- **Adaptive power test.** When $\theta_\gamma>10^{-6}$, the trial requires positive viscous power and the 1× ceiling
  $P_{\mathrm{num}}=-(\mathbf u^{n+1})^{\mathsf T}\mathbf F_{\mathrm{num}}^{n+1}\leq P_\mu=\sum_e2\mu_e V_e\,\mathbf D_e:\mathbf D_e$,
  where $\mathbf D_e$ is the symmetric gradient of the new velocity. At or below the weight threshold the power test is bypassed. The explicit and implicit viscosity–capillarity comparisons use their prescribed weights. Changing only the Cox stage leaves the adaptive power test active.
- **Tube mesh.** The inlet stays fixed, wall nodes redistribute axially and the meniscus follows the solved displacement. Mesh quality is checked at 1 ms intervals. The remap retains the boundary trace and checks the transferred field.
- **Bridge mesh.** The contact point is retracted onto the sphere after the velocity update. The connected mesh is rebuilt. A bounded film displacement then restores geometric volume. The direct primary weak volume-rate limit is $10^{-16}$ m³/s. The final cached Cox update has an independent saved-state check. These tests are separate from the finite-step geometric correction.

For the bridge correction, let $r_j$ denote the meridional radii, $b_j$ a unit-peak, sine-squared tapered volume-gradient mode with fixed endpoints, and $N_\phi$ the sector count. For $z_j\leftarrow z_j+\delta b_j$ at fixed radii, the signed polygon volume sensitivity in SI units is

$$
\frac{dV}{d\delta}=\frac{N_\phi\sin(2\pi/N_\phi)}{6}
\sum_j (r_{j+1}-r_j)
\left[(2r_j+r_{j+1})b_j+(r_j+2r_{j+1})b_{j+1}\right].
\tag{2-14}
$$

The code converts m³ to µL for the residual and derivative. It increments $\delta$ by $-(V-V_0)/(dV/d\delta)$ and limits $|\delta|$ to $0.005h_0$. The volume tolerance is $\max(10^{-8}\,\mu\mathrm L,10^{-10}|V_0|)$. If positivity is lost, the solver retries the projection from the transported state with additional height weighting. Failure rejects the trial. The contact line, junction and rim remain fixed during this correction.

## 3. Initial conditions, measurements and references

The settings below describe the **launcher**. The checksummed `data/publication_meshes.npz` contains the seven droplet meshes at release, their observer references, the two initial tube surfaces and the three initial bridge meshes. It contains no simulation trajectories or experimental curves. Tube tetrahedra are extruded from each saved surface after a roundoff check against the analytic geometry. The fine tube must still match the packaged coordinates, velocities, tetrahedra and surface triangles exactly. The bridge driver uses the saved coordinates and connectivity described in Section 3.3. The solver recomputes release limits and all subsequent states on each run.

The original seed packs retain historical metadata, including different mesh sizes, densities or lumped-mass settings. The resolved per-mesh inputs, study metadata and `suite_plan.json` identify what each worker actually uses.

| Liquid and geometry | $\rho$ (kg/m³) | $\mu$ (Pa·s) | $\gamma$ (N/m) | Geometry scale |
|---|---:|---:|---:|---|
| Inviscid AlCu10 reference | 2587.35 | 0 | 0.858 | Radius 1 mm |
| AlCu10 | 2587.35 | 0.00134 | 0.858 | Equivalent radius 0.5 mm |
| Copper at 1406 K | 7957 | 0.004 | 1.29 | Equivalent radius 0.49628 mm |
| Water | 997 | 0.0011 | 0.0728 | Tube radius 0.65 mm |
| Bridge liquid | 1065 | 0.1 | 0.021 | Sphere radius 5 mm |

### 3.1 Droplet oscillation

The release meshes were built with geodesic surface subdivision and Gmsh 4.15.2 volume meshing. The table gives vertices / tetrahedra. Using a droplet driver's separate `--mesh-study` command regenerates meshes locally and can change these counts. Use `run_benchmark.py` for the published discretizations. All three droplets start with zero internal velocity and zero body acceleration in the free-fall frame. The one-liquid model omits the surrounding gas.

| Release | Coarse | Medium | Fine |
|---|---:|---:|---:|
| Degree two | 224 / 778 | 587 / 2295 | 1262 / 5428 |
| AlCu10 | 224 / 778 | — | 1262 / 5428 |
| Copper | 224 / 778 | — | 1255 / 5424 |

**Degree two.** Apply a 1% radial perturbation proportional to $P_2(\cos\vartheta)$, correct the volume and release the drop from rest. Compare the signed degree-two projection normalized by its initial value to [Rayleigh (1879), *On the Capillary Phenomena of Jets*](https://www.jstor.org/stable/113738),

$$
\frac{a_2(t)}{a_2(0)}=\cos(2\pi f_2t),\qquad
f_2=\frac{1}{2\pi}\sqrt{\frac{8\gamma}{\rho R_0^3}}
\approx259.23\ \mathrm{Hz}.
\tag{3-1}
$$

The mesh comparison locates positive maxima, refines each peak with its two neighbours by quadratic interpolation and estimates frequency from the elapsed time between the first and last refined peaks.

**AlCu10.** Start with a volume-preserving prolate ellipsoid of axial aspect ratio 1.5. Compare the projected convex-hull area $A/(\pi R_0^2)$ with the digitized published CFD curve of [Fahimi et al. (2024), Fig. 6(a)](https://doi.org/10.1007/s00348-024-03926-6). This is a comparison between numerical models.

**Copper.** Compare the projected major-to-minor ratio with the digitized experiment of [Fahimi et al. (2023), Fig. 13(a)](https://doi.org/10.1007/s00348-023-03678-9). The model uses a volume-preserving prolate release and an aspect ratio calculated from the eigenvalues of the projected area covariance. The publication driver sets the density to 7957 kg/m³ in the generated inputs. The archived release is **conditioned on the first clear experimental prolate peak**, with initial aspect ratio 1.1796823 and time origin 0.7729456 ms on the reference clock. The prescribed release is excluded from scoring. Treat this as a conditional comparison. The original release provenance and the input values are recorded in the copper data pack. No subsequent measurement or simulation discrepancy controls a force, solver update or acceptance test.

### 3.2 Capillary rise

Water starts at rest with an initial column height of 1.1 µm and a meniscus angle of 89.99°. Use gravity 9.81 m/s², equilibrium angle 9.99°, minimum angle 2°, $L_{\mathrm{Cox}}=1$ mm and slip length 2 nm. The solid boundary is no-slip away from the contact line. The coarse mesh has 18 sectors, 7 axial layers and 5 meniscus rings (728 vertices, 3402 tetrahedra). The fine mesh uses 36, 14 and 10 (5415 vertices, 28 728 tetrahedra).

Compare volume-equivalent height $H=V/(\pi R_{\mathrm{tube}}^2)$ and apparent angle with the measurements of [Heshmati and Piri (2014)](https://doi.org/10.1021/la501724y). The apparent angle is obtained from a least-squares axisymmetric spherical-cap fit to the meniscus. It is distinct from the dynamic angle used in the contact-line force. The active launcher uses a quiescent release with no calibrated launch speed.

### 3.3 Thin-film bridge formation

A stationary sphere of radius 5 mm is centred above a substrate of radius 12 mm. Both the gap and the initial film thickness are 0.3 mm. The liquid starts at rest with a small geometric connection to the sphere. The configured initial bridge radius is about 24.495 µm. Gravity is 9.80665 m/s². Use equilibrium and minimum angles of 0°, $L_{\mathrm{Cox}}\approx2.07022$ mm and slip length 2 nm. The substrate and sphere impose no slip away from the contact line. The outer rim is fixed with numerical height 0.5 µm.

| Mesh | Film radial nodes | Through-gap elements | Azimuthal sectors | Vertices | Tetrahedra |
|---|---:|---:|---:|---:|---:|
| Coarse | 96 | 4 | 20 | 11,005 | 52,560 |
| Medium | 128 | 5 | 24 | 20,454 | 101,880 |
| Fine | 160 | 6 | 32 | 38,983 | 199,872 |

All nine bridge runs start from the three meshes saved at $t=0$ in the original calculations. Each resolution uses the same mesh for adaptive, explicit and implicit Cox treatment. At release, several valid triangulations can represent the same geometry. Saving the node coordinates and tetrahedron ordering avoids a platform-dependent choice of diagonals. The archive also preserves the boundary faces, ring and region indices, and meridional triangles.

The launcher verifies the archive against `data/manifest.json`. The bridge driver checks the prescribed geometry, boundary labels, cell orientation and meridional connectivity before computing the initial acceleration and timestep. It initializes the velocity to zero. Subsequent steps rebuild the mesh from the evolving surface. The release files fix the starting discretization. Later mesh changes and floating-point arithmetic can still affect agreement across platforms.

Use `run_benchmark.py` for the full study. A single bridge run with `--mesh-level coarse`, `medium` or `fine` loads the corresponding mesh automatically, as do matching explicit dimensions. Other dimensions use the local mesh generator. Running the bridge driver without mesh options selects the custom 168/6/32 grid. The three publication mesh keys are `ThinFilmBridge_coarse`, `ThinFilmBridge_medium` and `ThinFilmBridge_fine`. Check `case5/mesh_study.json` and each run’s `fast_run_identity.json` for the key, archive SHA-256 digest and mesh counts. The saved initial coordinates and tetrahedra are in `mesh_states/*step0000000_*.npz`.

The reported bridge volume is the connected liquid volume above the original film plane. The film thickness is read from the same free-surface mesh. Compare with [Siekman et al. (2025), *Growth dynamics of capillary bridges*](https://doi.org/10.1063/5.0267643), Fig. 5(a) for volume and Fig. 1(d) for profiles at 10, 100 and 3500 s. The two CSVs in `data/ThinFilmBridge/publication_validation/` contain digitized figure data. Their original filenames and source identifiers retain the archival spelling `siekmann`. Plotting uses the 300 µm series and the original time axis.

For scalar comparisons that report a root-mean-square error, the code linearly interpolates the simulated observable at the reference times inside the recorded interval and computes $\sqrt{\sum_{k=1}^{N}(y_k-y_{\mathrm{ref},k})^2/N}$. The bridge comparison overlays the digitized series and the saved profiles. Its geometric volume correction uses the initial simulated liquid inventory.

## 4. Automatic stops and reproducibility

`BenchmarkProgress` in `time_step_control.py` checks all 17 contact-flow runs after every non-overlapping block of 500 **accepted** steps, starting at release. A run stops when

$$
t_{500k}-t_{500(k-1)} < 0.001\,T_{\mathrm{requested}} .
\tag{4-1}
$$

The minimum advance is **1 ms per block** for capillary rise and **3.5 s per block** for bridge formation. Equality continues. Rejected trials do not count. The wall-clock safeguard applies independently to each contact-flow calculation at the first accepted step at or after four hours of integration. Completion takes priority. Setup, waiting for other workers, independent checks and plotting can add time. On a slower computer the wall limit can be reached sooner in simulated time. Neither rule alters the integration step or the force weights.

A progress limit records a **computational stop**. It is not a criterion for physical instability or convergence. Keep partial curves only over their simulated intervals. The 13 droplet configurations use their computed common grids without this contact-flow stop.

| File in the output directory | What to check |
|---|---|
| `suite_plan.json` | Case, mesh, integration mode, Cox stage, time policy and intended run count |
| `solver_source_freeze/`, `source_manifest.json`, `environment.json` | Source, bundled inputs, checksums, Python and library versions |
| `suite_status.json` | Full horizons, partial results, failures, stop codes, simulated endpoints and plot status |
| `case*/**/mesh_study.json` | Resolved mesh settings and comparison metadata |
| `integration_history.csv` in each run | Accepted interval boundaries, $\theta_\gamma$, $\theta_\mu$ and step size |
| `scalars.jsonl` or `case153_real_mesh_evolution_history.csv` | Accepted observations and contact-line weights where applicable |
| `attempts.jsonl` or `case153_rejected_trials.csv` | Trial history or rejected bridge trials |
| `partial_verification.json` or `publication_verification.json` | Checked partial or full bridge history |
| `Benchmark_results_NeatPlot/` | Comparison figures, with partial trajectories marked and profiles restricted to saved times |

A run records `progress_limit` or `wall_clock_limit` with its accepted step count, block advance, threshold, simulation time and elapsed wall time. The launcher continues with queued jobs. Exit code **0** means all requested horizons and reports completed, **2** means reports include partial trajectories, and **1** indicates an execution or reporting failure. The installation check has its own status. A successful check alone is not a full reproduction.

## 5. Source map

| Files | Role |
|---|---|
| `run_benchmark.py` and `benchmark_data.py` | Prepare and check the study, freeze inputs, dispatch workers, record results |
| `benchmark_case1_d1.py` through `benchmark_case5_thinfilmbridge.py` | Geometry, boundary conditions, mesh series, observables and comparisons |
| `solver.py`, `time_integral.py`, `pressure_mini.py`, `cartesian_factor.py` | Material-mesh driver, coupled acceleration–pressure assembly, stabilization and linear solves |
| `force_heron_native.py`, `force_heron_vectorized.py`, `force_viscous.py`, `force_cox.py`, `force_constraint.py` | Surface forces, viscous stress, contact traction and reaction recovery |
| `time_step_control.py` | Release limits, trial admission, power checks, retries and benchmark stops |
| `mesh_curvature_initialisation.py`, `mesh_remeshing.py`, `velocity_remap_and_mass.py` | Mesh generation, mesh quality, field transfer and mass assembly |
| `mode_observer.py` and `plot_droplet_runs.py` | Droplet measurements and common plotting routines |

The common kernel uses the same force and time-integration conventions across the five benchmarks. The droplet, tube and bridge drivers have distinct mesh-motion, pressure-space and boundary treatments. Legacy identifiers inside the bridge file and its output names refer to code embedded in that file. They require no separate historical project.
