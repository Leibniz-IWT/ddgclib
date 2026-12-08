# Energy-gradient contact-line model for capillary rise: theory

This note documents the discrete three-phase contact-line model implemented
in `cases_dynamic/capillary_rise_energy_grad/`.  It follows the two notes in
this directory (`Three_phase_angles.pdf`, `grok_report.pdf`): the
contact-line force is the **negative gradient of the sharp-interface wetting
energy on the complex**, no contact angle is reconstructed from principal
curvatures, and dynamic contact-angle models enter only through the
contact-line **mobility** (dissipation).

Notation: $\gamma$ liquid-gas tension, $\gamma_{SL}, \gamma_{SV}$ solid
tensions, $\theta$ contact angle through the liquid, $\theta_e$ the
equilibrium (Young) angle with $\gamma\cos\theta_e = \gamma_{SV}-\gamma_{SL}$,
$C$ the contact line, $\mathbf n_w$ the wall normal pointing into the fluid,
$\mathbf m$ the in-wall unit vector normal to $C$ pointing *away* from the
liquid (the advancing direction), $\mathbf N$ the liquid-gas normal pointing
from liquid to gas.

---

## 1. Continuous theory

### 1.1 Sharp-interface wetting energy

For a sharp interface the thermodynamic potential that generates the
contact-line force is

$$
U \;=\; \gamma\,A_{LG} \;+\; (\gamma_{SL}-\gamma_{SV})\,A_{SL} \;+\; \tau\,L_C
\;+\; U_{\text{bulk}}(\text{gravity, pressure}),
\qquad
\gamma_{SL}-\gamma_{SV} = -\gamma\cos\theta_e ,
$$

with $A_{LG}$ the liquid-gas area, $A_{SL}$ the wetted solid area and
$\tau$ a line tension (usually negligible).  The first variation of $U$ with
respect to a virtual displacement $\delta\mathbf x$ of the contact line is
the **unbalanced Young force integrated along $C$**:

$$
\delta U \;=\; -\oint_C \gamma\,\big(\cos\theta_e - \cos\theta_{\text{geom}}\big)\,
\mathbf m\cdot\delta\mathbf x\, \mathrm d s
\quad\Longrightarrow\quad
\mathbf F_C = -\frac{\delta U}{\delta \mathbf x}
= \gamma\,(\cos\theta_e-\cos\theta_{\text{geom}})\,\mathbf m
\ \ [\text{N/m}],
$$

which is Eq. (1) of the note with $\Theta_{\text{Local}}$ replaced by the
geometric angle $\theta_{\text{geom}}$ that the interface actually makes with
the wall.  Two points carry over to the discrete setting:

* $\delta A_{LG}$ produces, at the contact line, the pull of the surface
  along its inward conormal, $\gamma\,\mathbf t_{LG}$ with
  $\mathbf t_{LG}\cdot\mathbf m = -\cos\theta_{\text{geom}}$ and
  $\mathbf t_{LG}\cdot\mathbf n_w = \sin\theta_{\text{geom}}$.  The
  wall-normal part is balanced by the wall reaction; the in-wall part is
  $-\gamma\cos\theta_{\text{geom}}\,\mathbf m$.
* $\delta A_{SL}$ produces $+\gamma\cos\theta_e\,\mathbf m$ (wetting more
  solid lowers the energy when $\theta_e<90^\circ$).

Neither term requires the Gaussian curvature $K$, the mean curvature $H$,
or the principal curvatures.  Gauss-Bonnet,
$\int_{\partial M}k_g\,\mathrm ds = 2\pi\chi - \int_M K\,\mathrm dA$, is only
a consistency check on $\int K\,\mathrm dA$; it is not needed for the force.
This is why the loss of machine precision reported in the note (division of
the integrated $\int H\mathbf N\,\mathrm dA_i$ by a dual area, then
$\kappa_{1,2}=\tfrac12 H \pm\sqrt{(\tfrac12 H)^2-K}$) is avoided altogether:
the boundary term of the *integrated* area gradient **is** the
$\cos\theta_{\text{geom}}$ needed.

### 1.2 Dynamics: energy sets the force, friction sets the rate

Following Qian, Wang and Sheng (GNBC) and its sharp-interface, finite
contact-region form by Fullana, Fricke, Bothe, Zaleski et al. (2024), the
momentum balance of a contact-line control volume is

$$
m_i\,\dot{\mathbf u}_i = \mathbf F_i^{\text{stress}} + \mathbf F_i^{b}
- \zeta\,\ell_i\,\mathbf u_i^{\parallel},
\qquad
\zeta = \beta\,\varepsilon ,
$$

where $\mathbf F^b = -\nabla U$ is the energy-gradient force above, $\beta$
is the Navier friction coefficient, $\varepsilon$ the width of the contact
region (a physical parameter, not a mesh parameter) and $\zeta$ the
contact-line friction coefficient.  For a massless contact line
(quasi-steady) this reduces to the **mobility law**

$$
\zeta\,U_{cl} \;=\; \gamma\,(\cos\theta_e - \cos\theta_d),
$$

which identifies the *dynamic* contact angle $\theta_d$ with the geometric
angle at which the friction balances the unbalanced Young force.  The
Darmstadt group's kinematic evolution equation (Fricke, Köhne, Bothe 2019)
states that the angle changes only through the velocity gradient at the
wall,

$$
\dot\theta_d = (\partial_{\boldsymbol\tau}\mathbf v)\cdot\mathbf n_\Sigma ,
\qquad
\text{flat wall:}\quad 2\,\dot\theta_d = -\big\langle \mathbf n_\Gamma,\,(\nabla\mathbf v)\,\mathbf n_{\partial\Omega}\big\rangle ,
$$

i.e. the angle is a *kinematic consequence* of the contact line and the
adjacent interface moving at different speeds, not an independent
constitutive input.  Section 4 shows how the reduced and discrete models
here reproduce exactly this structure.

---

## 2. Discrete energy and its exact gradient on the complex

Let $X$ be the vertex positions of the liquid-gas surface (a triangulated
open surface in 3D, a polyline in 2D), $C$ its boundary on the wall.  The
discrete energy is

$$
U_h(X) = \gamma\Big[A_{LG}(X) - \cos\theta_{\text{target}}\,A_{SL}(X)\Big] + \tau\,L_C(X),
$$

and the discrete contact-line force on contact vertex $i$ is its exact
gradient with the wall-normal component removed by the wall reaction:

$$
\boxed{\;
\mathbf F_i = -\frac{\partial U_h}{\partial \mathbf x_i}
= -\gamma\,\frac{\partial A_{LG}}{\partial \mathbf x_i}
+ \gamma\cos\theta_{\text{target}}\,\frac{\partial A_{SL}}{\partial \mathbf x_i}
- \tau\,\frac{\partial L_C}{\partial \mathbf x_i},
\qquad
\mathbf F_i^{\parallel} = \mathbf F_i - (\mathbf F_i\cdot\mathbf n_w)\,\mathbf n_w .\;}
$$

### 2.1 Liquid-gas area gradient = integrated mean-curvature vector (ddgclib)

For a triangulated surface the gradient of the total area with respect to
vertex $i$ is the cotangent formula, which on an *open* surface carries a
single cotangent on each boundary edge:

$$
\frac{\partial A_{LG}}{\partial \mathbf x_i}
= \frac12 \sum_{j\in\text{st}(i)\setminus\partial M}(\cot\alpha_{ij}+\cot\beta_{ij})(\mathbf x_i-\mathbf x_j)
+ \frac12 \sum_{k\in\text{st}(i)\cap\partial M}\cot\alpha_{ik}\,(\mathbf x_i-\mathbf x_k)
\;=\; \widehat{H\mathbf N\,\mathrm dA}_i .
$$

This is exactly Eq. (2) of the note, and it is what
`ddgclib._curvatures_heron.hndA_i` (per vertex, Heron form of the cotangent
weights, $w_{ij} = (l_{jk}^2+l_{ik}^2-l_{ij}^2)/(8A_{ijk}) = \tfrac12\cot\theta_k$)
and the vectorised `heron_mean_curvature_vectors(points, faces)` compute,
*including* the one-sided boundary edges.  The conormal pull of the surface
on the contact line is therefore already inside the library operator;
nothing is added at the boundary.  (Sign convention found in the library:
`hndA_i` returns $+\partial A/\partial\mathbf x_i$, the vectorised kernel
returns $-\partial A/\partial\mathbf x_i$; both agree to $10^{-16}$ with an
independent per-triangle gradient $\tfrac12\,\hat{\mathbf n}\times(\mathbf x_k-\mathbf x_j)$,
see `results/static_verification.json`.)

In 2D the surface is a polyline of length $L$, and

$$
\frac{\partial L}{\partial\mathbf x_i} = \mathbf t_{\text{prev}}-\mathbf t_{\text{next}}
\quad(\text{interior}),\qquad
\frac{\partial L}{\partial\mathbf x_0} = -\mathbf t_{\text{next}}
\quad(\text{contact end}),
$$

whose interior part is $-\,$`ddgclib.operators.curvature_2d.integrated_curvature_normal_2d`
(the FTC identity $\int\kappa\mathbf N\,\mathrm ds = \mathbf t_{\text{next}}-\mathbf t_{\text{prev}}$).
The library operator returns zero at a chain end (it needs two interface
neighbours), so the one-sided end term is supplied by the case code.

### 2.2 Wetted-area gradient

The wetted area is the region of the wall on the $-\mathbf m$ side of the
contact polygon.  In developed (unrolled) wall coordinates $(s,z)$, $z$
along `up` and $s$ along the second wall tangent (for the tube $s=R\varphi$),
the trapezoid / shoelace rule gives

$$
A_{SL} = \sigma\sum_k \tfrac12 (z_k+z_{k+1})\,(s_{k+1}-s_k),\qquad
\frac{\partial A_{SL}}{\partial z_i} = \sigma\,\tfrac12(s_{i+1}-s_{i-1}),\quad
\frac{\partial A_{SL}}{\partial s_i} = -\sigma\,\tfrac12(z_{i+1}-z_{i-1}),
$$

with $\sigma=\pm1$ the traversal orientation (chosen so that $A_{SL}>0$).
Writing $\partial A_{SL}/\partial\mathbf x_i = \ell_i\,\mathbf m_i$ defines
the **dual contact-line segment** $\ell_i$ (half the developed distance
between the two neighbours) and the advance direction $\mathbf m_i$.  In 2D
(per unit depth) $\ell_i = 1$ and $\mathbf m_i=$ `up`.  No curvature is
involved; on a flat wall this is the exact planar polygon-area gradient.

### 2.3 Geometric angle as a diagnostic, Young identity

With $\mathbf g_i := -\partial A_{LG}/\partial\mathbf x_i$ (the pull of the
surface, $\gamma\mathbf g_i$ is the line-tension force) define

$$
\cos\theta_{\text{geom},i} := -\frac{\mathbf g_i\cdot\mathbf m_i}{\ell_i},
\qquad
\theta_{\text{geom},i} = \arccos\big(\cos\theta_{\text{geom},i}\big).
$$

Then, **identically** (by construction, verified to $10^{-15}$),

$$
\mathbf F_i^{\parallel}\cdot\mathbf m_i
= \gamma\,\ell_i\,\big(\cos\theta_{\text{target}} - \cos\theta_{\text{geom},i}\big),
$$

the discrete counterpart of Eq. (1) of the note.  The angle is never used
to compute the force; it is *read off* the same two vectors.  Properties:

| property | statement | verified |
|---|---|---|
| exact gradient | $\mathbf F_i = -\partial U_h/\partial\mathbf x_i$ for arbitrary rough meshes (2D chain, 3D cap in a tube, with $\tau$) | FD + Richardson, rel. err. $4\cdot10^{-11}$ (FD limited) |
| planar exactness | planar interface meeting a flat wall at $\theta$: $\cos\theta_{\text{geom}}=\cos\theta$ and $\mathbf F^\parallel=\gamma\ell(\cos\theta_e-\cos\theta)\mathbf m$ to round-off, any $\theta\in(0,\pi)$ | $10^{-16}$ (2D and 3D) |
| translation invariance | $\sum_i \partial A_{LG}/\partial\mathbf x_i = 0$ | $10^{-15}$ |
| curved interfaces | $\theta_{\text{geom}}\to\theta$ at first order in the mesh size (it is the chord angle of the boundary triangles) | rate 1.00 (2D arc), 0.95-0.98 (3D cap, rings spaced along the meridian) |

The planar exactness is the discrete statement of the grok report: for a
planar surface $\mathbf g_i = -\tfrac12\hat{\mathbf n}_{LG}\times(\mathbf x_{i+1}-\mathbf x_{i-1})$
and $\ell_i\mathbf m_i = \tfrac12\mathbf n_w\times(\mathbf x_{i+1}-\mathbf x_{i-1})$,
so $\cos\theta_{\text{geom}} = \hat{\mathbf n}_{LG}\cdot\mathbf n_w$: the
angle between the two discrete normals at the contact edge.  On curved
meshes the first-order error is a *geometric* property of the polyhedral
surface (chord vs tangent), not of the operator; the force remains the exact
gradient of the discrete energy.

---

### 2.4 The contact vertex of the volume-constrained problem: mesh independence

The interior vertices of the meniscus solve the stationarity condition of
the volume-constrained discrete energy $L_h = U_h - \Delta p\,V_h$,

$$
-\gamma_{LV}\frac{\partial A_{LV}}{\partial\mathbf x_i}
+ \Delta p\,\frac{\partial V_h}{\partial\mathbf x_i} = 0 ,
$$

the discrete Young-Laplace law.  The contact vertices belong to the same
discrete problem.  Their wall-parallel generalized force per unit length is

$$
f_i = \frac{1}{\ell_i}\Big(-\frac{\partial U_h}{\partial\mathbf x_i}
+ \Delta p\,\frac{\partial V_h}{\partial\mathbf x_i}\Big)\cdot\mathbf m_i
= f_i^{\text{Young}} + \frac{\Delta p}{\ell_i}\,\frac{\partial V_h}{\partial\mathbf x_i}\cdot\mathbf m_i ,
$$

the unbalanced Young force of Section 3b **plus the pressure jump acting on
the contact vertex's share of the meniscus** (in 2D
$\partial V_h/\partial\mathbf x_i\cdot\mathbf m_i = \Delta x/2$, half the
wall-normal extent of the end segment).  The extra term is $O(h)$ and
vanishes in the continuum, where Young's law is local.  Leaving it out
(`contact_force='energy'`) is what makes a contact-line law first-order
accurate: the end segment is a chord, its direction differs from the
tangent at the wall by half its turning angle, and the mobility law then
regulates the chord instead of the meniscus.  Keeping it
(`contact_force='constrained'`, the default) needs no angle and no
curvature reconstruction; it is the natural boundary condition of the
discrete variational problem.  (A finite-element weak form has it
automatically, because the test function of the contact node also weights
the pressure term; a mobility law for a massless contact vertex, or a
dual-cell scheme that moves the contact vertex kinematically, has to add
it.)

**Exact global balance.**  The discrete surface energy is translation
invariant, $\sum_i\partial A_{LV}/\partial\mathbf x_i = 0$, and
$\sum_i\partial V_h/\partial\mathbf x_i\cdot\mathbf e_{up} = A_{cs}$
exactly.  Summing the stationarity conditions of all vertices along the
tube axis gives, for every mesh,

$$
\sum_c f_c\,\ell_c \;=\; \Delta p\,A_{cs} + (\gamma_{SV}-\gamma_{SL})\,P_h ,
\qquad P_h = \sum_c\ell_c .
$$

At rest ($f_c = 0$) the capillary pressure of the discrete meniscus is
therefore exactly $(\gamma_{SV}-\gamma_{SL})P_h/A_{cs}$, Jurin's law, on
any mesh; with a friction law per unit line length it is
$-\Delta p = \big[(\gamma_{SV}-\gamma_{SL})P_h - \sum_c f_c(U_c)\ell_c\big]/A_{cs}$,
the relation the mesh-free models (Levels A, B) use.  The column thus
sees the mesh only through the discrete perimeter-to-area ratio $P_h/A_{cs}$:
exact in the 2D slit, second order for the inscribed polygon of the 3D
tube.  This is the statement behind the measured mesh independence
(Section 5 and README Section 6): 2D, 4 to 48 segments, column height
during the rise within $5\times10^{-5}$ of the finest mesh; 3D, 3 to 8
rings, within $9\times10^{-5}$ (with the two choices below; 0.36 % to
0.04 %, second order, without them), against 7 % to 0.5 % and 3.3 % to
1.4 % (first order) without the term.
`MeniscusRise.global_balance_residual()` monitors the identity.  The angle
of the end segment remains mesh dependent (49.8° at 4 segments, 35.4° at
48 for a meniscus whose force-equivalent angle is 34.1°), which
is why it is not used.

**Two choices that make the tube exact as well.**  The balance is a sum
of *axial* force components, and it contains the mesh through $P_h/A_{cs}$.

* *Degree of freedom of a contact vertex.*  In a vertical tube or slit a
  contact vertex slides along the wall generator through it.  The Onsager
  balance for that degree of freedom is
  $\Phi^{-1}(u_c)\,\ell^z_c = (\mathbf F_c + \Delta p\,\partial V_h/\partial\mathbf x_c)\cdot\mathbf e_{up}$
  with $\ell^z_c = \partial A_{SL}/\partial z_c$ (`contact_dof='axial'`,
  default).  Moving the vertex along $\mathbf m_c$, the wall tangent normal
  to the *discrete* contact line (`'normal'`, needed for general walls), is
  the same thing when the discrete line is level (2D, axisymmetric meshes)
  but differs at second order when it is not (hexagonal rings), and then
  the sum of the axial components no longer closes.
* *Boundary polygon.*  With $N$ boundary vertices at azimuthal spacings
  $\Delta\varphi_k$ on the radius $R_w$ the developed wetted perimeter is
  $2\pi R_w$ and the cross-section is $\tfrac12R_w^2\sum_k\sin\Delta\varphi_k$.
  Placing them on $R_w = 2\pi R/\sum_k\sin\Delta\varphi_k$ gives
  $P_h/A_{cs} = 2/R$ exactly (`perimeter_consistent=True`, default): the
  discrete tube has the hydraulic ratio of the physical one.  On the tube
  radius itself (inscribed polygon) the ratio is off at second order.

**Self-comparison without data** (`run_self_comparison.py`; no experiment
and no reference model, only the method against itself on different
meshes).

*Equilibrium.*  The stationarity conditions of the discrete model are
solved by Newton iteration on each mesh.  Mean column height
$h = V_h/A_{cs}$ at equilibrium, water-like properties, $\theta_e$ = 10°:

| | meshes | vertices | spread of $h_{eq}$, (max − min)/mean | largest deviation from the exact Jurin height |
|---|---|---|---|---|
| 2D slit | 2 to 256 segments | 3 to 257 | $4.7\times10^{-16}$ | $3.3\times10^{-16}$ |
| 3D tube, hexagonal rings | 1 to 16 rings | 7 to 817 | $1.2\times10^{-15}$ | $6.7\times10^{-16}$ |
| 3D tube, polar mesh | 1 to 16 rings | 7 to 1537 | $8.3\times10^{-16}$ | $6.7\times10^{-16}$ |
| 3D, all vertex components free | 1 to 4 rings | 7 to 61 (hexagonal), 7 to 97 (polar) | $3.5\times10^{-16}$ | $3.3\times10^{-16}$ |

The equilibrium height is the same number to the last bits of a double on
three vertices and on a thousand, and it is the exact height of the
continuous problem.  What does depend on the mesh at equilibrium is
everything local: the angle of the end segment (60.5° on 2 segments,
10.3° on 256, for $\theta_e$ = 9.99°) and the height of the contact line
itself (second order).  Controls: with the boundary on the tube radius the
height is off by 21 %, 4.7 %, 2.0 %, 1.1 %, 0.50 %, 0.28 %, 0.13 %, 0.07 %
(1 to 16 rings, second order) while still equal to its own
$(\gamma_{SV}-\gamma_{SL})P_h/(\rho gA_{cs})$ to $3\times10^{-16}$; with
`contact_dof='normal'` on hexagonal rings it is off by $3\times10^{-4}$ to
$7\times10^{-6}$.  (For large 3D meshes the Newton solve uses the axial
vertex components only: a triangulated surface has tangential sliding
modes that make the full system ill-conditioned; the balance needs only
the axial stationarity, and the full solve agrees where it converges.)

*Transient.*  The rise from rest (three-interface law, quasi-static
meniscus) is not exact: the kinematic link between the contact-line speed
and the column speed goes through the shape of the polyhedral cap.
Largest difference to the 32-segment run over the whole rise, in units of
the exact equilibrium (Jurin) height: $7.5\times10^{-4}$ (2 segments), $3.6\times10^{-4}$ (3),
$2.0\times10^{-4}$ (4), $4.6\times10^{-5}$ (8), $3.3\times10^{-5}$ (16):
second order down to the level of the time integration.  3D:
$8.9\times10^{-4}$ (1 hexagonal ring, 7 vertices), $2.1\times10^{-4}$ (2 rings),
$5.0\times10^{-5}$ (4 rings) against 8 rings.

---

## 3. Dynamic contact-angle models: one abstraction, two forms

Every model in `src/_contact_angle_models.py` implements

* the **forward form** $\theta_d(U)$ used by Washburn-type reduced models
  ($P_{cap} = 2\gamma\cos\theta_d(\dot h)/R$), and
* the **inverse / mobility form** $U_{cl}(\theta_{\text{geom}})$ used by
  sharp-interface solvers, where the geometric angle is *measured* on the
  mesh from the energy gradient and the model returns the contact-line
  speed.  A generic numerical inversion is provided; closed forms are used
  where they exist.

$U>0$ is advancing (wetted area grows), $\mathrm{Ca} = \mu U/\gamma$.

| registry key | forward $\theta_d(U)$ | inverse $U(\theta)$ | parameters |
|---|---|---|---|
| `static` | $\theta_e$ | penalty $\gamma(\cos\theta_e-\cos\theta)/\zeta_{\text{num}}$ | $\zeta_{\text{num}}$ (numerical) |
| `experimental` | $\theta_{\exp}(t)$ (measured CA) | penalty with $\theta_{\exp}(t)$ | data, $\zeta_{\text{num}}$ |
| `linear-friction` (`gnbc`, `mkt-linear`) | $\arccos\big(\cos\theta_e-\zeta U/\gamma\big)$ | $\gamma(\cos\theta_e-\cos\theta)/\zeta$ | $\zeta=\beta\varepsilon$ [Pa s] |
| `cox-voinov` | $\big(\theta_e^3 + 9\,\mathrm{Ca}\ln(L/\lambda)\big)^{1/3}$ | $\dfrac{\gamma}{\mu}\dfrac{\theta^3-\theta_e^3}{9\ln(L/\lambda)}$ | $\ln(L/\lambda)$ |
| `kistler` | $f_H\big(\mathrm{Ca}+f_H^{-1}(\theta_e)\big)$ | $\dfrac{\gamma}{\mu}\big(f_H^{-1}(\theta)-f_H^{-1}(\theta_e)\big)$ | none |
| `blake-mkt` | $\arccos\Big(\cos\theta_e - \dfrac{2k_BT}{\gamma\lambda^2}\operatorname{asinh}\dfrac{U}{2K_0\lambda}\Big)$ | $2K_0\lambda\sinh\dfrac{\gamma\lambda^2(\cos\theta_e-\cos\theta)}{2k_BT}$ | $K_0,\lambda,T$ |
| `mkt-energy` (Section 3b) | derived from the force law | $2K_0\lambda\sinh\dfrac{f\lambda^2}{2k_BT}$ with $f$ the unbalanced Young force, $K_0$ from the three energies | $\gamma_{LV},\ \gamma_{SV}-\gamma_{SL},\ \mu,\rho,M,\lambda,T$ (none fitted) |

with the Hoffman function
$f_H(x)=\arccos\!\big\{1-2\tanh\big[5.16\,(x/(1+1.31x^{0.99}))^{0.706}\big]\big\}$.

The linear friction law is the quasi-steady contact-region GNBC of the
Darmstadt/Paris group ($\zeta=\beta\varepsilon$), the linear molecular
kinetic theory, and Lunowa et al.'s $\cos\theta_d = \cos\theta_s - \eta\,\mathrm{Ca}\,v$
in dimensional form.  It is the only model for which the mobility form is
*literally* the discrete force balance of Section 2:

$$
\zeta\,\ell_i\,U_{cl,i} = \mathbf F_i^{\text{young}}\cdot\mathbf m_i,
\qquad
\mathbf F^{\text{young}} = -\partial U_h/\partial\mathbf x\ \text{ at }\ \theta_{\text{target}}=\theta_e ,
$$

(verified to $10^{-15}$ in every step of the discrete solver).  Cox-Voinov
and Kistler are hydrodynamic / empirical closures for the *same* quantity
(the dissipation near the line) with a non-linear friction; using their
inverse form in a sharp-interface solver is the "free angle" approach of
Fullana et al.: the angle is reconstructed from the geometry, the model
only converts it into a contact-line speed.

---

## 3b. Angle-free formulation: three energies, no angle

The wetting energy of Section 1 is a sum of three interfacial energies
and a line energy,

$$
U = \gamma_{LV}A_{LV} + \gamma_{SL}A_{SL} + \gamma_{SV}A_{SV} + \tau L_C,
\qquad A_{SL}+A_{SV} = A_S = \text{const},
$$

so that, up to a constant, $U = \gamma_{LV}A_{LV} - (\gamma_{SV}-\gamma_{SL})A_{SL} + \tau L_C$.
Section 2 wrote the second coefficient as $\gamma_{LV}\cos\theta_{\text{target}}$.
That substitution is Young's equation used as a *definition*, and it is
the only place an angle ever entered the force.  Without it, the discrete
force on a contact vertex is the sum of three tensions, each with its own
energy:

$$
\mathbf F_i = -\frac{\partial U_h}{\partial\mathbf x_i}
 = \gamma_{LV}\,\mathbf g_i + (\gamma_{SV}-\gamma_{SL})\,\ell_i\mathbf m_i
 - \tau\,\frac{\partial L_C}{\partial\mathbf x_i},
$$

with $\mathbf g_i = -\partial A_{LV}/\partial\mathbf x_i$ the integrated
mean-curvature vector of the liquid-vapour surface (one-sided boundary
edges included, Section 2.1) and $\ell_i\mathbf m_i = \partial A_{SL}/\partial\mathbf x_i$
the wetted-area gradient (Section 2.2).  Its wall-parallel component per
unit length of contact line,

$$
f_i = \frac{\mathbf F_i\cdot\mathbf m_i}{\ell_i}
 = \gamma_{LV}\,\frac{\mathbf g_i\cdot\mathbf m_i}{\ell_i} + (\gamma_{SV}-\gamma_{SL}),
$$

is the discrete **unbalanced Young force**.  In the continuum limit
$\mathbf g_i/\ell_i\to\mathbf t_{LV}$, the unit tangent of the liquid-vapour
interface at the line, and $f = \gamma_{LV}\,\mathbf t_{LV}\cdot\mathbf m + \gamma_{SV}-\gamma_{SL}$
is the classical line force balance.  Equilibrium $f=0$ *is* Young's
equation, $\gamma_{SV}-\gamma_{SL} = \gamma_{LV}\cos\theta_e$ with
$\cos\theta_e = -\mathbf g\cdot\mathbf m/\ell$ (Section 2.3): the angle is
an output of the balance, the rotation of the tension $\gamma_{LV}\mathbf g/\ell$
relative to the wall, not an input.  The wall-normal part of
$\mathbf F_i$ is the reaction of the wall, as before.

**Mobility in force form.**  The (massless, over-damped) contact line
responds to $f$ through a force law $U_{cl} = \Phi(f)$:

| model | $\Phi(f)$ |
|---|---|
| linear friction | $f/\zeta$ |
| molecular-kinetic (Blake-Haynes) | $2K_0\lambda\sinh\big(f\lambda^2/2k_BT\big)$ |
| Cox-Voinov, Kistler (angle laws by construction) | through the exact Young map $\cos\theta_{\text{geom}} = \cos\theta_e - f/\gamma_{LV}$ |

Every model exposes `contact_line_speed_from_force(f)`.  The Level C
solver (`mobility='force'`, the default) and the full driver
(`--contact-mode mobility`) feed $f_i = \mathbf F_i\cdot\mathbf m_i/\ell_i$
evaluated with the equilibrium energies; in the code
`cos_theta_target = cos_theta_e` is literally $(\gamma_{SV}-\gamma_{SL})/\gamma_{LV}$,
so the existing `contact_line_force` is reused unchanged.  For linear
friction the force form and the angle form give the same trajectory to
$10^{-12}$ (test); for the molecular-kinetic law the force form is the
native one.

**Closing the kinetics with the same three energies.**  The force law of
the molecular-kinetic theory needs $K_0$ and $\lambda$.  Blake & De
Coninck split the activation free energy per site into a viscous and a
solid-liquid part, eliminate the viscous part with Eyring's viscosity
$\mu = (h/v_m)\exp(\Delta G_{\text{vis}}/k_BT)$, and take the solid-liquid
part as the work of adhesion over one site, $\lambda^2 W_a$, with
$W_a = \gamma_{LV}+\gamma_{SV}-\gamma_{SL}$ (Dupré):

$$
K_0 = \frac{k_BT}{\mu\,v_m}\exp\!\left(-\frac{\lambda^2W_a}{k_BT}\right),
\qquad v_m = \frac{M}{\rho N_A},
\qquad
\zeta_{\text{lin}} = \frac{k_BT}{K_0\lambda^3}
 = \mu\,\frac{v_m}{\lambda^3}\exp\frac{\lambda^2W_a}{k_BT}.
$$

Registry key `mkt-energy`
(`MolecularKineticEnergy(gamma_lv, delta_gamma, mu, rho, molar_mass, lam, T)`).
Inputs are the three energies (as $\gamma_{LV}$ and
$\gamma_{SV}-\gamma_{SL}$, or $W_a$), the bulk fluid properties and one
molecular constant $\lambda$; $\theta_e$, $\theta_d(U)$ and $\zeta$ are
derived.  Temperature: as published the factor
$\exp(\lambda^2W_a/k_BT)$ is an Arrhenius law, but the one measured
temperature series (Blake & Batts 2019, DBP on PET, 15-55 °C) has
$\zeta/\mu$ constant within 3 % where that law predicts a drop by a
factor 3.  The solid-liquid factor is a constant of the pair; the model
therefore takes an optional reference state (`T_ref`, `W_a_ref`) at which
the factor is evaluated once, and temperature then enters through
$\mu(T)$, $\rho(T)$ and the $k_BT$ of the sinh law only
([ZETA_SCALING.md](ZETA_SCALING.md) Section 4.2).  When $\gamma_{SV}-\gamma_{SL}$ is not taken from a measured
static angle it follows from a combining rule for the surface-energy
components of solid and liquid (`work_of_adhesion_fowkes`, Owens-Wendt:
$W_a = 2(\sqrt{\gamma_s^d\gamma_l^d}+\sqrt{\gamma_s^p\gamma_l^p})$), and
the whole chain from tabulated energies to the contact-line speed on the
complex contains no angle.  Zero-fit results for the nine datasets are in
[ZETA_SCALING.md](ZETA_SCALING.md) Section 3.1
(`run_mkt_energy_prediction.py`).

---

## 3c. Three interfaces, each with its own energy and its own dissipation

The energy fixes the force; it says nothing about the rate.  Section 3b
closes the rate with one law for the line, calibrated by one coefficient
$\zeta$ that the molecular-kinetic theory attributes to the adhesion of
the liquid to the solid.  In the energy formulation the contact vertex is
the place where *three* interfaces are made or destroyed, at rates that
follow from the complex when the vertex moves with speed $U$ along
$\mathbf m$:

$$
\frac{\dot A_{SL}}{\ell} = U,\qquad
\frac{\dot A_{SV}}{\ell} = -U,\qquad
\frac{\dot A_{LV}}{\ell} = \frac{1}{\ell}\frac{\partial A_{LV}}{\partial\mathbf x}\cdot\mathbf m\,U = c\,U,
\qquad c = -\frac{\mathbf g\cdot\mathbf m}{\ell},
$$

$c$ being the wall-parallel component of the unit liquid-vapour tension.
Give each interface a rate-dependent energy at the line (a surface
dilatational viscosity of the freshly made or destroyed interface),

$$
\gamma_k^{\text{dyn}} = \gamma_k + \zeta_k\,\frac{\dot A_k}{\ell},
\qquad k\in\{SL,\,SV,\,LV\},
$$

and insert the three dynamic energies in the force of Section 3b.  The
wall-parallel balance becomes

$$
f = \big(\zeta_{SL}+\zeta_{SV} + \zeta_{LV}\,c^2\big)\,U ,
\qquad c = \frac{(\gamma_{SV}-\gamma_{SL}) - f}{\gamma_{LV}},
$$

with $f$ the unbalanced Young force of the equilibrium energies.  The same
law follows from Onsager's principle with the Rayleigh function
$\Phi_R = \tfrac{\ell}{2}\sum_k\zeta_k(\dot A_k/\ell)^2$,
$\partial\Phi_R/\partial U = f\ell$.  Registry key `three-interface`
(`InterfaceRateDissipation(gamma_lv, delta_gamma, mu, zeta_s, zeta_lv, lv_law)`).

* $c$ is obtained from the energies and the force, not from an angle.
* $\zeta_{SL}$ and $\zeta_{SV}$ act as a sum, $\zeta_s$, for a rigid wall
  and one direction of motion.  They separate between advancing and
  receding motion (hysteresis) or on a pre-wetted solid; the rise data are
  advancing only.
* $\zeta_{LV}=0$ is the linear friction law; the free-energy closure of
  Section 3b can supply $\zeta_s$.
* A second liquid-vapour law, `lv_law='wedge'`, replaces $c^2$ by
  $c/\sqrt{1-c^2}$: the viscous dissipation of the liquid wedge next to
  the line with $\zeta_{LV}=3\mu\ln(L/\lambda)$ (de Gennes 1985).  With
  $\zeta_s$ from the molecular-kinetic theory this is the combined
  molecular-hydrodynamic model (Petrov & Petrov 1992; Brochard-Wyart & de
  Gennes 1992) in force form.
* The dynamic Young equation with rate-dependent interfacial tensions is
  the structure of Shikhmurzaev's interface-formation model (Blake &
  Shikhmurzaev 2002, Eq. 7); here the rate dependence is the simplest
  linear one and is attached to the area rates of the complex.

What the rise curves can and cannot say about the split between the
channels is in [ZETA_SCALING.md](ZETA_SCALING.md) Section 4.3
(`run_three_interface_fit.py`).

---

## 4. Three levels of capillary-rise model

All levels integrate the same reduced column momentum balance (Poiseuille
drag, plug inertia; $R$ tube radius, or the matched 2D slit $a=R/2$,
$\mu_2=\tfrac23\mu$ with identical dynamics):

$$
\rho\,(h\ddot h + \dot h^2) = P_{cap} - \rho g h - \frac{8\mu h\dot h}{R^2}.
$$

**Level A: Washburn + model.** $P_{cap} = 2\gamma\cos\theta_d(\dot h,t)/R$.
The literature route: the angle is a function of the column speed.

**Level B: lumped meniscus, angle as a state.** The meniscus is a
quasi-static spherical cap of angle $\theta$; its curvature gives
$P_{cap}=2\gamma\cos\theta/R$, the contact line moves with the mobility
law $U_{cl}=U_{cl}(\theta)$, and the cap kinematics
$h_{cl} = h + R f(\theta)$ (with $f$ the cap void volume over $\pi R^3$)
close the system:

$$
\dot\theta = \frac{U_{cl}(\theta) - \dot h}{R\,f'(\theta)} .
$$

This is the 0-D version of the Fricke-Köhne-Bothe kinematic equation: the
angle changes because the contact line and the bulk interface move at
different speeds.  For a prescribed angle ($U_{cl}$ infinite mobility) it
reduces to Level A; for every velocity-dependent model Levels A and B agree
to $10^{-4}$ in $h(t)$ on all nine datasets (`results/reduced_comparison.json`).

**Level C: discrete meniscus with the energy-gradient contact line.**
Interface vertices $X$ (2D chain, 3D triangulated disk on hex rings) and the
column speed $U$ are the state; $h = V(X)/A_{cs}$.  Interior vertices are
advected with the column and relax over-damped to the discrete Young-Laplace
balance,

$$
\dot{\mathbf x}_i = U\,\mathbf e_z + M\Big(-\gamma\frac{\partial A_{LG}}{\partial\mathbf x_i} + \Delta p\,\frac{\partial V}{\partial\mathbf x_i}\Big),
$$

with $\Delta p = p_{liq}-p_{gas}$ the Lagrange multiplier that enforces the
volume-rate constraint $\dot V = A_{cs}U$ exactly (closed form).  Because
$\sum_{\text{all }i}\partial V/\partial z_i = A_{cs}$ exactly, the multiplier
splits into the Young-Laplace least-squares pressure and a mismatch term
linear in the column speed,

$$
\Delta p = \Delta p_{YL} + K\,U - K_{cl},\qquad
\Delta p_{YL} = \gamma\frac{\sum_i \partial_iV\cdot\partial_iA}{\sum_i|\partial_iV|^2},\quad
K = \frac{\sum_c \partial_cV\cdot\mathbf e_z}{M\sum_i|\partial_iV|^2},\quad
K_{cl} = \frac{\sum_c \partial_cV\cdot\dot{\mathbf x}_c}{M\sum_i|\partial_iV|^2},
$$

so that $\Delta p\to\Delta p_{YL}$ (the physical capillary pressure) when
the contact line and the column move together.  The column momentum
balance is advanced implicitly in $U$ for the Poiseuille drag, the
$\rho U^2$ term and the coupling $K$; for glycerol the drag rate
$8\mu/(\rho R^2)\approx 2.6\cdot10^4\,\mathrm{s^{-1}}$ and $K$ both exceed
$1/\mathrm dt$ at the relaxation step of a 1000 s window, and an explicit
update diverges.  Contact vertices move along the wall with the mobility
law evaluated at their own discrete geometric angle,

$$
\dot{\mathbf x}_c = U_{cl}\big(\theta_{\text{geom},c}\big)\,\mathbf m_c ,
$$

and the column is driven by $P_{cap} = -\Delta p$.  The mobility $M$ is
chosen from a relaxation time $\tau_{\text{relax}} = (t_{end}-t_0)/n_{\text{relax}}$
of the lowest meniscus mode so that the meniscus is quasi-static on the
rise time scale; the explicit step is limited by $M\gamma\sum_j|w_{ij}|$
(3D) or $M\gamma/h$ (2D) and by the contact-line CFL.  Splitting the rigid
advection $U\mathbf e_z$ from the relaxation is essential: a pure relaxation
would need an artificial drag $U/M$ to translate the meniscus at the rise
speed, which biases $\Delta p$ by $O(U/(M\,\mathrm dA))$.

Diagnostics recorded every step: the Young-Laplace residual
$\|{-\gamma\partial A}+\Delta p\,\partial V\|/\|\gamma\partial A\|$ (how
quasi-static the meniscus is), the energy-gradient closure
$|\dot U_h - \sum_i \partial_iU_h\cdot\dot{\mathbf x}_i|/|\cdot|$ (chain-rule
consistency of the discrete gradients, $\sim10^{-8}$), the linear-friction
identity above, and the agreement between the vectorised and the per-vertex
ddgclib operators ($10^{-16}$).

---

## 4b. Coupling to the weakly compressible Lagrangian solver

The full single-phase driver (`capillary_rise_2D_dynCA.py`) represents
the liquid as Lagrangian parcels with an EOS pressure $p = K(\rho/\rho_0-1)$
on barycentric dual cells and the face-averaged pressure flux
$-\tfrac12(p_i+p_j)\mathbf A_{ij}$ of `ddgclib.operators.stress`.  Two
case-local pieces connect the contact-line model to it (both opt-in
flags, defaults unchanged):

**Discrete Young-Laplace pressure condition on the surface half-cells.**
The static check (`run_free_surface_static_check.py`) shows that on a
truncated barycentric half-cell the production pressure force is exactly
$p\,\mathbf A_{\text{open},i}$ with $\mathbf A_{\text{open},i} = \tfrac12 R_{90}(\mathbf x_{i+1}-\mathbf x_{i-1})$
the free-surface vector area (closure of the operator's faces to
$4\cdot10^{-15}$).  The pressure for which the half-cell's normal force
balance with the exact length gradient is satisfied identically is

$$
p_i^{YL} = -\frac{\mathbf F^{st}_i\cdot\mathbf A_{\text{open},i}}{|\mathbf A_{\text{open},i}|^2},
\qquad \mathbf F^{st}_i = \gamma(\mathbf t_{\text{next}}-\mathbf t_{\text{prev}}),
$$

a ratio of two integrated quantities on the same dual segment (no
pointwise curvature; on a uniformly sampled circle with turning angle
$\Delta\varphi$ per segment it equals $-\gamma/(R\cos(\Delta\varphi/2))$,
the exact equilibrium pressure of the inscribed polygon, second-order
close to $-\gamma/R$).  With `--surface-bc yl` the surface cell density is prescribed
as $\rho(p_i^{YL})$ each step (the free-surface analogue of the
hydrostatic "dummy-particle" wall film), turning the surface pressure
into a Dirichlet condition instead of a floating acoustic degree of
freedom; the tangential residual of $\mathbf F^{st}$ stays in the
momentum equation.  On a static circular arc the remaining imbalance is
the second-order polygon effect (3 % at 8 cells across the slit).

**Mobility-law contact line.**  With `--contact-mode mobility` the two
contact vertices move along the wall with
$U_{cl}=$ `model.contact_line_speed`$(\theta_{\text{geom}})$, the angle
read from the discrete energy gradient of the chain (Section 2), instead
of being slaved to a prescribed angle.  No vertex mass is involved, so
the "finite line force on a vanishing mass" objection of the earlier
campaign does not arise.

**Density diffusion (optional, `--delta-diff`).**  A gradient-corrected,
pairwise-antisymmetric mass flux across the dual faces,
$\dot m_i = \sum_j \delta c_0 |\mathbf A_{ij}|\,[(\rho_j-\rho_i) - \tfrac12(\nabla\rho_i+\nabla\rho_j)\cdot\mathbf d_{ij}]$
with $\nabla\rho$ the library's integrated gradient, damps grid-scale
acoustic density noise while vanishing exactly on linear density fields
(hydrostatic equilibrium preserved to round-off) and conserving mass
exactly.  It turned out not to be needed once the root cause below was
fixed, and is kept as a documented option.

**Acoustic-Riemann pressure flux (optional, `pressure_flux='acoustic-riemann'`,
library method axis).**  The centred flux $-\tfrac12(p_i+p_j)\mathbf A_{ij}$ is
the exact volume gradient at uniform pressure but has no dissipation; the
Lagrangian Godunov contact pressure

$$
p^*_{ij} = \tfrac12(p_i+p_j) - \tfrac12\,\bar\rho_{ij}\,\bar c_{ij}\,(\mathbf u_j-\mathbf u_i)\cdot\hat{\mathbf n}_{ij},
\qquad \mathbf F^p_{ij} = -p^*_{ij}\mathbf A_{ij},
$$

is pairwise antisymmetric (momentum conserving), identical to the
centred flux for rigid translation and for tangential velocity jumps,
and damps normal velocity jumps (the acoustic velocity mode), at the
price of a numerical bulk viscosity of order $\rho c|\mathbf d_{ij}|$ on
compressive modes.  Registered as `pressure_flux_methods` in
`ddgclib.operators.stress` and as the `pressure_flux` axis of
`ddgclib.methods`; the density diffusion is the `density_diffusion` axis.

**Diagnosis of the "free-surface compression pathology".**  A
quiescent test (no flow, no capillary drive) must give a machine-precision
static column; the driver instead produced $\pm1800$ Pa pressure noise
and 1.5 m/s velocities within a thousand steps, with or without
remeshing, independent of the sound speed and of every surface
treatment.  A re-implementation of the same loop without the mesh
maintenance stayed quiet (2 Pa), and a per-step force decomposition of
the most accelerated vertex showed a surface-tension force of $0.7\gamma$
on a supposedly flat surface: the driver's orphan cleanup (merge every
vertex with two or fewer neighbours) had deleted the two top corner
vertices of the structured strip at step 0, leaving a surface chain
with a permanent 45-degree kink at each wall and a contact vertex slaved
from one row below.  Exempting domain-boundary vertices from the cleanup
removes the instability at its source (quiescent noise 2-7 Pa).  The
lesson for the library: the quiescent zero-force test is the first
diagnostic for any Lagrangian mesh driver, and every maintenance
operation needs an invariant check on the boundary topology.

---

## 5. What is exact, what converges, what is modelled

* **Exact (round-off):** $\mathbf F_i=-\partial U_h/\partial\mathbf x_i$;
  the Young identity $\mathbf F^\parallel\cdot\mathbf m=\gamma\ell(\cos\theta_{\text{target}}-\cos\theta_{\text{geom}})$;
  the geometric angle and force on planar interfaces; the equivalence of
  the GNBC mobility law and the discrete force balance.
* **Exact on every mesh (round-off), with the constrained contact force
  of Section 2.4:** the global balance
  $\sum_cf_c\ell_c=\Delta pA_{cs}+(\gamma_{SV}-\gamma_{SL})P_h$ and with it
  the equilibrium (Jurin) column height of the discrete model, identical
  on all meshes from 3 to 1537 vertices to $10^{-15}$ and equal to the exact
  value (2D; 3D with the perimeter-consistent boundary and the axial
  contact degree of freedom).
* **Second-order convergent:** the column height during the rise in the 3D
  tube (through the perimeter-to-area ratio of the boundary polygon and
  the shape of the polyhedral cap); in the 2D slit the transient is mesh
  independent to a few $10^{-5}$ from 4 segments on.
* **First-order convergent, and therefore not used:** the angle
  $\theta_{\text{geom}}$ of the end segment of a curved polyhedral meniscus
  (a chord).  With the surface-energy-only contact force
  (`contact_force='energy'`) this error enters the dynamics and the rise
  curve converges at first order (`fig/meniscus_convergence.png`, the
  state of the first results); no curved reconstruction is needed to
  remove it.
* **Modelled:** the dissipation ($\zeta$, $\ln L/\lambda$, ...).  On the
  nine Heshmati-Piri / Lunowa datasets a single fitted $\zeta$ per fluid
  and radius reproduces $h(t)$ to normalised L2 $1$-$3\cdot10^{-4}$, as
  well as the measured $\theta(t)$ forcing itself, with
  $\zeta\approx 0.03$-$0.05$ Pa s (water), $0.15$ Pa s (soltrol) and
  $86$-$91$ Pa s (glycerol); Cox-Voinov with fitted $\ln(L/\lambda)$
  reaches $3$-$30\cdot10^{-3}$, Kistler (no parameter) $5$-$60\cdot10^{-3}$,
  the static angle $2$-$13\cdot10^{-2}$.

---

## 6. Mapping to ddgclib

| quantity | ddgclib / hyperct code used | note |
|---|---|---|
| $\partial A_{LG}/\partial\mathbf x_i$ (3D) | `ddgclib._curvatures_heron.heron_mean_curvature_vectors` | returns $-\partial A/\partial\mathbf x$; sign fixed in the wrapper |
| same, per vertex on a `Complex` | `ddgclib._curvatures_heron.hndA_i(v, HC=HC)` with `hyperct.ddg.connect_and_cache_simplices` | returns $+\partial A/\partial\mathbf x$; cross-check only (slow) |
| $\partial L/\partial\mathbf x_i$ interior (2D) | `ddgclib.operators.curvature_2d.integrated_curvature_normal_2d` | zero at chain ends; one-sided end term added in the case |
| model registry | `ddgclib.operators._registry.MethodRegistry` | keys in Section 3 |
| wetted-area gradient, wall geometry, contact-line force, reduced models, meniscus solver | case code (`src/`) | candidates for `ddgclib/operators/contact_line.py` |

Not used: `ddgclib.dynamic_integrators`, `operators.stress`,
`multiphase`, EOS, `hyperct.remesh`.  The existing full-Lagrangian
`cases_dynamic/capillary_rise/capillary_rise_2D_dynCA.py` driver accepts
the new models through `--ca-model` (the model replaces the measured CA(t)
in the contact pull and the kinematic slaving); its known free-surface
pathology is unchanged by this, see `README.md`.

---

## 7. Provenance: what is taken from the literature and what is new here

Written 2026-10-01 for a possible publication.  "Read" means the paper is
in `lit/` and the statement was checked against it; "cited" means the
reference exists (Crossref-verified) but its content is quoted from
general knowledge and **must be re-read before a novelty claim is made**.

**Taken from the literature (not ours).**

| ingredient | source | status |
|---|---|---|
| wetting energy $U = \gamma_{LV}A_{LV}+\gamma_{SL}A_{SL}+\gamma_{SV}A_{SV}$ (+ line tension), Young and Young-Dupré equations | Young 1805, Dupré, Gibbs; de Gennes 1985 | textbook |
| contact-line force as $-\nabla U$, three-phase balance as a force/line-tension balance, no $K/H$ angle reconstruction | Endres 2026 note (`Three_phase_angles.pdf`), literature synthesis in `grok_report.pdf` | project-internal idea, starting point of this case |
| gradient of a triangulated area = cotangent / integrated mean-curvature vector | Pinkall & Polthier 1993; Meyer et al. 2003; ddgclib `heron_mean_curvature_vectors`, `hndA_i` | cited; operators are library code |
| discrete surface energy with wall (contact) energies minimised by its exact gradient, statics | Brakke 1992, *The Surface Evolver* | cited |
| three-energy interface functional $\int\gamma + \int\gamma_{s+} + \int\gamma_{s-}$, its shape derivative as the contact-line force $(\gamma_{s-}-\gamma_{s+})\mathbf m_s$, static angle *derived* from it, weak form without any angle (their Eqs. 75-81, 87-90, 103) | Buscaglia & Ausas 2011 (`lit/Buscaglia2011.pdf`, level-set finite elements) | **read. This is the same continuum model as Sections 1 and 3b; the angle-free three-energy force is theirs at the continuum / weak-form level** |
| localized dissipation at the contact line, $F=\gamma(\cos\theta_S-\cos\theta)=\zeta V$ added to that weak form (their Eqs. 92-98, 101-103); without it the continuum problem has $\theta\equiv\theta_S$ and any "dynamic angle" is a mesh-dependent artefact, with it the dynamics is "less mesh-dependent" | Buscaglia & Ausas 2011, Section 4.2-4.4 | **read. Line friction in an angle-free variational formulation is theirs; they do not show mesh independence** |
| GNBC in an ALE finite-element weak form: $\gamma\int_\Sigma\mathrm{tr}\nabla_\Sigma\mathbf v + \gamma\cos\theta_s\int_{\partial\Sigma}\mathbf t_{\partial\Omega}\cdot\mathbf v$; the dynamic angle is never computed, the static angle is an input (related to the wall energies in their Remark 4); dissipation by Navier slip on the wall, no line friction; discrete energy stability with a surface geometric conservation law | Gerbeau & Lelièvre 2009 (`lit/Gerbeau2009.pdf`) | read |
| unbalanced Young force $\gamma(\cos\theta_0-\cos\theta_D)$ as the driving force per unit length; sinh law; linear law with friction $\zeta = k_BT/(\kappa^0\lambda^3)$ | Blake & Haynes 1969; Blake 1993; restated in Blake & Batts 2019 Eqs. (1)-(3) | read (2019) |
| $\Delta g_w = \Delta g_s + \Delta g_{vis}$, Eyring elimination, $\zeta = \mu(v_L/\lambda^3)\exp(\lambda^2\Delta g_s/k_BT)$, $\Delta g_s$ related to $W_a$ | Blake 1993; Blake & De Coninck 2002; Blake & Batts 2019 Eqs. (4)-(6) | read (2019); 2002 cited |
| using that relation predictively | Duvivier, Blake & De Coninck 2013, "Toward a predictive theory of wetting dynamics"; Duvivier et al. 2011 | cited, **read before claiming the zero-fit prediction as new** |
| GNBC, contact-region GNBC $\zeta = \beta\varepsilon$, kinematic evolution of the contact angle | Qian, Wang & Sheng 2003; Fullana et al. 2024; Fricke, Köhne & Bothe 2019 | cited (via `grok_report.pdf`) |
| Cox-Voinov, Hoffman-Kistler laws | Voinov 1976; Cox 1986; Hoffman 1975; Kistler 1993 | cited |
| Washburn equation with a linear-friction dynamic angle (our Level A with `linear-friction`) | Hamraoui et al. 2000; Martic et al. 2002-2004; Popescu, Ralston & Sedev 2008; O'Loughlin et al. 2013 Eqs. (6)-(9); Lunowa et al. 2022 | read (2013); others cited |
| Owens-Wendt / Fowkes combining rule | Fowkes 1964; Owens & Wendt 1969 | cited |
| density diffusion (δ-SPH), acoustic Riemann contact pressure | Molteni & Colagrossi 2009; Antuono et al. 2010; Godunov-type Lagrangian schemes | cited |
| data | Heshmati & Piri 2014 through the Lunowa et al. 2022 repository (model-generated surrogates); tables of Blake & Batts 2019, Blake & Shikhmurzaev 2002, O'Loughlin et al. 2013, Fernández-Toledano et al. 2019, Keller et al. 2007 | read |

**New in this work, as far as checked.**

1. The *discretisation*, not the continuum model: the contact-line force
   on a moving simplicial complex as the exact gradient of a discrete
   wetting energy, built from the DDG integrated mean-curvature vector
   with one-sided boundary edges and a developed-wall wetted-area gradient
   $\ell_i\mathbf m_i$, with the wall reaction split off (Sections 2, 3b),
   for Lagrangian vertices with a mobility law.  The discrete Young
   identity
   $\mathbf F^\parallel_i\cdot\mathbf m_i = \gamma\ell_i(\cos\theta_{\text{target}}-\cos\theta_{\text{geom}})$
   to round-off, planar exactness.  The continuum statement "three
   energies, shape derivative, no angle, line friction" is Buscaglia &
   Ausas 2011; Surface Evolver does the discrete statics.  A paper must
   say so.
1b. The contact vertex of the volume-constrained discrete problem and the
   exact global balance $\sum_c f_c\ell_c = \Delta p A_{cs} + (\gamma_{SV}-\gamma_{SL})P_h$
   (Section 2.4), and the resulting **demonstrated mesh independence** of
   the contact-line dynamics (2D: 4 to 48 segments within $6\times10^{-5}$;
   3D second order).  Finite-element weak forms contain the pressure term
   of the contact node implicitly; neither of the two finite-element
   papers states the global balance or shows mesh independence (Buscaglia
   & Ausas report reduced mesh dependence only).
1c. The three-interface dissipation law of Section 3c (rate-dependent
   energies attached to the area rates of the complex).  To be delimited
   against Shikhmurzaev's interface-formation model, the combined
   molecular-hydrodynamic models and Onsager-principle formulations of the
   moving contact line (Qian, Wang & Sheng 2006, cited only); the rise
   data do not identify the split (ZETA_SCALING.md 4.3).
2. One abstraction for dynamic contact-line models in three forms
   (forward $\theta_d(U)$, inverse $U(\theta_{\text{geom}})$, force
   $U(f)$) with a registry, and the observation that linear friction in
   mobility form *is* the discrete force balance.
3. The Level C over-damped Lagrangian meniscus coupled to the reduced
   column: translation split and the implicit volume-constraint coupling
   (Section 4).
4. For the weakly compressible Lagrangian solver: the discrete
   Young-Laplace surface pressure condition
   $p_i = -(\mathbf F_{st}\cdot\mathbf A_{open})/|\mathbf A_{open}|^2$,
   the diagnosis of the free-surface stall (corner deletion by the
   orphan cleanup) and the checkerboard density mode (Section 4b).
   Library-specific.
5. The friction-scaling study on capillary-rise data: $\zeta$ is a fluid
   property across radii; one-parameter free-energy relation with
   leave-one-fluid-out test; zero-fit rise curves (ZETA_SCALING.md 2-3.1).
   The relation itself is Blake & De Coninck's; the application and the
   test are ours.
6. Re-analysis of published tables (ZETA_SCALING.md 4.2): $\zeta/\mu$ is
   temperature independent in Blake & Batts' data (they read the same
   fits as Arrhenius support with a fitted $\lambda(T)$); the
   molecular-volume prefactor is absent in Blake & Shikhmurzaev's
   mixture series; $\Delta g_s \approx (0.3$-$0.5)W_a$ in two
   experiments and $\approx W_a$ in the MD of Fernández-Toledano et al.
   (corrected 2026-10-05, ZETA_SCALING.md 4.2 (b)); the O'Loughlin bound
   conflicts with the glycerol
   friction fitted on the Heshmati-Piri/Lunowa data; a likely misprint in
   Blake & Batts' Table 2 ($\lambda$ at 55 °C).

**Citation note (decided 2026-10-01).**  Buscaglia & Ausas (2011) are to be
cited as the first to formulate the contact line this way: interface
energy with three densities, contact-line force as its shape derivative,
static angle as a consequence, line dissipation $F=\zeta V$, no angle in
the formulation.  (Their Eq. 95, $F=\gamma(\cos\theta_S-\cos\theta)$, is
the *name* they give to the out-of-balance tension that results; the
discrete problem they solve, Eq. 103, contains $\gamma M$ and
$\zeta\,\mathbf m_s\cdot\mathbf u$ and no angle.)  Once the full dynamic
solver works, their test cases are the natural comparison:

* spreading 2D droplet from 90° to $\theta_S$ = 45° with line friction
  $\zeta\in\{0, 10^{-5}, 10^{-4}, 5\times10^{-3}\}$, Navier slip
  $\beta = 10^5$ and $2\times10^2$, $\gamma$ = 0.075,
  $\mu_A = 10^{-5}$, $\mu_B = 0.2\times10^{-6}$ (their Section 4.4):
  contact angle and contact-point position against time on a coarse and a
  fine mesh (their Figs. 12-14).  They find reduced mesh dependence with
  $\zeta$; the claim to test is that ours has none;
* total wetting, $M = (\gamma_{s+}-\gamma_{s-})/\gamma = 2$, 2D and a 3D
  prismatic droplet (their Figs. 17-18);
* thermocapillary migration of a droplet with $\gamma = \gamma_0-\dot\gamma x$,
  exact speed $U = 2\dot\gamma R/(15\mu)$ (their Section 3.5), for the
  Marangoni force.

**What they do differently that this case could adopt** (read of their
Sections 2-4; none of it is implemented here yet):

1. *Variable surface energy.*  Their shape derivative is taken for
   $\gamma(\mathbf x)$, so the Marangoni force $\nabla_\Gamma\gamma$ comes out
   of the same variation as the capillary force (their Eqs. 50-52).  On
   the complex: $U_h = \sum_f\gamma_fA_f$ with a tension per face, and the
   exact gradient then contains both forces.  This is the entry point for
   a composition- or temperature-dependent $\gamma$ from the mixture
   thermodynamics (electrolysis bubble cases).
2. *Curvature-free form.*  $-\int_\Gamma\gamma\,\mathbf P:\nabla\mathbf w$
   with $\mathbf P = \mathbf I-\mathbf n\otimes\mathbf n$ (their Eq. 56;
   Bänsch 2001).  For piecewise-linear test functions on a triangulated
   surface this integral *is* $\partial A/\partial\mathbf x_i$, the
   quantity the DDG operator returns, so the two discretisations of the
   capillary force coincide and the finite-element error analysis (Gross
   & Reusken 2007) applies to ours.
3. *Semi-implicit surface tension.*  Evaluating the area gradient at
   $\mathbf x^n+\Delta t\,\mathbf u^{n+1}$ adds
   $\Delta t\,\gamma\int_\Gamma\nabla_\Gamma\mathbf u^{n+1}:\nabla_\Gamma\mathbf w$,
   a surface Laplacian of the new velocity (Bänsch; Dziuk), and removes
   the capillary time-step limit while staying linear.  With the cotangent
   Laplacian already in the library this would lift the
   $\Delta t\le\tfrac12\sqrt{\rho\,\Delta x^3/\gamma}$ limit of the
   Lagrangian driver and the $n^2$ step count of the Level C relaxation.
4. *Total wetting.*  Written in energies the model is defined for
   $|\gamma_{SV}-\gamma_{SL}| > \gamma_{LV}$, where no static angle
   exists: the liquid spreads at a rate set by the line dissipation.  Our
   models currently reject that case in their constructors although the
   force $f$ is defined; clean glass with glycerol or the oils is close to
   it.
5. *Two forms of the line dissipation in 3D* (their Remark 4.4):
   $\zeta(\mathbf u\cdot\mathbf m_s)(\mathbf w\cdot\mathbf m_s)$, which
   leaves sliding along the line free (what we do), or
   $\zeta\,\mathbf u\cdot\mathbf w$, which also damps it and would
   regularise the tangential drift of contact vertices.
6. *A second dissipation channel on the wall.*  They keep Navier slip
   $\beta$ on the whole wall next to the line friction; the distributed
   and the concentrated solid-side dissipation are both present.  In the
   three-interface model (Section 3c) this is the question of where
   $\zeta_s$ lives.  Their Corollary 4.2 says that slip alone gives
   $\theta\equiv\theta_S$ in the continuum, so the line term cannot be
   dropped.
7. *The full energy budget.*  $dE/dt = -\int2\mu|D\mathbf u|^2 - \beta\int|\mathbf u|^2 - \zeta\int_{\partial\Gamma}V^2$
   is the identity to verify in the full solver; Level C checks only its
   interface part (`energy_closure`).
8. *Prescribed angle by a Lagrange multiplier* (their Section 4.5): the
   multiplier is the line force that a measured $\theta(V)$ requires, an
   exact replacement for our penalty mobility of the `experimental` model.

Not transferable: their Eulerian level-set discretisation with a
discontinuous-pressure element; in a Lagrangian complex the interface is a
mesh boundary.  Their warning that line integrals are not bounded on
$H^1$ (velocity near the line is mesh dependent in the continuum problem)
is the same observation as our "line force on a vertex of vanishing mass",
and both answers are a dissipation concentrated at the line.

**Not established.**  The glycerol friction (surrogate data, conflict
with O'Loughlin et al.); the single $\lambda$ = 0.317 nm; the
molecular-volume prefactor; mesh independence of the full Lagrangian
multiphase driver (shown for the case-local solver only); any
claim about the full Lagrangian multiphase solver beyond the smoke
window.

---

## References

* Blake, T. D. & Batts, G. N. (2019) *J. Colloid Interface Sci.* 553, 108-116 (`lit/Blake2019.pdf`).  Blake, T. D. & Shikhmurzaev, Y. D. (2002) *J. Colloid Interface Sci.* 253, 196-202 (`lit/Blake2002.pdf`).
* Blake, T. D. & De Coninck, J. (2002) *Adv. Colloid Interface Sci.* 96, 21-36.  Duvivier, D., Blake, T. D. & De Coninck, J. (2013) *Langmuir* 29, 10132-10140.  Duvivier, D., Seveno, D., Rioboo, R., Blake, T. D. & De Coninck, J. (2011) *Langmuir* 27, 13015-13021.
* O'Loughlin, M., Wilk, K., Priest, C., Ralston, J. & Popescu, M. N. (2013) *J. Colloid Interface Sci.* 411, 257-264 (`lit/OLoughlin2013.pdf`).  Popescu, M. N., Ralston, J. & Sedev, R. (2008) *Langmuir* 24, 12710-12716.
* Fernández-Toledano, J.-C., Blake, T. D. & De Coninck, J. (2019) *J. Colloid Interface Sci.* 540, 322-329 (`lit/FernandezToledano2019.pdf`).  Long, Q., Zhang, Y., De Coninck, J. & Seveno, D. (2026) *J. Colloid Interface Sci.* 703, 139291 (`lit/Long2026.pdf`).
* Gerbeau, J.-F. & Lelièvre, T. (2009) *Comput. Methods Appl. Mech. Eng.* 198, 644-656 (`lit/Gerbeau2009.pdf`).  Buscaglia, G. C. & Ausas, R. F. (2011) *Comput. Methods Appl. Mech. Eng.* 200, 3011-3025 (`lit/Buscaglia2011.pdf`).  Brakke, K. A. (1992) *Exp. Math.* 1, 141-165.
* de Gennes, P.-G. (1985) *Rev. Mod. Phys.* 57, 827-863.  Petrov, P. G. & Petrov, J. G. (1992) *Langmuir* 8, 1762-1767.  Brochard-Wyart, F. & de Gennes, P.-G. (1992) *Adv. Colloid Interface Sci.* 39, 1-11.  Qian, T., Wang, X.-P. & Sheng, P. (2006) *J. Fluid Mech.* 564, 333-360.
* Cox, R. G. (1986) *J. Fluid Mech.* 168, 169-194.  Voinov, O. V. (1976) *Fluid Dyn.* 11, 714-721.
* Kistler, S. F. (1993) in *Wettability* (J. C. Berg ed.), Marcel Dekker; Hoffman, R. L. (1975) *J. Colloid Interface Sci.* 50, 228-241.
* Blake, T. D. & Haynes, J. M. (1969) *J. Colloid Interface Sci.* 30, 421-423.
* Qian, T., Wang, X.-P. & Sheng, P. (2003) *Phys. Rev. E* 68, 016306.
* Fricke, M., Köhne, M. & Bothe, D. (2019) *Physica D* 394, 26-43, [arXiv:1810.00830](https://arxiv.org/abs/1810.00830).
* Fullana, T., Kulkarni, Y., Fricke, M., Popinet, S., Afkhami, S., Bothe, D. & Zaleski, S. (2024) [arXiv:2411.10762](https://arxiv.org/abs/2411.10762).
* Heshmati, M. & Piri, M. (2014) *Langmuir* 30, 14151-14162.  Lunowa, S. B. et al. (2022) *Langmuir* 38.
* Endres, S. (2026) *Note on discretized three-phase contact angle in ddgclib* (`Three_phase_angles.pdf`).
