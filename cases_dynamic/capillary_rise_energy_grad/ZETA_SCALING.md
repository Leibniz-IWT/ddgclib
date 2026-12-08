# Is the contact-line friction $\zeta$ a function of the fluid properties?

Question from the project feedback: can the friction coefficient $\zeta$
of the linear (GNBC / molecular-kinetic) contact-line law
$\zeta U_{cl} = \gamma(\cos\theta_e - \cos\theta_d)$, fitted per dataset
in `results/reduced_comparison.json`, be expressed by one relation in
terms of the viscosity and other properties of the fluid?  Script:
`zeta_scaling_analysis.py`; numbers: `results/zeta_scaling.json`;
figure: `fig/zeta_scaling.png`.

## 1. Data

Nine datasets (Heshmati & Piri 2014 as sampled by Lunowa et al. 2022),
$\zeta$ fitted on the reduced capillary-rise model at 293 K.
$\zeta_{\text{pooled}}$ is one value per fluid fitted on all three radii
at once; `L2` is the normalised L2 error of $h(t)$.

| fluid | $R$ [mm] | $\zeta$ [Pa s] | $\zeta_{\text{pooled}}$ | L2 (per R) | L2 (pooled) | $\zeta/\mu$ | Oh | Bo | Ca$_{\text{ref}}$ | $\ln(L/\lambda)$ (Cox-Voinov fit) | $\zeta^{CV}_{\text{eff}}/\mu$ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| water | 0.375 | 0.0422 | 0.0351 | 0.0001 | 0.0026 | 38.4 | 0.0067 | 0.019 | 0.0076 | 4.2 | 40.4 |
| water | 0.5 | 0.0309 | 0.0351 | 0.0003 | 0.0055 | 28.1 | 0.0058 | 0.034 | 0.0073 | 3.2 | 29.4 |
| water | 0.65 | 0.0480 | 0.0351 | 0.0003 | 0.0090 | 43.6 | 0.0051 | 0.057 | 0.0060 | 5.7 | 40.8 |
| soltrol | 0.375 | 0.150 | 0.156 | 0.0001 | 0.0012 | 57.9 | 0.031 | 0.043 | 0.0149 | 8.8 | 62.9 |
| soltrol | 0.5 | 0.156 | 0.156 | 0.0001 | 0.0002 | 60.1 | 0.027 | 0.076 | 0.0139 | 10.3 | 66.5 |
| soltrol | 0.65 | 0.157 | 0.156 | 0.0001 | 0.0004 | 60.2 | 0.023 | 0.129 | 0.0133 | 11.1 | 66.9 |
| glycerol | 0.25 | 85.8 | 90.5 | 0.0002 | 0.0011 | 84.9 | 7.15 | 0.012 | 0.0112 | 8.8 | 92.2 |
| glycerol | 0.5 | 90.2 | 90.5 | 0.0002 | 0.0003 | 89.2 | 5.06 | 0.049 | 0.0111 | 14.3 | 103.7 |
| glycerol | 1.0 | 90.8 | 90.5 | 0.0002 | 0.0004 | 89.8 | 3.58 | 0.195 | 0.0111 | 18.3 | 106.7 |

Properties used: $\mu$ = 1.1, 2.6, 1011 mPa s; $\rho$ = 997, 774, 1260 kg/m³;
$\gamma$ = 72.8, 24.8, 63.5 mN/m; $\theta_e$ = 9.99, 9.79, 5.63°; molar
mass 18.0, 170 (Soltrol 170, a C10-C13 isoparaffin mixture), 92.1 g/mol.

Three facts before any fitting:

1. **$\zeta$ is a fluid property.**  One value per fluid reproduces all
   three radii with L2 $\le 0.009$ (water) and $\le 0.0012$ (soltrol,
   glycerol) against $10^{-4}$ per radius; the radius scatter is $\pm25$ %
   for water and $\pm2$ % for the other two.  There is no systematic
   trend with $R$, Bond number or Ca$_{\text{ref}}$.
2. **The Cox-Voinov and linear fits measure the same dissipation.**  The
   trajectory-averaged effective friction of the fitted Cox-Voinov law,
   $\zeta^{CV}_{\text{eff}} = \langle \gamma(\cos\theta_e-\cos\theta_d)/U\rangle$,
   agrees with the fitted $\zeta$ within 5-15 % (last column).  In the
   small-angle limit this is $\zeta \approx 9\mu\ln(L/\lambda)\,\langle(\cos\theta_e-\cos\theta_d)/(\theta_d^3-\theta_e^3)\rangle$,
   so any relation for $\zeta$ is also a relation for $\ln(L/\lambda)$.
3. **Three fluids give three independent numbers.**  Any two-parameter
   law is exact on them and proves nothing; only one-parameter laws can
   be tested, and only by leave-one-fluid-out (LOFO) prediction.

## 2. Candidate relations

Fits in log space; "fit" is the max factor by which a fitted value misses
a dataset, "LOFO" the max factor when each fluid is predicted from the
other two.

| relation | fitted constants | fit (max factor) | LOFO (max factor) | verdict |
|---|---|---|---|---|
| $\zeta = C\mu$ | $C$ = 57 | 2.0 | 2.6 | first-order truth: viscous dissipation |
| $\zeta = C\mu^a$ | $C$ = 90, $a$ = 1.11 | 1.55 | 22 | exponent set by the extremes, not predictive |
| $\zeta/\mu = C\,\mathrm{Oh}^b$ | $C$ = 76, $b$ = 0.12 | 1.48 | 4.0 | weak, not predictive |
| $\zeta/\mu = C\,\mathrm{Ca}_{\text{ref}}^b$ | $b$ = 0.79 | 1.56 | 6.0 | no |
| $\zeta/\mu = C\gamma^b$ | $b$ = -0.14 | 1.9 | 670 | no |
| $\zeta = C\mu^a\gamma^b$ | $a$ = 1.12, $b$ = -0.36 | 1.11 | (exact on 3 fluids) | untestable |
| **Blake-De Coninck** $\zeta = \mu\,\dfrac{v_m}{\lambda^3}\exp\!\dfrac{\lambda^2\gamma(1+\cos\theta_e)}{k_BT}$, one global $\lambda$ | $\lambda$ = 0.317 nm | **1.31** | **1.55** | the only accurate *and* predictive one |

Exponent scan (spread max/min of $\zeta/\mu^a$ over the nine datasets):
$a$ = 0.5: ×97; 0.75: ×18; **1.0: ×3.2**; 1.14: ×1.9; 1.25: ×3.2; 1.5: ×16;
2.0: ×470.  The dissipation is linear in the viscosity to first order;
the residual is a weak increase of $\zeta/\mu$ from 35 (water) to 59
(soltrol) to 88 (glycerol).

## 3. The free-energy (molecular-kinetic) relation

Blake & Haynes' molecular-kinetic theory gives $\zeta = k_BT/(K_0\lambda^3)$
with $K_0$ the equilibrium jump frequency of the contact line over sites
of spacing $\lambda$.  Blake & De Coninck (2002) split the activation free
energy into a viscous part and a solid-liquid part and eliminate the
former with Eyring's viscosity, $\mu = (h/v_m)\exp(\Delta G_{\text{vis}}/k_BT)$,
which leaves

$$
\zeta = \mu\,\frac{v_m}{\lambda^3}\,\exp\!\left(\frac{\Delta G_s}{k_BT}\right),
\qquad
\Delta G_s \approx \lambda^2 W_a = \lambda^2\gamma(1+\cos\theta_e),
$$

with $v_m = M/(\rho N_A)$ the molecular volume and $W_a$ the work of
adhesion.  Everything except $\lambda$ is a tabulated property.  With a
**single** $\lambda = 0.317$ nm for all three fluids:

| fluid | $\zeta$ predicted / fitted | $\lambda_{\text{eff}}$ that fits exactly | $v_m^{1/3}$ | $\ln(\zeta/\mu) = \Delta G_s/k_BT$ (prefactor 1) |
|---|---|---|---|---|
| water | 0.94 | 0.321 nm | 0.311 nm | 3.6 |
| soltrol | 0.66 | 0.495 nm | 0.714 nm | 4.1 |
| glycerol | 1.00 | 0.316 nm | 0.495 nm | 4.5 |

Reading: on glass, the solid-liquid activation barrier is
$\Delta G_s \approx (3.5$-$4.5)\,k_BT$ for all three liquids, i.e. the work of
adhesion over one molecular site of about 0.3 nm, while the three decades
of $\zeta$ come from the viscous (Eyring) part.  Water's effective site
spacing equals its molecular size; glycerol's 0.32 nm is the hydroxyl
scale rather than the whole molecule; soltrol's 0.50 nm is the chain
cross-section of an isoparaffin, and its 35 % under-prediction with the
global $\lambda$ is within the uncertainty of its molecular volume (a
mixture: $M$ = 142-184 g/mol gives 0.54-0.70).

So the answer to the question is: **yes, to within a factor 1.5, through
a free-energy relation, not through a power law in the viscosity**, and
the relation needs one molecular constant that the present data pin at
$\lambda \approx 0.32$ nm.  This is exactly the route the project
feedback and the user's own preference point to (a thermodynamic / EOS
type model rather than a correlation), and it is what the library now
exposes as `LinearFriction.from_molecular_kinetic(...)`.

Caveats (see Section 4.2 for what the retrieved literature adds: the
relation is not a temperature law, the molecular-volume prefactor is not
seen in a mixture series on PET, and the glycerol friction conflicts with
an independent capillary-rise experiment): three fluids only; the fitted $\zeta$ themselves are uncertain
by $\pm25$ % (water radii); the Lunowa CSVs are model-generated surrogates
of the experiment (see `data/caprise/.../README.md`); the exponential
makes $\zeta$ sensitive to $\lambda$ (a 10 % change in $\lambda$ is a
factor 1.9 in $\zeta$), so the relation is best read as
$\Delta G_s = \lambda^2 W_a$ with $\lambda$ a solid-liquid constant to be
measured per surface chemistry.

### 3.1 Angle-free three-energy closure: zero-fit capillary rise (2026-10-01)

The relation above is now a complete contact-line model with no angle in
it ([THEORY.md](THEORY.md) Section 3b, registry key `mkt-energy`): the
contact vertex carries the three tensions $\gamma_{LV}\mathbf g_i$ and
$(\gamma_{SV}-\gamma_{SL})\ell_i\mathbf m_i$ from the discrete energy
gradient, the unbalanced Young force per unit length $f_i$ drives the line
through $U = 2K_0\lambda\sinh(f\lambda^2/2k_BT)$, and $K_0$ follows from
$\mu$, $v_m$ and $\lambda^2W_a$.  With $\lambda = 0.317$ nm (pinned above on
the *fitted frictions*, not on the rise curves) and the static angle of
each dataset converted to $\gamma_{SV}-\gamma_{SL}$, Level A predicts all
nine rise curves with nothing fitted (`run_mkt_energy_prediction.py`,
`results/mkt_energy_prediction.json`, `fig/mkt_energy_prediction.png`):

| L2(h) vs experiment, mean over datasets | water | soltrol | glycerol | all nine |
|---|---|---|---|---|
| static angle (no line dissipation) | 0.032 | 0.064 | 0.073 | 0.056 |
| `mkt-energy`, zero fit | 0.0059 | 0.020 | 0.0023 | 0.0094 |
| linear limit of the same closure, zero fit | 0.0059 | 0.020 | 0.0011 | 0.0090 |
| linear friction, $\zeta$ fitted per dataset | 0.0002 | 0.0001 | 0.0002 | 0.0002 |

The free-energy closure removes 83 % of the static-angle error with no
fitted parameter; the residual is the factor 0.66 under-prediction of
soltrol's $\zeta$ (its molar mass is uncertain) and the 10-20 % scatter of
water.  The sinh argument $f\lambda^2/2k_BT$ reaches 0.2 for water and
soltrol and 0.5-0.7 for glycerol, so the non-linearity of the force law
is 1-8 %; for glycerol the data slightly prefer the linear law (the sinh
law lowers the effective friction at the large early-time forces), which
is within the uncertainty of $\lambda$.

| | $W_a$ [mN/m] | $K_0$ [1/s] | $\zeta_{\text{lin}}$ predicted [Pa s] | $\zeta$ fitted (three radii) |
|---|---|---|---|---|
| water | 144.5 | 3.4e9 | 0.0375 | 0.031-0.048 |
| soltrol | 49.3 | 1.3e9 | 0.101 | 0.150-0.157 |
| glycerol | 126.6 | 1.4e6 | 89.3 | 85.8-90.8 |

The same model runs in the Level C discrete meniscus with the force
mobility (`run_meniscus.py --model mkt-energy --mobility force`), see
README Section 3.

## 4. What data would decide it

The two candidate views ($\zeta = 57\mu$ against the molecular-kinetic
relation) differ where the present data are silent:

| experiment | $\zeta = C\mu$ predicts | free-energy relation predicts |
|---|---|---|
| water-glycerol mixtures at 20 °C (same chemistry, $\mu$ 1 → 1000 mPa s) | $\zeta/\mu$ constant | $\zeta/\mu$ = 34, 39, 44, 52, 58, 68, 85 at 0, 30, 50, 70, 80, 90, 99 wt % |
| one fluid, temperature series (water 10-80 °C) | $\zeta/\mu$ constant | $\zeta/\mu$ = 41, 34, 23, 17, 12 (Arrhenius: $\ln(\zeta/\mu)$ vs $1/T$ has slope $\lambda^2W_a/k_B$). **Withdrawn: Blake & Batts 2019 measure $\zeta/\mu$ constant, Section 4.2 (a)** |
| same fluid on solids of different $\theta_e$ | no dependence | $\zeta/\mu \propto \exp(\lambda^2\gamma(1+\cos\theta_e)/k_BT)$: water at $\theta_e$ = 60° gives 14 instead of 34 |
| alkane homologous series (hexane → hexadecane) | $\zeta \propto \mu$ | tests the $v_m/\lambda^3$ prefactor at nearly constant $W_a$ |

The mixture series is the cheapest and most decisive: a factor 2.5 in
$\zeta/\mu$ between water and 99 % glycerol is far outside the $\pm25$ %
scatter of the present fits.  Different tube radii (already covered) do
not discriminate.

### 4.1 Published data that could be used (literature search 2026-10-01)

Citations verified through the Europe PMC / Crossref metadata APIs;
abstracts were read where the API returns them.  No capillary-rise
experiment across a temperature range was found; the temperature series
that exist use plunging tapes or spreading drops, which the Level A/B
models (mobility form) can digest directly as $\theta_d(U,T)$ data.
"Access" is the publisher's status; everything marked paywalled would
need to be retrieved by the user.

| # | reference | system, method | series | gives us | access | priority |
|---|---|---|---|---|---|---|
| 1 | Blake & Batts, *J. Colloid Interface Sci.* 553 (2019) 108-116, doi 10.1016/j.jcis.2019.06.006 | di-n-butyl phthalate on PET tape, plunging tape, 0.003-100 cm/s, $\theta_d$ 8-180° | 5 temperatures, 15-55 °C | $\theta_d(U)$ at each $T$ with MKT fits: $K_0(T)$, $\lambda(T)$, activation free energy (Arrhenius); the direct test of $\ln(\zeta/\mu)$ vs $1/T$ with slope $\lambda^2W_a/k_B$, using $\gamma(T)$, $\mu(T)$ of DBP | paywalled (Elsevier) | 1 |
| 2 | Duvivier, Seveno, Rioboo, Blake, De Coninck, *Langmuir* 27 (2011) 13015-13021, doi 10.1021/la202836q | aqueous glycerol drops spreading on **glass**, radius and angle vs time over several decades | glycerol concentration (viscosity) series at room $T$ | exactly the mixture series of the table above, on our solid; the paper itself concludes "contact-line friction proportional to the viscosity and exponentially dependent on the work of adhesion", with $\lambda$ independent of viscosity | paywalled (ACS) | 1 |
| 3 | O'Loughlin, Wilk, Priest, Ralston, Popescu, *J. Colloid Interface Sci.* 411 (2013) 257-264, doi 10.1016/j.jcis.2013.05.077 | capillary rise of glycerol and aqueous glycerol in vertical **glass capillaries** of several radii, $h(t)$ | concentration (viscosity) series | our geometry and solid: can be run through Levels A-C unchanged; they report Washburn-like behaviour for pure glycerol and growing deviations with water content, attributed to an effective viscosity, which the three-energy closure would attribute to $\zeta(\mu, W_a)$ | paywalled (Elsevier) | 1 |
| 4 | Blake & Shikhmurzaev, *J. Colloid Interface Sci.* 253 (2002) 196-202, doi 10.1006/jcis.2002.8513 | water-glycerol solutions, 1.5-672 mPa s, $\theta_d(U)$ (plunging tape, PET) | viscosity series | $\zeta(\mu)$ over three decades on one solid; note the model critique by Eggers & Evans, *JCIS* 280 (2004) 537 (the data are unaffected) | paywalled | 2 |
| 5 | Ranabothu, Karnezis, Dai, *J. Colloid Interface Sci.* 288 (2005) 213-221, doi 10.1016/j.jcis.2005.02.074 | water, glycerin, formamide, ethylene glycol, water-EG mixture, PDMS oils; $\theta_d(U)$ with hydrodynamic / MKT / combined fits | fluid series at one $T$ | $K_0$, $\lambda$ for several simple liquids: tests the $v_m/\lambda^3$ prefactor and $W_a$ dependence | paywalled | 2 |
| 6 | Long, Zhang, De Coninck, Seveno, *J. Colloid Interface Sci.* 703 (2026) 139291, doi 10.1016/j.jcis.2025.139291 | PDMS of several molar masses on PET fibres, forced wetting | molar-mass (viscosity) series at several temperatures | explicit split $\Delta G^* = \Delta G_s^* + \Delta G_{\text{vis}}^*$ with $\Delta G_s^*/\lambda^2 \approx 0.013$ J/m², about one third of $W_a \approx 0.04$ J/m² for PDMS on PET; our closure takes $\Delta G_s = \lambda^2 W_a$, so such a ratio is absorbed in the effective $\lambda$ | paywalled | 2 |
| 7 | de Ruijter, Kölsch, Voué, De Coninck, Rabe, *Colloids Surf. A* 144 (1998) 235-243, doi 10.1016/S0927-7757(98)00659-1 | "Effect of temperature on the dynamic contact angle": spreading drops, MKT | temperature series | $K_0(T)$ Arrhenius; abstract not available through the API, liquid/solid to be confirmed from the paper | paywalled | 2 |
| 8 | Gribanova, *Adv. Colloid Interface Sci.* 39 (1992) 235-255, doi 10.1016/0001-8686(92)80062-3 | review: dynamic contact angles vs temperature and adsorption-film state (water and other liquids on quartz/glass) | temperature series | the closest published water-on-glass temperature data; tabulated values likely | paywalled | 3 |
| 9 | Zhang, Fuentes, Koekoekx, Clasen, Van Vuure, De Coninck, Seveno, *Langmuir* 33 (2017) 8447-8454, doi 10.1021/acs.langmuir.7b01500 | molten PP and PVDF drops spreading on glass | 200-260 °C | MKT at high $T$ on glass; jump lengths ~ Kuhn length | paywalled | 3 |
| 10 | Seveno, Vaillant, Rioboo, Adão, Conti, De Coninck, *Langmuir* 25 (2009) 13034-13044, doi 10.1021/la901125a | four liquids spreading on silica / PET, ms to s | fluid series | careful model discrimination (HD vs MKT vs combined) | paywalled | 3 |
| 11 | Li, Sedev, Ralston, *Phys. Chem. Chem. Phys.* 13 (2011) 3952-3959, doi 10.1039/c0cp02035d | six imidazolium ionic liquids spreading on Teflon AF1600 | viscosity series via the ionic liquids | MKT and viscous dissipation split per liquid | paywalled | 3 |
| 12 | Xiang, Fulmek, Platz, Schmid, *Langmuir* 38 (2022) 1631-1637, doi 10.1021/acs.langmuir.1c03202 | water on Teflon AF1600, evaporating drop, 20-80 °C | temperature series | static / pinning angles vs $T$ only (no $\theta_d(U)$); a temperature-independent friction-like pinning force is reported | open access (PMC8812120) | 3 |
| 13 | Hamraoui, Thuresson, Nylander, Yaminsky, *J. Colloid Interface Sci.* 226 (2000) 199-204 (DOI not verified through the API) | capillary rise of water and ethanol in glass capillaries, high-speed imaging; a rate-dependent contact angle (friction coefficient) added to Lucas-Washburn | two fluids | the friction-coefficient reading of capillary rise that our linear law reproduces | paywalled | 2 |
| 14 | Siebold, Nardin, Schultz, Walliser, Oppliger, *Colloids Surf. A* 161 (2000) 81-87, doi 10.1016/S0927-7757(99)00327-1 | capillary rise with dynamic contact angle, glass capillaries | several liquids | $h(t)$ data in our geometry | paywalled | 2 |

Open-access simulation references for the solid-liquid activation energy
(not data): arXiv 1710.08790 (molecular origin of contact-line friction)
and arXiv 2307.14189 (near-wall depletion / layering and contact-line
friction).

**Suggested retrieval order.** Items 1-3 together test the two
predictions of the table above (temperature slope; mixture series) and
give a capillary-rise dataset in our own geometry; item 4 adds a third
decade of viscosity on a different solid.  A temperature series *in a
capillary* does not seem to exist, so if the question is important for the
project it has to be measured (water in a glass capillary at 10-60 °C with
tabulated $\gamma(T)$, $\mu(T)$).

**Status 2026-10-01:** items 1, 3, 4, 5, 6 were retrieved (plus
Fernández-Toledano et al. 2019, Duchemin et al. 2021, Keller et al.
2007); item 2 (Duvivier 2011) is pending.  The files and what each
contains are catalogued in [lit/README.md](lit/README.md).

### 4.2 What the retrieved papers say

`lit_comparison.py` (→ `results/lit_comparison.json`) evaluates the
relations of Section 2-3 on the numbers *tabulated* in the papers; no
figure was digitised.  The raw $\theta_d(U)$ and $h(t)$ curves exist only
as figures, so the papers constrain the friction law but do not (yet)
give new curves to run through Levels A-C.

**(a) Temperature series, Blake & Batts 2019 (DBP on PET, 15-55 °C).**
Their Table 2 gives the molecular-kinetic fit per temperature; the
linear-regime friction is $\zeta = k_BT/(\kappa^0_w\lambda^3)$:

| $T$ [°C] | $\mu$ [mPa s] | $\zeta$ [Pa s] | $\zeta/\mu$ measured | Section 3 relation as published (Arrhenius), one $\lambda$ | solid-liquid factor frozen at 25 °C, one $\lambda$ |
|---|---|---|---|---|---|
| 15 | 26.4 | 7.64 | 290 | 506 | 289 |
| 25 | 16.7 | 4.89 | 293 | 364 | 292 |
| 35 | 11.2 | 3.29 | 293 | 272 | 294 |
| 45 | 8.1 | 2.40 | 296 | 207 | 296 |
| 55 | 6.6 | 1.96 | 297 | 160 | 298 |

$\zeta/\mu$ is constant within 3 % while the viscosity falls by a factor
4 and $W_a$ by 12 % (the high-speed branch gives 92 → 94).  The relation
of Section 3 read as an Arrhenius law with a fixed barrier
$\lambda^2W_a$ predicts a drop by a factor 3.2 (1.9 on the high-speed
branch) and is **refuted for the temperature dependence**: the prediction
"water 41, 34, 23, 17, 12" in the table of Section 4 is withdrawn.  The
data say that the solid-liquid factor $\exp(\Delta G_s/k_BT)$ is a
constant of the solid-liquid pair (the barrier scales with $k_BT$, and
does not follow $W_a(T)$), and that temperature enters only through
$\mu(T)$.  Blake & Batts reach their Arrhenius reading with a fitted
$\lambda(T)$ that grows by 7 % and a constant $\Delta g_s$; with one
constant $\lambda$ the same data are described by freezing the factor at
a reference state.  The model now has that option
(`MolecularKineticEnergy(..., T_ref=, W_a_ref=)`,
`LinearFriction.from_molecular_kinetic(..., T_ref=, W_a_ref=)`); with it
the five temperatures are reproduced within 1 % by one
$\lambda_{\text{eff}}$ = 0.53 nm for DBP on PET.  For the temperature
question $\zeta = C\mu(T)$ was the right answer.  (Note: Table 2 of the
paper lists $\lambda$ = 1.060 nm at 55 °C on the low-speed branch, which
is inconsistent with the paper's own $\zeta$ = 1.96 Pa s = 298 $\mu$ and
$\kappa^0_s$ = 10.6 GHz; 0.995 nm, the trend of the column, satisfies
both and is used.)

**(b) How much of the work of adhesion is the barrier?**  Blake & Batts:
$\Delta g_s/W_a$ = 0.42-0.49 (low-speed) and 0.46-0.54 (high-speed) with
$\lambda \approx$ 0.8-1.0 nm.  Long et al. 2026 (PDMS on PET):
$\Delta g_s \approx$ 0.013 J/m² against $W_a \approx$ 0.04 J/m², ratio
0.30-0.36 ($W_a = 2\gamma$ = 36-43 mJ/m² for $\theta_0 \approx 0$),
$\lambda \approx$ 1.1 nm.  Fernández-Toledano et al. 2019 (MD, Table 1,
six couplings, $\theta_0$ = 137° → 58°): $\ln(\zeta/\eta)$ is linear in
$W_a/k_BT$ with slope 0.190 nm² and intercept $-0.77$ (rms log residual
0.10), i.e. $\Delta g_s/W_a$ = 1.23 if $\lambda$ is the lattice spacing
0.393 nm and 1.03 for the 0.43 nm jump distance they report.  (Until
2026-10-05 this entry read "slope 0.073 nm², $\Delta g_s/W_a$ = 0.48": an
unscaled design matrix in `lit_comparison.py` had silently dropped the
intercept, which is a zero-intercept fit with rms residual 0.37;
corrected, `results/lit_comparison.json` keeps the old fit under
`zero_intercept_fit`.)  So the two experiments give
$\Delta g_s \approx (0.3$-$0.5)\,W_a$ and the MD gives
$\Delta g_s \approx W_a$ with $\lambda$ the jump distance; the fraction
is not a universal constant.  Our closure writes
$\Delta G_s = \lambda_{\text{eff}}^2W_a$ (fraction 1 with an effective
length), so $\lambda_{\text{eff}}$ = 0.317 nm on glass corresponds to a
physical site spacing $\lambda = \lambda_{\text{eff}}/\sqrt{c}$ =
0.45-0.58 nm for $c$ = 0.3-0.5, in line with Blake & Shikhmurzaev's
0.6 nm, or 0.32 nm for $c$ = 1.  The exponential dependence on the
solid-liquid energy at fixed temperature is supported by all three; its
temperature dependence is not ((a)).

**(c) Viscosity series at constant $W_a$, Blake & Shikhmurzaev 2002
(water-glycerol on PET).**  Their molecular-kinetic fit ($l$ = 0.6 nm,
$K \propto 1/\mu$ from 3.3×10⁸ to 0.74×10⁶ s⁻¹) gives $\zeta/\mu$ = 38
for all eight solutions (1.5-672 mPa s) at $W_a$ = 88-95 mN/m.  The
relation of Section 3 with the glass $\lambda$ predicts 9.7 → 33: the
right magnitude at the glycerol end, a factor 4 too low at the water end,
and a rise by 3.4 that is not observed.  The rise comes entirely from the
molecular-volume prefactor $v_m/\lambda^3$ ($v_m$ triples along the
series).  So on this series $\zeta \propto \mu$ with a constant factor
holds and the $v_m$ prefactor is **not supported**; the mixture prediction
"34 → 85 on glass" of Section 4 inherits that doubt.  On our three glass
fluids the prefactor is what makes the relation work (soltrol has the
lowest $W_a$ and a high $\zeta/\mu$; without $v_m$ the two-parameter form
$\zeta/\mu = C\exp(\lambda^2W_a/k_BT)$ has rms log residual 1.6 and
leave-one-fluid-out factor 14, against 0.25 and 1.5 with it).  The two
observations are compatible only if the Eyring flow volume of a
hydrogen-bonded mixture is not its mole-average molecular volume; a
homologous alkane series on one solid would test the prefactor cleanly.
Duvivier et al. 2011 (aqueous glycerol on *glass*, pending) is the direct
check.

**(d) Capillary rise in glass, O'Loughlin et al. 2013: a conflict.**
From the collapse of $h(t)$ across radii 0.215-0.465 mm they bound the
friction: $\zeta \le$ 21.3, 2.45, 0.47 Pa s for 99.5, 85, 70 wt %
glycerol, i.e. $\zeta/\eta \le$ 19-24; pure glycerol follows Washburn
with $\theta_e = 0$.  Our fits to the glycerol datasets give $\zeta$ =
86-91 Pa s ($\zeta/\mu$ = 85-90), four times above the bound.  With
$\zeta$ = 21.3 Pa s our Level A misses those datasets by L2 = 0.016,
0.049, 0.095 (R = 0.25, 0.5, 1 mm), close to the static-angle result,
so the two cannot be reconciled by fit tolerance: their parameter
$A = \zeta\rho gR^2/(8\sigma\eta)$ would be 0.13-2.2 in our datasets, far
above the 0.1 at which deviations become visible.  Possible reasons, in
order of likelihood: (i) the Lunowa CSVs we fit are model-generated
surrogates of the Heshmati-Piri experiment, so our glycerol $\zeta$ may
reproduce Lunowa's fitted dynamic-angle model and not a measurement;
(ii) different glass preparation (KOH-cleaned borosilicate,
$\theta_e <$ 10°, 0.35 nm roughness in O'Loughlin); (iii) time
resolution (15 fps against high-speed imaging).  Until the raw
Heshmati-Piri data or O'Loughlin's $h(t)$ are available, **the glycerol
point of this study, and with it the calibration $\lambda$ = 0.317 nm,
is unconfirmed**; water and soltrol are not affected by this bound.
O'Loughlin et al. attribute their mixture deviations to an effective
viscosity (factors 1.2 and 1.6 for 85 and 70 %), with water enrichment
at the wall as a candidate mechanism, which is also a reason why a
mixture series may not test $v_m$ cleanly ((c)).

**(e) Wilhelmy-plate data on glass (Keller et al. 2007; Ranabothu et al.
2005).**  The 20 → 80 μm/s slope of Keller's $\cos\theta$ tables gives
$\zeta/\mu$ = 63 for a 975 mPa s silicone oil (our soltrol: 58-60),
76-180 for refined oils and 670-760 for a crude oil; four speeds, a
plateau above 150 μm/s and inconsistent 15/25 °C trends make this an
order-of-magnitude check only.  Ranabothu's fits ($K_w$ = 10²-10⁴ s⁻¹ at
mm/min speeds, $\theta_e$ = 30-54° on cover glass) correspond to
$\zeta/\mu \sim 10^5$ and describe a pinning-dominated regime, not the
friction of a freely advancing line.

**Revised answer.**  Write $\zeta = \Phi\cdot\mu$.  This is only a
factorisation, not a claim that the friction is "just viscosity": the
viscosity carries what the liquid molecules do to each other, and the
dimensionless factor $\Phi$ carries everything the moving liquid does
with the solid lattice (site spacing, work of adhesion, roughness and
chemistry of the particular surface).  The free-energy relation is a
model *for* $\Phi$, namely
$\Phi = (v_m/\lambda^3)\exp(\lambda^2W_a/k_BT)$; it is not replaced.
What the literature adds is how $\Phi$ behaves:
(1) for one solid-liquid pair $\Phi$ did not change between 15 and
55 °C (Blake & Batts), so in that experiment the temperature dependence
of $\zeta$ was that of $\mu$, and the exponential cannot be read as an
Arrhenius law with a fixed barrier; one pair and one temperature window
do not make this a law, and nothing excludes other dependences of $\Phi$
(surface state, humidity, adsorbed films);
(2) along a mixture series at constant $W_a$ on one solid $\Phi$ stayed
constant (Blake & Shikhmurzaev);
(3) across solid-liquid pairs $\Phi$ depends exponentially on the
solid-liquid energy, with a barrier of $(0.3$-$0.5)W_a$ in two
experiments and about $W_a$ in the MD (4.2 (b)), which is the lattice
interaction;
(4) the molecular-volume prefactor and the single $\lambda$ = 0.317 nm
rest on our three fluids only, one of which differs from an independent
experiment on a different glass, so the value of $\Phi$ on a given
surface remains something to calibrate (roughness and cleaning change
it).  In the code: evaluate the free-energy relation once per
solid-liquid pair at a reference state (`T_ref`, `W_a_ref`).

### 4.3 More than one dissipation channel: the three-interface refit (2026-10-01)

Question: the energy formulation has three interfaces at the contact
vertex; if each gets its own dissipation (THEORY.md Section 3c,
$f = (\zeta_s + \zeta_{LV}w(c))U$), does the fit improve, and does the
solid-side friction move toward the literature values?
`run_three_interface_fit.py` (Level A, all nine datasets; $\zeta$ in
units of $\mu$; "share" = fraction of the low-angle friction carried by
the liquid-vapour channel, total refitted at each share):

| dataset | one friction: $\zeta/\mu$, L2 | free two-channel fit | L2 at share 0, 0.25, 0.5, 0.75, 1 (area-rate law) | $\zeta_s = 19\mu$ held: L2 ($\zeta_{LV}/\mu$) | viscous wedge, $\ln(L/\lambda)=10$: $\zeta_s/\mu$, L2 |
|---|---|---|---|---|---|
| water 0.375 | 38.4, 0.0001 | share 0 | 0.0001 0.0004 0.0007 0.0010 0.0013 | 0.0008 (25) | 0, 0.008 |
| water 0.5 | 28.1, 0.0003 | share 0 | 0.0003 0.0008 0.0014 0.0020 0.0026 | 0.0011 (12) | 0, 0.030 |
| water 0.65 | 43.6, 0.0003 | share 0 | 0.0003 0.0007 0.0012 0.0018 0.0024 | 0.0015 (34) | 0, 0.006 |
| soltrol 0.375 | 57.9, 0.0001 | share 0 | 0.0001 0.0014 0.0030 0.0048 0.0067 | 0.0050 (65) | 19, 0.007 |
| soltrol 0.5 | 60.1, 0.0001 | share 0 | 0.0001 0.0025 0.0056 0.0092 0.0132 | 0.0100 (78) | 28, 0.011 |
| soltrol 0.65 | 60.2, 0.0001 | share 0 | 0.0001 0.0031 0.0070 0.0118 0.0174 | 0.0131 (84) | 31, 0.013 |
| glycerol 0.25 | 84.9, 0.0002 | share 0 | 0.0002 0.0007 0.0014 0.0022 0.0029 | 0.0024 (90) | 28, 0.005 |
| glycerol 0.5 | 89.2, 0.0002 | share 0 | 0.0002 0.0027 0.0060 0.0102 0.0147 | 0.0124 (131) | 56, 0.009 |
| glycerol 1 | 89.8, 0.0002 | share 0 | 0.0002 0.0050 0.0120 0.0223 0.0372 | 0.0311 (176) | 66, 0.014 |

1. **No improvement, and none possible on these data.**  One constant
   friction already reproduces every curve to $10^{-4}$, and the free fit
   puts no weight on the second channel in any of the nine datasets
   (largest fitted share 0.4 %).  This is
   what one expects if the curves were generated with a linear law: the
   Lunowa CSVs are model-generated surrogates, and their model is the
   linear law $\cos\theta_d = \cos\theta_s - \eta\,\mathrm{Ca}$.  These
   datasets therefore cannot discriminate between forms of the law; they
   contain the linear one by construction.  Raw measurements are needed
   for that question.
2. **The split can be moved, at a price that depends on the fluid.**
   For water the solid-side friction can be held at the literature level
   $19\mu$ with the liquid-vapour channel taking the rest at L2 ≈ 0.001,
   far below any experimental scatter: for water the split is not
   identifiable from a rise curve.  For soltrol and glycerol the price is
   0.002-0.03, and the liquid-vapour coefficient that the fit then needs
   changes with the radius (90, 131, 176 $\mu$ for glycerol), so the
   redistributed model is no longer a fluid property, while the single
   friction is.  The viscous-wedge law with a physical
   $\ln(L/\lambda)=10$ over-dissipates for water (solid-side friction
   driven to zero, L2 up to 0.03) and leaves radius-dependent remainders
   for the other two.
3. **Redistribution does not reconcile the glycerol conflict.**
   O'Loughlin's bound is on the whole dynamic-angle effect in their
   capillaries, whichever channel produces it.  A model that keeps the
   total dissipation and renames part of it "liquid-vapour" still predicts
   the deviation they did not see.  The difference is between the two
   experiments (glass, cleaning, roughness, and our curves being
   surrogates), as noted in Section 4.2 (d).
4. **What the extension is good for.**  It costs nothing in mesh
   independence (the global balance of THEORY.md 2.4 holds for any law;
   verified, README Results 6), it gives the advancing/receding asymmetry
   and the dependence on the wall-parallel tension component a place in
   the model, and it is the form in which a combined molecular plus
   hydrodynamic law enters without an angle.  Its parameters need data
   that sample both directions of motion or a wide range of $c$ with real
   scatter; a rise curve alone constrains only the total.

## 5. Files

* `zeta_scaling_analysis.py` — pooled fits, dimensionless groups,
  candidate relations with LOFO, molecular-kinetic $\lambda$ per fluid and
  global, figure.
* `results/zeta_scaling.json`, `fig/zeta_scaling.png`.
* `src/_contact_angle_models.py`: `LinearFriction.from_molecular_kinetic(theta_e_deg, gamma, mu, rho, molar_mass, lam=0.317e-9, T=293.15)`;
  the angle-free `MolecularKineticEnergy(gamma_lv, delta_gamma, mu, rho, molar_mass, lam, T)`
  (registry `mkt-energy`), `work_of_adhesion_fowkes`, and
  `contact_line_speed_from_force(f)` on every model.
* `run_mkt_energy_prediction.py` — zero-fit Level A rise curves for the
  nine datasets, `results/mkt_energy_prediction.json`, `fig/mkt_energy_prediction.png`.
* `run_three_interface_fit.py` → `results/three_interface_fit.json`,
  `fig/three_interface_fit.png` (Section 4.3); model
  `InterfaceRateDissipation` (registry `three-interface`).
* `lit/` — retrieved papers (`FirstauthorYEAR.pdf`) with `lit/README.md`
  (content and use of each); `lit_comparison.py` →
  `results/lit_comparison.json` (Section 4.2).
