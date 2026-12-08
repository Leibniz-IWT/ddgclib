"""Numbers for doc/sections/predictive_chain.tex.

Every number quoted in the section is computed here from the tables of
lit/Blake2019.pdf (Tables 1, 2; Figs. 6-7 captions), lit/Blake2002.pdf
(Table 1; p. 201) and lit/FernandezToledano2019.pdf (Table 1; Section 2).

Run:  /home/endres/anaconda3/envs/ddg/bin/python predictive_chain_numbers.py
"""
from __future__ import annotations

import math

import numpy as np

K_B = 1.380649e-23      # J/K
H = 6.62607015e-34      # J s
N_A = 6.02214076e23     # 1/mol

# ---------------------------------------------------------------------------
# 1. Blake & Batts 2019, Tables 1 and 2 (PDF p. 109 and p. 113)
# ---------------------------------------------------------------------------
T_C = np.array([15, 25, 35, 45, 55], float)
T = T_C + 273.15
mu = np.array([26.4, 16.7, 11.2, 8.1, 6.6]) * 1e-3          # Pa s, Table 1
gam = np.array([35.0, 33.9, 32.9, 31.9, 30.9]) * 1e-3       # N/m,  Table 1
rho = np.array([1049, 1041, 1034, 1026, 1018], float)       # kg/m3, Table 1
# di-n-butyl phthalate C16H22O4
M_DBP = 16 * 12.011 + 22 * 1.008 + 4 * 15.999               # g/mol
v_L = M_DBP * 1e-3 / (rho * N_A)                            # m3, Eq. after (3): M/(N_A rho)

tab2 = {
    "low": dict(k0w=np.array([0.645, 0.992, 1.45, 1.95, 2.35]) * 1e6,
                k0s=np.array([11.3, 11.1, 10.9, 10.8, 10.6]) * 1e9,
                lam_printed=np.array([0.931, 0.947, 0.963, 0.979, 1.060]) * 1e-9,
                lam=np.array([0.931, 0.947, 0.963, 0.979, 0.995]) * 1e-9,   # 0.995 replaces 1.060
                dgs=np.array([28.8, 29.0, 29.2, 29.5, 29.7]) * 1e-3),
    "high": dict(k0w=np.array([3.87, 5.94, 8.67, 11.7, 14.1]) * 1e6,
                 k0s=np.array([67.7, 66.6, 65.5, 64.4, 63.4]) * 1e9,
                 lam_printed=np.array([0.752, 0.765, 0.778, 0.790, 0.802]) * 1e-9,
                 lam=np.array([0.752, 0.765, 0.778, 0.790, 0.802]) * 1e-9,
                 dgs=np.array([31.6, 31.9, 32.3, 32.6, 32.9]) * 1e-3),
}

print("M(DBP) = %.2f g/mol" % M_DBP)
print("v_L [1e-28 m3] =", np.round(v_L * 1e28, 3))
print("k_B T / h [THz] =", np.round(K_B * T / H / 1e12, 3))

# work of adhesion: paper quotes 69.2 (15 C) and 60.9 (55 C) mJ/m2 (p. 115);
# find the theta0 that reproduces them
for th in (0.0, 9.0, 12.0):
    Wa = gam * (1 + math.cos(math.radians(th)))
    print(f"W_a with theta0 = {th:4.1f} deg [mJ/m2]:", np.round(Wa * 1e3, 1))
W_a = gam * (1 + math.cos(math.radians(12.0)))   # closest to the paper's 69.2 / 60.9

for br, b in tab2.items():
    print(f"\n--- {br}-speed branch ---")
    lam, k0w, k0s, dgs = b["lam"], b["k0w"], b["k0s"], b["dgs"]
    zeta = K_B * T / (k0w * lam ** 3)                 # Eq. (3) with n = 1/lam^2
    print("zeta [Pa s]        :", np.round(zeta, 3))
    print("zeta/mu            :", np.round(zeta / mu, 1))
    print("ratio (zeta/mu)55/15 = %.3f" % ((zeta[-1] / mu[-1]) / (zeta[0] / mu[0])))
    print("zeta/(mu v_L) [1/m3] relative to 15 C:", np.round((zeta / mu / v_L) / (zeta[0] / mu[0] / v_L[0]), 4))
    # structure of Table 2: lam^2 / T and kappa0_s * lam
    print("lam^2/T [1e-21 m2/K]:", np.round(lam ** 2 / T * 1e21, 4))
    print("k_B T / lam^2 [mJ/m2]:", np.round(K_B * T / lam ** 2 * 1e3, 3))
    print("kappa0_s * lam [m/s]:", np.round(k0s * lam, 3))
    # consistency of Table 2 with Eqs. (4) and (5)
    k0w_from4 = k0s * H / (mu * v_L)
    print("kappa0_w from Eq.(4) [MHz]:", np.round(k0w_from4 / 1e6, 3), " printed:", np.round(k0w / 1e6, 3))
    dgs_from5 = (K_B * T / lam ** 2) * np.log(K_B * T / (H * k0s))
    print("dg_s from Eq.(5) [mJ/m2]  :", np.round(dgs_from5 * 1e3, 2), " printed:", np.round(dgs * 1e3, 1))
    expo = lam ** 2 * dgs / (K_B * T)
    print("lam^2 dg_s / k_B T        :", np.round(expo, 3))
    print("exp(lam^2 dg_s / k_B T)   :", np.round(np.exp(expo), 0))
    print("v_L / lam^3               :", np.round(v_L / lam ** 3, 4))
    Phi = v_L / lam ** 3 * np.exp(expo)
    print("Phi = (v_L/lam^3) exp(..) :", np.round(Phi, 1), "  (zeta/mu from kappa0_w:", np.round(zeta / mu, 1), ")")
    print("dg_s / W_a (theta0 = 12)  :", np.round(dgs / W_a, 3))
    print("dg_s / W_a (theta0 = 0)   :", np.round(dgs / (2 * gam), 3))
    # fixed-lambda Arrhenius reading: lam = lam(15 C), dg_s = dg_s(15 C) constant
    expo_fix = lam[0] ** 2 * dgs[0] / (K_B * T)
    print("fixed lam, fixed dg_s: exp factor relative to 15 C:", np.round(np.exp(expo_fix - expo_fix[0]), 3))
    # fixed lambda, dg_s = c W_a(T) with c = dg_s(15)/W_a(15)
    c0 = dgs[0] / W_a[0]
    expo_Wa = lam[0] ** 2 * c0 * W_a / (K_B * T)
    print("fixed lam, dg_s = c W_a(T): exp factor relative to 15 C:", np.round(np.exp(expo_Wa - expo_Wa[0]), 3))
    if br == "low":
        # the printed 1.060 nm at 55 C
        lp = b["lam_printed"][-1]
        z_p = K_B * T[-1] / (k0w[-1] * lp ** 3)
        k0s_p = K_B * T[-1] / H * math.exp(-lp ** 2 * dgs[-1] / (K_B * T[-1]))
        print(f"with the printed lam = 1.060 nm at 55 C: zeta = {z_p:.3f} Pa s ({z_p/mu[-1]:.0f} mu), "
              f"kappa0_s from Eq.(5) = {k0s_p/1e9:.2f} GHz (printed 10.6; paper p. 114: zeta = 1.96 Pa s = 298 mu)")
        z_q = K_B * T[-1] / (k0w[-1] * lam[-1] ** 3)
        k0s_q = K_B * T[-1] / H * math.exp(-lam[-1] ** 2 * dgs[-1] / (K_B * T[-1]))
        print(f"with lam = 0.995 nm: zeta = {z_q:.3f} Pa s ({z_q/mu[-1]:.0f} mu), kappa0_s = {k0s_q/1e9:.2f} GHz")

# separate fits, captions of Figs. 6 and 7 (PDF p. 113)
print("\n--- separate fits (Fig. 6: 15 C, Fig. 7: 55 C captions) ---")
for Tc, k0s_c, lam_c, k0w_c, dgs_c in [(15, 16.1e9, 0.862e-9, 1.18e6, 29.1e-3),
                                        (55, 7.79e9, 1.01e-9, 2.05e6, 28.9e-3)]:
    i = 0 if Tc == 15 else 4
    z = K_B * T[i] / (k0w_c * lam_c ** 3)
    k0w4 = k0s_c * H / (mu[i] * v_L[i])
    dgs5 = (K_B * T[i] / lam_c ** 2) * math.log(K_B * T[i] / (H * k0s_c))
    print(f"{Tc} C: zeta = kT/(kappa0_w lam^3) = {z:.2f} Pa s = {z/mu[i]:.0f} mu; "
          f"Eq.(4) would give kappa0_w = {k0w4/1e6:.2f} MHz (caption {k0w_c/1e6}); "
          f"Eq.(5) would give dg_s = {dgs5*1e3:.1f} mJ/m2 (caption {dgs_c*1e3})")

# ---------------------------------------------------------------------------
# 2. Blake & Shikhmurzaev 2002, Table 1 (PDF p. 197) and p. 201
# ---------------------------------------------------------------------------
print("\n=== Blake & Shikhmurzaev 2002 ===")
wt = np.array([16, 43, 59, 68, 70, 80, 86, 95], float)
mu2 = np.array([1.5, 4.2, 10, 19, 23, 58, 104, 672]) * 1e-3     # Pa s
sig = np.array([69.7, 64.9, 65.3, 64.8, 63.5, 64.5, 65.8, 64.5]) * 1e-3
ths = np.array([72.5, 67.0, 64.5, 65.5, 67.0, 65.2, 65.0, 62.0])
rho2 = np.array([1.036, 1.104, 1.150, 1.175, 1.181, 1.208, 1.224, 1.248]) * 1e3
T2 = np.array([22.0, 22.0, 21.1, 22.0, 24.0, 23.1, 22.3, 21.5]) + 273.15
l = 0.6e-9
K_lo, mu_lo = 3.3e8, 1.5e-3
K_hi, mu_hi = 0.74e6, 672e-3
print(f"K mu at the two quoted end points: {K_lo*mu_lo:.3e} and {K_hi*mu_hi:.3e} Pa/s... (s^-1 Pa s = Pa)")
Kmu = math.sqrt(K_lo * mu_lo * K_hi * mu_hi)       # geometric mean of the two end points
print(f"K mu (geometric mean) = {Kmu:.3e} Pa")
K = Kmu / mu2
zeta2 = K_B * T2 / (K * l ** 3)
W_a2 = sig * (1 + np.cos(np.radians(ths)))
M_w, M_g = 18.015, 92.094
x_g = (wt / 100 / M_g) / (wt / 100 / M_g + (1 - wt / 100) / M_w)
M_mix = x_g * M_g + (1 - x_g) * M_w
v_m2 = M_mix * 1e-3 / (rho2 * N_A)
print("wt% glycerol       :", wt)
print("mu [mPa s]         :", mu2 * 1e3)
print("K [1/s]            :", ["%.2e" % k for k in K])
print("zeta [Pa s]        :", np.round(zeta2, 3))
print("zeta/mu            :", np.round(zeta2 / mu2, 1))
print("W_a [mN/m]         :", np.round(W_a2 * 1e3, 1))
print("x_glycerol         :", np.round(x_g, 3))
print("v_m [1e-29 m3]     :", np.round(v_m2 * 1e29, 2), " ratio last/first = %.2f" % (v_m2[-1] / v_m2[0]))
# fixed-T variant (T = 295.15 K for all)
print("zeta/mu at a common 295.15 K: %.1f" % (K_B * 295.15 / (Kmu * l ** 3)))

# ---------------------------------------------------------------------------
# 3. Fernandez-Toledano, Blake, De Coninck 2019, Table 1 (PDF p. 325)
# ---------------------------------------------------------------------------
print("\n=== Fernandez-Toledano et al. 2019 ===")
th0 = np.array([137, 122, 110, 92, 79, 58], float)
z1 = np.array([0.15, 0.21, 0.31, 0.43, 0.53, 0.74]) * 1e-3
z2 = np.array([0.15, 0.20, 0.29, 0.39, 0.52, 0.69]) * 1e-3
zM = np.array([0.15, 0.20, 0.32, 0.41, 0.50, 0.68]) * 1e-3
gam3, eta3, T3, a_latt = 2.84e-3, 0.264e-3, 33.0, 0.393e-9
W_a3 = gam3 * (1 + np.cos(np.radians(th0)))
x3 = W_a3 / (K_B * T3)
xs = x3 * 1e-18                                   # W_a/k_BT in 1/nm^2 (scaled abscissa)
for name, z in (("zeta_MKT", zM), ("(zeta1+zeta2)/2", 0.5 * (z1 + z2))):
    y = np.log(z / eta3)
    # (a) badly scaled lstsq as in lit_comparison.py: the intercept column is
    #     numerically singular against x ~ 1e18 and is silently dropped
    A = np.column_stack([np.ones(6), x3])
    c_bad, *_ = np.linalg.lstsq(A, y, rcond=None)
    r_bad = y - A @ c_bad
    # (b) two-parameter fit with scaled abscissa (polyfit); (c) zero-intercept fit
    slope, icpt = np.polyfit(xs, y, 1)
    r_free = y - (icpt + slope * xs)
    slope0 = float(np.dot(xs, y) / np.dot(xs, xs))
    r_zero = y - slope0 * xs
    print(f"{name}:")
    print(f"   unscaled lstsq (as lit_comparison.py): intercept {c_bad[0]:.3f}, slope {c_bad[1]*1e18:.4f} nm^2, rms {np.sqrt(np.mean(r_bad**2)):.3f}")
    print(f"   zero-intercept fit                    : slope {slope0:.4f} nm^2, rms {np.sqrt(np.mean(r_zero**2)):.3f}, c = {slope0/(a_latt*1e9)**2:.2f} (a = 0.393 nm)")
    print(f"   free-intercept fit                    : intercept {icpt:.3f} (prefactor {math.exp(icpt):.3f}), slope {slope:.4f} nm^2 "
          f"-> lam_eff = {math.sqrt(slope):.3f} nm, rms {np.sqrt(np.mean(r_free**2)):.3f}, c = {slope/(a_latt*1e9)**2:.2f} (a = 0.393 nm), "
          f"{slope/0.43**2:.2f} (jump 0.43 nm)")
    print("   exponent slope*W_a/k_BT per coupling  :", np.round(slope * xs, 3))
print("W_a [mN/m]:", np.round(W_a3 * 1e3, 3), " W_a/k_BT [1e18 /m2]:", np.round(x3 * 1e-18, 3))
print("zeta_MKT/eta:", np.round(zM / eta3, 3))
# molecular volume of the LJ liquid: 19.30 atoms/nm3
v_atom = 1 / 19.30e27
print(f"v_atom = {v_atom*1e27:.4f} nm3, v_chain(8) = {8*v_atom*1e27:.3f} nm3, a^3 = {a_latt**3*1e27:.4f} nm3, "
      f"v_atom/a^3 = {v_atom/a_latt**3:.2f}, v_chain/a^3 = {8*v_atom/a_latt**3:.2f}")
