# Binary electrolyte–water data sources for e-NRTL fitting

Authoritative compilations of mean ionic activity coefficient γ±(m), osmotic
coefficient φ(m), and/or water activity a_w(m) at 25 °C for the target systems.
These are the standard references to fit against. The tables used for the
manuscript fit are the `*.csv` files of this folder (schema in `datasets.py`).
Each file names its source table or figure in its header.

## KOH – H₂O (headline system; NO literature e-NRTL exists — fit from scratch)
- **Hamer & Wu (1972)**, *Osmotic coefficients and mean activity coefficients of
  uni-univalent electrolytes in water at 25 °C*, J. Phys. Chem. Ref. Data **1**,
  1047. — recommended γ± and φ, ~0.1–20 mol/kg. **Primary source for KOH.**
- **Åkerlöf & Bender (1948)**, J. Am. Chem. Soc. **70**, 2366. — EMF-based γ±.
- **Balej (1985)**, Int. J. Hydrogen Energy **10**, 233. — water vapour pressure
  / a_w over KOH (useful for the alkaline-electrolysis regime, high m).

## H₂SO₄ – H₂O (2:1, bisulfate speciation — stoichiometric γ± vs speciated model)
- **Rard, Habenschuss & Spedding (1976)**, J. Chem. Eng. Data **21**, 374. —
  osmotic & activity coefficients, isopiestic.
- **Clegg, Rard & Pitzer (1994)**, J. Chem. Soc. Faraday Trans. **90**, 1875. —
  comprehensive H₂SO₄(aq) thermodynamic model / data.
- **Staples (1981)**, J. Phys. Chem. Ref. Data **10**, 779. — recommended values.
- **Que, Song & Chen (2011)**, J. Chem. Eng. Data **56**, 963 — the speciated
  symmetric e-NRTL parameters already in `lit/enrtl_parameters.py`
  (`QUE2011_TAU`); use as a cross-check / initial guess.

## KCl – H₂O (Valverde proxy; well-characterised reference salt)
- **Robinson & Stokes (1959/2002)**, *Electrolyte Solutions*, 2nd ed.,
  Appendix 8.10. — canonical γ± (the `kcl_example.csv` anchors).
- **Hamer & Wu (1972)** (as above) — γ± and φ.
- **Archer (1999)**, J. Phys. Chem. Ref. Data **28**, 1. — KCl(aq) reference model.
- **Valverde et al. (2022/2023)** — e-NRTL τ already in `lit/enrtl_parameters.py`
  (`VALVERDE2023_SALT_WATER['KCl']`); use as initial guess / cross-check.

## Notes for fitting
- Fit `gamma_pm` and `phi` jointly (they are Gibbs–Duhem-consistent; fitting
  both constrains the τ better than either alone). `residuals(..., use=('gamma_pm','phi'))`.
- **Model-form caveat:** the lumped 2-parameter e-NRTL here may be structurally
  unable to match a strong electrolyte across the full molality range (see
  `fit_example.py` output for KCl). Options, in order of effort: (i) restrict the
  fit range; (ii) also fit `A_phi` and/or `rho`; (iii) move to a speciated /
  ion-specific e-NRTL (Que2011-style) — a `SPECIATED` extension is on the roadmap.
- H₂SO₄: decide up front whether you fit **stoichiometric** γ± (treat as fully
  dissociated 2:1, `H2SO4_TEMPLATE`) or the **speciated** (HSO₄⁻/SO₄²⁻) model.
  The lumped template is the former; the latter needs the reaction equilibria in
  `lit/enrtl_parameters.py` (`QUE2011_REACTIONS`).
