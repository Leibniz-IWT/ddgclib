# e-NRTL binary fitting kit

Prepare a **clean dataset** + a **fittable forward model ("EOS")** so the toy's
electrolyte thermodynamics can be *fitted to real binary data* instead of the
current hand-tuned "representative" τ. Portable to any fitting library.

## Why
`bubble_enrtl_electrostatic_toy.py` (and everything built on it) uses
**hand-tuned, representative** τ in a **swapped** sign convention — not a
literature fetch. Literature e-NRTL exists only for H₂SO₄ (Que2011) and a few
salts (Valverde2023, in `../lit/enrtl_parameters.py`); **KOH has none** and is
currently proxied by KCl. This kit lets you fit the τ properly.

## Contents
| file | role |
|---|---|
| `enrtl_binary.py` | forward model (the "EOS"): `ENRTLParams`, `predict()`, γ±/φ/a_w, `residuals()`, `pack/unpack`, `to_toy_salt()` |
| `datasets.py` | CSV schema + `load_csv()` |
| `data/SOURCES.md` | authoritative data references per system (KOH: Hamer&Wu 1972; H₂SO₄: Rard/Clegg; KCl: Robinson&Stokes) |
| `data/kcl_example.csv` | illustrative KCl γ± anchors (demonstrates the pipeline) |
| `fit_example.py` | end-to-end `scipy.least_squares` fit driver |
| `reproduce_manuscript_fit.py` | re-runs the manuscript fit (Table 2) from the data, checks Eq. (2) as typeset against the code, and follows τ through Butler (Eq. 3) to every quoted σ_lv, increment and V_d; run from the case root |

## The model (standard convention — fit targets in **bold**)
Symmetric-reference e-NRTL = Pitzer–Debye–Hückel + lumped-salt NRTL:
- **`tau_cw`** = τ_{salt→water} (negative, ~−4…−6)
- **`tau_wc`** = τ_{water→salt} (positive, ~+8…+12)
- fixed: `alpha`=0.2, `A_phi`=0.392, `rho`=14.9; salt stoichiometry z, ν.

Observables fitted: `gamma_pm(m)`, `phi(m)` (Gibbs–Duhem-consistent — fit both),
optionally `a_w(m)`.

## Fit (any library)
```python
from scipy.optimize import least_squares
import enrtl_binary as eb
from datasets import load_csv
data = load_csv("data/KOH.csv", system="KOH")     # your data
p0   = eb.KOH_TEMPLATE
sol  = least_squares(eb.residuals, eb.pack(p0), args=(data, p0))
p_fit = eb.unpack(sol.x, p0)                        # fitted ENRTLParams
salt  = eb.to_toy_salt(p_fit, "KOH", sigma0=.17, A_s=8.4e4, V_app=27e-6, k_sech=.134)
# -> drop `salt` into systems.py in place of toy.KOH
```

## Validation (run `fit_example.py`)
- Reproduces the toy's e-NRTL to ~1e-11 for matched params; respects the DH
  limit (φ→1 as m→0); recovers synthetic τ exactly.
- KCl demo: fitting the **2 τ** matches γ± to **~7 % RMS**. Also fitting
  `A_phi`,`rho` reaches ~1.6 % but drives them **unphysical** — so fit the two
  τ only (and restrict range / go speciated if you need better; see
  `data/SOURCES.md`).

## To get to fitted manuscript numbers
1. Populate `data/KOH.csv`, `data/H2SO4.csv` (schema in `datasets.py`; sources in
   `data/SOURCES.md`).
2. `python fit_example.py data/KOH.csv KOH`.
3. `to_toy_salt(p_fit, ...)` → replace `toy.KOH` / `toy.H2SO4` in `systems.py`.
4. Re-run `decomposition.py`, `detachment_rates_case.py`; the σ(m) curves and the
   bias figures now rest on fitted thermodynamics. Update `manuscript/CORRECTIONS.md`.

**Decisions still needed** (see chat): which data source, which systems, and
which fitting library — those shape `data/*.csv` and whether we keep the lumped
model or add a speciated one.
