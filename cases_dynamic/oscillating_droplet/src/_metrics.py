"""Quantitative metrics for the oscillating-droplet regression harness.

Two scores gate every phase of the fix plan:

- ``equilibrium_score``: a static droplet with epsilon=0 should stay
  at rest. Small values → good equilibrium.
- ``oscillation_score``: a perturbed droplet should decay along the
  Rayleigh–Lamb envelope. Small values → good agreement.

Both consume a list of per-frame diagnostic dicts (as produced by
:func:`_plot_helpers.compute_diagnostics` + ``{'t': t}``) and emit a
JSON-serializable summary.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np

from ._analytical import (
    kinetic_energy_shape_two_fluid, max_radius_envelope,
    perturbation_surface_energy_2d, radius_perturbation,
    radius_perturbation_two_fluid,
)
from ._two_fluid_3d import perturbation_surface_energy_3d


def _as_arr(diags: Iterable[dict], key: str) -> np.ndarray:
    return np.array([float(d[key]) for d in diags])


def equilibrium_score(
    diags: list[dict],
    M0: float,
    c_s: float,
    R0: float,
) -> dict:
    """Equilibrium regression score for a static (epsilon=0) droplet.

    The three normalized pieces should all be ≪ 1 in a healthy run.
    The summary scalar is the max of the three.
    """
    t = _as_arr(diags, 't')
    KE = _as_arr(diags, 'KE')
    total_mass = _as_arr(diags, 'total_mass')
    R_max = _as_arr(diags, 'R_max')
    R_min = _as_arr(diags, 'R_min')

    KE_scale = 0.5 * M0 * c_s * c_s
    max_KE_norm = float(np.max(KE) / KE_scale) if KE_scale > 0 else float('inf')
    mass_drift = float(np.max(np.abs(total_mass - total_mass[0])) / total_mass[0])
    R_drift = float(np.max(np.abs(np.concatenate([R_max, R_min]) - R0)) / R0)

    summary = max(max_KE_norm, mass_drift, R_drift)

    return {
        'kind': 'equilibrium',
        'n_frames': int(len(t)),
        't_start': float(t[0]) if len(t) else 0.0,
        't_end': float(t[-1]) if len(t) else 0.0,
        'max_KE_normalized': max_KE_norm,
        'mass_drift': mass_drift,
        'interface_radius_drift': R_drift,
        'summary': summary,
        'inputs': {'M0': float(M0), 'c_s': float(c_s), 'R0': float(R0)},
    }


def _late_mean(err: np.ndarray) -> float:
    """Mean of the last quarter of the frames (``np.array_split`` in 4)."""
    return float(np.mean(np.array_split(np.asarray(err), 4)[-1]))


def oscillation_score(
    diags: list[dict],
    R0: float,
    epsilon: float,
    l: int,
    omega: float,
    beta: float,
) -> dict:
    """Oscillation regression score.

    L2 error of r_apex(t) against Rayleigh–Lamb evaluated at the actual
    tracked apex angle theta_apex(t) (per-frame, not fixed to 0). Also
    returns mass drift and a flag for KE monotonic decay in the tail.

    ``late_mean_error_normalized`` (laneS, 2026-12-06) is the SIGNED mean
    of the same error over the last quarter of the frames, in units of
    eps R0 (positive = the droplet decays too slowly).  The l2 of the 2D
    default passes through a sign change of this error between
    refinement 3/3 and 4/4, so it is pinned beside the l2.
    """
    t = _as_arr(diags, 't')
    r_apex = _as_arr(diags, 'r_apex')
    theta_apex = _as_arr(diags, 'theta_apex')
    KE = _as_arr(diags, 'KE')
    total_mass = _as_arr(diags, 'total_mass')

    r_analytical = np.array([
        float(radius_perturbation(ti, thi, R0, epsilon, l, omega, beta))
        for ti, thi in zip(t, theta_apex)
    ])

    l2_err = float(np.sqrt(np.mean((r_apex - r_analytical) ** 2)) / (epsilon * R0))
    linf_err = float(np.max(np.abs(r_apex - r_analytical)) / (epsilon * R0))
    late_err = _late_mean(r_apex - r_analytical) / (epsilon * R0)

    # KE should be non-growing after the first relaxation; flag the
    # ratio of tail-max to overall-max. 1.0 means KE kept growing;
    # near 0 means it decayed properly.
    if len(KE) >= 4:
        tail = KE[len(KE) // 2:]
        head_max = float(np.max(KE[: len(KE) // 2]))
        tail_max = float(np.max(tail))
        tail_growth = tail_max / head_max if head_max > 0 else float('inf')
    else:
        tail_growth = float('nan')

    mass_drift = float(np.max(np.abs(total_mass - total_mass[0])) / total_mass[0])

    summary = max(l2_err, mass_drift, max(0.0, tail_growth - 1.0))

    return {
        'kind': 'oscillation',
        'n_frames': int(len(t)),
        't_start': float(t[0]) if len(t) else 0.0,
        't_end': float(t[-1]) if len(t) else 0.0,
        'l2_error_normalized': l2_err,
        'linf_error_normalized': linf_err,
        'late_mean_error_normalized': late_err,
        'tail_growth': tail_growth,
        'mass_drift': mass_drift,
        'summary': summary,
        'inputs': {
            'R0': float(R0), 'epsilon': float(epsilon), 'l': int(l),
            'omega': float(omega), 'beta': float(beta),
        },
    }


def add_two_fluid_reference(
    score: dict,
    diags: list[dict],
    R0: float,
    epsilon: float,
    l: int,
    omega_two_fluid: float,
    beta_two_fluid: float,
    beta_energy: float | None = None,
    radius: str = 'apex',
) -> dict:
    """Attach the two-fluid-reference error to an oscillation score.

    Computes the same apex-tracked L2/Linf construction as
    :func:`oscillation_score` but against
    :func:`~._analytical.radius_perturbation_two_fluid` with the
    two-fluid dispersion ``(omega, beta)``
    (:func:`~._analytical.two_fluid_omega_beta_2d`).  The pinned
    single-fluid fields (``l2_error_normalized``, ``summary``, ...)
    are left untouched — regression continuity — and all new keys are
    suffixed ``_two_fluid``.  ``beta_energy`` optionally records the
    closed-form Lamb-method estimate
    (:func:`~._analytical.lamb_damping_rate_two_fluid`) for
    side-by-side reporting.  Mutates and returns *score*.

    ``radius='R_max'`` (laneR, 2026-12-06, the 3D score): the error of
    ``R_max(t)`` against the reference at theta = 0, the construction of
    the primary metric of :func:`oscillation_score_3d`, with the 3D
    ``(omega, beta)`` of
    :func:`~._two_fluid_3d.two_fluid_omega_beta_3d`.  ``'apex'``
    (default) is the 2D construction above.
    """
    if radius not in ('apex', 'R_max'):
        raise ValueError(f"radius must be 'apex' or 'R_max', got {radius!r}")
    t = _as_arr(diags, 't')
    if radius == 'R_max':
        r_apex = _as_arr(diags, 'R_max')
        theta_apex = np.zeros_like(t)
    else:
        r_apex = _as_arr(diags, 'r_apex')
        theta_apex = _as_arr(diags, 'theta_apex')

    r_ref = np.array([
        float(radius_perturbation_two_fluid(
            ti, thi, R0, epsilon, l, omega_two_fluid, beta_two_fluid))
        for ti, thi in zip(t, theta_apex)
    ])
    score['l2_error_normalized_two_fluid'] = float(
        np.sqrt(np.mean((r_apex - r_ref) ** 2)) / (epsilon * R0))
    score['linf_error_normalized_two_fluid'] = float(
        np.max(np.abs(r_apex - r_ref)) / (epsilon * R0))
    score['late_mean_error_normalized_two_fluid'] = (
        _late_mean(r_apex - r_ref) / (epsilon * R0))
    score['inputs_two_fluid'] = {
        'omega': float(omega_two_fluid),
        'beta': float(beta_two_fluid),
        'beta_energy': None if beta_energy is None else float(beta_energy),
    }
    return score


def _half_ratio(KE: np.ndarray) -> float:
    """Second-half max over first-half max: the split of ``tail_growth``."""
    head_max = float(np.max(KE[: len(KE) // 2]))
    return float(np.max(KE[len(KE) // 2:])) / head_max if head_max > 0 \
        else float('inf')


def _late_ratio(KE: np.ndarray) -> float:
    """Max of the last quarter of the frames over the max before it."""
    k = 3 * len(KE) // 4
    before = float(np.max(KE[:k]))
    return float(np.max(KE[k:])) / before if before > 0 else float('inf')


def add_two_fluid_ke_gate(
    score: dict,
    diags: list[dict],
    R0: float,
    epsilon: float,
    l: int,
    gamma: float,
    omega_two_fluid: float,
    beta_two_fluid: float,
    dim: int = 2,
) -> dict:
    """Attach the recalibrated KE channels to an oscillation score
    (laneT, 2026-12, for 2D; the rule that reads them is
    :func:`tail_gate_two_fluid`).  ``dim=3`` (laneR, 2026-12-06): the
    same channels on a 3D score, with the 3D ``(omega, beta)`` of
    :func:`~._two_fluid_3d.two_fluid_omega_beta_3d` and the free energy
    of the Legendre mode,
    :func:`~._two_fluid_3d.perturbation_surface_energy_3d` (the energy
    bound holds for ``perturbation='legendre'`` only).

    The pinned ``tail_growth`` (second-half KE max over first-half KE
    max) is left untouched.  It was gated at 1, which holds for a
    decaying single-fluid KE; the KE of the two-fluid reference,
    :func:`~._analytical.kinetic_energy_shape_two_fluid`, still rises
    on the scored horizon.  New keys:

    - ``tail_growth_two_fluid_ref``: the same half-split ratio of the
      reference KE shape sampled at the frame times of this run.
    - ``tail_deviation_two_fluid``: ``tail_growth /
      tail_growth_two_fluid_ref - 1``.  0 is the reference's late-KE
      ratio, negative is a KE that fades earlier than the reference,
      positive one that grows later than it.
    - ``ke_max_over_surface_energy``: ``max KE`` over the free energy of
      the initial perturbation
      (:func:`~._analytical.perturbation_surface_energy_2d`, in 3D
      :func:`~._two_fluid_3d.perturbation_surface_energy_3d`).  A run
      started from rest cannot exceed 1; this is the scale the half-split
      ratio cannot see (a KE pump with a flat noisy KE has an
      unremarkable ratio at 1e4 times the available energy).
    - ``ke_late_growth``, ``ke_late_growth_two_fluid_ref``: max KE of the
      last quarter of the frames over the max before it, for the run and
      for the reference shape.  Where the reference value is below 1
      (the horizon reaches past the reference's KE maximum, as the 2x
      endurance horizon does) a run at or above 1 is still setting new
      KE maxima while the reference decays.
    - ``summary_two_fluid_gate`` (laneC of December): the scalar
      ``summary`` with its old gate term ``tail_growth - 1`` replaced by
      the absolute checks of :func:`tail_gate_two_fluid`: ``max(l2,
      mass drift, ke_max_over_surface_energy - 1, ke_late_growth - 1
      where the reference's is below 1)``, excesses clipped at 0.  It
      equals the l2 error for a run that passes those checks.  The
      ``tail`` check of the gate is relative to a pin and is not in it;
      ``summary`` itself is unchanged.
    - ``ke_regrowth_after_ref_peak`` (laneR, 2026-12-06): over the frames
      from the reference's KE maximum on, the largest ``KE(t)`` over the
      smallest KE between that maximum and ``t``.  The reference decays
      monotonically there, so its value is 1; a run reads 1 while its KE
      falls and the factor of the rise once it grows again from a trough.
      1 where the horizon ends before the reference's maximum (the 2D
      scored horizon).  ``ke_late_growth`` compares with the largest KE
      of the whole run and cannot see a regrowth below an early burst:
      the 3D arms with ``projection_every > 1`` rise 3.1 to 3.4 times on
      the 2x horizon under an early maximum that the unperturbed droplet
      produces as well, with ``ke_late_growth`` 0.51 to 0.88.  Measured
      2D, 2x horizon: default and previous default 1.0, cadence 3 / 5
      1.0005 / 1.0010, bare Delaunay 2.22.

    Mutates and returns *score*.
    """
    t = _as_arr(diags, 't')
    KE = _as_arr(diags, 'KE')
    ref = np.asarray(kinetic_energy_shape_two_fluid(
        t, omega_two_fluid, beta_two_fluid), dtype=float)
    if dim not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim}")
    energy = (perturbation_surface_energy_2d if dim == 2
              else perturbation_surface_energy_3d)
    E0 = float(energy(R0, epsilon, l, gamma))
    tail_ref = _half_ratio(ref)
    score['tail_growth_two_fluid_ref'] = tail_ref
    score['tail_deviation_two_fluid'] = _half_ratio(KE) / tail_ref - 1.0
    score['ke_max_over_surface_energy'] = float(np.max(KE)) / E0
    score['ke_late_growth'] = _late_ratio(KE)
    score['ke_late_growth_two_fluid_ref'] = _late_ratio(ref)
    score['surface_energy'] = E0
    k = int(np.argmax(ref))
    if k >= len(KE) - 1:
        score['ke_regrowth_after_ref_peak'] = 1.0
    else:
        trough = np.minimum.accumulate(KE[k:])
        with np.errstate(divide='ignore', invalid='ignore'):
            rise = np.where(trough > 0, KE[k:] / trough,
                            np.where(KE[k:] > 0, np.inf, 1.0))
        score['ke_regrowth_after_ref_peak'] = float(np.max(rise))
    late_excess = (score['ke_late_growth'] - 1.0
                   if score['ke_late_growth_two_fluid_ref'] < 1.0 else 0.0)
    score['summary_two_fluid_gate'] = max(
        score['l2_error_normalized'], score['mass_drift'],
        max(0.0, score['ke_max_over_surface_energy'] - 1.0),
        max(0.0, late_excess))
    return score


def tail_gate_two_fluid(score: dict, pin: dict,
                        regrowth: bool = False) -> dict:
    """Recalibrated tail gate of the 2D droplet (laneT, 2026-12): the
    verdict of *score* against *pin*, both scored on the SAME horizon
    with :func:`add_two_fluid_ke_gate`.

    - ``energy_bound``: ``ke_max_over_surface_energy <= 1`` (physics, no
      threshold to choose).
    - ``tail``: ``|tail_deviation_two_fluid|`` at most the pin's (the
      late-KE ratio is at least as close to the reference's).
    - ``late_growth``: ``ke_late_growth < 1`` wherever the reference's
      is (no new KE maximum in the last quarter once the reference
      decays there).

    The flip rule of the protocol (debugging_plan.md) asks for
    ``passed`` on the scored horizon AND on the 2x horizon, next to a
    better l2.

    ``regrowth=True`` (laneR, 2026-12-06, the 3D rule) adds

    - ``regrowth``: ``ke_regrowth_after_ref_peak`` at most the pin's (no
      KE rise after the reference's KE maximum that the pin does not
      have).  Relative to the pin like ``tail``; with a pin at exactly 1
      it rejects any rise, which is why it is not part of the 2D rule
      (2D cadence 3 / 5 read 1.0005 / 1.0010 on 2x).
    """
    out = {
        'energy_bound': score['ke_max_over_surface_energy'] <= 1.0,
        'tail': (abs(score['tail_deviation_two_fluid'])
                 <= abs(pin['tail_deviation_two_fluid'])),
        'late_growth': (score['ke_late_growth_two_fluid_ref'] >= 1.0
                        or score['ke_late_growth'] < 1.0),
    }
    if regrowth:
        out['regrowth'] = (score['ke_regrowth_after_ref_peak']
                           <= pin['ke_regrowth_after_ref_peak'])
    out['passed'] = all(out.values())
    return out


def oscillation_score_3d(
    diags: list[dict],
    R0: float,
    epsilon: float,
    l: int,
    omega: float,
    beta: float,
    r_boundary: float | None = None,
    saturation_frac: float = 0.9,
    perturbation: str = 'legendre',
) -> dict:
    """3D oscillation regression score (Tier 3B harness, 06 §1.6).

    Primary metric: L2 error of R_max(t) against the Rayleigh–Lamb
    ``max_radius_envelope`` (theta=0), normalized by ``epsilon * R0``
    exactly like the 2D ``oscillation_score``.  ``omega``/``beta`` are
    the 3D values from ``_analytical`` (Miller–Scriven outer-density
    correction when the runner passes ``rho_outer``; Lamb ``beta_3d``).

    When per-frame apex tracking is recorded (``r_apex`` +
    ``theta_apex``, with theta measured from the perturbation axis —
    the 3D runner uses ``compute_diagnostics(..., polar_axis='z')``),
    a secondary apex score against ``radius_perturbation`` at the
    tracked angle is included (``apex_l2_error_normalized`` /
    ``apex_linf_error_normalized``); otherwise those keys are None.
    *perturbation* is the initial shape of the run
    (``setup_oscillating_droplet(perturbation=)``, recorded in
    ``inputs``) and selects the angular factor of that reference:
    ``'legendre'`` (the 3D default since laneE, 2026-12-04) reads
    ``P_l(cos theta_apex)``, ``'cos'`` (the shape of every 3D pin
    before) reads ``cos(l theta_apex)``.  The two agree at theta = 0, so
    the primary R_max score does not depend on it.

    Boundary-saturation guard: the documented 3D artefact
    (DEVELOPMENT.md Tier 3B note) is R_max inflating until interface
    vertices pile up at the outer mesh boundary (~5·R0).  When
    *r_boundary* is given (the runner passes ``L_domain``), any frame
    with ``R_max >= saturation_frac * r_boundary`` sets
    ``boundary_saturation: True`` — the numeric scores are still
    reported but must NOT be read as a physics comparison.

    Optional per-frame fields consumed when present on every frame
    (A/B bookkeeping checks for the dual-only retopo policy):

    - ``total_dual_vol``: reports ``dual_vol_step0_jump`` (the known
      frame-0→1 boundary-cell-zeroing + mps.refresh transition) and
      ``dual_vol_drift_post`` (max relative drift from frame 1 on).
    - ``n_interface``: reports start/end/min/max interface counts.
    """
    t = _as_arr(diags, 't')
    R_max = _as_arr(diags, 'R_max')
    KE = _as_arr(diags, 'KE')
    total_mass = _as_arr(diags, 'total_mass')

    R_env = np.asarray(
        max_radius_envelope(t, R0, epsilon, omega, beta, l=l), dtype=float,
    )
    l2_err = float(np.sqrt(np.mean((R_max - R_env) ** 2)) / (epsilon * R0))
    linf_err = float(np.max(np.abs(R_max - R_env)) / (epsilon * R0))
    # laneS: the signed last-quarter error, as in the 2D score (on R_max)
    late_err = _late_mean(R_max - R_env) / (epsilon * R0)

    # Secondary apex score (same construction as the 2D score).
    apex_l2 = apex_linf = None
    if all(('r_apex' in d and 'theta_apex' in d) for d in diags):
        r_apex = _as_arr(diags, 'r_apex')
        theta_apex = _as_arr(diags, 'theta_apex')
        r_analytical = np.array([
            float(radius_perturbation(ti, thi, R0, epsilon, l, omega, beta,
                                      shape=perturbation))
            for ti, thi in zip(t, theta_apex)
        ])
        apex_l2 = float(
            np.sqrt(np.mean((r_apex - r_analytical) ** 2)) / (epsilon * R0)
        )
        apex_linf = float(
            np.max(np.abs(r_apex - r_analytical)) / (epsilon * R0)
        )

    # KE tail flag — identical to the 2D score.
    if len(KE) >= 4:
        tail = KE[len(KE) // 2:]
        head_max = float(np.max(KE[: len(KE) // 2]))
        tail_max = float(np.max(tail))
        tail_growth = tail_max / head_max if head_max > 0 else float('inf')
    else:
        tail_growth = float('nan')

    mass_drift = float(np.max(np.abs(total_mass - total_mass[0])) / total_mass[0])

    # Boundary-saturation artefact detection.
    R_max_peak = float(np.max(R_max))
    boundary_saturation = False
    n_saturated_frames = 0
    if r_boundary is not None:
        thresh = saturation_frac * float(r_boundary)
        n_saturated_frames = int(np.sum(R_max >= thresh))
        boundary_saturation = bool(n_saturated_frames > 0)

    summary = max(l2_err, mass_drift, max(0.0, tail_growth - 1.0))

    score = {
        'kind': 'oscillation_3d',
        'n_frames': int(len(t)),
        't_start': float(t[0]) if len(t) else 0.0,
        't_end': float(t[-1]) if len(t) else 0.0,
        'l2_error_normalized': l2_err,
        'linf_error_normalized': linf_err,
        'late_mean_error_normalized': late_err,
        'apex_l2_error_normalized': apex_l2,
        'apex_linf_error_normalized': apex_linf,
        'tail_growth': tail_growth,
        'mass_drift': mass_drift,
        'R_max_peak': R_max_peak,
        'boundary_saturation': boundary_saturation,
        'n_saturated_frames': n_saturated_frames,
        'summary': summary,
        'inputs': {
            'R0': float(R0), 'epsilon': float(epsilon), 'l': int(l),
            'omega': float(omega), 'beta': float(beta),
            'r_boundary': None if r_boundary is None else float(r_boundary),
            'saturation_frac': float(saturation_frac),
            'perturbation': perturbation,
        },
    }

    # Optional A/B bookkeeping diagnostics.
    if all('total_dual_vol' in d for d in diags):
        V = _as_arr(diags, 'total_dual_vol')
        if len(V) >= 2 and V[0] > 0:
            score['dual_vol_step0_jump'] = float(abs(V[1] - V[0]) / V[0])
        if len(V) >= 2 and V[1] > 0:
            score['dual_vol_drift_post'] = float(
                np.max(np.abs(V[1:] - V[1])) / V[1]
            )
    if all('n_interface' in d for d in diags):
        n_if = _as_arr(diags, 'n_interface').astype(int)
        score['n_interface_start'] = int(n_if[0])
        score['n_interface_end'] = int(n_if[-1])
        score['n_interface_min'] = int(np.min(n_if))
        score['n_interface_max'] = int(np.max(n_if))

    return score


def save_score(path: str | Path, score: dict, methods=None) -> None:
    """Write *score* as JSON.

    *methods* (a ``ddgclib.methods.SolverMethods``) is embedded under the
    ``'methods'`` key so the score is self-describing: a baseline pins a
    number AND the configuration that produced it, and
    :func:`diff_baselines` flags a configuration drift before comparing
    numbers.  Reproducibility rule of the campaign (debugging_plan.md,
    2026-09-25): every scored run passes its config here.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if methods is not None:
        score = dict(score)
        score['methods'] = methods.to_dict()
    with open(path, 'w') as f:
        json.dump(score, f, indent=2, sort_keys=True)


def load_score(path: str | Path) -> dict:
    with open(path) as f:
        return json.load(f)


def diff_baselines(baseline_path: str | Path, current_path: str | Path) -> dict:
    """Print and return a comparison between a baseline and a current run.

    Positive delta on ``summary`` means the current run is WORSE.
    """
    base = load_score(baseline_path)
    curr = load_score(current_path)
    assert base['kind'] == curr['kind'], (
        f"kind mismatch: {base['kind']} vs {curr['kind']}"
    )

    # Configuration drift check (reproducibility rule, 2026-09-25): the
    # numbers are only comparable if the solver methods match.
    mb, mc = base.get('methods'), curr.get('methods')
    _doc_fields = ('label', 'notes')   # documentation, not method choices
    if mb is not None and mc is not None:
        # A score written before an axis existed reads as that axis'
        # default (laneL: else every new axis reports a difference).
        from ddgclib.methods import AXES

        def _get(m, k):
            return m[k] if k in m else (AXES[k].default if k in AXES
                                        else None)

        changed = sorted(k for k in set(mb) | set(mc)
                         if k not in _doc_fields
                         and _get(mb, k) != _get(mc, k))
        if changed:
            print(f"\n!! SOLVER METHODS DIFFER from the baseline on: "
                  + ', '.join(f"{k}: {_get(mb, k)!r} -> {_get(mc, k)!r}"
                              for k in changed))
            print("!! (a different method, not a regression of the same one)")
    elif mb is None or mc is None:
        print("\n?? one of the scores carries no 'methods' block; comparison "
              "is not configuration-checked")

    keys = sorted(k for k in base if isinstance(base[k], (int, float)))
    rows = []
    for k in keys:
        b = float(base[k])
        c = float(curr[k])
        delta = c - b
        rel = (delta / b) if b != 0 else float('inf')
        rows.append((k, b, c, delta, rel))

    print(f"\n=== {base['kind']} score: {baseline_path} -> {current_path} ===")
    print(f"{'metric':<28} {'baseline':>14} {'current':>14} "
          f"{'delta':>14} {'rel':>10}")
    for k, b, c, d, r in rows:
        marker = '  '
        if k == 'summary':
            marker = '!!' if d > 0 else '  '
        print(f"{marker}{k:<26} {b:>14.4e} {c:>14.4e} {d:>+14.4e} {r:>+10.2%}")

    return {
        'kind': base['kind'],
        'baseline': base,
        'current': curr,
        'improved': float(curr['summary']) <= float(base['summary']),
    }
