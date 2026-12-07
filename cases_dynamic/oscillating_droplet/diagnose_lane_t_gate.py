#!/usr/bin/env python3
"""laneT (2026-12): the recalibrated tail gate of the 2D oscillating
droplet, read off the arms of ``diagnose_lane_d_arms.py``.

MEASUREMENT ONLY, and no run of its own: the arms are scored by the
shipped runner through ``diagnose_lane_d_arms.py run --dim 2 --arm NAME
[--horizon 2] --out DIR`` (one fresh process each).  This script reads
their ``score.json`` / ``score_h2.json`` and prints

- the old gate (``tail_growth`` against the pin) and the new channels
  (``src/_metrics.py:add_two_fluid_ke_gate``) on the scored horizon and
  on the 2x endurance horizon, and
- the verdict of ``src/_metrics.py:tail_gate_two_fluid`` and of the flip
  rule (protocol rule 5 of debugging_plan.md): lower l2 against both
  references, the gate passed on the scored horizon AND on 2x.

The pin of the comparison is the arm ``--pin``.  Its default is ``p2``,
the default preset ``oscillating_droplet_2D`` since the laneT flip (the
arms are ``replace`` keywords on ``oscillating_droplet_2D_projection1``,
so ``p2`` IS the default).  laneT's own tables were printed with ``--pin
base``, the every-step projection that was the default before its flip:
pass that option to reproduce them.

Usage (repo root, ddg env python)::

    D=cases_dynamic/oscillating_droplet
    for a in base bare dual_only p2 p3 p5 p2_dual_only p3_dual_only p5_dual_only; do
      python $D/diagnose_lane_d_arms.py run --dim 2 --arm $a --out DIR
      python $D/diagnose_lane_d_arms.py run --dim 2 --arm $a --horizon 2 --out DIR
    done
    python $D/diagnose_lane_t_gate.py table --out DIR [--pin p2] [--refine N]
    python $D/diagnose_lane_t_gate.py table --out DIR --pin base   # laneT log

A ``score.json`` written before laneT (the laneD scratch tree) is
completed from its ``diag_series.json``.

laneR (2026-12-06): ``table --dim 3`` reads the 3D arms
(``DIR/3d_<arm>[_h2]/``; the 3D runner writes the same channels against
the 3D two-fluid reference, ``src/_two_fluid_3d.py``).  The 3D pin is
the arm ``base``, so pass ``--pin base``.  In 3D the verdict includes
the check ``regrowth`` (``tail_gate_two_fluid(..., regrowth=True)``: no
KE rise after the reference's KE maximum that the pin does not have);
the column is printed in 2D as well and is not part of the 2D verdict.

laneQ (2026-12-07): the 3D default is the arm ``fb_p2`` (force balance,
``projection_every=2``); ``base`` is the default until then and
reproduces the tables of the laneR log, ``--pin fb`` (the force balance
with the every-step projection) those of the laneQ log.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from cases_dynamic.oscillating_droplet.src._metrics import (  # noqa: E402
    add_two_fluid_ke_gate, tail_gate_two_fluid,
)
from cases_dynamic.oscillating_droplet.src._params import (  # noqa: E402
    R0, epsilon, gamma, l,
)

HORIZONS = (1, 2)


REFINE = None       # --refine N: the arms run with --refine N (2d_<arm>_r<N>)
DIM = 2             # --dim 3: the 3D arms (laneR)


def _path(out: str, arm: str, horizon: int, name: str = 'score') -> str:
    sfx = '' if horizon == 1 else f'_h{horizon}'
    r = f'_r{REFINE}' if REFINE else ''
    rs = f'_r{REFINE}{REFINE}' if REFINE and DIM == 3 else ''
    return os.path.join(out, f'{DIM}d_{arm}{r}{sfx}', 'results',
                        f'{name}{rs}{sfx}.json')


def load(out: str, arm: str, horizon: int) -> dict | None:
    """The arm's score; a score written before laneT is completed from
    the ``diag_series`` next to it (the channels are functions of the
    recorded frames only)."""
    p = _path(out, arm, horizon)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        score = json.load(f)
    if ('tail_deviation_two_fluid' not in score
            or 'ke_regrowth_after_ref_peak' not in score):   # pre-laneR
        with open(_path(out, arm, horizon, 'diag_series')) as f:
            diags = json.load(f)['diags']
        tf = score['inputs_two_fluid']
        add_two_fluid_ke_gate(score, diags, R0=R0, epsilon=epsilon, l=l,
                              gamma=gamma, omega_two_fluid=tf['omega'],
                              beta_two_fluid=tf['beta'], dim=DIM)
    return score


def arms_found(out: str) -> list[str]:
    r = f'_r{REFINE}' if REFINE else ''
    names = (d[3:len(d) - len(r)] for d in os.listdir(out)
             if d.startswith(f'{DIM}d_') and d.endswith(r))
    return sorted(a for a in names if '_r' not in a and '_h' not in a
                  and '_eps' not in a
                  and os.path.exists(_path(out, a, 1)))


def table(out: str, pin: str) -> str:
    pins = {h: load(out, pin, h) for h in HORIZONS}
    if pins[1] is None:
        raise SystemExit(f'pin arm {pin!r} has no score under {out}')
    lines = []
    for h in HORIZONS:
        if pins[h] is None:
            continue
        ref = pins[h]
        lines += [
            '',
            f'horizon {h} x t_end (t_end = {ref["t_end"]:.4f} s, '
            f'{ref["n_frames"]} frames); reference KE shape: tail '
            f'{ref["tail_growth_two_fluid_ref"]!r}, late growth '
            f'{ref["ke_late_growth_two_fluid_ref"]!r}; surface energy '
            f'{ref["surface_energy"]!r} J',
            '',
            '| arm | l2 | l2 two-fluid | tail (old) | old gate: tail <= '
            'pin | tail deviation | KE max / E0 | late growth | energy '
            'bound | tail | late growth | new gate | KE regrowth after '
            'the reference peak | regrowth |',
            '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|',
        ]
        for arm in arms_found(out):
            s = load(out, arm, h)
            if s is None:
                continue
            v = tail_gate_two_fluid(s, ref)         # laneT's three checks
            reg = tail_gate_two_fluid(s, ref, regrowth=True)['regrowth']
            yn = lambda b: 'pass' if b else 'FAIL'   # noqa: E731
            lines.append(
                f"| `{arm}` | {s['l2_error_normalized']!r} | "
                f"{s['l2_error_normalized_two_fluid']!r} | "
                f"{s['tail_growth']!r} | "
                f"{yn(s['tail_growth'] <= ref['tail_growth'])} | "
                f"{s['tail_deviation_two_fluid']:+.6f} | "
                f"{s['ke_max_over_surface_energy']:.4e} | "
                f"{s['ke_late_growth']:.6f} | {yn(v['energy_bound'])} | "
                f"{yn(v['tail'])} | {yn(v['late_growth'])} | "
                f"{yn(v['passed'])} | "
                f"{s['ke_regrowth_after_ref_peak']:.4f} | {yn(reg)} |")
    # flip rule: better l2 on the scored horizon, gate on both horizons
    lines += ['', f'flip rule against the pin `{pin}`:', '',
              '| arm | l2 lower | l2 two-fluid lower | gate 1x | '
              'gate 2x | verdict |'
              + (' regrowth 1x | regrowth 2x | verdict with regrowth '
                 '(the 3D rule) |' if DIM == 3 else ''),
              '|---|---|---|---|---|---|' + ('---|---|---|' if DIM == 3
                                             else '')]
    for arm in arms_found(out):
        if arm == pin:
            continue
        s1, s2 = load(out, arm, 1), load(out, arm, 2)
        l2 = s1['l2_error_normalized'] < pins[1]['l2_error_normalized']
        l2tf = (s1['l2_error_normalized_two_fluid']
                < pins[1]['l2_error_normalized_two_fluid'])
        g1 = tail_gate_two_fluid(s1, pins[1])['passed']
        g2 = (None if s2 is None or pins[2] is None
              else tail_gate_two_fluid(s2, pins[2])['passed'])
        verdict = ('no 2x run' if g2 is None else
                   'PASSES' if (l2 and l2tf and g1 and g2) else 'fails')
        row = f'| `{arm}` | {l2} | {l2tf} | {g1} | {g2} | {verdict} |'
        if DIM == 3:
            r1 = tail_gate_two_fluid(s1, pins[1], regrowth=True)['regrowth']
            r2 = (None if g2 is None else tail_gate_two_fluid(
                s2, pins[2], regrowth=True)['regrowth'])
            v3 = ('no 2x run' if g2 is None else 'PASSES'
                  if (l2 and l2tf and g1 and g2 and r1 and r2) else 'fails')
            row += f' {r1} | {r2} | {v3} |'
        lines.append(row)
    return '\n'.join(lines)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('task', choices=('table',))
    ap.add_argument('--out', required=True)
    ap.add_argument('--pin', default='p2',
                    help="the arm the gate and the flip rule compare with "
                         "(default 'p2', the default preset; 'base' "
                         "reproduces the tables of the laneT log)")
    ap.add_argument('--refine', type=int, default=None,
                    help='table of the arms run with --refine N (default: '
                         'the pinned refinement 3/3)')
    ap.add_argument('--dim', type=int, choices=(2, 3), default=2,
                    help='3: the 3D arms (laneR; pin arm: base until '
                         'laneQ 2026-12-07, fb_p2 since)')
    a = ap.parse_args()
    REFINE = a.refine
    DIM = a.dim
    print(table(a.out, a.pin))
