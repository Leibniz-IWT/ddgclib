import sys, numpy as np
sys.path.insert(0, '.')
from cases_dynamic.shear_verification.src._channel import build_channel, _error
from ddgclib.analytical import dual_cell_integrals
for r in (2, 3, 4, 5):
    HC, bV, b = build_channel(r)
    f = lambda X: np.sin(np.pi * X[:, 1])
    for v in HC.V:
        v.u = np.array([np.sin(np.pi * v.x_a[1]), 0.0])
    free = [v for v in HC.V if v not in bV]
    eA = _error(HC, free, f, 0)
    cells = dual_cell_integrals(HC, f)
    # centroid offsets of the cells
    cy = dual_cell_integrals(HC, lambda X: X[:, 1])
    off = max(abs(cy[v] / v.dual_vol - v.x_a[1]) for v in free)
    worst = max(free, key=lambda v: abs(cells[v] / v.dual_vol - v.u[0]))
    print(r, len(free), 'A', eA, 'max centroid offset/h', off * 2**r, 'worst y', worst.x_a[1])
