"""Shapes of the supercells (Proposition `prop:shape` of the article): enumeration against the hyperbolic measure.

For each pair, the generic (non-isotropic) matches are enumerated and, for the supercell of layer 1 with shortest
period |p1| and area A1, the aspect s = A1/|p1|^2 is computed. The fraction with s > s0 is compared with
3/(pi s0), and the fraction with |p1| >= L with the prediction of `predict(..., min_length=L)`.
Writes figures/shapes.csv and prints a log (figures/shapes.log when run as `python examples/shapes.py`).
"""
import csv
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from supercell_count.core import (aspect_tail, cell_aspect, enumerate_matches, lattice_basis, predict,
                                  period_ratio, ratio_tail, _generic_with_min_length)
from supercell_count.materials import MATERIALS

OUT = os.path.join(os.path.dirname(__file__), '..', 'figures')
CASES = [  # name, layer 1, layer 2, eps, area, lengths L for the min-length test
    ('Z2/oblique', (1.0, 1.0, 90.0), (1.0712, 1.0232, 67.71), 0.05, 60.0, (1.0, 2.0, 3.0)),
    ('A/B', (1.0, 1.13, 77.0), (1.04, 1.21, 103.5), 0.05, 60.0, (1.0, 2.0, 3.0)),
    ('graphene/MoS2', MATERIALS['graphene'], MATERIALS['MoS2'], 0.04, 400.0, (5.0, 8.0, 10.0)),
]
S0 = (1.0, 1.5, 2.0, 3.0, 5.0)
R0 = (1.2, 1.5, 2.0, 3.0, 5.0)


def main():
    rows = []
    for name, l1, l2, eps, area, Ls in CASES:
        t = time.time()
        B1 = lattice_basis(*l1)
        ms = [x for x in enumerate_matches(l1, l2, eps, area) if not x.isotropic]
        asp = np.array([cell_aspect(B1 @ np.array(x.M, float)) for x in ms])
        rat = np.array([period_ratio(B1 @ np.array(x.M, float)) for x in ms])
        A1 = np.array([x.area for x in ms])
        short = np.sqrt(A1 / asp)
        lam = predict(l1, l2, eps, area)['regime']
        print(f'{name}: {len(ms)} generic matches, eps={eps}, A={area}, lambda={lam:.2f} ({time.time() - t:.0f} s)')
        for s0 in S0:
            f, p = float((asp > s0).mean()), aspect_tail(s0)
            rows.append({'pair': name, 'eps': eps, 'area': area, 'lambda': round(lam, 3), 'n': len(ms),
                         'test': 'aspect>', 'value': s0, 'found': round(f, 4), 'predicted': round(p, 4),
                         'ratio': round(f / p, 3)})
            print(f'  aspect > {s0:3.1f}: found {f:.3f}, predicted {p:.3f}, ratio {f / p:.2f}')
        for a in R0:
            f, p = float((rat >= a).mean()), ratio_tail(a)
            rows.append({'pair': name, 'eps': eps, 'area': area, 'lambda': round(lam, 3), 'n': len(ms),
                         'test': 'ratio>=', 'value': a, 'found': round(f, 4), 'predicted': round(p, 4),
                         'ratio': round(f / p, 3)})
            print(f'  lambda2/lambda1 >= {a:3.1f}: found {f:.3f}, predicted {p:.3f}, ratio {f / p:.2f}')
        for L in Ls:
            f, p = float((short >= L).mean()), _generic_with_min_length(area, L)
            rows.append({'pair': name, 'eps': eps, 'area': area, 'lambda': round(lam, 3), 'n': len(ms),
                         'test': 'shortest>=', 'value': L, 'found': round(f, 4), 'predicted': round(p, 4),
                         'ratio': round(f / p, 3)})
            print(f'  shortest period >= {L}: found {f:.3f}, predicted {p:.3f}, ratio {f / p:.2f}')
    with open(os.path.join(OUT, 'shapes.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
