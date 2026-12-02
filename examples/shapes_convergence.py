"""Convergence of the shape tails of Proposition `prop:shape` as A grows (about 25 minutes).

  python examples/shapes_convergence.py

For two synthetic pairs whose tails deviate in opposite directions at A = 60, the generic (non-isotropic) matches
with spectral tolerance eps = 0.05 are enumerated for A = 30 ... 100, and the fraction whose supercell of layer 1
has aspect s > s0 is divided by the limit 3 / (pi s0). Output: one line per (pair, A).
"""
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from supercell_count.core import cell_aspect, enumerate_matches, lattice_basis, predict

CASES = [('Z2/oblique', (1.0, 1.0, 90.0), (1.0712, 1.0232, 67.71)),
         ('A/B', (1.0, 1.13, 77.0), (1.04, 1.21, 103.5))]
S0 = (1.5, 2.0, 3.0, 5.0)


def main():
    for name, l1, l2 in CASES:
        B1 = lattice_basis(*l1)
        for A in (30.0, 45.0, 60.0, 80.0, 100.0):
            t = time.time()
            ms = [x for x in enumerate_matches(l1, l2, 0.05, A) if not x.isotropic]
            s = np.array([cell_aspect(B1 @ np.array(x.M, float)) for x in ms])
            lam = predict(l1, l2, 0.05, A)['regime']
            ratios = ', '.join(f's>{s0}: {(s > s0).mean() / (3 / (math.pi * s0)):.3f}' for s0 in S0)
            print(f'{name}: A = {A:5.1f}, lambda = {lam:.2f}, {len(ms)} matches, found/limit {ratios} '
                  f'({time.time() - t:.0f} s)', flush=True)


if __name__ == '__main__':
    main()
