"""Rate of convergence of Corollary 4 for a generic pair (Z^2 / oblique), cube tolerance.

  python examples/convergence.py     # writes figures/convergence.csv, prints power-law fits

Three tolerances, areas up to lambda ~ 7. For each eps the relative excess (found/predicted - 1) is fitted
with C * A^(-delta) on the points with lambda >= 1.5. If the excess depended on lambda only, the three
series would collapse when plotted against lambda; if it depended on A only, against A.

The fits printed here use the raw ratios (prediction at A). The article fits the ratios with the prediction at
the effective area (delta = 1.12 and 1.19): that fit is in examples/discreteness.py and figures/discreteness.log.
"""
import csv
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from supercell_count import predict  # noqa: E402
from supercell_count.core import count_matches  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
L1 = (1.0, 1.0, 90.0)
L2 = (1.0712, math.hypot(0.3881, 0.9467), math.degrees(math.atan2(0.9467, 0.3881)))
SERIES = [(0.05, [30, 40, 50, 60, 70, 80, 90, 100, 115, 130, 145]),
          (0.02, [75, 100, 125, 150, 175, 200, 250, 300]),
          (0.01, [200, 300])]           # the points in figures/convergence.csv; the largest take ~20 minutes


def fit(rows):
    pts = [(r['area'], r['ratio'] - 1) for r in rows if r['lambda'] >= 1.5 and r['ratio'] > 1]
    if len(pts) < 3:
        return None
    x = np.log([p[0] for p in pts])
    y = np.log([p[1] for p in pts])
    A = np.vstack([np.ones_like(x), x]).T
    coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    s2 = resid @ resid / max(len(x) - 2, 1)
    cov = s2 * np.linalg.inv(A.T @ A)
    return -coef[1], math.sqrt(cov[1, 1]), len(pts)


if __name__ == '__main__':
    rows = []
    path = os.path.join(OUT, 'convergence.csv')
    for eps, areas in SERIES:
        for A in areas:
            t = time.time()
            p = predict(L1, L2, eps, A, 'cube')
            n = count_matches(L1, L2, eps, A, 'cube')
            rows.append({'eps': eps, 'area': A, 'lambda': round(p['regime'], 3), 'found': n,
                         'predicted': round(p['generic_all'], 1), 'ratio': round(n / p['generic_all'], 5),
                         'seconds': round(time.time() - t)})
            print(rows[-1], flush=True)
            with open(path, 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    for eps, _ in SERIES:
        r = fit([x for x in rows if x['eps'] == eps])
        if r:
            print(f'eps = {eps}: raw excess (prediction at A) ~ A^(-delta), delta = {r[0]:.2f} +- {r[1]:.2f} ({r[2]} points, lambda >= 1.5)')
        k = [round((x['ratio'] - 1) * x['lambda'], 3) for x in rows if x['eps'] == eps and x['lambda'] >= 1.5]
        print(f'eps = {eps}: lambda * excess = {k}')
