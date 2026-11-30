"""Is the finite-size correction of Corollary 4 of order c/lambda with a stable c across generic pairs?

  python examples/convergence_pairs.py      # writes figures/convergence_pairs.csv

Three further pairs without special symmetry (cell areas of order 1), cube tolerance, eps = 0.05 and 0.02,
lambda = 2, 3, 4, 5. For each point: excess = found/predicted - 1 and lambda * excess.
"""
import csv
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from supercell_count import predict  # noqa: E402
from supercell_count.core import cell_area, count_matches  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
PAIRS = {
    'oblique A / oblique B': ((1.0, 1.13, 77.0), (1.04, 1.21, 103.5)),
    'oblique C / oblique D': ((1.0, 1.3, 100.0), (1.02, 1.25, 97.0)),
    'hexagonal / oblique E': ((1.0, 1.0, 120.0), (1.09, 1.17, 84.0)),
}

if __name__ == '__main__':
    rows = []
    only = sys.argv[1:]            # optional: indices of the pairs to run (0, 1, 2), output file per selection
    suffix = ('_' + '_'.join(only)) if only else ''
    for idx, (name, (l1, l2)) in enumerate(PAIRS.items()):
        if only and str(idx) not in only:
            continue
        s = math.sqrt(cell_area(*l1) * cell_area(*l2))
        for eps in (0.05, 0.02):
            for lam in (2, 3, 4, 5):
                A = lam * s / eps
                t = time.time()
                p = predict(l1, l2, eps, A, 'cube')
                n = count_matches(l1, l2, eps, A, 'cube')
                ex = n / p['generic_all'] - 1
                rows.append({'pair': name, 'eps': eps, 'area': round(A, 2), 'lambda': round(p['regime'], 3),
                             'found': n, 'predicted': round(p['generic_all'], 1), 'excess': round(ex, 5),
                             'lambda_times_excess': round(ex * p['regime'], 4), 'seconds': round(time.time() - t)})
                print(rows[-1], flush=True)
                with open(os.path.join(OUT, f'convergence_pairs{suffix}.csv'), 'w', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
