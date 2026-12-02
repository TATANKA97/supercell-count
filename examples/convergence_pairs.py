"""Is the finite-size correction of Corollary 4 of order c/lambda with a stable c across generic pairs?

  python examples/convergence_pairs.py          # all pairs, writes figures/convergence_pairs.csv
  python examples/convergence_pairs.py 1        # only pair 1, writes figures/convergence_pairs_1.csv
  python examples/convergence_pairs.py merge    # writes figures/convergence_pairs_all.csv (read by discreteness.py)

Three further pairs without special symmetry (cell areas of order 1), cube tolerance, eps = 0.05 and 0.02,
lambda = 2, 3, 4, 5. For each point: excess = found/predicted - 1 and lambda * excess.

The committed files come from three runs (pair 0 in convergence_pairs.csv, pair 1 in _1, pair 2 in _2), each
stopped when the next point became too slow: 16 of the 24 points were computed (all of eps = 0.05; at eps = 0.02,
lambda = 2-4 for pair 0 and lambda = 2 for pair 1). `merge` joins them; the article uses these 16 points.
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

def merge():
    rows = []
    for part in ('_2', '', '_1'):           # hexagonal / E, A / B, C / D, as in figures/discreteness.log
        with open(os.path.join(OUT, f'convergence_pairs{part}.csv')) as f:
            rows += list(csv.DictReader(f))
    with open(os.path.join(OUT, 'convergence_pairs_all.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), 'points written to convergence_pairs_all.csv')


if __name__ == '__main__' and sys.argv[1:] == ['merge']:
    merge()
elif __name__ == '__main__':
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
