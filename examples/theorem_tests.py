"""Tests of Corollary 4 (generic count) and Theorem 8 (hexagonal isotropic count) by direct enumeration.

  python examples/theorem_tests.py          # writes figures/theorem1_tests.csv and figures/isotropic_tests.csv

Corollary 4: cube tolerance |E_ij| <= eps (volume 8 eps^3), lattices with cell area of order 1, all series
reported (no selection). Theorem 8: exact count of coprime Eisenstein pairs, independent of the enumeration.
"""
import csv
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from supercell_count import enumerate_matches, predict  # noqa: E402
from supercell_count.core import ZETA_K2  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')

THEOREM1 = [  # name, layer 1, layer 2, eps, areas
    ('Z2 / oblique', (1.0, 1.0, 90.0), (1.0712, math.hypot(0.3881, 0.9467), math.degrees(math.atan2(0.9467, 0.3881))),
     0.05, [20, 30, 40, 50, 60]),
    ('oblique / oblique', (1.0, 1.3, 100.0), (1.02, 1.25, 97.0), 0.05, [20, 30, 40, 50]),
    ('Z2 / hexagonal x 1.07', (1.0, 1.0, 90.0), (1.07, 1.07, 120.0), 0.05, [20, 30, 40, 50, 60]),
    ('Z2 / 1.07 Z[sqrt-2]', (1.0, 1.0, 90.0), (1.07, 1.07 * math.sqrt(2), 90.0), 0.05, [20, 30, 40, 50]),
    ('Z2 / 1.07 Z[sqrt-5]', (1.0, 1.0, 90.0), (1.07, 1.07 * math.sqrt(5), 90.0), 0.05, [20, 30, 40, 50]),
    ('phosphorene twisted', (1.0, 1.3233, 90.0), (1.0, 1.3233, 90.0), 0.05, [20, 30, 40, 50, 60]),
    ('phosphorene twisted', (1.0, 1.3233, 90.0), (1.0, 1.3233, 90.0), 0.03, [20, 30, 40, 50, 60]),
]


def theorem1():
    rows = []
    for name, l1, l2, eps, areas in THEOREM1:
        for A in areas:
            t = time.time()
            p = predict(l1, l2, eps, A, 'cube')
            found = enumerate_matches(l1, l2, eps, A, 'cube')
            n_iso = sum(x.isotropic for x in found)
            row = {'pair': name, 'eps': eps, 'area': A, 'lambda': round(p['regime'], 3), 'found': len(found),
                   'isotropic_found': n_iso, 'predicted': round(p['generic_all'], 1),
                   'ratio_all': round(len(found) / p['generic_all'], 3),
                   'ratio_generic': round((len(found) - n_iso) / p['generic_all'], 3), 'seconds': round(time.time() - t)}
            rows.append(row)
            print(row, flush=True)
    return rows


def eisenstein_coprime_count(rho, eps, X):
    """Configurations (pairs modulo units x units) of coprime z1, z2 in Z[omega], N(z1) <= X, |e| <= eps,
    rho^2 N(z2) = (1 + e)^2 N(z1). Counted as (number of coprime pairs in R_X) / 36."""
    def norm(a, b):
        return a * a - a * b + b * b
    R1 = int(math.isqrt(int(4 * X / 3)) + 2)
    pts1 = {}
    for a in range(-R1, R1 + 1):
        for b in range(-R1, R1 + 1):
            n = norm(a, b)
            if 0 < n <= X:
                pts1.setdefault(n, []).append((a, b))
    X2 = X * (1 + eps) ** 2 / rho**2
    R2 = int(math.isqrt(int(4 * X2 / 3)) + 2)
    pts2 = {}
    for a in range(-R2, R2 + 1):
        for b in range(-R2, R2 + 1):
            n = norm(a, b)
            if 0 < n <= X2:
                pts2.setdefault(n, []).append((a, b))

    def gcd_eis(z, w):
        # Euclid in Z[omega]; z = (a, b) means a + b omega
        def mul(x, y):
            return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0] - x[1] * y[1])

        def divround(x, y):
            # x / y = x * conj(y) / N(y); conj(c + d omega) = (c - d) - d omega
            yc = (y[0] - y[1], -y[1])
            num = mul(x, yc)
            n = norm(*y)
            return (round(num[0] / n), round(num[1] / n))
        while norm(*w) > 0:
            q = divround(z, w)
            qw = mul(q, w)
            z, w = w, (z[0] - qw[0], z[1] - qw[1])
        return norm(*z)
    count = 0
    for n1, list1 in pts1.items():
        lo = (1 - eps) ** 2 * n1 / rho**2
        hi = (1 + eps) ** 2 * n1 / rho**2
        for n2 in range(max(1, math.ceil(lo - 1e-12)), math.floor(hi + 1e-12) + 1):
            for z2 in pts2.get(n2, ()):
                for z1 in list1:
                    if gcd_eis(z1, z2) == 1:
                        count += 1
    return count / 36


def isotropic():
    rows = []
    for rho, eps, X in [(1.0018, 0.002, 1500), (1.0175, 0.005, 1000), (1.0175, 0.01, 800), (1.04, 0.01, 800),
                        (1.1, 0.01, 800), (1.25, 0.01, 800)]:
        t = time.time()
        c = eisenstein_coprime_count(rho, eps, X)
        pred = 4 * math.pi**2 * eps / (54 * ZETA_K2) * X**2 / rho**2
        rows.append({'rho': rho, 'eps': eps, 'X': X, 'found': c, 'predicted': round(pred, 2),
                     'ratio': round(c / pred, 4), 'seconds': round(time.time() - t)})
        print(rows[-1], flush=True)
    return rows


def write(name, rows):
    with open(os.path.join(OUT, name), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    if '--only3' not in sys.argv:
        write('theorem1_tests.csv', theorem1())
    write('isotropic_tests.csv', isotropic())
