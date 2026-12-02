"""Matches with very small strain as quasinull subspaces of Eskin, Margulis and Mozes (Ann. Math. 161, 2005).

  python examples/emm_quasinull.py        (numpy only; open question (1) of the article)

For the form Q(u, w) = |u|^2 - |w|^2 on Gamma = L1 (+) L2 (u: layer-1 coordinates, w: layer 2), the isotropic
planes are exactly the graphs of isometries. EMM's conventions (their Sec. 2): Q(v) = B(g_Q v) with
B(z) = z1 z4 - z2 z3, and Lambda^2 R^4 = V1 (+) V2 with bases (their Lemma 2.1)
  V1: e11^e12, e21^e22, e11^e22 - e12^e21      V2: e11^e21, e12^e22, e11^e22 + e12^e21.
A rational plane L is eps1-quasinull if |pi1(vL)| |pi2(vL)| < eps1, with vL = v1 ^ v2 for an integer basis of L.
Here z = (u1 - w1, u2 - w2, -(u2 + w2), u1 + w1), so that B(z) = |u|^2 - |w|^2. A match is the plane {(p, T p)},
with basis (p_k, q_k), q_k = T p_k the two supercells.

Checked: (1) graphs of isometries have one projection zero; (2) |pi1|^2 + |pi2|^2 = |vL|^2; (3) on the matches of
three pairs, how the product |pi1| |pi2| scales with the largest principal strain and the area.
"""
import itertools
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from supercell_count.core import enumerate_matches, lattice_basis


def to_z(u, w):
    return np.array([u[0] - w[0], u[1] - w[1], -(u[1] + w[1]), u[0] + w[0]])


def bivector(a, b):
    """Coordinates of a ^ b on the pairs (i < j) of the basis z1..z4."""
    return {(i, j): a[i] * b[j] - a[j] * b[i] for i, j in itertools.combinations(range(4), 2)}


def projections(a, b):
    w = bivector(a, b)
    e11, e12, e21, e22 = 0, 1, 2, 3
    c_11_22 = w[(e11, e22)]
    c_12_21 = w[(e12, e21)]
    # a e11^e22 + b e12^e21 = (a-b)/2 (e11^e22 - e12^e21) + (a+b)/2 (e11^e22 + e12^e21)
    p1 = np.array([w[(e11, e12)], w[(e21, e22)], (c_11_22 - c_12_21) / 2 * math.sqrt(2)])
    p2 = np.array([w[(e11, e21)], w[(e12, e22)], (c_11_22 + c_12_21) / 2 * math.sqrt(2)])
    # Euclidean norm with the normalised bases (|f3| = sqrt 2); |p1|^2 + |p2|^2 = |a^b|^2
    full = math.sqrt(sum(v * v for v in w.values()))
    return np.linalg.norm(p1), np.linalg.norm(p2), full


def check_isometries():
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(200):
        th = rng.uniform(0, 2 * math.pi)
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        if rng.random() < 0.5:
            R = R @ np.diag([1, -1])          # reflection
        P = rng.normal(size=(2, 2))
        a, b = to_z(P[:, 0], R @ P[:, 0]), to_z(P[:, 1], R @ P[:, 1])
        n1, n2, full = projections(a, b)
        worst = max(worst, min(n1, n2) / full)
    return worst


def check_norm_identity():
    rng = np.random.default_rng(2)
    err = 0.0
    for _ in range(200):
        u1, w1, u2, w2 = rng.normal(size=(4, 2))
        n1, n2, full = projections(to_z(u1, w1), to_z(u2, w2))
        err = max(err, abs(n1 ** 2 + n2 ** 2 - full ** 2) / full ** 2)
    return err


def run(l1, l2, eps, area):
    B1, B2 = np.array(lattice_basis(*l1)), np.array(lattice_basis(*l2))
    rows = []
    for m in enumerate_matches(l1, l2, eps, area):
        P = B1 @ np.array(m.M, dtype=float)
        Q = B2 @ np.array(m.N, dtype=float)              # columns = supercell vectors
        n1, n2, full = projections(to_z(P[:, 0], Q[:, 0]), to_z(P[:, 1], Q[:, 1]))
        rows.append((m.area, m.max_strain, min(n1, n2), max(n1, n2), full))
    return rows


if __name__ == '__main__':
    print(f'(1) graphs of isometries: max min(|pi1|, |pi2|) / |vL| = {check_isometries():.2e} (expected ~1e-16)')
    print(f'(2) |pi1|^2 + |pi2|^2 = |vL|^2: largest relative error {check_norm_identity():.2e}')
    for name, l1, l2, eps, A in [
        ('generic oblique', (1.0, 1.31, 74.0), (1.17, 1.43, 63.0), 0.02, 60.0),
        ('A/B hexagonal', (1.0, 1.0, 60.0), (1.2357, 1.2357, 60.0), 0.01, 80.0),
        ('graphene/MoS2', (2.4617, 2.4617, 60.0), (3.1604, 3.1604, 60.0), 0.01, 1200.0),
    ]:
        rows = run(l1, l2, eps, A)
        if not rows:
            print(name, ': no match')
            continue
        r_small = [s / (e * a) for a, e, s, b, f in rows if e > 0]
        r_big = [b / a for a, e, s, b, f in rows]
        r_full = [f / a for a, e, s, b, f in rows]
        prod = [s * b / (e * a * a) for a, e, s, b, f in rows if e > 0]
        print(f'(3) {name}: {len(rows)} matches (eps = {eps}, A <= {A})')
        print(f'    |pi_small| / (eps_max A): min {min(r_small):.3f}  max {max(r_small):.3f}')
        print(f'    |pi_big| / A:             min {min(r_big):.3f}  max {max(r_big):.3f}')
        print(f'    |vL| / A:                 min {min(r_full):.3f}  max {max(r_full):.3f}')
        print(f'    product / (eps_max A^2):  min {min(prod):.3f}  max {max(prod):.3f}')
