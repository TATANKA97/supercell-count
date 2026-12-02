"""Checks of the elementary heuristic for the constant of Theorem 1 (Remark "where the constant comes from").

  python examples/check_heuristic.py        (numpy only)

Heuristic. Fix a supercell H1 of L1 of index n1 with basis matrix P, and a basis matrix B of L2. The matches
(primitive or not) whose supercell in layer 1 is H1 are the T in calT = {R_theta (I + E): E in S} with
T H1 in L2, i.e. T = B K P^(-1) with K an integer matrix: they are the integer points of the region
B^(-1) calT P, of volume Leb(calT) (n1 a1)^2 / a2^2, and Leb(calT) = 4 pi vol(S) for S = -S. Replacing the
number of integer points by this volume and summing over the sigma(n1) supercells of each index n1 <= A / a1
gives pi^3 vol(S) A^4 / (6 (a1 a2)^2) matches, primitive or not. Primitive ones are a fraction
1 / (zeta(3) zeta(4)) of all, which gives 15 vol(S) / (pi zeta(3)), the constant of Corollary 4.

Checked here:
 (1) the identities: Jacobian of (theta, E) -> R_theta (I + E) at E = 0, Jacobian of X -> A X C,
     sum sigma(n) n^2 ~ pi^2 X^4 / 24, sum sigma(k) / k^4 = zeta(3) zeta(4), and
     pi^3 / (6 zeta(3) zeta(4)) = 15 / (pi zeta(3));
 (2) the volume step directly: for every supercell H1 with n1 <= A / a1 we count the integer points of
     B^(-1) calT P (all matches with that H1, by brute force over pairs of vectors of L2) and compare with the
     volume, index by index and supercell by supercell. The primitive ones are compared with count_matches.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from supercell_count.core import (lattice_basis, count_matches, _sublattices, _lattice_points)

Z3 = 1.2020569031595942
Z4 = math.pi ** 4 / 90


def identities():
    def T(p):
        th, e11, e12, e22 = p
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        return (R @ (np.eye(2) + np.array([[e11, e12], [e12, e22]]))).ravel()
    h = 1e-6
    for th in (0.0, 0.7, 2.3):
        p0 = np.array([th, 0, 0, 0.0])
        J = np.array([(T(p0 + h * e) - T(p0 - h * e)) / (2 * h) for e in np.eye(4)]).T
        print(f'(1) theta = {th}: |det d(R_theta (I+E))| at E = 0: {abs(np.linalg.det(J)):.6f} (expected 2)')
    rng = np.random.default_rng(0)
    A, C = rng.normal(size=(2, 2)), rng.normal(size=(2, 2))
    print(f'(1) X -> A X C: |det| = {abs(np.linalg.det(np.kron(A, C.T))):.6f}, '
          f'|det A|^2 |det C|^2 = {np.linalg.det(A) ** 2 * np.linalg.det(C) ** 2:.6f}')
    X = 20000
    sig = np.zeros(X + 1, dtype=np.int64)
    for d in range(1, X + 1):
        sig[d::d] += d
    n = np.arange(X + 1, dtype=float)
    print(f'(1) sum sigma(n) n^2 / (pi^2 X^4 / 24) at X = {X}: {(sig * n ** 2).sum() / (math.pi ** 2 * X ** 4 / 24):.5f}')
    print(f'(1) sum_(k <= X) sigma(k) / k^4 = {(sig[1:] / n[1:] ** 4).sum():.8f}, zeta(3) zeta(4) = {Z3 * Z4:.8f}')
    print(f'(1) pi^3 / (6 zeta(3) zeta(4)) = {math.pi ** 3 / (6 * Z3 * Z4):.8f}, 15 / (pi zeta(3)) = {15 / (math.pi * Z3):.8f}')


def per_supercell(l1, l2, eps, area):
    """For each supercell H1 (index <= area / a1): (index, aspect |p2|/|p1|, all matches, primitive matches)."""
    B1, B2 = lattice_basis(*l1), lattice_basis(*l2)
    a1 = abs(np.linalg.det(B1))
    nmax = int(area / a1 + 1e-9)
    R = (1 + eps) * math.sqrt(2 * nmax * a1 / math.sqrt(3)) * 1.0001 + max(np.linalg.norm(B1, axis=0)) * nmax
    ints, cart, ln = _lattice_points(B2, R)
    out = []
    for M, P, _ in _sublattices(B1, nmax):
        n1 = int(round(abs(np.linalg.det(M))))
        l_1, l_2 = np.linalg.norm(P, axis=0)
        sel = []
        for L in (l_1, l_2):
            lo, hi = np.searchsorted(ln, [(1 - eps) * L * (1 - 1e-12), (1 + eps) * L * (1 + 1e-12)])
            sel.append(np.arange(lo, hi))
        i1, i2 = np.meshgrid(sel[0], sel[1], indexing='ij')
        i1, i2 = i1.ravel(), i2.ravel()
        if i1.size == 0:
            out.append((n1, l_2 / l_1, 0, 0))
            continue
        T = np.stack([cart[i1], cart[i2]], axis=2) @ np.linalg.inv(P)
        S = np.swapaxes(T, 1, 2) @ T
        sd = np.sqrt(np.maximum(S[:, 0, 0] * S[:, 1, 1] - S[:, 0, 1] ** 2, 0))
        U = (S + sd[:, None, None] * np.eye(2)) / np.sqrt(S[:, 0, 0] + S[:, 1, 1] + 2 * sd)[:, None, None]
        E = U - np.eye(2)
        m = (E[:, 0, 0] + E[:, 1, 1]) / 2
        r = np.hypot((E[:, 0, 0] - E[:, 1, 1]) / 2, E[:, 0, 1])
        good = (np.abs(m) + r <= eps) & (T[:, 0, 0] * T[:, 1, 1] - T[:, 0, 1] * T[:, 1, 0] > 0)
        N0, N1 = ints[i1[good]].astype(np.int64), ints[i2[good]].astype(np.int64)
        rows = [np.full(len(N0), M[0, 0]), np.full(len(N0), M[1, 0]), N0[:, 0], N0[:, 1]]
        cols = [np.full(len(N0), M[0, 1]), np.full(len(N0), M[1, 1]), N1[:, 0], N1[:, 1]]
        g = np.zeros(len(N0), dtype=np.int64)
        for a in range(4):
            for b in range(a + 1, 4):
                g = np.gcd(g, np.abs(rows[a] * cols[b] - rows[b] * cols[a]))
        out.append((n1, l_2 / l_1, int(good.sum()), int((g == 1).sum())))
    return out


def volume_step(l1, l2, eps, area):
    a1 = abs(np.linalg.det(lattice_basis(*l1)))
    a2 = abs(np.linalg.det(lattice_basis(*l2)))
    volS = 4 * math.pi * eps ** 3 / 3
    volT = 4 * math.pi * volS
    rows = per_supercell(l1, l2, eps, area)
    n1 = np.array([r[0] for r in rows]); asp = np.array([r[1] for r in rows])
    allm = np.array([r[2] for r in rows]); prim = np.array([r[3] for r in rows])
    vol = volT * (n1 * a1) ** 2 / a2 ** 2                       # volume of the region of K, per supercell
    X = int(area / a1 + 1e-9)
    print(f'(2) L1 = {l1}, L2 = {l2}, spectral eps = {eps}, A = {area} (n1 <= {X}), {len(rows)} supercells')
    print(f'    primitive matches: {prim.sum()} here, {count_matches(l1, l2, eps, area)} from count_matches')
    print(f'    all matches {allm.sum()}; sum of volumes {vol.sum():.1f} (ratio {allm.sum() / vol.sum():.3f}); '
          f'asymptotic pi^3 vol(S) A^4/(6 (a1 a2)^2) = {math.pi ** 3 * volS * area ** 4 / (6 * (a1 * a2) ** 2):.1f}')
    blocks = [(1, X // 4), (X // 4 + 1, X // 2), (X // 2 + 1, 3 * X // 4), (3 * X // 4 + 1, X)]
    for lo, hi in blocks:
        s = (n1 >= lo) & (n1 <= hi)
        print(f'    n1 in [{lo:3d}, {hi:3d}]: all matches / volume = {allm[s].sum() / vol[s].sum():.3f}')
    big = n1 > X // 2
    for lo, hi in ((1, 6), (12, np.inf)):
        s = big & (asp >= lo) & (asp < hi)
        q = allm[s] / vol[s]
        print(f'    n1 > {X // 2}, ratio |p2|/|p1| in [{lo}, {hi}): {s.sum()} supercells, '
              f'count/volume in [0.7, 1.3] for {np.mean((q >= 0.7) & (q <= 1.3)):.0%}, no match for {np.mean(q == 0):.0%}')
    print(f'    supercells with n1 > {X // 2}, by aspect |p2|/|p1| of the reduced basis:')
    edges = [1, 1.5, 3, 6, 12, np.inf]
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = big & (asp >= lo) & (asp < hi)
        if s.any():
            q = allm[s] / vol[s]
            print(f'      aspect [{lo:4.1f}, {hi:4.1f}): {s.sum():4d} supercells, count/volume: total '
                  f'{allm[s].sum() / vol[s].sum():.2f}, per supercell 10/50/90% = '
                  f'{np.percentile(q, 10):.2f}/{np.percentile(q, 50):.2f}/{np.percentile(q, 90):.2f}, '
                  f'with no match {np.mean(allm[s] == 0):.0%}')


if __name__ == '__main__':
    identities()
    volume_step((1.0, 1.0, 90.0), (1.0712, 1.0232, 67.71), 0.05, 40.0)
    volume_step((1.0, 1.0, 90.0), (1.0712, 1.0232, 67.71), 0.05, 80.0)
