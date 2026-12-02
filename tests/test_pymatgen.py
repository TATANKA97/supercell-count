"""Cross-check with the Zur-McGill algorithm of pymatgen (skipped if pymatgen is not installed).

ZSL returns one match per pair of sublattices whose reduced bases agree within relative length and angle
tolerances; it does not require primitivity. Every primitive ZSL match must appear in our enumeration with the
same supercell area and the same principal strains, when our spectral tolerance is the largest principal strain
found by ZSL.
"""
import itertools
import math

import numpy as np
import pytest

from supercell_count import MATERIALS, enumerate_matches, lattice_basis

zsl = pytest.importorskip('pymatgen.analysis.interfaces.zsl')


def _key(area, e1, e2):
    return (round(area, 3), round(e1, 6), round(e2, 6))


def _zsl_classes(l1, l2, area, tol):
    B1, B2 = lattice_basis(*l1), lattice_basis(*l2)
    v = lambda B: [np.array([B[0, 0], B[1, 0], 0.0]), np.array([B[0, 1], B[1, 1], 0.0])]
    gen = zsl.ZSLGenerator(max_area_ratio_tol=0.09, max_area=area, max_length_tol=tol, max_angle_tol=tol)
    out = []
    for m in gen(v(B1), v(B2)):
        F = np.array([m.film_sl_vectors[0][:2], m.film_sl_vectors[1][:2]]).T
        S = np.array([m.substrate_sl_vectors[0][:2], m.substrate_sl_vectors[1][:2]]).T
        Mi = np.round(np.linalg.solve(B1, F)).astype(int)
        Ni = np.round(np.linalg.solve(B2, S)).astype(int)
        X = np.hstack([Mi.T, Ni.T])
        g = 0
        for i, j in itertools.combinations(range(4), 2):
            g = math.gcd(g, int(round(X[0, i] * X[1, j] - X[0, j] * X[1, i])))
        T = S @ np.linalg.inv(F)
        e = np.sort(np.sqrt(np.linalg.eigvalsh(T.T @ T)) - 1)
        out.append((abs(np.linalg.det(F)), e[0], e[1], g == 1))
    return out


def test_every_primitive_zsl_match_is_enumerated():
    l1, l2 = MATERIALS['MoS2'], MATERIALS['WSe2']
    Z = _zsl_classes(l1, l2, 400.0, 0.01)
    assert Z
    eps = max(max(abs(a), abs(b)) for _, a, b, _ in Z) + 1e-9
    ours = {_key(x.area, x.e_min, x.e_max) for x in enumerate_matches(l1, l2, eps, 400.0 + 1e-6)}
    prim = {_key(a, e1, e2) for a, e1, e2, p in Z if p}
    assert prim and prim <= ours


def test_reduce_matches_on_raw_zsl_output():
    """reduce_matches on the film/substrate vectors exactly as ZSL returns them: every reduced match is a
    primitive match of our enumeration, and the counts of the reduction add up."""
    from supercell_count import reduce_matches
    l1, l2 = MATERIALS['MoS2'], MATERIALS['WSe2']
    B1, B2 = lattice_basis(*l1), lattice_basis(*l2)
    v = lambda B: [np.array([B[0, 0], B[1, 0], 0.0]), np.array([B[0, 1], B[1, 1], 0.0])]
    gen = zsl.ZSLGenerator(max_area_ratio_tol=0.09, max_area=400.0, max_length_tol=0.01, max_angle_tol=0.01)
    pairs = [([u[:2] for u in m.film_sl_vectors], [u[:2] for u in m.substrate_sl_vectors]) for m in gen(v(B1), v(B2))]
    red = reduce_matches(l1, l2, pairs)
    R = red['matches']
    assert R and red['non_primitive'] > 0 and red['reflected'] > 0
    assert red['input'] - red['reflected'] - red['duplicates'] == len(R)
    eps = max(x.max_strain for x in R) + 1e-9
    ours = {x.canonical() for x in enumerate_matches(l1, l2, eps, 400.0 + 1e-6)}
    assert all(x.canonical() in ours for x in R)
