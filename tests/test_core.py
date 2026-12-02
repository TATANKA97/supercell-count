import itertools
import math

import numpy as np
import pytest

from supercell_count import MATERIALS, enumerate_matches, predict, split_to_one_layer
from supercell_count.core import ZETA3, _is_primitive, _sublattices, lattice_basis


def sigma(n):
    return sum(d for d in range(1, n + 1) if n % d == 0)


def test_constants():
    # eps = 0.1, A = 10: eps^3 A^4 / (a1 a2)^2 = 10
    p = predict((1, 1, 90), (1, 1, 90), 0.1, 10.0, 'spectral')
    assert p['generic_all'] == pytest.approx(10 * 20 / ZETA3)       # 15/(pi zeta3) * 4pi/3
    p = predict((1, 1, 90), (1, 1, 90), 0.1, 10.0, 'cube')
    assert p['generic_all'] == pytest.approx(10 * 120 / (math.pi * ZETA3))


def test_split_convention():
    assert split_to_one_layer(0.01) == pytest.approx(1.01 / 0.99 - 1)


def test_sublattice_count():
    B = lattice_basis(1.0, 1.3, 75.0)
    subs = _sublattices(B, 12)
    for n in range(1, 13):
        assert sum(1 for M, _, _ in subs if round(abs(np.linalg.det(M))) == n) == sigma(n)


def test_graphene_hbn_28_27_cell():
    found = enumerate_matches(MATERIALS['graphene'], MATERIALS['hBN'], 0.001, 150.0)
    assert found, 'the 28/27 cell must be found'
    x = found[0]
    a1 = 2.4617**2 * math.sqrt(3) / 2
    assert x.area == pytest.approx(28 * a1, rel=1e-9)
    expected = math.sqrt(27 / 28) * 2.5047 / 2.4617 - 1
    assert x.isotropic
    assert x.e_min == pytest.approx(expected, abs=1e-9)
    # 28 = 4 * 7 has two hexagonal sublattices of graphene (mirror images, angles +theta and -theta),
    # 27 = 3^3 one of h-BN; each pair is matched by 6 rotations: 12 matches over all angles
    same = [y for y in found if abs(y.area - x.area) < 1e-6]
    assert len(same) == 12
    assert sorted({round(min(y.theta % 60, 60 - y.theta % 60), 4) for y in same}) == [pytest.approx(10.8933, abs=1e-3)]


def _brute_force(l1, l2, eps, area, kind='spectral', slack=1.0):
    """Independent count, with no reduction on the side of layer 2 and no condition coupling the columns.

    For every sublattice of layer 1 (basis P = B1 M) and every pair of integer vectors (n1, n2) of layer 2
    with (1 - e)|p_k| <= |B2 n_k| <= (1 + e)|p_k|, where e bounds the principal strains (e = eps for the
    spectral tolerance, 2 eps for the cube), test the map T = B2 N P^-1 directly.
    """
    e = (eps if kind == 'spectral' else 2 * eps) * slack     # slack > 1: deliberately wider search
    B1, B2 = lattice_basis(*l1), lattice_basis(*l2)
    a1, a2 = abs(np.linalg.det(B1)), abs(np.linalg.det(B2))
    blen = max(np.linalg.norm(B2[:, 0]), np.linalg.norm(B2[:, 1]))
    count = 0
    for M, P, _ in _sublattices(B1, int(area / a1 + 1e-9)):
        cols = []
        for k in range(2):
            p = np.linalg.norm(P[:, k])
            K = int(math.ceil((1 + e) * p * blen / a2)) + 1      # |coordinate| <= |v| |b_other| / a2
            c = [np.array(n) for n in itertools.product(range(-K, K + 1), repeat=2)
                 if (1 - e) * p - 1e-9 <= np.linalg.norm(B2 @ np.array(n)) <= (1 + e) * p + 1e-9]
            cols.append(c)
        Pinv = np.linalg.inv(P)
        for n1 in cols[0]:
            for n2 in cols[1]:
                N = np.column_stack([n1, n2])
                if N[0, 0] * N[1, 1] - N[0, 1] * N[1, 0] <= 0:
                    continue
                T = B2 @ N @ Pinv
                w, V = np.linalg.eigh(T.T @ T)
                E = V @ np.diag(np.sqrt(w)) @ V.T - np.eye(2)
                if kind == 'spectral':
                    good = np.max(np.abs(np.sqrt(w) - 1)) <= eps * (1 + 1e-12)
                else:
                    good = np.max(np.abs(E)) <= eps * (1 + 1e-12)
                if good and _is_primitive(M, N.astype(np.int64)):
                    count += 1
    return count


CASES = [  # (layer 1, layer 2, eps, area, tolerance): oblique, square, hexagonal, identical layers, thin strips
    ((1.0, 1.0, 90.0), (1.0712, 1.0, 81.0), 0.03, 14.0, 'spectral'),
    ((1.0, 1.0, 120.0), (1.03, 1.03, 120.0), 0.03, 14.0, 'spectral'),
    ((1.0, 1.3, 100.0), (1.02, 1.25, 97.0), 0.03, 14.0, 'spectral'),
    ((1.0, 1.0, 90.0), (1.0712, 1.0, 81.0), 0.05, 24.0, 'spectral'),   # many thin strips (1 x 20 cells)
    ((1.0, 1.3, 100.0), (1.02, 1.25, 97.0), 0.08, 20.0, 'spectral'),
    ((1.0, 1.0, 90.0), (1.0, 1.0, 90.0), 0.01, 30.0, 'spectral'),       # identical layers
    ((1.0, 1.0, 90.0), (1.0712, 1.0, 81.0), 0.03, 16.0, 'cube'),
    ((1.0, 1.0, 90.0), (1.07, 1.07, 120.0), 0.03, 16.0, 'cube'),
    ((1.0, 1.3233, 90.0), (1.0, 1.3233, 90.0), 0.04, 12.0, 'cube'),     # phosphorene-like, twisted
]


@pytest.mark.parametrize('l1,l2,eps,area,kind', CASES)
def test_enumeration_against_brute_force(l1, l2, eps, area, kind):
    fast = len(enumerate_matches(l1, l2, eps, area, kind))
    slow = _brute_force(l1, l2, eps, area, kind)
    assert fast == slow and fast > 0


@pytest.mark.parametrize('l1,l2,eps,area,kind', [CASES[0], CASES[6], CASES[8]])
def test_brute_force_wider_search(l1, l2, eps, area, kind):
    """Same counts with annuli 1.5 times wider than necessary: the radius e is not the limiting factor."""
    assert len(enumerate_matches(l1, l2, eps, area, kind)) == _brute_force(l1, l2, eps, area, kind, slack=1.5)


@pytest.mark.parametrize('l1,l2,eps,kind', [((1.0, 1.0, 120.0), (1.0175, 1.0175, 120.0), 0.001, 'spectral'),
                                            ((1.0, 1.0, 120.0), (1.0175, 1.0175, 120.0), 0.004, 'spectral'),
                                            ((1.0, 1.0, 120.0), (0.9875, 0.9875, 120.0), 0.002, 'spectral'),
                                            ((1.0, 1.0, 90.0), (1.03, 1.0, 88.0), 0.01, 'spectral'),
                                            ((1.0, 1.3, 100.0), (1.0, 1.25, 97.0), 0.005, 'spectral'),
                                            ((1.0, 1.0, 90.0), (1.04, 1.0, 90.0), 0.005, 'cube')])
def test_size_bound(l1, l2, eps, kind):
    """Proposition 9 against enumeration: no match has fewer cells than the bound, in either layer."""
    from supercell_count.core import cell_area, size_bound
    a1, a2 = cell_area(*l1), cell_area(*l2)
    b = size_bound(a1, a2, eps, kind)
    assert b, 'the bound applies here'
    n = b['size_bound']
    area = a1 * (3 * n + 10) * max(a2 / a1, 1.0)
    found = enumerate_matches(l1, l2, eps, area, kind)
    assert found
    for x in found:
        n1 = round(x.area / a1)
        n2 = round(abs(np.linalg.det(np.array(x.N, dtype=float))))
        big, other = (n2, n1) if b['size_bound_layer'] == 2 else (n1, n2)
        assert big >= n and other >= b['size_bound_other']
        assert n1 >= b['min_cells_1'] and n2 >= b['min_cells_2']


@pytest.mark.parametrize('n1,n2', [('graphene', 'MoS2'), ('graphene', 'WSe2'), ('hBN', 'MoS2')])
def test_exact_size_bound_real_pairs(n1, n2):
    """The exact arithmetic bound of Proposition 9 is sharp or nearly so on real pairs at eps = 0.1 %."""
    from supercell_count.core import cell_area, size_bound
    l1, l2 = MATERIALS[n1], MATERIALS[n2]
    a1, a2 = cell_area(*l1), cell_area(*l2)
    b = size_bound(a1, a2, 0.001)
    found = enumerate_matches(l1, l2, 0.001, a1 * (b['min_cells_1'] + 3))
    for x in found:
        assert round(x.area / a1) >= b['min_cells_1']
        assert round(abs(np.linalg.det(np.array(x.N, dtype=float)))) >= b['min_cells_2']


def test_cli_runs(capsys):
    from supercell_count.cli import main
    assert main(['graphene', 'hBN', '--eps', '0.002', '--area', '300', '--enumerate', '--show', '3']) == 0
    out = capsys.readouterr().out
    assert 'regime parameter' in out and 'Direct enumeration' in out


def test_isotropic_count_normalisation():
    """Theorem 8: iso_all = 4 pi^2 eps A^2 / (9 zeta_K(2) a1 a2) over all angles, iso_distinct = iso_all / 6."""
    from supercell_count.core import ZETA_K2
    l1, l2, eps, area = MATERIALS['graphene'], MATERIALS['hBN'], 0.01, 500.0
    p = predict(l1, l2, eps, area)
    a1, a2 = p['a1'], p['a2']
    assert p['iso_all'] == pytest.approx(4 * math.pi**2 / (9 * ZETA_K2) * eps * area**2 / (a1 * a2))
    assert p['iso_distinct'] == pytest.approx(p['iso_all'] / 6)


@pytest.mark.parametrize('eps,kind', [(1.0, 'spectral'), (0.5, 'cube'), (0.0, 'spectral'), (0.01, 'box')])
def test_invalid_tolerance_rejected(eps, kind):
    from supercell_count.core import count_matches
    l1, l2 = MATERIALS['graphene'], MATERIALS['hBN']
    for f in (predict, enumerate_matches, count_matches):
        with pytest.raises(ValueError):
            f(l1, l2, eps, 50.0, kind)


def test_cli_unknown_material():
    from supercell_count.cli import main
    with pytest.raises(SystemExit):
        main(['graphene', 'hbn', '--eps', '0.01', '--area', '100'])


@pytest.mark.parametrize('l1,l2,eps,area,kind', [CASES[3], CASES[6], CASES[8],
                                                 (MATERIALS['graphene'], MATERIALS['hBN'], 0.01, 300.0, 'spectral')])
def test_count_matches_equals_enumeration(l1, l2, eps, area, kind):
    from supercell_count.core import count_matches
    assert count_matches(l1, l2, eps, area, kind) == len(enumerate_matches(l1, l2, eps, area, kind))


# ----------------------------------------------------------------------------- v2: robustness and shapes
@pytest.mark.parametrize('bad', [(1.0, 1.0, 0.0), (1.0, 1.0, 180.0), (1.0, 1.0, -60.0), (1.0, 1.0, 240.0),
                                 (0.0, 1.0, 90.0), (1.0, -1.0, 90.0)])
def test_invalid_lattice_rejected(bad):
    from supercell_count.core import count_matches
    good = (1.0, 1.0, 90.0)
    for f in (predict, enumerate_matches, count_matches):
        with pytest.raises(ValueError):
            f(bad, good, 0.05, 10.0)
        with pytest.raises(ValueError):
            f(good, bad, 0.05, 10.0)


@pytest.mark.parametrize('lat,order', [((1.0, math.sqrt(2), 45.0), 4), ((1.0, math.sqrt(3), 30.0), 6),
                                        ((1.0, 1.0, 60.0), 6), ((1.0, 1.0, 120.0), 6), ((1.0, 1.0, 90.0), 4),
                                        ((1.0, 1.3, 90.0), 2), ((1.0, 1.0, 75.0), 2)])
def test_rotation_order_any_basis(lat, order):
    from supercell_count.core import rotation_order
    assert rotation_order(*lat) == order


def test_predict_independent_of_basis():
    """Same hexagonal lattices described by a reduced and a non-reduced basis: same predictions."""
    l1, l2 = (2.4617, 2.4617, 120.0), (2.5047, 2.5047, 120.0)
    m1 = (2.4617, 2.4617 * math.sqrt(3), 30.0)
    m2 = (2.5047, 2.5047 * math.sqrt(3), 30.0)
    p, q = predict(l1, l2, 0.01, 500.0), predict(m1, m2, 0.01, 500.0)
    for k in ('generic_all', 'generic_distinct', 'iso_all', 'min_cells_1', 'min_cells_2'):
        assert q[k] == pytest.approx(p[k], rel=1e-9)


@pytest.mark.parametrize('l1,l2,eps,area', [((2.4617, 2.4617, 120.0), (2.5047, 2.5047, 120.0), 0.005, 400.0),
                                            ((1.0, 1.13, 77.0), (1.04, 1.21, 103.5), 0.05, 20.0)])
def test_unit_invariance(l1, l2, eps, area):
    """Same problem in other units (x 1e-10 to x 1e7): same matches, same canonical matrices, no reflection."""
    ref = None
    for s in (1.0, 1e-10, 1e-3, 1e4, 1e7):
        L1, L2 = (l1[0] * s, l1[1] * s, l1[2]), (l2[0] * s, l2[1] * s, l2[2])
        ms = enumerate_matches(L1, L2, eps, area * s * s)
        B1, B2 = lattice_basis(*L1), lattice_basis(*L2)
        for x in ms:
            T = B2 @ np.array(x.N, float) @ np.linalg.inv(B1 @ np.array(x.M, float))
            assert np.linalg.det(T) > 0
        k = sorted(x.canonical() for x in ms)
        if ref is None:
            ref = k
        assert k == ref


def test_canonical_form():
    from supercell_count.core import count_matches
    l1, l2 = (1.0, 1.0, 120.0), (1.03, 1.03, 120.0)
    B1, B2 = lattice_basis(*l1), lattice_basis(*l2)
    for x in enumerate_matches(l1, l2, 0.03, 14.0):
        H, NU = x.canonical()
        assert H[1][0] == 0 and H[0][0] > 0 and H[1][1] > 0 and 0 <= H[0][1] < H[0][0]
        assert H[0][0] * H[1][1] == round(abs(np.linalg.det(np.array(x.M, float))))
        # same map T in the two bases
        T1 = B2 @ np.array(x.N, float) @ np.linalg.inv(B1 @ np.array(x.M, float))
        T2 = B2 @ np.array(NU, float) @ np.linalg.inv(B1 @ np.array(H, float))
        assert np.allclose(T1, T2)


def test_aspect_tail():
    from supercell_count.core import aspect_tail
    assert aspect_tail(1.0) == pytest.approx(3 / math.pi)
    assert aspect_tail(math.sqrt(3) / 2 + 1e-12) == pytest.approx(1.0)
    assert aspect_tail(2.0) == pytest.approx(3 / (2 * math.pi))
    # hyperbolic measure of {Im tau > s} in the fundamental domain, by direct integration
    for s in (0.9, 0.95, 1.2, 3.0):
        x = (np.arange(20000) + 0.5) / 20000 - 0.5
        m = np.mean(1 / np.maximum(s, np.sqrt(1 - x**2)))
        assert aspect_tail(s) == pytest.approx(m * 3 / math.pi, rel=1e-6)


def test_shapes_follow_hyperbolic_measure():
    """Proposition on shapes, numerically: fraction of generic matches with aspect > 1.5 against 3/(1.5 pi)
    (asymptotic; at lambda ~ 2 the observed deviations are within 10 % for aspect <= 2)."""
    from supercell_count.core import cell_aspect, aspect_tail
    l1, l2 = (1.0, 1.13, 77.0), (1.04, 1.21, 103.5)
    B1 = lattice_basis(*l1)
    ms = [x for x in enumerate_matches(l1, l2, 0.05, 45.0) if not x.isotropic]
    f = np.mean([cell_aspect(B1 @ np.array(x.M, float)) > 1.5 for x in ms])
    assert f == pytest.approx(aspect_tail(1.5), rel=0.1)


def test_cli_shape_options(capsys):
    from supercell_count.cli import main
    assert main(['graphene', 'hBN', '--eps', '0.01', '--area', '300', '--min-length', '10', '--enumerate',
                 '--show', '2']) == 0
    out = capsys.readouterr().out
    assert 'Shape restriction' in out and 'with the required shape' in out


def test_ratio_tail_schmidt():
    """Schmidt 1998, eq. (9.7): measure of {lambda2/lambda1 >= a} = (6/pi) arcsin(1/(2a)); check by integration
    over the fundamental domain |x| <= 1/2, |tau| >= 1 with the hyperbolic measure dx dy / y^2 (total pi/3)."""
    from supercell_count.core import ratio_tail
    for a in (1.1, 1.5, 3.0):
        x = (np.arange(20000) + 0.5) / 20000 - 0.5
        m = np.mean(1 / np.sqrt(a * a - x * x))        # integral of dy/y^2 from sqrt(a^2 - x^2) to infinity
        assert ratio_tail(a) == pytest.approx(m * 3 / math.pi, rel=1e-6)


def test_shape_fraction_joint_law():
    """Joint fraction {aspect <= S, ratio <= C}: reduces to the two marginals, and agrees with a direct
    integration over the fundamental domain (where the product of the marginals is far off)."""
    from supercell_count.core import aspect_tail, ratio_tail, shape_fraction
    for s in (0.87, 0.95, 1.0, 1.5, 10.0):
        assert shape_fraction(s) == pytest.approx(1 - aspect_tail(s), abs=1e-12)
    for c in (1.0, 1.1, 2.0, 5.0):
        assert shape_fraction(max_ratio=c) == pytest.approx(1 - ratio_tail(c), abs=1e-12)
    x = (np.arange(200000) + 0.5) / 200000 / 2           # 0 < x < 1/2, by symmetry
    for S, C in ((1.2, 1.1), (2.0, 1.5), (0.95, 1.05), (3.0, 3.5)):
        lo = np.sqrt(1 - x * x)
        hi = np.minimum(S, np.sqrt(C * C - x * x))
        m = np.mean(np.where(hi > lo, 1 / lo - 1 / hi, 0.0)) / 2     # integral over 0 < x < 1/2
        assert shape_fraction(S, C) == pytest.approx(6 / math.pi * m, rel=1e-5)
        assert shape_fraction(S, C) <= min(1 - aspect_tail(S), 1 - ratio_tail(C)) + 1e-12
    # aspect <= 3 implies ratio <= sqrt(9.25) < 3.5: the ratio bound is redundant, the product would not see it
    assert shape_fraction(3.0, 3.5) == pytest.approx(1 - aspect_tail(3.0), abs=1e-12)
    assert shape_fraction(3.0, 3.5) > 1.3 * (1 - aspect_tail(3.0)) * (1 - ratio_tail(3.5))


def test_predict_shape_filters_are_not_multiplied():
    """Shortest period >= L means aspect <= A1 / L^2: a max_aspect that this already implies changes nothing,
    and every combination of the three filters is accepted."""
    l1, l2 = MATERIALS['graphene'], MATERIALS['MoS2']
    a = predict(l1, l2, 0.02, 400.0, min_length=10.0)['generic_shape']
    assert predict(l1, l2, 0.02, 400.0, min_length=10.0, max_aspect=4.0)['generic_shape'] == pytest.approx(a)
    b = predict(l1, l2, 0.02, 400.0, min_length=10.0, max_aspect=2.0, max_ratio=1.5)['generic_shape']
    c = predict(l1, l2, 0.02, 400.0, max_aspect=2.0, max_ratio=1.5)['generic_shape']
    assert 0 < b < min(a, c)
    P = predict(MATERIALS['graphene'], MATERIALS['hBN'], 0.02, 400.0, max_ratio=0.9)
    assert P['generic_shape'] == 0 and P['iso_shape'] == 0


@pytest.mark.parametrize('l1, l2, eps, area', [
    (MATERIALS['graphene'], MATERIALS['hBN'], 0.01, 300.0),
    ((1.0, 1.13, 77.0), (1.04, 1.21, 103.5), 0.05, 25.0),
])
def test_reduce_matches(l1, l2, eps, area):
    """Raw search output (other bases, duplicates, multiples, reflected pairings, 3D vectors) reduces to the
    enumeration exactly."""
    from supercell_count import reduce_matches
    rng = np.random.default_rng(7)
    B1, B2 = lattice_basis(*l1), lattice_basis(*l2)
    ms = enumerate_matches(l1, l2, eps, area)
    unimod = [np.array(u) for u in ([[1, 0], [0, 1]], [[1, 1], [0, 1]], [[2, 1], [1, 1]], [[0, 1], [-1, 0]],
                                   [[1, 0], [-3, 1]], [[0, 1], [1, 0]])]
    multiples = [np.array(k) for k in ([[2, 0], [0, 1]], [[1, 1], [-1, 2]], [[3, 1], [0, 2]])]
    pairs, n_refl, n_mult = [], 0, 0
    for x in ms:
        M, N = np.array(x.M), np.array(x.N)
        for U in unimod[:3]:
            V = U @ unimod[rng.integers(len(unimod))]
            F, S = B1 @ M @ V, B2 @ N @ V
            pairs.append((F.T, np.c_[S.T, np.zeros(2)]))         # rows = vectors; substrate as 3D vectors
        K = multiples[rng.integers(len(multiples))]
        pairs.append(((B1 @ M @ K).T, (B2 @ N @ K).T))
        n_mult += 1
        pairs.append(((B1 @ M).T, (B2 @ N[:, ::-1]).T))            # swapped substrate vectors: det T < 0
        n_refl += 1
    r = reduce_matches(l1, l2, pairs)
    assert {y.canonical() for y in r['matches']} == {x.canonical() for x in ms}
    assert len(r['matches']) == len(ms)
    assert r['input'] == len(pairs) and r['reflected'] == n_refl and r['non_primitive'] == n_mult
    assert r['duplicates'] == len(pairs) - n_refl - len(ms)
    ref = {x.canonical(): x for x in ms}
    for y in r['matches']:
        x = ref[y.canonical()]
        assert math.isclose(y.area, x.area) and math.isclose(y.theta, x.theta, abs_tol=1e-9)
        assert math.isclose(y.e_min, x.e_min, abs_tol=1e-12) and math.isclose(y.e_max, x.e_max, abs_tol=1e-12)


def test_reduce_matches_rejects_bad_input():
    from supercell_count import reduce_matches
    l1 = l2 = (1.0, 1.0, 90.0)
    with pytest.raises(ValueError, match='not lattice vectors'):
        reduce_matches(l1, l2, [([[1.0, 0.0], [0.5, 1.0]], [[1.0, 0.0], [0.0, 1.0]])])
    with pytest.raises(ValueError, match='parallel'):
        reduce_matches(l1, l2, [([[1.0, 0.0], [2.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]])])
    with pytest.raises(ValueError, match='shape'):
        reduce_matches(l1, l2, [([1.0, 0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]])])


@pytest.mark.parametrize('area', [-5.0, 0.0, float('nan'), float('inf'), None])
def test_invalid_area_rejected(area):
    from supercell_count.core import count_matches
    l1, l2 = (1.0, 1.0, 90.0), (1.03, 1.0, 90.0)
    for f in (enumerate_matches, count_matches, predict):
        with pytest.raises(ValueError, match='area'):
            f(l1, l2, 0.02, area)
