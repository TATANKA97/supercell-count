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
                    good = np.max(np.abs(np.sqrt(w) - 1)) <= eps
                else:
                    good = np.max(np.abs(E)) <= eps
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
    """Proposition 8 against enumeration: no match has fewer cells than the bound, in either layer."""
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
    """The exact arithmetic bound of Proposition 8 is sharp or nearly so on real pairs at eps = 0.1 %."""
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
    """Theorem 7: iso_all = 4 pi^2 eps A^2 / (9 zeta_K(2) a1 a2) over all angles, iso_distinct = iso_all / 6."""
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
