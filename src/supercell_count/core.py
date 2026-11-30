"""Counting formulas and direct enumeration of near-commensurate supercells of a bilayer.

Conventions (as in the article):
  * a match is a pair of supercells, one of each layer, and a linear map T = R(theta)(I + E) that takes
    the supercell of layer 1 onto the supercell of layer 2; E is symmetric (right polar decomposition);
  * the whole mismatch is assigned to layer 1 ("one-layer convention"); a split convention with strain
    e' on each layer corresponds to 1 + e = (1 + e')/(1 - e'), see `split_to_one_layer`;
  * tolerance 'spectral': both principal strains |lambda_i(E)| <= eps; tolerance 'cube': |E_ij| <= eps;
  * area: area of the supercell of layer 1 (angstrom^2);
  * a match is counted once for each rotation angle theta in [0, 2 pi) and only if it is primitive
    (the coincidence lattice is not a proper multiple of a smaller one).
"""
import itertools
import math
from dataclasses import dataclass

import numpy as np

ZETA3 = 1.2020569031595942        # zeta(3)
ZETA_K2 = 1.2851909554841512      # Dedekind zeta of Q(sqrt(-3)) at 2, = zeta(2) L(2, chi_-3)


# ----------------------------------------------------------------------------- lattices
def lattice_basis(a, b, gamma):
    """Columns are the two lattice vectors."""
    g = math.radians(gamma)
    return np.array([[a, b * math.cos(g)], [0.0, b * math.sin(g)]])


def cell_area(a, b, gamma):
    return a * b * math.sin(math.radians(gamma))


def rotation_order(a, b, gamma, tol=1e-6):
    """Order of the rotation group of the lattice: 6 hexagonal, 4 square, 2 otherwise."""
    g = gamma % 180
    if abs(a - b) < tol * a:
        if abs(g - 60) < 1e-6 or abs(g - 120) < 1e-6:
            return 6
        if abs(g - 90) < 1e-6:
            return 4
    return 2


def tolerance_volume(kind):
    """Volume of the tolerance set in the space (e11, e22, e12) of symmetric strains, divided by eps^3."""
    if kind == 'spectral':
        return 4 * math.pi / 3
    if kind == 'cube':
        return 8.0
    raise ValueError(kind)


def split_to_one_layer(eps_split):
    """Strain e' applied to each layer in opposite directions -> equivalent strain on one layer."""
    return (1 + eps_split) / (1 - eps_split) - 1


# ----------------------------------------------------------------------------- predictions
def effective_area(l1, area):
    """Area at which to evaluate the continuous formulas when comparing with a count that keeps
    n1 <= floor(area/a1) cells: (floor(area/a1) + 1/2) a1 (first-order Euler-Maclaurin correction)."""
    a1 = cell_area(*l1)
    return (math.floor(area / a1 + 1e-9) + 0.5) * a1


def predict(l1, l2, eps, area, kind='spectral', discrete=False):
    """Predicted counts for supercells of layer-1 area <= `area` (see the article for the statements).

    With discrete=True the formulas are evaluated at `effective_area(l1, area)`, the fair comparison with an
    enumeration (which counts whole cells); the regime parameter always uses `area`.

    Returns a dict with
      regime            lambda = eps * area / sqrt(a1 a2), an empirical indicator (see the article)
      generic_all       Corollary 4: matches counted over all angles, asymptotic in area at fixed eps
      generic_distinct  generic_all divided by |SO(L1)| |SO(L2)| / 2 (configurations up to symmetry)
      min_area_order, min_eps_order   order-of-magnitude estimates (heuristic, not bounds)
    and, if both layers are hexagonal,
      iso_all           Theorem 7: isotropic (pure dilation) matches over all angles, same normalisation as generic_all
      iso_distinct      iso_all / 6: isotropic configurations up to rotations of the layers by multiples of 60 degrees
    and, for every pair when the cell areas differ enough (Proposition 8),
      min_cells_1/2     exact arithmetic lower bounds on the cells of each layer, for every match
      size_bound        closed-form bound on the cells of the layer with the larger cell (size_bound_layer),
                        when the cell areas differ by more than the tolerance allows; size_bound_other = +1
    """
    _strain_radius(eps, kind)            # validates eps and kind
    a1, a2 = cell_area(*l1), cell_area(*l2)
    lam = eps * area / math.sqrt(a1 * a2)
    if discrete:
        area = effective_area(l1, area)
    C = 15 / (math.pi * ZETA3) * tolerance_volume(kind)
    k = rotation_order(*l1) * rotation_order(*l2) / 2
    N = C * eps**3 * area**4 / (a1 * a2) ** 2
    out = {
        'a1': a1, 'a2': a2, 'symmetry_factor': k,
        'regime': lam,
        'generic_all': N,
        'generic_distinct': N / k,
        'min_area_order': math.sqrt(a1 * a2) * (k / (C * eps**3)) ** 0.25,
        'min_eps_order': (k * (a1 * a2) ** 2 / (C * area**4)) ** (1 / 3),
    }
    if rotation_order(*l1) == 6 and rotation_order(*l2) == 6:
        # isotropic matches: rho z2 = (1 + e) e^{i theta} z1 with z_i in Z[omega], N(z_i) = number of cells
        rho = l2[0] / l1[0]
        X = area / a1
        out['iso_distinct'] = math.pi**2 * 4 * eps / (54 * ZETA_K2) * X**2 / rho**2
        out['iso_all'] = 6 * out['iso_distinct']
    out.update(size_bound(a1, a2, eps, kind))
    return out


def det_window(eps, kind='spectral'):
    """Range of det(I + E) over the tolerance set: [(1-eps)^2, (1+eps)^2] (spectral), [(1-eps)^2 - eps^2, (1+eps)^2] (cube)."""
    if kind == 'spectral':
        return (1 - eps) ** 2, (1 + eps) ** 2
    if kind == 'cube':
        return (1 - eps) ** 2 - eps**2, (1 + eps) ** 2
    raise ValueError(kind)


def size_bound(a1, a2, eps, kind='spectral'):
    """Proposition 8: lower bounds on the size of every match, for any two lattices (a_i = cell areas).

    Every match has n2 a2 = n1 a1 D with D = det(I + E) in [D-, D+], so n2/n1 lies in [D-/r, D+/r], r = a2/a1.
    Exact criterion: n1 >= the smallest n such that [n D-/r, n D+/r] contains an integer (`min_cells_1`), and
    n2 >= the smallest n such that [n r/D+, n r/D-] contains an integer (`min_cells_2`).
    Closed forms (Proposition 8, closed forms), reported as `size_bound` on the layer with the larger cell:
    if r > D+, n1 > n2 and n2 >= D-/(r - D-);  if r < D-, n2 > n1 and n1 >= r/(D+ - r).
    """
    lo, hi = det_window(eps, kind)
    r = a2 / a1

    def smallest(f_lo, f_hi):
        n = 1
        while True:
            if math.floor(n * f_hi + 1e-12) >= max(1, math.ceil(n * f_lo - 1e-12)):
                return n
            n += 1
    if lo <= 0:            # tolerance so large that det(I + E) can vanish: no constraint
        return {'min_cells_1': 1, 'min_cells_2': 1}
    out = {'min_cells_1': smallest(lo / r, hi / r), 'min_cells_2': smallest(r / hi, r / lo)}
    if r > hi:
        n = math.ceil(lo / (r - lo) - 1e-12)
        out.update({'size_bound': n, 'size_bound_layer': 2, 'size_bound_other': n + 1})
    elif r < lo:
        n = math.ceil(r / (hi - r) - 1e-12)
        out.update({'size_bound': n, 'size_bound_layer': 1, 'size_bound_other': n + 1})
    return out


# ----------------------------------------------------------------------------- enumeration
def _hnf(nmax):
    """Hermite normal forms of all sublattices of Z^2 of index <= nmax (columns are the basis)."""
    for n in range(1, nmax + 1):
        for i in range(1, n + 1):
            if n % i:
                continue
            m = n // i
            for j in range(i):
                yield np.array([[i, j], [0, m]], dtype=np.int64)


def _lagrange(v1, v2, G):
    """Lagrange-Gauss reduction of the integer basis (v1, v2) for the metric G."""
    def nrm(v):
        return v @ G @ v
    if nrm(v1) > nrm(v2):
        v1, v2 = v2, v1
    while True:
        mu = round((v1 @ G @ v2) / nrm(v1))
        v2 = v2 - mu * v1
        if nrm(v2) < nrm(v1):
            v1, v2 = v2, v1
        else:
            return v1, v2


def _sublattices(B, nmax):
    G = B.T @ B
    out = []
    for H in _hnf(nmax):
        v1, v2 = _lagrange(H[:, 0].copy(), H[:, 1].copy(), G)
        if np.linalg.det(np.column_stack([v1, v2])) < 0:
            v2 = -v2
        M = np.column_stack([v1, v2])
        P = B @ M
        out.append((M, P, P.T @ P))
    return out


def _is_primitive(M, N):
    """The map Z^2 -> Z^4, x -> (M x, N x) has primitive image (gcd of the 2x2 minors is 1)."""
    X = np.vstack([M, N])
    g = 0
    for i, j in itertools.combinations(range(4), 2):
        g = math.gcd(g, int(round(abs(X[i, 0] * X[j, 1] - X[i, 1] * X[j, 0]))))
    return g == 1


@dataclass(frozen=True)
class Match:
    area: float          # supercell area in layer 1 (angstrom^2)
    theta: float         # rotation angle of T (degrees, in [0, 360))
    e_min: float         # principal strains of E, e_min <= e_max
    e_max: float
    isotropic: bool      # E is a multiple of the identity
    M: tuple             # supercell of layer 1, integer coordinates (columns)
    N: tuple             # supercell of layer 2, integer coordinates (columns)

    @property
    def max_strain(self):
        return max(abs(self.e_min), abs(self.e_max))


def _strain_radius(eps, kind):
    """Bound on the principal strains implied by the tolerance: eps (spectral), 2 eps (cube, |E_ij| <= eps).

    Raises ValueError unless 0 < bound < 1, i.e. 0 < eps < 1 (spectral) or 0 < eps < 1/2 (cube): beyond that,
    I + E can be singular and the conditions of the search and of the bounds no longer hold."""
    if kind == 'spectral':
        r = eps
    elif kind == 'cube':
        r = 2 * eps
    else:
        raise ValueError(f"unknown tolerance {kind!r}: use 'spectral' or 'cube'")
    if not 0 < r < 1:
        raise ValueError(f"eps = {eps} out of range: need 0 < eps < 1 (spectral) or 0 < eps < 1/2 (cube)")
    return r


def _lattice_points(B, R):
    """All integer vectors n with |B n| <= R, sorted by length: (integer coords, cartesian, lengths)."""
    a = abs(np.linalg.det(B))
    L = [np.linalg.norm(B[:, 0]), np.linalg.norm(B[:, 1])]
    K0 = int(math.ceil(R * L[1] / a)) + 1          # |n_0| <= |v| |b_1| / a
    K1 = int(math.ceil(R * L[0] / a)) + 1
    i, j = np.meshgrid(np.arange(-K0, K0 + 1), np.arange(-K1, K1 + 1), indexing='ij')
    ints = np.stack([i.ravel(), j.ravel()], axis=1)
    cart = ints @ B.T
    ln = np.linalg.norm(cart, axis=1)
    keep = (ln <= R) & (ln > 0)
    order = np.argsort(ln[keep])
    return ints[keep][order], cart[keep][order], ln[keep][order]


def enumerate_matches(l1, l2, eps, area, kind='spectral'):
    """All primitive matches with layer-1 supercell area <= `area` and strain within the tolerance.

    Complete by construction. For every sublattice of layer 1 (Hermite normal forms up to index area/a1)
    with reduced basis p1, p2, a map T whose principal strains are bounded by e (e = eps for the spectral
    tolerance, 2 eps for the cube) satisfies the necessary conditions
        (1 - e)|p1| <= |T p1| <= (1 + e)|p1|,
        |T p1 . T p2 - p1 . p2| <= ((1 + e)^2 - 1) |p1| |p2|,
        (1 - e)^2 det P <= det[T p1, T p2] <= (1 + e)^2 det P;
    the lattice vectors q1 = T p1 of layer 2 are taken from the annulus, and for each q1 the vectors
    q2 = T p2 from the parallelogram cut out by the last two conditions. Every candidate is then tested
    exactly (det T > 0, tolerance, primitivity).
    """
    B1 = lattice_basis(*l1)
    B2 = lattice_basis(*l2)
    a1 = abs(np.linalg.det(B1))
    e = _strain_radius(eps, kind)
    B2inv = np.linalg.inv(B2)
    nmax = int(area / a1 + 1e-9)
    R1 = (1 + e) * math.sqrt(2 * nmax * a1 / math.sqrt(3)) + 1e-9     # shortest vector of a 2D lattice
    ints2, cart2, len2 = _lattice_points(B2, R1)
    dg = (1 + e) ** 2 - 1
    found = []
    for M, P, _ in _sublattices(B1, nmax):
        p1, p2 = P[:, 0], P[:, 1]
        n1, n2 = np.linalg.norm(p1), np.linalg.norm(p2)
        dP = P[0, 0] * P[1, 1] - P[0, 1] * P[1, 0]
        dot = p1 @ p2
        Pinv = np.linalg.inv(P)
        lo, hi = np.searchsorted(len2, [(1 - e) * n1 - 1e-12, (1 + e) * n1 + 1e-12])
        for k in range(lo, hi):
            q1 = cart2[k]
            l = len2[k]
            u = q1 / l
            v = np.array([-u[1], u[0]])
            al = ((dot - dg * n1 * n2) / l, (dot + dg * n1 * n2) / l)
            be = ((1 - e) ** 2 * dP / l, (1 + e) ** 2 * dP / l)
            corners = np.array([a_ * u + b_ * v for a_ in al for b_ in be]) @ B2inv.T
            cmin = np.floor(corners.min(axis=0)).astype(int)
            cmax = np.ceil(corners.max(axis=0)).astype(int)
            i, j = np.meshgrid(np.arange(cmin[0], cmax[0] + 1), np.arange(cmin[1], cmax[1] + 1), indexing='ij')
            cand = np.stack([i.ravel(), j.ravel()], axis=1)
            q2 = cand @ B2.T
            aa = q2 @ u
            bb = q2 @ v
            ln2 = np.linalg.norm(q2, axis=1)
            ok = ((aa >= al[0] - 1e-9) & (aa <= al[1] + 1e-9) & (bb >= be[0] - 1e-9) & (bb <= be[1] + 1e-9)
                  & (ln2 >= (1 - e) * n2 - 1e-9) & (ln2 <= (1 + e) * n2 + 1e-9))
            for c, w in zip(cand[ok], q2[ok]):
                T = np.column_stack([q1, w]) @ Pinv
                S = T.T @ T
                sd = math.sqrt(max(S[0, 0] * S[1, 1] - S[0, 1] ** 2, 0.0))
                U = (S + sd * np.eye(2)) / math.sqrt(S[0, 0] + S[1, 1] + 2 * sd)
                E = U - np.eye(2)
                m = (E[0, 0] + E[1, 1]) / 2
                r = math.hypot((E[0, 0] - E[1, 1]) / 2, E[0, 1])
                if kind == 'spectral':
                    good = abs(m) + r <= eps
                else:
                    good = abs(E[0, 0]) <= eps and abs(E[1, 1]) <= eps and abs(E[0, 1]) <= eps
                if not good:
                    continue
                N = np.column_stack([ints2[k], c]).astype(np.int64)
                if not _is_primitive(M, N):
                    continue
                Rm = T @ np.linalg.inv(U)
                theta = math.degrees(math.atan2(Rm[1, 0], Rm[0, 0])) % 360
                found.append(Match(abs(dP), theta, float(m - r), float(m + r), bool(r < 1e-9),
                                   tuple(map(tuple, M)), tuple(map(tuple, N))))
    found.sort(key=lambda x: (x.area, x.max_strain, x.theta))
    return found


def count_matches(l1, l2, eps, area, kind='spectral'):
    """Number of matches, same search as `enumerate_matches` but vectorised and without building Match objects
    (for large areas; the test suite checks that the two agree)."""
    B1 = lattice_basis(*l1)
    B2 = lattice_basis(*l2)
    a1 = abs(np.linalg.det(B1))
    e = _strain_radius(eps, kind)
    B2inv = np.linalg.inv(B2)
    nmax = int(area / a1 + 1e-9)
    R1 = (1 + e) * math.sqrt(2 * nmax * a1 / math.sqrt(3)) + 1e-9
    ints2, cart2, len2 = _lattice_points(B2, R1)
    dg = (1 + e) ** 2 - 1
    total = 0
    for M, P, _ in _sublattices(B1, nmax):
        p1, p2 = P[:, 0], P[:, 1]
        n1, n2 = np.linalg.norm(p1), np.linalg.norm(p2)
        dP = P[0, 0] * P[1, 1] - P[0, 1] * P[1, 0]
        dot = p1 @ p2
        Pinv = np.linalg.inv(P)
        lo, hi = np.searchsorted(len2, [(1 - e) * n1 - 1e-12, (1 + e) * n1 + 1e-12])
        Q1, C1, Q2, C2 = [], [], [], []
        for k in range(lo, hi):
            q1 = cart2[k]
            l = len2[k]
            u = q1 / l
            v = np.array([-u[1], u[0]])
            al = ((dot - dg * n1 * n2) / l, (dot + dg * n1 * n2) / l)
            be = ((1 - e) ** 2 * dP / l, (1 + e) ** 2 * dP / l)
            corners = np.array([a_ * u + b_ * v for a_ in al for b_ in be]) @ B2inv.T
            cmin = np.floor(corners.min(axis=0)).astype(int)
            cmax = np.ceil(corners.max(axis=0)).astype(int)
            i, j = np.meshgrid(np.arange(cmin[0], cmax[0] + 1), np.arange(cmin[1], cmax[1] + 1), indexing='ij')
            cand = np.stack([i.ravel(), j.ravel()], axis=1)
            q2 = cand @ B2.T
            aa = q2 @ u
            bb = q2 @ v
            ln2 = np.linalg.norm(q2, axis=1)
            ok = ((aa >= al[0] - 1e-9) & (aa <= al[1] + 1e-9) & (bb >= be[0] - 1e-9) & (bb <= be[1] + 1e-9)
                  & (ln2 >= (1 - e) * n2 - 1e-9) & (ln2 <= (1 + e) * n2 + 1e-9))
            if ok.any():
                nk = int(ok.sum())
                Q1.append(np.repeat(q1[None], nk, 0)); C1.append(np.repeat(ints2[k][None], nk, 0))
                Q2.append(q2[ok]); C2.append(cand[ok])
        if not Q1:
            continue
        Q1 = np.concatenate(Q1); Q2 = np.concatenate(Q2); C1 = np.concatenate(C1); C2 = np.concatenate(C2)
        T = np.stack([Q1, Q2], axis=2) @ Pinv                          # (n, 2, 2), columns q1, q2
        S = np.swapaxes(T, 1, 2) @ T
        sd = np.sqrt(np.maximum(S[:, 0, 0] * S[:, 1, 1] - S[:, 0, 1] ** 2, 0))
        U = (S + sd[:, None, None] * np.eye(2)) / np.sqrt(S[:, 0, 0] + S[:, 1, 1] + 2 * sd)[:, None, None]
        E = U - np.eye(2)
        if kind == 'spectral':
            m = (E[:, 0, 0] + E[:, 1, 1]) / 2
            r = np.hypot((E[:, 0, 0] - E[:, 1, 1]) / 2, E[:, 0, 1])
            good = np.abs(m) + r <= eps
        else:
            good = (np.abs(E[:, 0, 0]) <= eps) & (np.abs(E[:, 1, 1]) <= eps) & (np.abs(E[:, 0, 1]) <= eps)
        if not good.any():
            continue
        # primitivity: gcd of the 2x2 minors of the 4x2 integer matrix [M; N], N = [c1, c2]
        N0, N1 = C1[good].astype(np.int64), C2[good].astype(np.int64)  # columns of N
        rows = [np.full(len(N0), M[0, 0]), np.full(len(N0), M[1, 0]), N0[:, 0], N0[:, 1]]
        cols = [np.full(len(N0), M[0, 1]), np.full(len(N0), M[1, 1]), N1[:, 0], N1[:, 1]]
        g = np.zeros(len(N0), dtype=np.int64)
        for i_, j_ in itertools.combinations(range(4), 2):
            g = np.gcd(g, np.abs(rows[i_] * cols[j_] - rows[j_] * cols[i_]))
        total += int((g == 1).sum())
    return total


def orbits(matches, ndigits=9):
    """Group matches with the same area and principal strains (symmetry-related configurations)."""
    groups = {}
    for x in matches:
        key = (round(x.area, 6), round(x.e_min, ndigits), round(x.e_max, ndigits))
        groups.setdefault(key, []).append(x)
    return list(groups.values())
