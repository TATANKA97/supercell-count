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
def _check_lattice(a, b, gamma):
    """Lattice parameters must describe a nondegenerate cell: a, b > 0 and 0 < gamma < 180 degrees."""
    if not (a > 0 and b > 0 and 0 < gamma < 180):
        raise ValueError(f"invalid lattice (a={a}, b={b}, gamma={gamma}): need a, b > 0 and 0 < gamma < 180 degrees")


def lattice_basis(a, b, gamma):
    """Columns are the two lattice vectors."""
    _check_lattice(a, b, gamma)
    g = math.radians(gamma)
    return np.array([[a, b * math.cos(g)], [0.0, b * math.sin(g)]])


def cell_area(a, b, gamma):
    _check_lattice(a, b, gamma)
    return a * b * math.sin(math.radians(gamma))


def reduced_parameters(a, b, gamma):
    """(a, b, gamma) of the Lagrange-Gauss reduced basis of the same lattice: a <= b, 60 <= gamma <= 90 degrees
    after the choice of sign of the second vector. Lattice properties are read on this basis."""
    B = lattice_basis(a, b, gamma)
    p1, p2 = _reduce_vectors(B[:, 0], B[:, 1])
    a_, b_ = np.linalg.norm(p1), np.linalg.norm(p2)
    c = abs(p1 @ p2) / (a_ * b_)
    return a_, b_, math.degrees(math.acos(min(1.0, c)))


def rotation_order(a, b, gamma, tol=1e-6):
    """Order of the rotation group of the lattice: 6 hexagonal, 4 square, 2 otherwise.

    Computed on the reduced basis, so it does not depend on the basis used to describe the lattice."""
    a, b, g = reduced_parameters(a, b, gamma)
    if abs(a - b) < tol * a:
        if abs(g - 60) < 1e-6:
            return 6
        if abs(g - 90) < 1e-6:
            return 4
    return 2


def _reduce_vectors(p1, p2):
    """Lagrange-Gauss reduction of two cartesian vectors: |p1| <= |p2| <= |p2 +- p1|."""
    p1, p2 = np.array(p1, float), np.array(p2, float)
    while True:
        if p1 @ p1 > p2 @ p2:
            p1, p2 = p2, p1
        k = round((p1 @ p2) / (p1 @ p1))
        if k == 0:
            return p1, p2
        p2 = p2 - k * p1


def cell_aspect(P):
    """Shape parameter of the supercell with basis the columns of P: s = area / |shortest period|^2.

    s >= sqrt(3)/2, with equality for hexagonal cells; for a rectangle it is the ratio of the sides. It is
    Im(tau) of the point of the modular surface that represents the shape of the cell."""
    p1, p2 = _reduce_vectors(P[:, 0], P[:, 1])
    return abs(p1[0] * p2[1] - p1[1] * p2[0]) / (p1 @ p1)


def period_ratio(P):
    """Ratio lambda2/lambda1 >= 1 of the two shortest independent periods of the cell with basis the columns of P
    (the lengths of the reduced basis); for a rectangle a x b it is b/a."""
    p1, p2 = _reduce_vectors(P[:, 0], P[:, 1])
    return math.sqrt((p2 @ p2) / (p1 @ p1))


def ratio_tail(a):
    """Fraction of the shapes with lambda2/lambda1 >= a under the invariant measure: (6/pi) arcsin(1/(2a)) for a >= 1
    (Schmidt, Monatsh. Math. 125 (1998), Theorem 5 and eq. (9.7)); 1 for a <= 1."""
    if a <= 1:
        return 1.0
    return 6 / math.pi * math.asin(1 / (2 * a))


def aspect_tail(s):
    """Fraction of the shapes with aspect > s under the hyperbolic measure of the modular surface:
    3/(pi s) for s >= 1, (3/pi)(2 arcsin(sqrt(1 - s^2)) + (1 - 2 sqrt(1 - s^2))/s) for sqrt(3)/2 <= s <= 1,
    1 below sqrt(3)/2."""
    if s >= 1:
        return 3 / (math.pi * s)
    if s <= math.sqrt(3) / 2:
        return 1.0
    w = math.sqrt(1 - s * s)
    return 3 / math.pi * (2 * math.asin(w) + (1 - 2 * w) / s)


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


def shape_fraction(max_aspect=math.inf, max_ratio=math.inf):
    """Fraction of the shapes with aspect <= max_aspect AND lambda2/lambda1 <= max_ratio, under the hyperbolic
    measure of the modular surface (Proposition 6 of the article), in closed form. A reduced shape is
    tau = x + iy in the standard fundamental domain (|x| <= 1/2, |tau| >= 1); its aspect is y and its ratio |tau|,
    so the fraction is (6/pi) times the integral over 0 <= x <= 1/2 of 1/sqrt(1 - x^2) - 1/min(S, sqrt(C^2 - x^2))
    where positive. The two conditions are not independent: the product of the two marginals is wrong."""
    S, C = float(max_aspect), float(max_ratio)
    if math.isnan(S) or math.isnan(C):
        raise ValueError('max_aspect and max_ratio must be numbers')
    if S <= math.sqrt(3) / 2 or C < 1:
        return 0.0
    a = math.sqrt(1 - S * S) if S < 1 else 0.0               # below a, y = sqrt(1 - x^2) already exceeds S
    xs = math.sqrt(C * C - S * S) if C > S else 0.0            # below xs the bound is y <= S, above it |tau| <= C
    xs = min(xs, 0.5)
    total = 0.0
    if xs > a:                                                 # part where the aspect bound is active
        total += math.asin(xs) - math.asin(a) - (0.0 if math.isinf(S) else (xs - a) / S)
    lo = max(a, xs)
    if lo < 0.5:                                               # part where the ratio bound is active
        total += math.asin(0.5) - math.asin(lo) - (0.0 if math.isinf(C) else math.asin(0.5 / C) - math.asin(lo / C))
    return 6 / math.pi * total


def _generic_with_min_length(area, L, max_aspect=math.inf, max_ratio=math.inf, n_points=4000):
    """Fraction of the generic count (area^4 law) whose layer-1 supercell has shortest period >= L (and,
    optionally, aspect <= max_aspect and period ratio <= max_ratio), if the shapes follow the hyperbolic measure
    (Proposition 6 of the article): the integral over the area A1 <= area of the density 4 A1^3 / area^4 times
    shape_fraction(min(max_aspect, A1 / L^2), max_ratio), since shortest period >= L means aspect <= A1 / L^2."""
    x = (np.arange(n_points) + 0.5) / n_points          # midpoint rule on A1 = x * area
    if L <= 0:
        return shape_fraction(max_aspect, max_ratio)
    w = np.array([shape_fraction(min(max_aspect, xi * area / L**2), max_ratio) for xi in x])
    return float(np.mean(4 * x**3 * w))


def predict(l1, l2, eps, area, kind='spectral', discrete=False, min_length=None, max_aspect=None, max_ratio=None):
    """Predicted counts for supercells of layer-1 area <= `area` (see the article for the statements).

    With discrete=True the formulas are evaluated at `effective_area(l1, area)`, the fair comparison with an
    enumeration (which counts whole cells); the regime parameter always uses `area`.

    Shape restrictions (optional; asymptotic, from the equidistribution of shapes, Proposition 6):
      max_aspect        keep the supercells of layer 1 with aspect area/|shortest period|^2 <= max_aspect
      min_length        keep the supercells of layer 1 whose shortest period is >= min_length (angstrom)
      max_ratio         keep the supercells of layer 1 whose two shortest periods have ratio <= max_ratio
    with the outputs generic_shape (and iso_shape for hexagonal pairs); isotropic supercells are hexagonal.

    Returns a dict with
      regime            lambda = eps * area / sqrt(a1 a2), an empirical indicator (see the article)
      generic_all       Corollary 4: matches counted over all angles, asymptotic in area at fixed eps
      generic_distinct  generic_all divided by |SO(L1)| |SO(L2)| / 2 (configurations up to symmetry)
      min_area_order, min_eps_order   order-of-magnitude estimates (heuristic, not bounds)
      unit_cell_match   True if the primitive cells themselves match within the tolerance (e.g. eps above the
                        lattice mismatch of nearly equal layers): matches then cluster near that map and the
                        generic count can be off by tens of percent even at lambda > 2
    and, if both layers are hexagonal,
      iso_all           Theorem 8: isotropic (pure dilation) matches over all angles, same normalisation as generic_all
      iso_distinct      iso_all / 6: isotropic configurations up to rotations of the layers by multiples of 60 degrees
    and, for every pair when the cell areas differ enough (Proposition 9),
      min_cells_1/2     exact arithmetic lower bounds on the cells of each layer, for every match
      size_bound        closed-form bound on the cells of the layer with the larger cell (size_bound_layer),
                        when the cell areas differ by more than the tolerance allows; size_bound_other = +1
    """
    _strain_radius(eps, kind)            # validates eps and kind
    _check_area(area)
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
        # the primitive cells themselves match within the tolerance: matches then cluster around that map
        # (near alignment for nearly equal layers) and the generic count is unreliable (see the article)
        'unit_cell_match': count_matches(l1, l2, eps, a1 * (1 + 1e-9), kind) > 0,
    }
    if rotation_order(*l1) == 6 and rotation_order(*l2) == 6:
        # isotropic matches: rho z2 = (1 + e) e^{i theta} z1 with z_i in Z[omega], N(z_i) = number of cells
        rho2 = a2 / a1                       # rho^2, independent of the basis used to describe the lattices
        X = area / a1
        out['iso_distinct'] = math.pi**2 * 4 * eps / (54 * ZETA_K2) * X**2 / rho2
        out['iso_all'] = 6 * out['iso_distinct']
    if min_length is not None or max_aspect is not None or max_ratio is not None:
        # the three filters bound the same shape (shortest period >= L is aspect <= A1 / L^2): joint law, not a product
        S = math.inf if max_aspect is None else max_aspect
        C = math.inf if max_ratio is None else max_ratio
        f = _generic_with_min_length(area, 0.0 if min_length is None else min_length, S, C)
        out['generic_shape'] = N * f
        if 'iso_all' in out:
            ok = (max_aspect is None or max_aspect >= math.sqrt(3) / 2) and (max_ratio is None or max_ratio >= 1)
            # an isotropic supercell of A1 = n a1 is hexagonal, shortest period sqrt(2 A1 / sqrt 3)
            A_min = 0.0 if min_length is None else math.sqrt(3) / 2 * min_length**2
            out['iso_shape'] = out['iso_all'] * max(0.0, 1 - (A_min / area) ** 2) if ok else 0.0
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
    """Proposition 9: lower bounds on the size of every match, for any two lattices (a_i = cell areas).

    Every match has n2 a2 = n1 a1 D with D = det(I + E) in [D-, D+], so n2/n1 lies in [D-/r, D+/r], r = a2/a1.
    Exact criterion: n1 >= the smallest n such that [n D-/r, n D+/r] contains an integer (`min_cells_1`), and
    n2 >= the smallest n such that [n r/D+, n r/D-] contains an integer (`min_cells_2`).
    Closed forms (Proposition 9, closed forms), reported as `size_bound` on the layer with the larger cell:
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

    def canonical(self):
        """(H, N U): the supercell of layer 1 in Hermite normal form H = M U = [[i, j], [0, m]], 0 <= j < i,
        and the supercell of layer 2 in the corresponding basis. Unlike (M, N), which are reduced bases
        (convenient for building structures), this form does not depend on ties in the reduction, hence on
        the units or on rounding: two runs give the same (H, N U) for the same match."""
        M = [[int(v) for v in r] for r in self.M]
        N = [[int(v) for v in r] for r in self.N]
        U = _hnf_transform(M)
        mul = lambda X: tuple(tuple(X[r][0] * U[0][c] + X[r][1] * U[1][c] for c in range(2)) for r in range(2))
        return mul(M), mul(N)


def _hnf_transform(M):
    """Unimodular U with M U = [[i, j], [0, m]], i, m > 0, 0 <= j < i (M integer 2x2 with det M > 0)."""
    (a, b), (c, d) = M
    g = math.gcd(c, d)
    u1 = (d // g, -c // g)                       # M u1 = (det M / g, 0)
    x, y = _ext_gcd(c, d)                        # c x + d y = g
    u2 = [x, y]
    i = a * u1[0] + b * u1[1]
    j = a * u2[0] + b * u2[1]
    k = j // i
    u2 = [u2[0] - k * u1[0], u2[1] - k * u1[1]]
    return [[u1[0], u2[0]], [u1[1], u2[1]]]


def _ext_gcd(c, d):
    """(x, y) with c x + d y = gcd(c, d) >= 0."""
    x0, y0, x1, y1, r0, r1 = 1, 0, 0, 1, c, d
    while r1:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        x0, x1 = x1, x0 - q * x1
        y0, y1 = y1, y0 - q * y1
    if r0 < 0:
        x0, y0 = -x0, -y0
    return x0, y0


def _check_area(area):
    """The area bound must be a finite positive number (otherwise an enumeration would return nothing silently)."""
    try:
        ok = math.isfinite(area) and area > 0
    except TypeError:
        ok = False
    if not ok:
        raise ValueError(f'area = {area!r}: need a finite positive number (angstrom^2)')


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
    _check_area(area)
    B2inv = np.linalg.inv(B2)
    nmax = int(area / a1 + 1e-9)
    R1 = (1 + e) * math.sqrt(2 * nmax * a1 / math.sqrt(3)) * (1 + 1e-9)   # shortest vector of a 2D lattice
    ints2, cart2, len2 = _lattice_points(B2, R1)
    dg = (1 + e) ** 2 - 1
    found = []
    for M, P, _ in _sublattices(B1, nmax):
        p1, p2 = P[:, 0], P[:, 1]
        n1, n2 = np.linalg.norm(p1), np.linalg.norm(p2)
        dP = P[0, 0] * P[1, 1] - P[0, 1] * P[1, 0]
        dot = p1 @ p2
        Pinv = np.linalg.inv(P)
        tol = 1e-9 * n2                                   # slack relative to the cell size
        lo, hi = np.searchsorted(len2, [(1 - e) * n1 * (1 - 1e-12), (1 + e) * n1 * (1 + 1e-12)])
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
            ok = ((aa >= al[0] - tol) & (aa <= al[1] + tol) & (bb >= be[0] - tol) & (bb <= be[1] + tol)
                  & (ln2 >= (1 - e) * n2 - tol) & (ln2 <= (1 + e) * n2 + tol))
            for c, w in zip(cand[ok], q2[ok]):
                T = np.column_stack([q1, w]) @ Pinv
                if T[0, 0] * T[1, 1] - T[0, 1] * T[1, 0] <= 0:     # reflections are not matches
                    continue
                S = T.T @ T
                sd = math.sqrt(max(S[0, 0] * S[1, 1] - S[0, 1] ** 2, 0.0))
                U = (S + sd * np.eye(2)) / math.sqrt(S[0, 0] + S[1, 1] + 2 * sd)
                E = U - np.eye(2)
                m = (E[0, 0] + E[1, 1]) / 2
                r = math.hypot((E[0, 0] - E[1, 1]) / 2, E[0, 1])
                if kind == 'spectral':
                    good = abs(m) + r <= eps * (1 + 1e-12)
                else:
                    good = max(abs(E[0, 0]), abs(E[1, 1]), abs(E[0, 1])) <= eps * (1 + 1e-12)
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
    _check_area(area)
    B2inv = np.linalg.inv(B2)
    nmax = int(area / a1 + 1e-9)
    R1 = (1 + e) * math.sqrt(2 * nmax * a1 / math.sqrt(3)) * (1 + 1e-9)
    ints2, cart2, len2 = _lattice_points(B2, R1)
    dg = (1 + e) ** 2 - 1
    total = 0
    for M, P, _ in _sublattices(B1, nmax):
        p1, p2 = P[:, 0], P[:, 1]
        n1, n2 = np.linalg.norm(p1), np.linalg.norm(p2)
        dP = P[0, 0] * P[1, 1] - P[0, 1] * P[1, 0]
        dot = p1 @ p2
        Pinv = np.linalg.inv(P)
        tol = 1e-9 * n2                                   # slack relative to the cell size
        lo, hi = np.searchsorted(len2, [(1 - e) * n1 * (1 - 1e-12), (1 + e) * n1 * (1 + 1e-12)])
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
            ok = ((aa >= al[0] - tol) & (aa <= al[1] + tol) & (bb >= be[0] - tol) & (bb <= be[1] + tol)
                  & (ln2 >= (1 - e) * n2 - tol) & (ln2 <= (1 + e) * n2 + tol))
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
            good = np.abs(m) + r <= eps * (1 + 1e-12)
        else:
            good = np.maximum(np.maximum(np.abs(E[:, 0, 0]), np.abs(E[:, 1, 1])), np.abs(E[:, 0, 1])) <= eps * (1 + 1e-12)
        good &= (T[:, 0, 0] * T[:, 1, 1] - T[:, 0, 1] * T[:, 1, 0]) > 0     # reflections are not matches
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


def _as_columns(V, name):
    """Two supercell vectors (each of length 2, or 3 with zero third component) -> 2x2 matrix with them as columns."""
    V = np.asarray(V, dtype=float)
    if V.shape not in ((2, 2), (2, 3)):
        raise ValueError(f'{name}: expected two vectors of length 2 or 3, got an array of shape {V.shape}')
    if V.shape[1] == 3:
        if np.any(np.abs(V[:, 2]) > 1e-6 * np.abs(V).max()):
            raise ValueError(f'{name}: the vectors must lie in the plane (third component 0)')
        V = V[:, :2]
    return V.T.copy()


def _integer_coords(B, V, name):
    X = np.linalg.solve(B, V)
    R = np.round(X)
    if np.any(np.abs(X - R) > 1e-6 * max(1.0, np.abs(X).max())):
        raise ValueError(f'{name}: the vectors are not lattice vectors of the given lattice '
                         f'(integer coordinates {np.round(X, 4).tolist()})')
    R = R.astype(np.int64)
    if R[0, 0] * R[1, 1] - R[0, 1] * R[1, 0] == 0:
        raise ValueError(f'{name}: the two vectors are parallel')
    return R


def _hnf_generators(G):
    """Upper triangular basis [[h11, h12], [0, h22]] of the sublattice of Z^2 generated by the columns of G."""
    cols = [list(map(int, c)) for c in np.asarray(G).T if any(int(v) for v in c)]
    # eliminate the second coordinate with gcd steps, keeping one vector with nonzero second coordinate
    piv = None
    rest = []
    for c in cols:
        if c[1] == 0:
            rest.append(c[0])
            continue
        if piv is None:
            piv = c
            continue
        x, y = _ext_gcd(piv[1], c[1])
        g = piv[1] * x + c[1] * y
        new_piv = [piv[0] * x + c[0] * y, g]
        rest.append(piv[0] * (c[1] // g) - c[0] * (piv[1] // g))
        piv = new_piv
    h11 = 0
    for r in rest:
        h11 = math.gcd(h11, abs(r))
    if piv is None or h11 == 0:
        raise ValueError('the generators do not span a lattice of rank 2')
    if piv[1] < 0:
        piv = [-piv[0], -piv[1]]
    return np.array([[h11, piv[0] % h11], [0, piv[1]]], dtype=np.int64)


def _match_from(M, N, B1, B2):
    P, Q = B1 @ M, B2 @ N
    T = Q @ np.linalg.inv(P)
    S = T.T @ T
    sd = math.sqrt(max(S[0, 0] * S[1, 1] - S[0, 1] ** 2, 0.0))
    U = (S + sd * np.eye(2)) / math.sqrt(S[0, 0] + S[1, 1] + 2 * sd)
    E = U - np.eye(2)
    m = (E[0, 0] + E[1, 1]) / 2
    r = math.hypot((E[0, 0] - E[1, 1]) / 2, E[0, 1])
    Rm = T @ np.linalg.inv(U)
    theta = math.degrees(math.atan2(Rm[1, 0], Rm[0, 0])) % 360
    return Match(abs(np.linalg.det(P)), theta, float(m - r), float(m + r), bool(r < 1e-9),
                 tuple(map(tuple, M.tolist())), tuple(map(tuple, N.tolist())))


def reduce_matches(l1, l2, pairs):
    """Reduce the raw output of a supercell search (e.g. pymatgen's ZSLGenerator) to distinct primitive matches.

    `pairs` is an iterable of (film_vectors, substrate_vectors): the two supercell vectors of layer 1 and the
    corresponding two of layer 2 (for pymatgen, m.film_sl_vectors and m.substrate_sl_vectors), in the same
    cartesian frame as lattice_basis(*l1) and lattice_basis(*l2). Each pair defines the map T taking the first
    vectors to the second. A non-primitive match is replaced by its primitive saturation (same T, smaller cell);
    pairs with det T < 0 (reflected pairings) are not matches in our sense and are only counted. Duplicates
    (the same match given by different bases) are merged through Match.canonical().

    Returns a dict: 'matches' (distinct primitive matches, sorted by area), 'input', 'reflected',
    'non_primitive' (replaced by their saturation), 'duplicates' (inputs that gave an already listed match).
    Raises ValueError if a vector is not a lattice vector of its layer."""
    B1, B2 = lattice_basis(*l1), lattice_basis(*l2)
    out, seen = [], set()
    n_in = n_refl = n_nonprim = n_dup = 0
    for idx, (F, S) in enumerate(pairs):
        n_in += 1
        M = _integer_coords(B1, _as_columns(F, f'pair {idx}, film'), f'pair {idx}, film')
        N = _integer_coords(B2, _as_columns(S, f'pair {idx}, substrate'), f'pair {idx}, substrate')
        dM = int(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0])
        dN = int(N[0, 0] * N[1, 1] - N[0, 1] * N[1, 0])
        if (dM > 0) != (dN > 0):                # det T = det(B2 N) / det(B1 M) has the sign of dN / dM
            n_refl += 1
            continue
        if dM < 0:                              # same match, positively oriented basis
            M, N = M[:, ::-1].copy(), N[:, ::-1].copy()
            dM, dN = -dM, -dN
        if not _is_primitive(M, N):
            n_nonprim += 1
            # saturation: H1 = {a in Z^2 : N M^-1 a integer}, found among the coset representatives of M Z^2
            H = np.array(_hnf_transform(M.tolist()), dtype=np.int64)
            Hm = M @ H                          # upper triangular basis of M Z^2
            W = N @ np.array([[M[1, 1], -M[0, 1]], [-M[1, 0], M[0, 0]]], dtype=np.int64)   # N adj(M)
            gens = [M[:, 0], M[:, 1]]
            for x in range(int(Hm[0, 0])):
                for y in range(int(Hm[1, 1])):
                    a = np.array([x, y], dtype=np.int64)
                    if not np.any((W @ a) % dM):
                        gens.append(a)
            M2 = _hnf_generators(np.array(gens).T)
            N2 = (W @ M2) // dM
            M, N = M2, N2
        x = _match_from(M, N, B1, B2)
        key = x.canonical()
        if key in seen:
            n_dup += 1
            continue
        seen.add(key)
        out.append(x)
    out.sort(key=lambda x: (x.area, x.max_strain, x.theta))
    return {'matches': out, 'input': n_in, 'reflected': n_refl, 'non_primitive': n_nonprim, 'duplicates': n_dup}


def orbits(matches, ndigits=9):
    """Group matches with the same area and principal strains (symmetry-related configurations)."""
    groups = {}
    for x in matches:
        key = (round(x.area, 6), round(x.e_min, ndigits), round(x.e_max, ndigits))
        groups.setdefault(key, []).append(x)
    return list(groups.values())
