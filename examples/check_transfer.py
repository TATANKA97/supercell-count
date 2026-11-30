"""Independent numerical checks of the ingredients of Theorem 1 (needs scipy).

  python examples/check_transfer.py

(a) Lemma 2: for g in GL(4, R) and V0 uniform on Gr(2, 4), E[|det g|^2 / J(g, V0)^4] = 1, where J(g, V0) is
    the factor by which g multiplies areas on V0; this is the density of g_* mu with respect to mu.
    Six matrices: Gamma = Z^2 (+) 1.07 * hexagonal, four random Gaussian matrices, one strongly anisotropic.
(b) Normalisation in the graph chart: int det(I + T^T T)^(-2) dT = 2 pi^2 (proved in Appendix A).
(c) Volume of the spectral ball {E symmetric: |principal strains| <= eps} in (E11, E12, E22): 4 pi eps^3 / 3.
"""
import numpy as np
from scipy import integrate

rng = np.random.default_rng(12345)


def test_a(n_g=6, n_v=400_000):
    out = []
    for k in range(n_g):
        if k == 0:
            B1 = np.eye(2)
            B2 = 1.07 * np.array([[1.0, 0.5], [0.0, np.sqrt(3) / 2]])
            g = np.block([[B1, np.zeros((2, 2))], [np.zeros((2, 2)), B2]])
        else:
            g = rng.normal(size=(4, 4))
            if k == n_g - 1:
                g = g @ np.diag([1, 1, 1, 30.0])
        X = rng.normal(size=(n_v, 4, 2))
        Q, _ = np.linalg.qr(X)                       # orthonormal basis of a uniformly random plane
        M = np.einsum("ij,njk->nik", g, Q)
        Jv = np.sqrt(np.linalg.det(np.einsum("nji,njk->nik", M, M)))
        w = abs(np.linalg.det(g)) ** 2 / Jv ** 4
        out.append((k, w.mean(), w.std() / np.sqrt(n_v)))
    return out


def test_b():
    # T = [[p,-q],[q,p]] + [[r,s],[s,-r]], u = p^2+q^2, v = r^2+s^2, dT = 4 dp dq dr ds = 4 pi^2 du dv.
    # Inner integral over v in closed form (Appendix A, before the arctangent identity is used), then
    # adaptive quadrature in u; a plain 2D quadrature on the infinite quadrant is not accurate enough.
    def inner(u):
        su = np.sqrt(u)
        return (np.pi / (4 * su) - (1 - u) / (1 + u) ** 2 - np.arctan((1 - u) / (2 * su)) / (2 * su)) / (8 * u)
    # numerical check of the closed form at a few points
    for u in (0.3, 1.7, 9.0):
        num, _ = integrate.quad(lambda v: ((v + 1 - u) ** 2 + 4 * u) ** -2, 0, np.inf, epsabs=1e-14, epsrel=1e-12)
        assert abs(num - inner(u)) < 1e-10 * max(1, abs(num)), (u, num, inner(u))
    # inner(u) -> 1/3 as u -> 0 (catastrophic cancellation there): use the limit on [0, 1e-4]
    I = 1e-4 / 3 + sum(integrate.quad(inner, a, b, epsabs=1e-13, epsrel=1e-12, limit=500)[0]
                       for a, b in [(1e-4, 1), (1, 100), (100, np.inf)])
    return 4 * np.pi ** 2 * I, 2 * np.pi ** 2


def test_c(eps=1.0, n=4_000_000):
    E = rng.uniform(-eps, eps, size=(n, 3))
    m = (E[:, 0] + E[:, 2]) / 2
    r = np.sqrt(((E[:, 0] - E[:, 2]) / 2) ** 2 + E[:, 1] ** 2)
    inside = (np.abs(m) + r) <= eps
    return 8 * eps ** 3 * inside.mean(), 4 * np.pi * eps ** 3 / 3


if __name__ == "__main__":
    for k, m, s in test_a():
        print(f"(a) g #{k}: mean = {m:.4f} +- {s:.4f}  (expected 1)")
    b, b0 = test_b()
    print(f"(b) integral = {b:.6f}, 2 pi^2 = {b0:.6f}")
    c, c0 = test_c()
    print(f"(c) spectral ball volume (eps = 1) = {c:.4f}, 4 pi / 3 = {c0:.4f}")
