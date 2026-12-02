"""Independent numerical checks of the ingredients of Theorem 1 (needs scipy).

  python examples/check_transfer.py

(a) Lemma 2 is checked in check_lemma2.py with bounded-weight estimators. The naive estimate of
    E[|det g|^2 / J^4] = 1 used in version 1 had unbounded-in-practice weights for anisotropic g and was removed.
(b) Normalisation in the graph chart: int det(I + T^T T)^(-2) dT = 2 pi^2 (proved in Appendix A).
(c) Volume of the spectral ball {E symmetric: |principal strains| <= eps} in (E11, E12, E22): 4 pi eps^3 / 3.
"""
import numpy as np
from scipy import integrate

rng = np.random.default_rng(12345)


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


def test_c(eps=1.0, n=10_000_000):
    E = rng.uniform(-eps, eps, size=(n, 3))
    m = (E[:, 0] + E[:, 2]) / 2
    r = np.sqrt(((E[:, 0] - E[:, 2]) / 2) ** 2 + E[:, 1] ** 2)
    inside = (np.abs(m) + r) <= eps
    p = inside.mean()
    return 8 * eps ** 3 * p, 8 * eps ** 3 * np.sqrt(p * (1 - p) / n), 4 * np.pi * eps ** 3 / 3


if __name__ == "__main__":
    print("(a) Lemma 2: see check_lemma2.py")
    b, b0 = test_b()
    print(f"(b) integral = {b:.6f}, 2 pi^2 = {b0:.6f}")
    c, cs, c0 = test_c()
    print(f"(c) spectral ball volume (eps = 1) = {c:.4f} +- {cs:.4f}, 4 pi / 3 = {c0:.4f}")
