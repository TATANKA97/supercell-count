"""Lemma 2 checked with estimators whose weights are bounded (replaces part (a) of check_transfer.py).

  python examples/check_lemma2.py        (numpy only)

Lemma 2: the image g_* nu of the uniform measure nu on Gr(2,4) has density
    rho(V) = |det S|^(-1) det(X^T S^(-1) X)^(-2),   S = g g^T,  X an orthonormal basis of V,
with respect to nu, and at V = g V0 this equals |det g|^(-2) J(g, V0)^4.

Why part (a) of check_transfer.py failed for the anisotropic matrix (g #5: 0.42 +- 0.15): it averaged
w = |det g|^2 / J(g, V0)^4 over V0 ~ nu. E[w] = 1 but w <= (s1 s2 / (s3 s4))^2 = 1.5e6 for g #5, with the large
values on a set of tiny probability, so the sample mean is dominated by whether that set is hit. Averaging
rho over nu has the same defect (rho obeys the same bound).

The checks below:
  (1) the algebraic step of the proof, J(g, V0)^(-2) = det(X^T S^(-1) X) for V = g V0, pointwise;
  (2) a mixture test with bounded weights. Both nu (span of a Gaussian 4x2 matrix) and g_* nu (span of g times
      it) can be sampled exactly, hence so can q = (nu + g_* nu)/2. If rho is the density of g_* nu, then q has
      density m = (1 + rho)/2 and, for every bounded F,
          E_q[F / m] = E_nu[F]        and        E_q[F rho / m] = E_{g_* nu}[F],
      where the weights 1/m and rho/m lie in [0, 2]. A wrong rho breaks these identities. We use F = 1,
      indicators of {rho > c} (the region where the old test failed) and entries of the projection onto V:
      9 test functions, each in the two identities, so 18 standardised deviations per matrix, 108 in all;
  (3) control: the same 18 checks on the same samples with the exponent -2 of the density replaced by -1 or -3
      (not renormalised; the identities must fail), to show that the test can see a wrong density.
"""
import numpy as np

rng = np.random.default_rng(20261202)


def matrices():
    out = []
    B1 = np.eye(2)
    B2 = 1.07 * np.array([[1.0, 0.5], [0.0, np.sqrt(3) / 2]])
    out.append(np.block([[B1, np.zeros((2, 2))], [np.zeros((2, 2)), B2]]))
    r = np.random.default_rng(12345)          # the same matrices as check_transfer.py
    for k in range(1, 6):
        g = r.normal(size=(4, 4))
        if k == 5:
            g = g @ np.diag([1, 1, 1, 30.0])
        out.append(g)
    return out


def plane_basis(A):
    Q, _ = np.linalg.qr(A)
    return Q


def proj(X):
    return np.einsum('nik,njk->nij', X, X)


def rho(X, S, p=2):
    D = np.linalg.det(np.einsum('nji,jk,nkl->nil', X, np.linalg.inv(S), X))
    return 1.0 / (abs(np.linalg.det(S)) * D ** p)


def checks(rq, ru, rg, Pq, Pu, Pg):
    """The 18 checks of (2): (name, sample on q, sample to compare with, or None for the constant 1)."""
    m = (1 + rq) / 2
    lines = [('E_q[1/m] = 1', 1 / m, None), ('E_q[rho/m] = 1', rq / m, None)]
    for c in (1, 10, 100, 1000):
        lines.append((f'rho>{c:<4d}: E_q[F/m] = P_nu', (rq > c) / m, (ru > c).astype(float)))
        lines.append((f'rho>{c:<4d}: E_q[F rho/m] = P_g', (rq > c) * rq / m, (rg > c).astype(float)))
    for name, (i, j) in (('P11', (0, 0)), ('P14', (0, 3)), ('P23', (1, 2)), ('P44', (3, 3))):
        lines.append((f'{name}: E_q[F/m] = E_nu[F]', Pq[:, i, j] / m, Pu[:, i, j]))
        lines.append((f'{name}: E_q[F rho/m] = E_g[F]', Pq[:, i, j] * rq / m, Pg[:, i, j]))
    out = []
    for name, a, b in lines:
        if b is None:
            sd = a.std() / np.sqrt(a.size)
            z = (a.mean() - 1) / sd if sd > 0 else 0.0
            out.append((name, a.mean(), 1.0, z))
        else:
            out.append((name, a.mean(), b.mean(), zscore(a, b)))
    return out


def zscore(a, b):
    se = np.sqrt(a.var() / a.size + b.var() / b.size)
    return (a.mean() - b.mean()) / se if se > 0 else 0.0


def run(n=400_000):
    worst, n_checks, n_trivial, worst_wrong, least_wrong = 0.0, 0, 0, {}, float('inf')
    for k, g in enumerate(matrices()):
        S = g @ g.T
        s = np.linalg.svd(g, compute_uv=False)
        bound = (s[0] * s[1] / (s[2] * s[3])) ** 2
        # (1) pointwise identity
        X0 = plane_basis(rng.normal(size=(2000, 4, 2)))
        M = np.einsum('ij,njk->nik', g, X0)
        J = np.sqrt(np.linalg.det(np.einsum('nji,njk->nik', M, M)))
        X = plane_basis(M)
        rhs = np.linalg.det(np.einsum('nji,jk,nkl->nil', X, np.linalg.inv(S), X))
        err1 = np.max(np.abs(J ** -2 - rhs) / rhs)
        # independent exact samples: nu, g_* nu, and the mixture q
        Xu = plane_basis(rng.normal(size=(n, 4, 2)))
        Xg = plane_basis(np.einsum('ij,njk->nik', g, rng.normal(size=(n, 4, 2))))
        half = n // 2
        Xq = np.concatenate([plane_basis(rng.normal(size=(half, 4, 2))),
                             plane_basis(np.einsum('ij,njk->nik', g, rng.normal(size=(n - half, 4, 2))))])
        rq, ru, rg = rho(Xq, S), rho(Xu, S), rho(Xg, S)
        Pq, Pu, Pg = proj(Xq), proj(Xu), proj(Xg)
        print(f'g #{k}: singular values {np.round(s, 3)}; weights of the old test up to {bound:.3g}')
        print(f'   (1) J^-2 = det(X^T S^-1 X): max relative error {err1:.1e}')
        for name, ma, mb, z in checks(rq, ru, rg, Pq, Pu, Pg):
            print(f'   (2) {name:30s} {ma:.4f} vs {mb:.4f}   z = {z:+.2f}')
            worst, n_checks = max(worst, abs(z)), n_checks + 1
            n_trivial += ma == 0 and mb == 0          # an indicator {rho > c} that no sample reaches
        # (3) control with a wrong exponent (the samples are the same; only the density used in the weights changes)
        for p in (1, 3):
            zw = max(abs(z) for *_, z in checks(rho(Xq, S, p), rho(Xu, S, p), rho(Xg, S, p), Pq, Pu, Pg))
            worst_wrong[p] = max(worst_wrong.get(p, 0.0), zw)
            least_wrong = min(least_wrong, zw)
            print(f'   (3) exponent -{p} instead of -2: largest |z| = {zw:.1f}')
    print(f'largest |z| over all {n_checks} checks (6 matrices x 18): {worst:.2f}; {n_trivial} of them are 0 vs 0 '
          f'(indicators that no sample reaches)')
    print('control, largest |z| with a wrong exponent: ' +
          ', '.join(f'-{p}: {z:.1f}' for p, z in worst_wrong.items()) +
          f'; smallest over matrices and wrong exponents: {least_wrong:.1f}')


if __name__ == '__main__':
    run()
