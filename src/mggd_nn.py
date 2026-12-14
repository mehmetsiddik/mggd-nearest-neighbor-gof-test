"""Nearest-neighbour goodness-of-fit test for the composite MGGD null hypothesis.

Same code as Sections 2 and 3 of MGGD_NN_GoF.ipynb, for use in your own scripts:

    import numpy as np
    from mggd_nn import mggd_nn_test
    res = mggd_nn_test(X, B=199, K=10, rho=0.5, seed=1)      # X: n x m array
    print(res)
"""
import numpy as np
from scipy.special import gammaln, gammainc
from scipy.optimize import minimize_scalar


def spatial_median(X, tol=1e-6, itmax=200):
    mu = np.median(X, 0)
    for _ in range(itmax):
        d = np.maximum(np.linalg.norm(X - mu, axis=1), 1e-10)
        new = (X / d[:, None]).sum(0) / (1 / d).sum()
        if np.linalg.norm(new - mu) <= tol * (1 + np.linalg.norm(mu)):
            return new
        mu = new
    return mu


def reg_tyler(Xc, rho, tol=1e-6, itmax=500):
    """Trace-normalised regularised Tyler estimator (trace = m).
    Returns the eigen form  a*I + V diag(ev - a) V'."""
    n, m = Xc.shape
    if m > n:                                   # work in the n-dimensional SVD subspace
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        B = Vt.T
        C = Xc @ B
    else:
        B = None
        C = Xc
    r = C.shape[1]
    M = np.eye(r)
    a = 1.0
    for _ in range(itmax):
        q = np.einsum("ij,ji->i", C, np.linalg.solve(M, C.T))
        S = (1 - rho) * (m / n) * (C.T / q) @ C + rho * np.eye(r)
        c = m / (np.trace(S) + rho * (m - r))
        Mn = c * S
        a = c * rho if m > r else 0.0
        done = np.linalg.norm(Mn - M) <= tol * np.linalg.norm(M)
        M = Mn
        if done:
            break
    ev, E = np.linalg.eigh(M)
    V = E if B is None else B @ E
    return a, V, ev


def apply_pow(x, a, V, ev, p):
    """x (k x m) times Lambda^p"""
    c = x @ V
    if V.shape[1] == V.shape[0]:
        return (c * ev ** p) @ V.T
    return a ** p * x + (c * (ev ** p - a ** p)) @ V.T


def radial_mle(r, m):
    """Profile ML of beta; returns beta and the ML scale c = (mean r^(2 beta))^(1/(2 beta))."""
    n = len(r)
    lr = np.log(r)
    lmax = lr.max()

    def lmv(b):
        return 2 * b * lmax + np.log(np.mean(np.exp(2 * b * (lr - lmax))))

    def nll(lb):
        b = np.exp(lb)
        k = m / (2 * b)
        lth = lmv(b) - np.log(k)
        return -(n * (np.log(2 * b) - gammaln(k) - k * lth - k) + (m - 1) * lr.sum())

    res = minimize_scalar(nll, bounds=(np.log(0.001), np.log(30)), method="bounded", options={"xatol": 1e-5})
    b = np.exp(res.x)
    return b, np.exp(lmv(b) / (2 * b))


def directions(n, m, rng):
    U = rng.standard_normal((n, m))
    return U / np.linalg.norm(U, axis=1)[:, None]


def rmggd(n, m, beta, rng):
    """Exact sample from MGGD(0, I, beta)."""
    return directions(n, m, rng) * ((2 * rng.gamma(m / (2 * beta), 1.0, n)) ** (1 / (2 * beta)))[:, None]


def rref(n, m, beta, rng):
    """MGGD rescaled to E||Y||^(2 beta) = 1 (same law up to a constant; avoids overflow for small beta)."""
    k = m / (2 * beta)
    return directions(n, m, rng) * ((rng.gamma(k, 1.0, n) / k) ** (1 / (2 * beta)))[:, None]


def fit(X, rho):
    """Estimate (mu, Sigma, scale, beta) and return the standardised cloud Z."""
    mu = spatial_median(X)
    Xc = X - mu
    a, V, ev = reg_tyler(Xc, rho)
    W = apply_pow(Xc, a, V, ev, -0.5)
    beta, c = radial_mle(np.linalg.norm(W, axis=1), X.shape[1])
    return mu, (a, V, ev), c, beta, W / c


def sqd(A, B):
    return np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T, 0)


def stats(Z, beta, K, rng, energy=True):
    """Returns [averaged within-reference NN count, averaged energy distance, radial Cramer-von Mises]."""
    n, m = Z.shape
    T = 0.0
    E = 0.0
    if energy:
        Dzz = np.sqrt(sqd(Z, Z))
        np.fill_diagonal(Dzz, 0)
        ezz = Dzz.mean()
    for _ in range(K):
        Y = rref(n, m, beta, rng)
        yy = sqd(Y, Y)
        yz = sqd(Y, Z)
        if energy:
            Dyy = np.sqrt(yy)
            np.fill_diagonal(Dyy, 0)
            E += 2 * np.sqrt(yz).mean() - ezz - Dyy.mean()
        np.fill_diagonal(yy, np.inf)
        T += np.count_nonzero(yy.min(1) < yz.min(1))
    u = np.sort(gammainc(m / (2 * beta), m / (2 * beta) * np.linalg.norm(Z, axis=1) ** (2 * beta)))
    cvm = 1 / (12 * n) + np.sum((u - (2 * np.arange(1, n + 1) - 1) / (2 * n)) ** 2)
    out = np.array([T / K, E / K, cvm])
    assert np.all(np.isfinite(out))
    return out


def p_values(T, Ts):
    """T: observed [NN, EN, CvM]; Ts: bootstrap array (B x 3). Add-one rule; NN two-sided."""
    B = len(Ts)
    pnn = min(1.0, 2 * min(1 + np.sum(Ts[:, 0] <= T[0]), 1 + np.sum(Ts[:, 0] >= T[0])) / (B + 1))
    pcv = (1 + np.sum(Ts[:, 2] >= T[2])) / (B + 1)
    return pnn, pcv



def mggd_nn_test(X, B=199, K=10, rho=0.5, seed=None):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] < 10:
        raise ValueError("X must be an n x m array with n >= 10")
    n, m = X.shape
    rng = np.random.default_rng(seed)
    mu, (a, V, ev), c, beta, Z = fit(X, rho)
    T_obs, _, cvm_obs = stats(Z, beta, K, rng, energy=False)
    Tb = np.empty(B)
    Cb = np.empty(B)
    for b in range(B):
        Xb = c * apply_pow(rref(n, m, beta, rng), a, V, ev, 0.5)     # parametric bootstrap sample
        _, _, _, beta_b, Zb = fit(Xb, rho)
        Tb[b], _, Cb[b] = stats(Zb, beta_b, K, rng, energy=False)
    p_nn = min(1.0, 2 * min(1 + np.sum(Tb <= T_obs), 1 + np.sum(Tb >= T_obs)) / (B + 1))
    p_cvm = (1 + np.sum(Cb >= cvm_obs)) / (B + 1)
    return dict(beta_hat=float(beta), T_obs=float(T_obs), p_nn=float(p_nn),
                cvm_obs=float(cvm_obs), p_cvm=float(p_cvm), n=n, m=m, B=B, K=K, rho=rho)


if __name__ == "__main__":
    import sys
    X = np.loadtxt(sys.argv[1], delimiter=",") if len(sys.argv) > 1 else rmggd(100, 50, 0.5, np.random.default_rng(3))
    print(mggd_nn_test(X, B=199, K=10, seed=1))
