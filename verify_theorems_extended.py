"""Extended SymPy + numerical verification for all proofs in manuscript/proofs.tex."""
import numpy as np
import sympy as sp
from scipy.stats import binom, chi2


def main() -> None:
    print("=== 1. Theorem 1: Girsanov KL closed forms & variance bounds ===")
    u, kap, c, t, T, sig = sp.symbols("u kappa c t T sig", positive=True)
    g_kap = sp.simplify(sp.integrate((1 - sp.sqrt(1 - kap * u)) ** 2, (u, 0, 1)))
    g_cf = 2 - kap / 2 - sp.Rational(4, 3) / kap * (1 - (1 - kap) ** sp.Rational(3, 2))
    assert sp.simplify(g_kap - g_cf) == 0
    assert sp.limit(g_cf, kap, 1) == sp.Rational(1, 6)
    assert sp.limit(g_cf / kap ** 2, kap, 0) == sp.Rational(1, 12)
    kl_static_0_c = sp.simplify(sp.Rational(1, 2) / sig ** 2 * sp.integrate((c / T) ** 2 * sig ** 2 * t, (t, 0, T)))
    assert sp.simplify(kl_static_0_c - c ** 2 / 4) == 0
    print("  Theorem 1 exact formulas verified.")

    print("=== 2. Theorem 2: Hoeffding j_{N,alpha} bound & Binomial KL sufficiency identity ===")
    for alpha in [0.01, 0.05, 0.10, 0.20]:
        b_alpha = 1.0 + np.sqrt(0.5 * np.log(2.0 / alpha))
        for N in [1, 2, 3, 5, 10, 30, 100, 500]:
            j = 0
            for cand in range(N // 2 + 1):
                if binom.cdf(cand - 1, N, 0.5) <= alpha / 2.0:
                    j = cand
            assert j >= N / 2.0 - b_alpha * np.sqrt(N) - 1e-12
    for N in [1, 5, 30, 100]:
        for q in [0.0, 0.1, 0.35, 0.49, 0.5]:
            ks = np.arange(N + 1)
            pq = binom.pmf(ks, N, q)
            p5 = binom.pmf(ks, N, 0.5)
            mask = pq > 0
            kl_direct = float(np.sum(pq[mask] * np.log(pq[mask] / p5[mask])))
            kl_tensor = N * ((q * np.log(2 * q) if q > 0 else 0.0) + ((1 - q) * np.log(2 * (1 - q)) if q < 1 else 0.0))
            assert abs(kl_direct - kl_tensor) < 1e-11
            assert kl_tensor <= 4 * N * (0.5 - q) ** 2 + 1e-12
    print("  Theorem 2 Hoeffding bound and Binomial KL/Pinsker inequality verified.")

    print("=== 3. Theorem 3(a): B_T(rho) > 0 for all rho in (-1,1], T>=3 & heterogeneous mu_i known-intercept LR ===")
    rho = sp.symbols("rho", real=True)
    T_int = sp.symbols("T_int", integer=True, positive=True)
    k = sp.symbols("k", integer=True, nonnegative=True)
    S_exact = sp.simplify(sp.summation((T_int - 1 - k) * rho ** k, (k, 0, T_int - 2)) / T_int)
    S_closed = sp.simplify((1 - (1 - rho ** T_int) / (T_int * (1 - rho))) / (1 - rho))
    assert sp.simplify(S_exact.args[1][0] - S_closed) == 0
    for Tv in [3, 4, 10, 50]:
        for rv in [-0.99, -0.5, 0.0, 0.5, 0.99, 1.0]:
            B = (Tv - 1) / 2.0 if rv == 1.0 else (1.0 - (1.0 - rv ** Tv) / (Tv * (1.0 - rv))) / (1.0 - rv)
            assert B > 0.0
    rng = np.random.default_rng(2026)
    R_mc, N_mc, n_mc, rho0 = 2000, 400, 5, 0.8
    mus = np.linspace(-3.0, 3.0, N_mc)
    lrs = np.empty(R_mc)
    for r in range(R_mc):
        e = rng.standard_normal((N_mc, n_mc + 1))
        y = np.zeros((N_mc, n_mc + 1))
        y[:, 0] = mus + e[:, 0] / np.sqrt(1 - rho0 ** 2)
        alpha_i = (1 - rho0) * mus
        for idx in range(n_mc):
            y[:, idx + 1] = alpha_i + rho0 * y[:, idx] + e[:, idx + 1]
        y_lag = y[:, :-1]
        y_dep = y[:, 1:] - alpha_i[:, None]
        rho_hat = np.sum(y_lag * y_dep) / np.sum(y_lag ** 2)
        ssr0 = np.sum((y_dep - rho0 * y_lag) ** 2)
        ssr1 = np.sum((y_dep - rho_hat * y_lag) ** 2)
        lrs[r] = N_mc * n_mc * np.log(ssr0 / ssr1)
    print(f"  Heterogeneous bounded mu_i known-intercept LR: mean={lrs.mean():.3f} (theo 1.000), q90={np.quantile(lrs, 0.90):.3f} (chi2_1 q90={chi2.ppf(0.90, 1):.3f})")
    assert abs(lrs.mean() - 1.0) < 0.10 and abs(np.quantile(lrs, 0.90) - chi2.ppf(0.90, 1)) < 0.25

    print("=== 4. Theorem 4(a): Exact bridge identity ===")
    T_s = 6
    xs = sp.symbols(f"x0:{T_s + 1}")
    dxs = [xs[i + 1] - xs[i] for i in range(T_s)]
    dbar = sum(dxs) / T_s
    for j in range(1, T_s + 1):
        assert sp.simplify(sum(dxs[s] - dbar for s in range(j)) - (xs[j] - xs[0] - sp.Rational(j, T_s) * (xs[T_s] - xs[0]))) == 0
    print("  Theorem 4(a) bridge identity verified.")

    print("=== 5. Proposition 1: Cross-sectional invariance, Helmert contrasts, Legendre projections ===")
    for N in [2, 5, 10]:
        Q = np.zeros((N - 1, N))
        for i in range(N - 1):
            Q[i, : i + 1] = 1.0 / np.sqrt((i + 1) * (i + 2))
            Q[i, i + 1] = -(i + 1) / np.sqrt((i + 1) * (i + 2))
        assert np.allclose(Q @ np.ones(N), 0.0)
        assert np.allclose(Q @ Q.T, np.eye(N - 1))
    phis = [sp.Integer(1), sp.sqrt(3) * (2 * u - 1), sp.sqrt(5) * (6 * u ** 2 - 6 * u + 1)]
    for i in range(3):
        for j in range(3):
            assert sp.integrate(phis[i] * phis[j], (u, 0, 1)) == (1 if i == j else 0)
    vars_k = [sp.integrate(sp.integrate(phi, (u, t, 1)) ** 2, (t, 0, 1)) for phi in phis]
    assert vars_k == [sp.Rational(1, 3), sp.Rational(1, 10), sp.Rational(1, 42)]
    cum_ratios = [sum(vars_k[: d + 1]) / sp.Rational(1, 2) for d in range(3)]
    assert cum_ratios == [sp.Rational(2, 3), sp.Rational(13, 15), sp.Rational(32, 35)]
    print("  Proposition 1 Helmert & Legendre projections verified:", cum_ratios)
    print("\nALL EXTENDED SYMPY & MONTE CARLO CHECKS PASSED.")


if __name__ == "__main__":
    main()
