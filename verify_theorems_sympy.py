"""SymPy + numerical verification for all core theorems in theorems_R1.tex."""
import numpy as np
import sympy as sp

print("=== 1. Theorem 1: Girsanov KL closed forms ===")
u, kap, c, c0, c1, lam0, T, sig = sp.symbols("u kappa c c0 c1 lam0 T sig", positive=True)
# 1a. Dynamic saddle-node reverse KL: K(theta_0 || theta_1) = (c0/4) * int_0^1 (1 - sqrt(1 - kap*u))^2 du
g_kap = sp.simplify(sp.integrate((1 - sp.sqrt(1 - kap * u)) ** 2, (u, 0, 1)))
g_expected = 2 - kap / 2 - sp.Rational(4, 3) / kap * (1 - (1 - kap) ** sp.Rational(3, 2))
assert sp.simplify(g_kap - g_expected) == 0, f"Mismatch: {g_kap} vs {g_expected}"
print("g(kappa) verified:", g_expected)
print("lim_{kappa->0+} g(kappa)/kappa^2 =", sp.limit(g_expected / kap ** 2, kap, 0))
print("lim_{kappa->1-} g(kappa) =", sp.limit(g_expected, kap, 1))

# Check convexity / monotonicity of g(kappa) on (0,1)
dg = sp.diff(g_expected, kap)
for kv in [0.1, 0.3, 0.5, 0.8, 0.99]:
    val = float(g_expected.subs(kap, kv))
    dval = float(dg.subs(kap, kv))
    assert dval > 0 and 0 < val < 1 / 6, f"Bad g({kv})={val}, g'={dval}"
print("g(kappa) strictly increasing on (0,1), bounded by 1/6. g(0.8) =", round(float(g_expected.subs(kap, 0.8)), 6))

# 1b. Static fixed X_0 = mu: KL(P_0 || P_c) = (1/(2*sig^2)) * int_0^T (c/T)^2 * sig^2 * t dt
t = sp.symbols("t", nonnegative=True)
kl_static_0_c = sp.simplify(sp.Rational(1, 2) / sig ** 2 * sp.integrate((c / T) ** 2 * sig ** 2 * t, (t, 0, T)))
assert sp.simplify(kl_static_0_c - c ** 2 / 4) == 0
print("KL(P_0 || P_c) [fixed X_0] =", kl_static_0_c)

# 1c. Static forward KL(P_c || P_0) [fixed X_0]: E_c[(X_t-mu)^2] = (sig^2/(2*lam))*(1 - exp(-2*lam*t))
kl_static_c_0 = sp.simplify(sp.Rational(1, 2) / sig ** 2 * sp.integrate((c / T) ** 2 * (sig ** 2 / (2 * c / T)) * (1 - sp.exp(-2 * c * t / T)), (t, 0, T)))
assert sp.simplify(kl_static_c_0 - sp.Rational(1, 4) * (c - (1 - sp.exp(-2 * c)) / 2)) == 0
print("KL(P_c || P_0) [fixed X_0] =", kl_static_c_0)

# 1d. Static stationary X_0: KL(P_{c0} || P_{c1}) for c0, c1 > 0
kl_stat_path = sp.simplify(sp.Rational(1, 2) / sig ** 2 * ((c1 - c0) / T) ** 2 * (sig ** 2 / (2 * c0 / T)) * T)
# Initial Gaussian N(0, v0) vs N(0, v1) where v_j = sig^2 / (2*lam_j) => v0/v1 = c1/c0
kl_stat_init = sp.Rational(1, 2) * (c1 / c0 - 1 - sp.log(c1 / c0))
kl_stat_total = sp.simplify(kl_stat_path + kl_stat_init)
assert sp.simplify(kl_stat_path - (c1 - c0) ** 2 / (4 * c0)) == 0
print("KL(P_{c0} || P_{c1}) [stationary] =", kl_stat_total)

# 1e. Binary KL lower bound: if p0 >= 1-alpha, then p1 >= exp(-(K' + H(alpha))/(1-alpha))
for alpha in [0.05, 0.10, 0.20]:
    H = -alpha * np.log(alpha) - (1 - alpha) * np.log(1 - alpha)
    for p1 in np.linspace(1e-4, 0.999, 200):
        for p0 in np.linspace(1 - alpha, 0.9999, 20):
            dkl = p0 * np.log(p0 / p1) + (1 - p0) * np.log((1 - p0) / (1 - p1))
            lb = np.exp(-(dkl + H) / (1 - alpha))
            assert p1 >= lb - 1e-12, f"Failed: p0={p0}, p1={p1}, lb={lb}"
print("Binary KL lower bound numerically verified across all (alpha, p0, p1).")

print("\n=== 2. Theorem 3(a): Exact Nickell Fixed-Effects Score Expectation ===")
rho = sp.symbols("rho", positive=True)
T_int = sp.symbols("T_int", integer=True, positive=True)
# Exact sum: (1/T) * sum_{k=0}^{T-2} (T - 1 - k) * rho^k
k = sp.symbols("k", integer=True, nonnegative=True)
S_exact = sp.simplify(sp.summation((T_int - 1 - k) * rho ** k, (k, 0, T_int - 2)) / T_int)
S_closed = sp.simplify((1 - (1 - rho ** T_int) / (T_int * (1 - rho))) / (1 - rho))
assert sp.simplify(S_exact.args[1][0] - S_closed) == 0, f"Mismatch: {S_exact} vs {S_closed}"
print("Nickell exact score bias factor verified:", S_closed)
for Tv in [5, 20, 100]:
    for rv in [0.5, 0.9, 0.99]:
        num_sum = sum((Tv - 1 - kv) * (rv ** kv) for kv in range(Tv - 1)) / Tv
        cf = (1 - (1 - rv ** Tv) / (Tv * (1 - rv))) / (1 - rv)
        assert abs(num_sum - cf) < 1e-12
    # Check limit rho -> 1
    lim1 = sp.limit(S_closed.subs(T_int, Tv), rho, 1)
    assert sp.simplify(lim1 - sp.Rational(Tv - 1, 2)) == 0
print("Limit as rho -> 1 equals (T-1)/2 verified.")

# Monte Carlo sanity check of exact score expectation E[sum_{t=1}^T (y_{t-1}-ybar_{-1})(e_t - ebar)] = -sig^2 * S_closed
rng = np.random.default_rng(42)
M, Tv, rv = 100000, 30, 0.9
e = rng.standard_normal((M, Tv + 1))
y = np.zeros((M, Tv + 1))
y[:, 0] = e[:, 0] / np.sqrt(1 - rv ** 2)
for j in range(Tv):
    y[:, j + 1] = rv * y[:, j] + e[:, j + 1]
y0 = y[:, :-1]
ec = e[:, 1:] - e[:, 1:].mean(1, keepdims=True)
y0c = y0 - y0.mean(1, keepdims=True)
emp_score = (y0c * ec).sum(1).mean()
theo_score = -(1 - (1 - rv ** Tv) / (Tv * (1 - rv))) / (1 - rv)
print(f"Monte Carlo Nickell score: emp={emp_score:.4f}, exact={theo_score:.4f}")
assert abs(emp_score - theo_score) < 0.08

print("\n=== 3. Theorem 3(b): Right-skewed Huber/Mean bias ===")
# Check: if F(u) + F(-u) < 1 for all u > 0 (stochastic right skewness around median 0),
# then for any odd strictly increasing psi on R, E[psi(Z)] = int_0^inf psi'(u) [1 - F(u) - F(-u)] du > 0!
# Verify numerically on shifted Exponential(1) - log(2) (median = 0, right-skewed)
z = rng.exponential(1.0, size=200000) - np.log(2.0)
for kh in [0.5, 1.345, 3.0]:
    psi_h = np.clip(z, -kh, kh)
    assert psi_h.mean() > 0.01
    print(f"Right-skewed median-0 Exp-log2: E[psi_Huber(k={kh})] = {psi_h.mean():+.4f} > 0")

print("\n=== 4. Proposition 1: Cross-sectional-mean detrending exact correlation invariance ===")
m_sym, g_ts, g_tt, g_ss = sp.symbols("m g_ts g_tt g_ss", positive=True)
N_sym = m_sym + 1  # N > 1
cov_cm = ((N_sym - 1) / N_sym) ** 2 * g_ts + (N_sym - 1) * (1 / N_sym) ** 2 * g_ts
assert sp.simplify(cov_cm - (1 - 1 / N_sym) * g_ts) == 0
corr_cm = sp.simplify(cov_cm / sp.sqrt(((1 - 1 / N_sym) * g_tt) * ((1 - 1 / N_sym) * g_ss)))
assert sp.simplify(corr_cm - g_ts / sp.sqrt(g_tt * g_ss)) == 0
print("Cross-sectional-mean covariance factor =", sp.simplify(cov_cm / g_ts), "and exact correlation ratio =", corr_cm)

print("\n=== 5. Theorem 4(a): Demeaning first differences induces exact bridge detrending ===")
# Check algebraically for arbitrary vector x_0, ..., x_T
T_s = 6
xs = sp.symbols(f"x0:{T_s+1}")
dxs = [xs[i + 1] - xs[i] for i in range(T_s)]
dbar = sum(dxs) / T_s
for j in range(1, T_s + 1):
    x_tilde_j = sp.simplify(sum(dxs[s] - dbar for s in range(j)))
    bridge_j = sp.simplify(xs[j] - xs[0] - sp.Rational(j, T_s) * (xs[T_s] - xs[0]))
    assert sp.simplify(x_tilde_j - bridge_j) == 0
print("Demeaned first-difference cumsum == exact Brownian-bridge detrending verified.")

print("\nALL SYMPY & NUMERICAL CHECKS PASSED.")
