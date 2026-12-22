"""Stage 6 for R1: core-claim strengthening and boundary simulations.

PW   Power curves and interval lengths across N in {1, 10, 30, 100} and kappa in {0, 0.25, 0.5, 0.7, 0.85}
FAC  Cross-sectional dependence in tipping-time panels (common innovation factor & additive common factor) and first-difference PCA adjustment
UA   Unified heterogeneous + colored/measurement-noise default: unit-level ARMA(1,1) ML + sign-test inversion
MIS  Misspecification of the saddle-node scaling exponent beta in {0.5, 1.0, 0.25}, plus identifiability of beta in panels vs single series
SDE  Continuous-time nonlinear SDE benchmarks (1D saddle-node normal form & Scheffer grazing ecosystem), with detrending and observation noise
"""
import json
import os
import sys
import time
import zlib

import numpy as np
from scipy import stats
from scipy.interpolate import CubicSpline, RegularGridInterpolator
from scipy.optimize import brentq, fsolve

import stage3_sim as s3
import stage4_sim as s4
import stage5_sim as s5

SEED = 20261225
rng = np.random.default_rng(SEED)
OUT = {"seed": SEED}
T0 = time.time()
PARTS = []


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def save():
    with open(f"stage6_results_{''.join(PARTS)}.json", "w", encoding="utf-8") as f:
        json.dump(OUT, f, indent=1)


def sign_eval(x, RHO, tab1, kap, batch=None):
    """Memory-friendly unit-level ML + sign-test inversion on panels x of shape (R, N, n_obs + 1)."""
    R, N, _ = x.shape
    if batch is None:
        batch = max(1, 2000 // N)
    below = np.empty((R, len(s5.KAP)), dtype=np.int32)
    at_or_below = np.empty((R, len(s5.KAP)), dtype=np.int32)
    for s in range(0, R, batch):
        e = min(R, s + batch)
        m = e - s
        su = s5.unit_ssr(x[s:e], RHO, len(s5.LAM))
        k_i, _, lam_r, _ = s5.lr_stats(su.reshape(m * N, len(s5.LAM), -1), 1, s5.LAM, s5.KAP)
        k_i = k_i.reshape(m, N, 1)
        med_i = tab1.ev("med", lam_r, s5.KAP[None, :]).reshape(m, N, -1)
        below[s:e] = (k_i < med_i - 1e-9).sum(1)
        at_or_below[s:e] = (k_i <= med_i + 1e-9).sum(1)
    j = int(stats.binom.ppf(0.05, N, 0.5))
    acc = (at_or_below >= j) & (below <= N - j)
    mid = 0.5 * (below + at_or_below)
    # Break ties at boundary sensibly: if all counts < N/2, point estimate is at upper boundary KAP[-1]
    k_pt = np.where((mid < N / 2).all(1), s5.KAP[-1], s5.KAP[np.abs(mid - N / 2).argmin(1)])
    lo, hi, _ = s5.hull(acc, s5.KAP, k_pt)
    res = s5.summarize(k_pt, lo, hi, acc[:, s5.kidx(kap)], kap)
    res["power_reject_no_approach"] = float(1.0 - res["cannot_exclude_no_approach"])
    return res


def pooled_eval(x, RHO, tabN, n_obs, kap, batch=None):
    """Memory-friendly pooled ML (raw chi2 and calibrated LR) on panels x of shape (R, N, n_obs + 1)."""
    R, N, _ = x.shape
    if batch is None:
        batch = max(1, 2000 // N)
    ssr_all = np.empty((R, len(s5.LAM), len(s5.KAP)))
    for s in range(0, R, batch):
        e = min(R, s + batch)
        ssr_all[s:e] = s5.unit_ssr(x[s:e], RHO, len(s5.LAM)).sum(1)
    raw, cal = s5.pooled_methods(ssr_all, tabN, N * n_obs, kap)
    raw["power_reject_no_approach"] = float(1.0 - raw["cannot_exclude_no_approach"])
    cal["power_reject_no_approach"] = float(1.0 - cal["cannot_exclude_no_approach"])
    return raw, cal


def fmt(d):
    return (f"kap {d['median_kappa']:.3f} rmse {d['kappa_rmse']:.3f} cov {d['coverage90']:.3f} "
            f"[{d['median_kappa_lo']:.2f}, {d['median_kappa_hi']:.2f}] len {d['median_length']:.2f} "
            f"rej0 {d['power_reject_no_approach']:.3f}")


# ---------------------------------------------------------------- PW: Power curves & interval widths
def part_pw():
    n_obs = 400
    RHO = s4.ml_grid(n_obs, s5.LAM, s5.KAP)
    tab1 = s5.Table(1, n_obs, 4000)
    tab30 = s5.Table(30, n_obs, 1000)
    tab100 = s5.Table(100, n_obs, 500)
    kaps = [0.0, 0.25, 0.5, 0.7, 0.85]
    rows = []
    configs = [
        ("homogeneous, lambda0 = 0.2", lambda N: np.full(N, 0.2), [1, 10, 30, 100]),
        ("homogeneous, lambda0 = 0.05", lambda N: np.full(N, 0.05), [1, 10, 30, 100]),
        ("heterogeneous, lambda0 in [0.05, 0.2]", lambda N: np.linspace(0.05, 0.2, N), [10, 30, 100]),
    ]
    for cname, lam_fn, Ns in configs:
        for N in Ns:
            R = 1000 if N <= 30 else 600
            lam0s = lam_fn(N)
            for kap in kaps:
                x = s5.sim_panel(R, lam0s, n_obs, kap)
                row = {"config": cname, "N": N, "n_obs": n_obs, "kappa": kap, "R": R}
                if N == 1:
                    raw, cal = pooled_eval(x, RHO, tab1, n_obs, kap)
                    row["single_ml_chi2"] = raw
                    row["single_ml_calibrated"] = cal
                    msg = f"cal: {fmt(cal)}"
                else:
                    row["unit_ml_sign"] = sign_eval(x, RHO, tab1, kap)
                    msg = f"sign: {fmt(row['unit_ml_sign'])}"
                    if N in (30, 100) and "homogeneous" in cname:
                        tabN = tab30 if N == 30 else tab100
                        _, cal = pooled_eval(x, RHO, tabN, n_obs, kap)
                        row["pooled_ml_calibrated"] = cal
                        msg += f" | pooled_cal: {fmt(cal)}"
                rows.append(row)
                log(f"PW {cname} N={N} kap={kap:.2f} | {msg}")
                OUT["PW"] = rows
                save()


# ---------------------------------------------------------------- FAC: Cross-sectional dependence & PCA adjustment
def pca_defactor(x, k=1):
    """Remove k common factors via SVD on first differences (no demeaning) and re-accumulate."""
    R, N, T1 = x.shape
    out = np.empty_like(x)
    out[:, :, 0] = 0.0
    dx = np.diff(x, axis=2)  # (R, N, T)
    for r in range(R):
        U, s, Vt = np.linalg.svd(dx[r], full_matrices=False)
        res = dx[r] - (U[:, :k] * s[:k]) @ Vt[:k, :]
        out[r, :, 1:] = np.cumsum(res, axis=1)
    return out


def sim_panel_factor_innov(R, lam0s, n_obs, kap, r_corr):
    """Panel ramp where unit innovations share a common shock: sqrt(r_corr)*f_t + sqrt(1-r_corr)*e_{i,t}."""
    N = len(lam0s)
    t = np.arange(n_obs + 1)
    t_c = n_obs / kap if kap > 0 else np.inf
    rho = np.exp(-lam0s[:, None] * np.sqrt(1 - t / t_c)[None, :])
    x = np.empty((R, N, n_obs + 1))
    s_f, s_e = np.sqrt(r_corr), np.sqrt(1.0 - r_corr)
    f0 = rng.standard_normal((R, 1))
    e0 = rng.standard_normal((R, N))
    x[:, :, 0] = (s_f * f0 + s_e * e0) / np.sqrt(1 - rho[:, 0] ** 2)
    for k in range(n_obs):
        fk = rng.standard_normal((R, 1))
        ek = rng.standard_normal((R, N))
        x[:, :, k + 1] = rho[:, k] * x[:, :, k] + s_f * fk + s_e * ek
    return x


def sim_panel_additive_factor(R, lam0s, n_obs, kap, rho_f=0.7, scale_f=2.0):
    """Panel ramp plus an additive stationary common factor gamma_i * F_t (independent of tipping)."""
    N = len(lam0s)
    u = s5.sim_panel(R, lam0s, n_obs, kap)
    F = np.empty((R, n_obs + 1))
    F[:, 0] = rng.standard_normal(R) / np.sqrt(1 - rho_f ** 2)
    for k in range(n_obs):
        F[:, k + 1] = rho_f * F[:, k] + rng.standard_normal(R)
    gam = np.linspace(0.5, 1.5, N)[None, :, None]
    return u + scale_f * gam * F[:, None, :]


def part_fac():
    n_obs, kap = 400, 0.8
    RHO = s4.ml_grid(n_obs, s5.LAM, s5.KAP)
    tab1 = s5.Table(1, n_obs, 4000)
    rows = []
    for N, R in ((30, 500), (100, 300)):
        lam0s = np.linspace(0.05, 0.2, N)
        scen = [
            ("independent control (r = 0)", lambda: s5.sim_panel(R, lam0s, n_obs, kap)),
            ("common innovation shock (r = 0.15)", lambda: sim_panel_factor_innov(R, lam0s, n_obs, kap, 0.15)),
            ("common innovation shock (r = 0.35)", lambda: sim_panel_factor_innov(R, lam0s, n_obs, kap, 0.35)),
            ("additive stationary common factor (rho_F = 0.7)", lambda: sim_panel_additive_factor(R, lam0s, n_obs, kap, 0.7, 2.0)),
            ("additive near-unit common factor (rho_F = 0.95)", lambda: sim_panel_additive_factor(R, lam0s, n_obs, kap, 0.95, 1.5)),
            ("no approach + common shock (kap = 0, r = 0.35)", lambda: sim_panel_factor_innov(R, lam0s, n_obs, 0.0, 0.35)),
        ]
        for name, gen in scen:
            kt = 0.0 if "kap = 0" in name else kap
            x = gen()
            raw = sign_eval(x, RHO, tab1, kt)
            adj = sign_eval(pca_defactor(x, k=1), RHO, tab1, kt)
            row = {"N": N, "R": R, "scenario": name, "kappa": kt, "sign_raw": raw, "sign_pca1": adj}
            rows.append(row)
            log(f"FAC N={N} {name} | raw: {fmt(raw)} | pca1: {fmt(adj)}")
            OUT["FAC"] = rows
            save()


# ---------------------------------------------------------------- UA: Unit-level ARMA(1,1) ML + sign test
LT_UA = np.geomspace(0.03, 0.3, 5)
TH_UA = np.array([-0.4, 0.0, 0.4])
KT_UA = np.array([0.0, 0.2, 0.4, 0.6, 0.75, 0.85, 0.95])


def profile_theta_fast(S):
    """Fast parabolic minimization over theta (axis=1) for S of shape (m, nTh, G)."""
    L = S.shape[1]
    i = S.argmin(1)
    ic = np.clip(i, 1, L - 2)
    take = lambda j: np.take_along_axis(S, j[:, None, :], 1)[:, 0, :]
    y0, y1, y2 = take(ic - 1), take(ic), take(ic + 1)
    den = y0 - 2 * y1 + y2
    use = (i == ic) & (den > 0)
    shift = np.clip(np.where(use, 0.5 * (y0 - y2) / np.where(den > 0, den, 1.0), 0.0), -1.0, 1.0)
    prof = np.where(use, np.minimum(y1 - 0.25 * (y0 - y2) * shift, y1), take(i))
    step = s5.THETAS[1] - s5.THETAS[0]
    th = np.where(use, s5.THETAS[ic] + shift * step, s5.THETAS[i])
    return prof, th


def arma_unit_fit(x_flat, RHO, batch=400):
    """For each single series in x_flat (M, n_obs+1), profile theta then refine lambda0 for every kappa.
    Returns k_hat (M,), lam_r (M, K), th_r (M, K).
    """
    M = x_flat.shape[0]
    nL, nK = len(s5.LAM), len(s5.KAP)
    k_hat = np.empty(M)
    lam_r = np.empty((M, nK))
    th_r = np.empty((M, nK))
    for s in range(0, M, batch):
        e = min(M, s + batch)
        S = s5.ml_ssr_arma(x_flat[s:e], RHO, chunk=batch)  # (m, nTh, G)
        prof_th, th_best = profile_theta_fast(S)            # (m, G)
        S2 = prof_th.reshape(e - s, nL, nK)
        th2 = th_best.reshape(e - s, nL, nK)
        prof, lr_lam = s5.refine_min(S2, s5.LAM)
        li = S2.argmin(1)
        th_at_lam = np.take_along_axis(th2, li[:, None, :], 1)[:, 0, :]
        k_hat[s:e] = s5.KAP[prof.argmin(1)]
        lam_r[s:e] = lr_lam
        th_r[s:e] = th_at_lam
    return k_hat, lam_r, th_r


class ArmaTable1:
    """Single-series median of kappa-hat under ARMA(1,1) ML on (log lambda0, theta, kappa0)."""

    def __init__(self, n_obs=400, P=1500):
        path = f"table6_arma_N1_n{n_obs}_P{P}.npz"
        part_path = f"table6_arma_N1_n{n_obs}_P{P}.partial.npz"
        if os.path.exists(path):
            med = np.load(path)["med"]
        else:
            RHO = s4.ml_grid(n_obs, s5.LAM, s5.KAP)
            if os.path.exists(part_path):
                d = np.load(part_path)
                med, done = d["med"], d["done"]
            else:
                med = np.empty((len(LT_UA), len(TH_UA), len(KT_UA)))
                done = np.zeros((len(LT_UA), len(TH_UA)), dtype=bool)
            for i, l0 in enumerate(LT_UA):
                for j, th in enumerate(TH_UA):
                    if done[i, j]:
                        continue
                    for k, kp in enumerate(KT_UA):
                        tc = n_obs / kp if kp > 0 else np.inf
                        x = s5.ramp_ma(P, n_obs, tc, l0, th)
                        kh, _, _ = arma_unit_fit(x, RHO, batch=500)
                        med[i, j, k] = np.median(kh)
                    done[i, j] = True
                    np.savez(part_path, med=med, done=done)
                    log(f"arma table n_obs={n_obs}: lam0={l0:.3f} th={th:+.1f} med=" + " ".join(f"{v:.3f}" for v in med[i, j]))
            np.savez(path, med=med)
        self.med_arr = med
        self.f = RegularGridInterpolator((np.log(LT_UA), TH_UA, KT_UA), med)

    def ev(self, lam, th, kap):
        lam, th, kap = np.broadcast_arrays(
            np.log(np.clip(lam, LT_UA[0], LT_UA[-1])),
            np.clip(th, TH_UA[0], TH_UA[-1]),
            np.clip(kap, KT_UA[0], KT_UA[-1]),
        )
        return self.f(np.column_stack([lam.ravel(), th.ravel(), kap.ravel()])).reshape(lam.shape)


def arma_sign_eval(x, RHO, tab_ua, kap, batch=None):
    R, N, _ = x.shape
    if batch is None:
        batch = max(1, 600 // N)
    below = np.empty((R, len(s5.KAP)), dtype=np.int32)
    at_or_below = np.empty((R, len(s5.KAP)), dtype=np.int32)
    for s in range(0, R, batch):
        e = min(R, s + batch)
        m = e - s
        k_i, lam_r, th_r = arma_unit_fit(x[s:e].reshape(m * N, -1), RHO)
        k_i = k_i.reshape(m, N, 1)
        med_i = tab_ua.ev(lam_r, th_r, s5.KAP[None, :]).reshape(m, N, -1)
        below[s:e] = (k_i < med_i - 1e-9).sum(1)
        at_or_below[s:e] = (k_i <= med_i + 1e-9).sum(1)
    j = int(stats.binom.ppf(0.05, N, 0.5))
    acc = (at_or_below >= j) & (below <= N - j)
    mid = 0.5 * (below + at_or_below)
    # Break ties at boundary sensibly: if all counts < N/2, point estimate is at upper boundary KAP[-1]
    k_pt = np.where((mid < N / 2).all(1), s5.KAP[-1], s5.KAP[np.abs(mid - N / 2).argmin(1)])
    lo, hi, _ = s5.hull(acc, s5.KAP, k_pt)
    res = s5.summarize(k_pt, lo, hi, acc[:, s5.kidx(kap)], kap)
    res["power_reject_no_approach"] = float(1.0 - res["cannot_exclude_no_approach"])
    return res


def sim_panel_ma_het(R, lam0s, thetas, n_obs, kap, burn=300):
    """Panel where each unit i has its own (lam0_i, theta_i) and shared kappa."""
    N = len(lam0s)
    t_c = n_obs / kap if kap > 0 else np.inf
    t = np.arange(n_obs)
    rho = np.exp(-lam0s[:, None] * np.sqrt(1 - t / t_c)[None, :])  # (N, n_obs)
    e = rng.standard_normal((R, N, burn + n_obs + 1))
    u = e[:, :, 1:] + thetas[None, :, None] * e[:, :, :-1]
    x = np.zeros((R, N))
    for b in range(burn):
        x = rho[:, 0] * x + u[:, :, b]
    out = np.empty((R, N, n_obs + 1))
    out[:, :, 0] = x
    for k in range(n_obs):
        out[:, :, k + 1] = rho[:, k] * out[:, :, k] + u[:, :, burn + k]
    return out


def part_ua():
    n_obs = 400
    RHO = s4.ml_grid(n_obs, s5.LAM, s5.KAP)
    tab1 = s5.Table(1, n_obs, 4000)
    tab_ua = ArmaTable1(n_obs, P=1500)
    rows = []
    for N, R in ((30, 400), (100, 200)):
        lam0s = np.linspace(0.05, 0.2, N)
        scen = [
            ("het lam0, white noise (theta = 0)", 0.8, np.zeros(N)),
            ("het lam0, positive MA (theta = +0.4)", 0.8, np.full(N, 0.4)),
            ("het lam0, negative MA / obs noise (theta = -0.4)", 0.8, np.full(N, -0.4)),
            ("het lam0 & het theta in [-0.4, +0.4]", 0.8, np.linspace(-0.4, 0.4, N)),
            ("no approach, het lam0, theta = -0.4", 0.0, np.full(N, -0.4)),
        ]
        for name, kap, ths in scen:
            x = sim_panel_ma_het(R, lam0s, ths, n_obs, kap)
            plain = sign_eval(x, RHO, tab1, kap)
            arma = arma_sign_eval(x, RHO, tab_ua, kap)
            row = {"N": N, "R": R, "scenario": name, "kappa": kap, "plain_sign": plain, "arma_sign": arma}
            rows.append(row)
            log(f"UA N={N} {name} | plain_sign: {fmt(plain)} | arma_sign: {fmt(arma)}")
            OUT["UA"] = rows
            save()


# ---------------------------------------------------------------- MIS: Misspecified scaling exponent beta
def sim_panel_beta(R, lam0s, n_obs, kap, beta):
    """Panel where lambda_t = lam0 * (1 - kap * t / n_obs)^beta."""
    N = len(lam0s)
    t = np.arange(n_obs + 1)
    rho = np.exp(-lam0s[:, None] * np.maximum(1 - kap * t / n_obs, 0.0)[None, :] ** beta)
    x = np.empty((R, N, n_obs + 1))
    x[:, :, 0] = rng.standard_normal((R, N)) / np.sqrt(1 - rho[:, 0] ** 2)
    for k in range(n_obs):
        x[:, :, k + 1] = rho[:, k] * x[:, :, k] + rng.standard_normal((R, N))
    return x


def ml_grid_beta(n_obs, lam_grid, kap_grid, beta):
    t = np.arange(n_obs)
    return np.exp(-lam_grid[:, None, None] * np.maximum(1 - kap_grid[None, :, None] * t[None, None, :] / n_obs, 0.0) ** beta).reshape(-1, n_obs)


def part_mis():
    n_obs, kap = 400, 0.8
    RHO = s4.ml_grid(n_obs, s5.LAM, s5.KAP)
    tab1 = s5.Table(1, n_obs, 4000)
    tab30 = s5.Table(30, n_obs, 1000)
    tab100 = s5.Table(100, n_obs, 500)
    betas = [0.5, 1.0, 0.25]
    RHO_b = {b: ml_grid_beta(n_obs, s5.LAM, s5.KAP, b) for b in betas}
    rows = []
    for b in betas:
        for N, R in ((1, 1000), (30, 500), (100, 300)):
            lam0s = np.full(N, 0.2)
            x = sim_panel_beta(R, lam0s, n_obs, kap, b)
            row = {"true_beta": b, "N": N, "R": R, "kappa": kap}
            if N == 1:
                _, cal = pooled_eval(x, RHO, tab1, n_obs, kap)
                row["saddle_node_ml_cal"] = cal
                msg = f"cal: {fmt(cal)}"
            else:
                tabN = tab30 if N == 30 else tab100
                _, cal = pooled_eval(x, RHO, tabN, n_obs, kap)
                sgn = sign_eval(x, RHO, tab1, kap)
                row["pooled_ml_cal"] = cal
                row["unit_ml_sign"] = sgn
                msg = f"sign: {fmt(sgn)} | pooled: {fmt(cal)}"
            # Can likelihood distinguish beta among {0.25, 0.5, 1.0}?
            mins = np.empty((R, len(betas)))
            batch = max(1, 2000 // N)
            for bi, bc in enumerate(betas):
                for s in range(0, R, batch):
                    e = min(R, s + batch)
                    ssr = s5.unit_ssr(x[s:e], RHO_b[bc], len(s5.LAM)).sum(1)
                    mins[s:e, bi] = ssr.reshape(e - s, -1).min(1)
            pick = mins.argmin(1)
            row["beta_id_share"] = {str(bc): float((pick == bi).mean()) for bi, bc in enumerate(betas)}
            rows.append(row)
            log(f"MIS beta={b:.2f} N={N} | {msg} | id_beta={row['beta_id_share']}")
            OUT["MIS"] = rows
            save()


# ---------------------------------------------------------------- SDE: Continuous-time nonlinear benchmarks
def sim_fold_sde(R, N, n_obs, kap, lam0=0.2, sigma=0.003, dt_sub=50, burn=100):
    """1D saddle-node SDE: dx = -(x^2 + mu(t)) dt + sigma dW, mu(t) = - (lam0/2)^2 * (1 - kap*t/n_obs).
    Stable equilibrium x*(t) = (lam0/2) * sqrt(1 - kap*t/n_obs), Jacobian = -2*x*(t) = -lam0*sqrt(1 - kap*t/n_obs).
    Returns x (R, N, n_obs+1), eq (n_obs+1,), escaped_unit_share.
    """
    mu0 = -(lam0 / 2.0) ** 2
    dt = 1.0 / dt_sub
    sqdt = np.sqrt(dt)
    x = np.full((R, N), np.sqrt(-mu0))
    for _ in range(burn * dt_sub):
        x += -(x * x + mu0) * dt + sigma * sqdt * rng.standard_normal((R, N))
    out = np.empty((R, N, n_obs + 1))
    out[:, :, 0] = x
    t_arr = np.arange(n_obs + 1, dtype=float)
    eq = np.sqrt(-mu0 * np.maximum(1.0 - kap * t_arr / n_obs, 0.0))
    escaped = np.zeros((R, N), dtype=bool)
    for k in range(n_obs):
        for s in range(dt_sub):
            tt = k + s * dt
            mu_t = mu0 * (1.0 - kap * tt / n_obs)
            x += -(x * x + mu_t) * dt + sigma * sqdt * rng.standard_normal((R, N))
            escaped |= (x < -np.sqrt(max(-mu_t, 0.0)))
        out[:, :, k + 1] = x
    return out, eq, float(escaped.mean())


def scheffer_eq_curve(c_arr):
    """Upper stable equilibrium x*(c) of dx/dt = x(1 - x/10) - c x^2 / (x^2 + 1)."""
    xc = 4.781284
    return np.array([brentq(lambda x: x * (1 - x / 10.0) - c * x * x / (x * x + 1.0), xc, 10.0) for c in c_arr])


def sim_scheffer_sde(R, N, n_obs, kap, c0=2.0, dt_obs=0.4, sigma=0.05, dt_sub=20, burn=80):
    """Scheffer/May grazing ecosystem SDE: dx = (x(1 - x/10) - c(t) x^2 / (x^2 + 1)) dt + sigma dW.
    Upper saddle-node bifurcation at c_c = 2.604365; c(t) ramps from c0 to c0 + kap*(c_c - c0).
    """
    cc = 2.604365187
    dt = dt_obs / dt_sub
    sqdt = np.sqrt(dt)
    x0 = float(scheffer_eq_curve([c0])[0])
    x = np.full((R, N), x0)
    for _ in range(burn * dt_sub):
        drift = x * (1.0 - x / 10.0) - c0 * x * x / (x * x + 1.0)
        x += drift * dt + sigma * sqdt * rng.standard_normal((R, N))
    out = np.empty((R, N, n_obs + 1))
    out[:, :, 0] = x
    c_grid = c0 + kap * (cc - c0) * (np.arange(n_obs + 1) / n_obs)
    eq = scheffer_eq_curve(c_grid)
    escaped = np.zeros((R, N), dtype=bool)
    for k in range(n_obs):
        for s in range(dt_sub):
            frac = (k + s / dt_sub) / n_obs
            ct = c0 + kap * (cc - c0) * frac
            drift = x * (1.0 - x / 10.0) - ct * x * x / (x * x + 1.0)
            x += drift * dt + sigma * sqdt * rng.standard_normal((R, N))
            escaped |= (x < 3.5)
        out[:, :, k + 1] = x
    return out, eq, float(escaped.mean())


def sim_scheffer_sde_het(R, N, n_obs, kap, c0_lo=1.85, c0_hi=2.25, dt_obs=0.4, sigma=0.05, dt_sub=20, burn=80):
    """Heterogeneous Scheffer ecosystem panel: unit-specific initial grazing c0_i in [c0_lo, c0_hi], shared tipping time t_c."""
    cc = 2.604365187
    dt = dt_obs / dt_sub
    sqdt = np.sqrt(dt)
    c0s = np.linspace(c0_lo, c0_hi, N)
    x0 = scheffer_eq_curve(c0s)  # (N,)
    x = np.broadcast_to(x0[None, :], (R, N)).copy()
    for _ in range(burn * dt_sub):
        drift = x * (1.0 - x / 10.0) - c0s[None, :] * x * x / (x * x + 1.0)
        x += drift * dt + sigma * sqdt * rng.standard_normal((R, N))
    out = np.empty((R, N, n_obs + 1))
    out[:, :, 0] = x
    frac_arr = np.arange(n_obs + 1) / n_obs
    eq = np.array([scheffer_eq_curve(c0 + kap * (cc - c0) * frac_arr) for c0 in c0s])  # (N, n_obs+1)
    escaped = np.zeros((R, N), dtype=bool)
    for k in range(n_obs):
        for s in range(dt_sub):
            frac = (k + s / dt_sub) / n_obs
            ct = c0s[None, :] + kap * (cc - c0s[None, :]) * frac
            drift = x * (1.0 - x / 10.0) - ct * x * x / (x * x + 1.0)
            x += drift * dt + sigma * sqdt * rng.standard_normal((R, N))
            escaped |= (x < 3.5)
        out[:, :, k + 1] = x
    return out, eq, float(escaped.mean())


def detrend_poly(x, deg=2):
    """Subtract a per-unit polynomial of degree `deg` along time."""
    T1 = x.shape[-1]
    t = np.linspace(-1.0, 1.0, T1)
    V = np.vander(t, deg + 1)
    Q, _ = np.linalg.qr(V)
    return x - (x @ Q) @ Q.T


def part_sde():
    n_obs = 400
    RHO = s4.ml_grid(n_obs, s5.LAM, s5.KAP)
    tab1 = s5.Table(1, n_obs, 4000)
    tab30 = s5.Table(30, n_obs, 1000)
    tab100 = s5.Table(100, n_obs, 500)
    tab_ua = ArmaTable1(n_obs, P=1500)
    rows = []

    systems = [
        ("fold_sde_kap0.8", 0.8, False, lambda R, N: sim_fold_sde(R, N, n_obs, 0.8, lam0=0.2, sigma=0.003), 0.0025),
        ("fold_sde_kap0.0", 0.0, False, lambda R, N: sim_fold_sde(R, N, n_obs, 0.0, lam0=0.2, sigma=0.003), 0.0025),
        ("scheffer_sde_kap0.8", 0.8, False, lambda R, N: sim_scheffer_sde(R, N, n_obs, 0.8, c0=2.0, dt_obs=0.4, sigma=0.05), 0.025),
        ("scheffer_sde_kap0.0", 0.0, False, lambda R, N: sim_scheffer_sde(R, N, n_obs, 0.0, c0=2.0, dt_obs=0.4, sigma=0.05), 0.025),
        ("scheffer_sde_het_kap0.8", 0.8, True, lambda R, N: sim_scheffer_sde_het(R, N, n_obs, 0.8), 0.025),
    ]
    for sname, kap, is_het, gen, obs_sd in systems:
        Ns = ((30, 300), (100, 150)) if is_het else ((1, 600), (30, 300), (100, 150))
        for N, R in Ns:
            x_raw, eq, esc = gen(R, N)
            x_eq = x_raw - (eq[None, :, :] if is_het else eq[None, None, :])
            x_poly = detrend_poly(x_raw, deg=2)
            row = {"system": sname, "N": N, "R": R, "kappa": kap, "escaped_unit_share": esc}
            if N == 1:
                _, cal_eq = pooled_eval(x_eq, RHO, tab1, n_obs, kap)
                _, cal_poly = pooled_eval(x_poly, RHO, tab1, n_obs, kap)
                row["eq_detrend_ml_cal"] = cal_eq
                row["poly2_detrend_ml_cal"] = cal_poly
                log(f"SDE {sname} N=1 esc={esc:.4f} | eq: {fmt(cal_eq)} | poly2: {fmt(cal_poly)}")
            else:
                row["eq_sign"] = sign_eval(x_eq, RHO, tab1, kap)
                row["poly2_sign"] = sign_eval(x_poly, RHO, tab1, kap)
                base_for_obs = x_poly if is_het else (x_raw - x_raw.mean(axis=1, keepdims=True))
                if not is_het:
                    tabN = tab30 if N == 30 else tab100
                    row["cmean_sign"] = sign_eval(base_for_obs, RHO, tab1, kap)
                    _, row["cmean_pooled_cal"] = pooled_eval(base_for_obs, RHO, tabN, n_obs, kap)
                x_noisy = base_for_obs + obs_sd * rng.standard_normal(base_for_obs.shape)
                row["obsnoise_plain_sign"] = sign_eval(x_noisy, RHO, tab1, kap)
                row["obsnoise_arma_sign"] = arma_sign_eval(x_noisy, RHO, tab_ua, kap)
                msg = (f"eq_sign: {fmt(row['eq_sign'])} | poly2_sign: {fmt(row['poly2_sign'])} | "
                       f"obs_plain: {fmt(row['obsnoise_plain_sign'])} | obs_arma: {fmt(row['obsnoise_arma_sign'])}")
                if not is_het:
                    msg = f"cmean_sign: {fmt(row['cmean_sign'])} | " + msg
                log(f"SDE {sname} N={N} esc={esc:.4f} | " + msg)
            rows.append(row)
            OUT["SDE"] = rows
            save()


def part_ua_tab():
    ArmaTable1(400, P=1500)


if __name__ == "__main__":
    PARTS = sys.argv[1:] or ["PW", "FAC", "UA", "MIS", "SDE"]
    off = zlib.crc32("".join(PARTS).encode())
    rng = np.random.default_rng([SEED, off])
    s3.rng = np.random.default_rng([SEED, off, 3])
    s4.rng = np.random.default_rng([SEED, off, 4])
    s5.rng = np.random.default_rng([SEED, off, 5])
    dispatch = {"PW": part_pw, "FAC": part_fac, "UA": part_ua, "MIS": part_mis, "SDE": part_sde, "UATAB": part_ua_tab}
    for p in PARTS:
        dispatch[p]()
    log("done")
