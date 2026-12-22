"""Stage 5 for R1: settle the estimator before the full simulation.

T1     single series: maximum likelihood with the likelihood-ratio statistic inverted against its simulated null quantiles
TP30   panels of 30 units: pooled ML with calibrated LR; unit-level ML with a sign-test inversion; unit-specific-lambda likelihood with a bootstrap LR
TP100  the same with 100 units
CN     MA(1) innovations: plain versus augmented ML, each calibrated under white noise
"""
import json
import os
import sys
import time
import zlib

import numpy as np
from scipy import stats
from scipy.interpolate import CubicSpline, RegularGridInterpolator

import stage3_sim as s3
import stage4_sim as s4

SEED = 20261224
rng = np.random.default_rng(SEED)
OUT = {"seed": SEED}
T0 = time.time()
CHI = 2.705543
LAM = np.geomspace(0.008, 0.8, 40)
KAP = np.arange(0.0, 0.9876, 0.0125)
LAMC = np.geomspace(0.008, 0.8, 20)
KAPC = np.arange(0.0, 0.9876, 0.025)
LT = np.geomspace(0.03, 0.3, 5)
KT = np.array([0.0, 0.15, 0.3, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975])


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def kidx(k, grid=KAP):
    return int(np.argmin(np.abs(grid - k)))


def sim_panel(P, lam0s, n_obs, kap):
    return s3.panel_ramp(P, np.asarray(lam0s, float), n_obs, n_obs / kap if kap > 0 else np.inf)


def unit_ssr(x, RHO, n_lam):
    P, N, _ = x.shape
    return s4.ml_ssr(x.reshape(P * N, -1), RHO).reshape(P, N, n_lam, -1)


def refine_min(ssr, lam_grid, fine=16, chunk=200):
    """Minimum over lambda0 for each kappa: cubic spline in log lambda0 onto a grid `fine` times denser, then a parabola through the minimum."""
    lg = np.log(lam_grid)
    lf = np.linspace(lg[0], lg[-1], (len(lg) - 1) * fine + 1)
    prof, lam = np.empty((ssr.shape[0], ssr.shape[2])), np.empty((ssr.shape[0], ssr.shape[2]))
    for s in range(0, ssr.shape[0], chunk):
        prof[s:s + chunk], lam[s:s + chunk] = parabola_min(CubicSpline(lg, ssr[s:s + chunk], axis=1)(lf), np.exp(lf))
    return prof, lam


def parabola_min(ssr, lam_grid):
    L = ssr.shape[1]
    i = ssr.argmin(1)
    ic = np.clip(i, 1, L - 2)
    take = lambda j: np.take_along_axis(ssr, j[:, None, :], 1)[:, 0, :]
    y0, y1, y2 = take(ic - 1), take(ic), take(ic + 1)
    den = y0 - 2 * y1 + y2
    use = (i == ic) & (den > 0)
    shift = np.clip(np.where(use, 0.5 * (y0 - y2) / np.where(den > 0, den, 1.0), 0.0), -1.0, 1.0)
    prof = np.where(use, np.minimum(y1 - 0.25 * (y0 - y2) * shift, y1), take(i))
    step = np.log(lam_grid[1] / lam_grid[0])
    return prof, np.where(use, np.exp(np.log(lam_grid[ic]) + shift * step), lam_grid[i])


def lr_stats(ssr, n_eff, lam_grid, kap_grid):
    prof, lam_r = refine_min(ssr, lam_grid)
    ki = prof.argmin(1)
    return kap_grid[ki], n_eff * np.log(prof / prof.min(1, keepdims=True)), lam_r, lam_r[np.arange(len(ki)), ki]


def hull(acc, grid, fallback):
    some = acc.any(1)
    lo = np.where(some, grid[acc.argmax(1)], fallback)
    hi = np.where(some, grid[len(grid) - 1 - acc[:, ::-1].argmax(1)], fallback)
    return lo, hi, some


class Table:
    """Median of kappa-hat and 90% quantile of LR(kappa0) under (lambda0, kappa0), homogeneous units, white noise."""

    def __init__(self, N, n_obs, P):
        path = f"table5s_N{N}_n{n_obs}_P{P}.npz"
        if os.path.exists(path):
            d = np.load(path)
            med, q90 = d["med"], d["q90"]
        else:
            RHO = s4.ml_grid(n_obs, LAM, KAP)
            med = np.empty((len(LT), len(KT)))
            q90 = np.empty_like(med)
            step = max(1, 20000 // N)
            for i, l0 in enumerate(LT):
                for j, kp in enumerate(KT):
                    ks, lrs = [], []
                    for s in range(0, P, step):
                        ssr = unit_ssr(sim_panel(min(step, P - s), np.full(N, l0), n_obs, kp), RHO, len(LAM)).sum(1)
                        k, lr, _, _ = lr_stats(ssr, N * n_obs, LAM, KAP)
                        ks.append(k)
                        lrs.append(lr[:, kidx(kp)])
                    med[i, j], q90[i, j] = np.median(np.concatenate(ks)), np.quantile(np.concatenate(lrs), 0.9)
                log(f"table N={N} n_obs={n_obs}: lambda0={l0:.3f} done, q90 of LR along kappa: " + " ".join(f"{v:.2f}" for v in q90[i]))
            np.savez(path, med=med, q90=q90)
        self.med_arr, self.q90_arr = med, q90
        self.f = {"med": RegularGridInterpolator((np.log(LT), KT), med), "q90": RegularGridInterpolator((np.log(LT), KT), q90)}

    def ev(self, name, lam, kap):
        lam, kap = np.broadcast_arrays(np.log(np.clip(lam, LT[0], LT[-1])), np.clip(kap, KT[0], KT[-1]))
        return self.f[name](np.column_stack([lam.ravel(), kap.ravel()])).reshape(lam.shape)


def summarize(k_hat, lo, hi, cov, kap):
    return {"median_kappa": float(np.median(k_hat)), "kappa_rmse": float(np.sqrt(((k_hat - kap) ** 2).mean())),
            "share_later_than_truth": float((k_hat < kap).mean()), "coverage90": float(cov.mean()),
            "median_kappa_lo": float(np.median(lo)), "median_kappa_hi": float(np.median(hi)), "median_length": float(np.median(hi - lo)),
            "cannot_exclude_no_approach": float((lo <= 1e-9).mean())}


def pooled_methods(ssr, tab, n_eff, kap):
    """Raw ML with the chi-square LR interval, and ML with median correction and calibrated LR interval."""
    k_hat, lr, lam_r, lam_hat = lr_stats(ssr, n_eff, LAM, KAP)
    kt = kidx(kap)
    lo, hi, _ = hull(lr <= CHI, KAP, k_hat)
    raw = summarize(k_hat, lo, hi, lr[:, kt] <= CHI, kap)
    crit = tab.ev("q90", lam_r, KAP[None, :])
    lo, hi, some = hull(lr <= crit, KAP, k_hat)
    kf = np.linspace(0.0, KT[-1], 157)
    k_mu = kf[np.abs(tab.ev("med", lam_hat[:, None], kf[None, :]) - k_hat[:, None]).argmin(1)]
    cal = summarize(k_mu, lo, hi, lr[:, kt] <= crit[:, kt], kap)
    cal["median_critical_value_at_truth"] = float(np.median(crit[:, kt]))
    return raw, cal


def sign_method(su, tab1, kap):
    """Unit-level ML estimates compared with their null medians; binomial acceptance region for the count.

    The estimate has an atom at kappa = 0, so ties are counted on the conservative side of each one-sided test.
    """
    R, N = su.shape[:2]
    k_i, _, lam_r, _ = lr_stats(su.reshape(R * N, len(LAM), -1), 1, LAM, KAP)
    k_i, med_i = k_i.reshape(R, N, 1), tab1.ev("med", lam_r, KAP[None, :]).reshape(R, N, -1)
    below, at_or_below = (k_i < med_i - 1e-9).sum(1), (k_i <= med_i + 1e-9).sum(1)
    j = int(stats.binom.ppf(0.05, N, 0.5))
    acc = (at_or_below >= j) & (below <= N - j)
    k_pt = KAP[np.abs(0.5 * (below + at_or_below) - N / 2).argmin(1)]
    lo, hi, _ = hull(acc, KAP, k_pt)
    return summarize(k_pt, lo, hi, acc[:, kidx(kap)], kap)


def het_likelihood(x, kap, n_obs, B=99):
    """Likelihood with one lambda0 per unit and a common kappa; LR at the truth against a parametric bootstrap under the restricted fit."""
    R, N, _ = x.shape
    RHOc = s4.ml_grid(n_obs, LAMC, KAPC)
    su = unit_ssr(x, RHOc, len(LAMC))
    het = su.min(2).sum(1)
    k_hat = KAPC[het.argmin(1)]
    lr = N * n_obs * np.log(het / het.min(1, keepdims=True))
    kt = kidx(kap, KAPC)
    lam_i = LAMC[su.argmin(2)[:, :, kt]].ravel()
    boot = np.empty((B, R))
    for b in range(B):
        sb = unit_ssr(s4.ramp_vec(lam_i, np.full(len(lam_i), kap), n_obs).reshape(R, N, -1), RHOc, len(LAMC))
        hb = sb.min(2).sum(1)
        boot[b] = N * n_obs * np.log(hb[:, kt] / hb.min(1))
    crit = np.quantile(boot, 0.9, 0)
    lo, hi, _ = hull(lr <= crit[:, None], KAPC, k_hat)
    out = summarize(k_hat, lo, hi, lr[:, kt] <= crit, kap)
    out["median_critical_value_at_truth"] = float(np.median(crit))
    return out


# ---------------------------------------------------------------- T1
def part_t1(R=4000):
    rows = []
    tabs = {400: Table(1, 400, 4000), 1600: Table(1, 1600, 3000)}
    scen = [("far from critical", 2000, 1600, 0.20), ("close to critical", 2000, 1600, 0.05), ("short record", 500, 400, 0.20),
            ("short record, close", 500, 400, 0.05), ("halfway", 3200, 1600, 0.20), ("halfway, close", 3200, 1600, 0.05),
            ("not approaching", np.inf, 1600, 0.20), ("not approaching, close", np.inf, 1600, 0.05),
            ("not approaching, short record", np.inf, 400, 0.20), ("not approaching, short record, close", np.inf, 400, 0.05)]
    for name, t_c, n_obs, lam0 in scen:
        kap = n_obs / t_c
        ssr = unit_ssr(sim_panel(R, [lam0], n_obs, kap), s4.ml_grid(n_obs, LAM, KAP), len(LAM)).sum(1)
        raw, cal = pooled_methods(ssr, tabs[n_obs], n_obs, kap)
        rows.append({"scenario": name, "N": 1, "n_obs": n_obs, "kappa": kap, "ml_chi2": raw, "ml_calibrated": cal})
        log(f"T1 {name}: " + fmt(rows[-1]))
        OUT["T1"] = rows
        save()


def fmt(row):
    return "; ".join(f"{k}: kappa {v['median_kappa']:.3f} rmse {v['kappa_rmse']:.3f} cov {v['coverage90']:.3f} [{v['median_kappa_lo']:.2f}, {v['median_kappa_hi']:.2f}] "
                     f"no-approach {v['cannot_exclude_no_approach']:.2f}" for k, v in row.items() if isinstance(v, dict))


# ---------------------------------------------------------------- TP
def part_tp(N, R=300, R_het=200):
    rows = []
    n_obs, kap = 400, 0.8
    tab1 = Table(1, n_obs, 4000)
    tabN = Table(N, n_obs, 1000 if N <= 30 else 500)
    RHO = s4.ml_grid(n_obs, LAM, KAP)
    m = round(0.2 * N)
    scen = [("homogeneous, lambda0 = 0.2", 0.8, lambda P: sim_panel(P, np.full(N, 0.2), n_obs, 0.8)),
            ("homogeneous, lambda0 = 0.05", 0.8, lambda P: sim_panel(P, np.full(N, 0.05), n_obs, 0.8)),
            ("unit-specific lambda0 in [0.05, 0.2]", 0.8, lambda P: sim_panel(P, np.linspace(0.05, 0.2, N), n_obs, 0.8)),
            ("20% of units not approaching", 0.8, lambda P: np.concatenate([sim_panel(P, np.full(N - m, 0.2), n_obs, 0.8), sim_panel(P, np.full(m, 0.2), n_obs, 0.0)], 1)),
            ("no unit approaching, lambda0 = 0.2", 0.0, lambda P: sim_panel(P, np.full(N, 0.2), n_obs, 0.0)),
            ("no unit approaching, unit-specific lambda0 in [0.05, 0.2]", 0.0, lambda P: sim_panel(P, np.linspace(0.05, 0.2, N), n_obs, 0.0))]
    for name, kap, gen in scen:
        x = gen(R)
        su = unit_ssr(x, RHO, len(LAM))
        raw, cal = pooled_methods(su.sum(1), tabN, N * n_obs, kap)
        row = {"scenario": name, "N": N, "kappa": kap, "pooled_ml_chi2": raw, "pooled_ml_calibrated": cal, "unit_ml_sign": sign_method(su, tab1, kap)}
        del su
        row["unit_lambda_ml_bootstrap"] = het_likelihood(x[:R_het], kap, n_obs)
        rows.append(row)
        log(f"TP N={N} {name}: " + fmt(row))
        OUT[f"TP{N}"] = rows
        save()


# ---------------------------------------------------------------- CN
def ml_ssr_aug(x, RHO, p, chunk=800):
    """As ml_ssr, with p lagged differences projected out (observations k = p..n-1)."""
    Rg = RHO[:, p:]
    W = 1 - Rg
    sww = (W ** 2).sum(1)[None, :]
    out = np.empty((x.shape[0], RHO.shape[0]))
    for s in range(0, x.shape[0], chunk):
        xx = x[s:s + chunk]
        x0, x1 = xx[:, p:-1], xx[:, p + 1:]
        dx = np.diff(xx, axis=1)
        D = np.stack([dx[:, p - j:dx.shape[1] - j] for j in range(1, p + 1)], 2)
        Gi = np.linalg.inv(D.transpose(0, 2, 1) @ D)
        saa = (x1 ** 2).sum(1)[:, None] - 2 * (x1 * x0) @ Rg.T + (x0 ** 2) @ (Rg ** 2).T
        saw = x1 @ W.T - x0 @ (Rg * W).T
        aD = (x1[:, :, None] * D).sum(1)[:, None, :] - np.stack([(x0 * D[:, :, j]) @ Rg.T for j in range(p)], 2)
        wD = np.stack([D[:, :, j] @ W.T for j in range(p)], 2)
        aDi = aD @ Gi
        out[s:s + chunk] = (saa - (aDi * aD).sum(2)) - (saw - (aDi * wD).sum(2)) ** 2 / (sww - ((wD @ Gi) * wD).sum(2))
    return out


def ramp_ma(M, n_obs, t_c, lam0, theta, burn=300):
    rho = np.exp(-lam0 * np.sqrt(1 - np.arange(n_obs) / t_c))
    e = rng.standard_normal((M, burn + n_obs + 1))
    u = e[:, 1:] + theta * e[:, :-1]
    x = np.zeros(M)
    for b in range(burn):
        x = rho[0] * x + u[:, b]
    out = np.empty((M, n_obs + 1))
    out[:, 0] = x
    for k in range(n_obs):
        out[:, k + 1] = rho[k] * out[:, k] + u[:, burn + k]
    return out


def part_cn(p=4, configs=((1, 1600, 2000, 0.2, 2000, 2000), (1, 400, 500, 0.2, 2000, 2000), (30, 400, 500, 0.2, 300, 400))):
    rows = []
    lt1 = np.geomspace(0.05, 0.6, 6)
    for N, n_obs, t_c, lam0, R, P in configs:
        kap = n_obs / t_c
        kt = kidx(kap)
        RHO = s4.ml_grid(n_obs, LAM, KAP)
        fits = {"plain": (lambda x: s4.ml_ssr(x, RHO), N * n_obs), "augmented": (lambda x: ml_ssr_aug(x, RHO, p), N * (n_obs - p))}

        def run(x, key):
            fn, n_eff = fits[key]
            return lr_stats(fn(x).reshape(-1, N, len(LAM), len(KAP)).sum(1), n_eff, LAM, KAP)

        q90 = {}
        for key in fits:
            q90[key] = np.array([np.quantile(run(ramp_ma(P * N, n_obs, t_c, l0, 0.0), key)[1][:, kt], 0.9) for l0 in lt1])
            log(f"CN N={N} n_obs={n_obs} {key}: white-noise q90 of LR at truth along lambda0: " + " ".join(f"{v:.2f}" for v in q90[key]))
        for theta in (0.0, 0.4, -0.4):
            x = ramp_ma(R * N, n_obs, t_c, lam0, theta)
            row = {"N": N, "n_obs": n_obs, "theta": theta, "p": p}
            for key in fits:
                k_hat, lr, lam_r, lam_hat = run(x, key)
                crit = np.interp(np.log(np.clip(lam_r[:, kt], lt1[0], lt1[-1])), np.log(lt1), q90[key])
                row[key] = {"median_kappa": float(np.median(k_hat)), "kappa_rmse": float(np.sqrt(((k_hat - kap) ** 2).mean())),
                            "median_lam0": float(np.median(lam_hat)), "chi2_coverage90": float((lr[:, kt] <= CHI).mean()),
                            "calibrated_coverage90": float((lr[:, kt] <= crit).mean())}
            rows.append(row)
            log(f"CN N={N} n_obs={n_obs} theta={theta}: " + "; ".join(
                f"{k}: kappa {row[k]['median_kappa']:.3f} rmse {row[k]['kappa_rmse']:.3f} lam0 {row[k]['median_lam0']:.3f} chi2 cov {row[k]['chi2_coverage90']:.3f} "
                f"calibrated cov {row[k]['calibrated_coverage90']:.3f}" for k in fits))
            OUT["CN"] = rows
            save()


# ---------------------------------------------------------------- MX: two-group likelihood for contaminated panels
PI = np.arange(0.5, 1.0001, 0.05)


def mix_fit(su, n_obs):
    """Each unit either shares kappa or does not approach (kappa = 0); unit-specific lambda0 and variance profiled out."""
    a = -0.5 * n_obs * np.log(su.min(2))                                   # (R, N, K) unit log-likelihoods
    d = np.clip(a - a[:, :, :1], -700, 700)
    ll = np.log(PI[None, None, :, None] * np.exp(d.transpose(0, 2, 1))[:, :, None, :] + 1 - PI[None, None, :, None]).sum(3)   # (R, K, PI)
    prof = ll.max(2)
    return prof, PI[ll.argmax(2)], d


def mixture_likelihood(x, kap, n_obs, B=99):
    R, N, _ = x.shape
    RHOc = s4.ml_grid(n_obs, LAMC, KAPC)
    su = unit_ssr(x, RHOc, len(LAMC))
    prof, pi_r, d = mix_fit(su, n_obs)
    ki = prof.argmax(1)
    k_hat = KAPC[ki]
    lr = 2 * (prof.max(1, keepdims=True) - prof)
    kt = kidx(kap, KAPC)
    pt = pi_r[:, kt][:, None]
    w = pt * np.exp(d[:, :, kt]) / (pt * np.exp(d[:, :, kt]) + 1 - pt)
    lam_in, lam_out = LAMC[su.argmin(2)[:, :, kt]], LAMC[su.argmin(2)[:, :, 0]]
    boot = np.empty((B, R))
    for b in range(B):
        z = rng.random((R, N)) < w
        xb = s4.ramp_vec(np.where(z, lam_in, lam_out).ravel(), np.where(z, kap, 0.0).ravel(), n_obs).reshape(R, N, -1)
        pb = mix_fit(unit_ssr(xb, RHOc, len(LAMC)), n_obs)[0]
        boot[b] = 2 * (pb.max(1) - pb[:, kt])
    crit = np.quantile(boot, 0.9, 0)
    lo, hi, _ = hull(lr <= crit[:, None], KAPC, k_hat)
    out = summarize(k_hat, lo, hi, lr[:, kt] <= crit, kap)
    out["median_critical_value_at_truth"] = float(np.median(crit))
    out["median_share_approaching"] = float(np.median(pi_r[np.arange(R), ki]))
    return out


def part_mx(N, R=200):
    rows = []
    n_obs, kap = 400, 0.8
    for name, share, lam0s in (("homogeneous, lambda0 = 0.2", 0.0, np.full(N, 0.2)), ("unit-specific lambda0 in [0.05, 0.2]", 0.0, np.linspace(0.05, 0.2, N)),
                               ("20% of units not approaching", 0.2, np.full(N, 0.2)), ("40% of units not approaching", 0.4, np.full(N, 0.2))):
        m = round(share * N)
        x = sim_panel(R, lam0s[:N - m], n_obs, kap)
        if m:
            x = np.concatenate([x, sim_panel(R, lam0s[N - m:], n_obs, 0.0)], 1)
        row = {"scenario": name, "N": N, "kappa": kap, "two_group_ml_bootstrap": mixture_likelihood(x, kap, n_obs)}
        if share == 0.4:
            row["unit_lambda_ml_bootstrap"] = het_likelihood(x, kap, n_obs)
        rows.append(row)
        log(f"MX N={N} {name}: " + fmt(row) + f"; share approaching {row['two_group_ml_bootstrap']['median_share_approaching']:.2f}")
        OUT[f"MX{N}"] = rows
        save()


# ---------------------------------------------------------------- CA: ARMA(1,1) likelihood (MA coefficient estimated)
THETAS = np.round(np.arange(-0.6, 0.601, 0.1), 2)
THETA_FINE = np.linspace(THETAS[0], THETAS[-1], 121)


def ml_ssr_arma(x, RHO, thetas=THETAS, J=10, chunk=1000):
    """Conditional sum of squares of e_k = u_k - theta e_{k-1}, u_k = x_{k+1} - mu - rho_k (x_k - mu), pre-sample e set to zero,
    the inverse filter cut after J lags, mu profiled out. Returns (series, theta, grid)."""
    G, n = RHO.shape
    W = 1 - RHO
    pre = []
    for th in thetas:
        c = (-th) ** np.arange(J + 1)
        m = W.copy()
        for j in range(1, J + 1):
            m[:, j:] += c[j] * W[:, :n - j]
        mm = m.copy()
        for j in range(1, J + 1):
            mm[:, :n - j] += c[j] * m[:, j:]
        pre.append((c, m, RHO * mm, (m ** 2).sum(1)[None, :]))
    out = np.empty((x.shape[0], len(thetas), G))
    for s in range(0, x.shape[0], chunk):
        x0, x1 = x[s:s + chunk, :-1], x[s:s + chunk, 1:]
        B = np.zeros((2 * J + 1, x0.shape[0], G))
        for d in range(J + 1):
            Pd, Qd = x0[:, :n - d] * x0[:, d:], RHO[:, :n - d] * RHO[:, d:]
            C = Pd @ Qd.T
            for j in range(J - d + 1):
                if j:
                    C -= np.outer(Pd[:, n - d - j], Qd[:, n - d - j])
                B[2 * j + d] += C if d == 0 else 2 * C
        for ti, th in enumerate(thetas):
            c, m, rmm, smm = pre[ti]
            y = x1.copy()
            for j in range(1, J + 1):
                y[:, j:] += c[j] * x1[:, :n - j]
            yy = y.copy()
            for j in range(1, J + 1):
                yy[:, :n - j] += c[j] * y[:, j:]
            srr = np.tensordot((-th) ** np.arange(2 * J + 1), B, 1)
            out[s:s + chunk, ti] = (y ** 2).sum(1)[:, None] - 2 * (x0 * yy) @ RHO.T + srr - (y @ m.T - x0 @ rmm.T) ** 2 / smm
    return out


def css_brute(x, rho, theta):
    """Direct recursion for one series and one coefficient path; reference for ml_ssr_arma."""
    a, w = np.zeros(len(rho)), np.zeros(len(rho))
    for k in range(len(rho)):
        a[k] = x[k + 1] - rho[k] * x[k] - (theta * a[k - 1] if k else 0.0)
        w[k] = 1 - rho[k] - (theta * w[k - 1] if k else 0.0)
    return (a ** 2).sum() - (a * w).sum() ** 2 / (w ** 2).sum()


def profile_theta(S, chunk=40):
    """Minimum over theta (cubic spline onto THETA_FINE) for every grid point. S is (panels, theta, grid)."""
    prof, th = np.empty((S.shape[0], S.shape[2])), np.empty((S.shape[0], S.shape[2]))
    for s in range(0, S.shape[0], chunk):
        v = CubicSpline(THETAS, S[s:s + chunk], axis=1)(THETA_FINE)
        prof[s:s + chunk], th[s:s + chunk] = v.min(1), THETA_FINE[v.argmin(1)]
    return prof, th


def part_ca():
    x = ramp_ma(3, 120, 150, 0.2, -0.4)
    RHO = s4.ml_grid(120, LAM[::8], KAP[::16])
    fast = ml_ssr_arma(x, RHO)
    err = max(abs(fast[i, ti, g] / css_brute(x[i], RHO[g], th) - 1) for i in range(3) for ti, th in enumerate(THETAS) for g in range(0, RHO.shape[0], 3))
    log(f"CA check: largest relative gap between the fast and the direct conditional sum of squares: {err:.2e}")
    OUT["CA_check_max_relative_gap"] = float(err)
    rows = []
    lt1 = np.geomspace(0.05, 0.6, 6)
    for N, n_obs, t_c, lam0, R, P in ((1, 400, 500, 0.2, 2000, 2000), (30, 400, 500, 0.2, 300, 400), (1, 1600, 2000, 0.2, 1000, 1000)):
        kap = n_obs / t_c
        kt = kidx(kap)
        RHO = s4.ml_grid(n_obs, LAM, KAP)

        def run(x):
            S = np.zeros((x.shape[0] // N, len(THETAS), RHO.shape[0]))
            for s in range(0, S.shape[0], max(1, 2000 // N)):
                e = min(S.shape[0], s + max(1, 2000 // N))
                S[s:e] = ml_ssr_arma(x[s * N:e * N], RHO).reshape(e - s, N, len(THETAS), -1).sum(1)
            prof, th = profile_theta(S)
            k_hat, lr, lam_r, lam_hat = lr_stats(prof.reshape(-1, len(LAM), len(KAP)), N * n_obs, LAM, KAP)
            return k_hat, lr, lam_r, lam_hat, th[np.arange(len(th)), prof.argmin(1)]

        q90 = np.array([np.quantile(run(ramp_ma(P * N, n_obs, t_c, l0, 0.0))[1][:, kt], 0.9) for l0 in lt1])
        log(f"CA N={N} n_obs={n_obs}: white-noise q90 of LR at truth along lambda0: " + " ".join(f"{v:.2f}" for v in q90))
        for theta in (0.0, 0.4, -0.4):
            k_hat, lr, lam_r, lam_hat, th_hat = run(ramp_ma(R * N, n_obs, t_c, lam0, theta))
            crit = np.interp(np.log(np.clip(lam_r[:, kt], lt1[0], lt1[-1])), np.log(lt1), q90)
            row = {"N": N, "n_obs": n_obs, "theta": theta, "median_kappa": float(np.median(k_hat)), "kappa_rmse": float(np.sqrt(((k_hat - kap) ** 2).mean())),
                   "median_lam0": float(np.median(lam_hat)), "median_theta": float(np.median(th_hat)), "chi2_coverage90": float((lr[:, kt] <= CHI).mean()),
                   "calibrated_coverage90": float((lr[:, kt] <= crit).mean()), "cannot_exclude_no_approach_chi2": float((lr[:, 0] <= CHI).mean())}
            rows.append(row)
            log(f"CA N={N} n_obs={n_obs} theta={theta}: kappa {row['median_kappa']:.3f} rmse {row['kappa_rmse']:.3f} lam0 {row['median_lam0']:.3f} theta-hat {row['median_theta']:.3f} "
                f"chi2 cov {row['chi2_coverage90']:.3f} calibrated cov {row['calibrated_coverage90']:.3f}")
            OUT["CA"] = rows
            save()


# ---------------------------------------------------------------- NK: is the pooled bias the fixed-effects (incidental parameter) bias?
def ml_ssr_known_mean(x, RHO, chunk=2000):
    out = np.empty((x.shape[0], RHO.shape[0]))
    for s in range(0, x.shape[0], chunk):
        x0, x1 = x[s:s + chunk, :-1], x[s:s + chunk, 1:]
        out[s:s + chunk] = (x1 ** 2).sum(1)[:, None] - 2 * (x1 * x0) @ RHO.T + (x0 ** 2) @ (RHO ** 2).T
    return out


def part_nk(R=300):
    rows = []
    n_obs, kap = 400, 0.8
    RHO = s4.ml_grid(n_obs, LAM, KAP)
    kt = kidx(kap)
    for N in (30, 100):
        for lam0 in (0.2, 0.05):
            x = sim_panel(R, np.full(N, lam0), n_obs, kap)
            row = {"N": N, "lam0": lam0}
            for key, fn in (("unit_means_estimated", s4.ml_ssr), ("means_known", ml_ssr_known_mean)):
                k_hat, lr, _, lam_hat = lr_stats(fn(x.reshape(R * N, -1), RHO).reshape(R, N, len(LAM), -1).sum(1), N * n_obs, LAM, KAP)
                row[key] = {"median_kappa": float(np.median(k_hat)), "median_lam0": float(np.median(lam_hat)), "kappa_rmse": float(np.sqrt(((k_hat - kap) ** 2).mean())),
                            "chi2_coverage90": float((lr[:, kt] <= CHI).mean()), "q90_of_lr": float(np.quantile(lr[:, kt], 0.9))}
            rows.append(row)
            log(f"NK N={N} lam0={lam0}: " + "; ".join(f"{k}: kappa {v['median_kappa']:.3f} lam0 {v['median_lam0']:.3f} rmse {v['kappa_rmse']:.3f} chi2 cov {v['chi2_coverage90']:.3f} q90 {v['q90_of_lr']:.2f}"
                                                         for k, v in row.items() if isinstance(v, dict)))
            OUT["NK"] = rows
            save()


def save():
    with open(f"stage5_results_{''.join(PARTS)}.json", "w", encoding="utf-8") as f:
        json.dump(OUT, f, indent=1)


if __name__ == "__main__":
    PARTS = sys.argv[1:] or ["T1", "TP30", "TP100", "CN"]
    off = zlib.crc32("".join(PARTS).encode())
    rng = np.random.default_rng([SEED, off])
    s3.rng = np.random.default_rng([SEED, off, 3])
    s4.rng = np.random.default_rng([SEED, off, 4])
    for part in PARTS:
        {"T1": part_t1, "TP30": lambda: part_tp(30), "TP100": lambda: part_tp(100), "CN": part_cn,
         "CN8": lambda: part_cn(8, ((1, 400, 500, 0.2, 2000, 2000), (30, 400, 500, 0.2, 300, 400))),
         "TP30L": lambda: part_tp(30, 1000, 1000), "TP100L": lambda: part_tp(100, 1000, 1000),
         "CA": part_ca, "NK": part_nk, "MX30": lambda: part_mx(30), "MX100": lambda: part_mx(100)}[part]()
    log("done")
