"""Stage 3 for R1: panel tipping time, serially correlated noise, mode aggregation under heavy contamination.

P  panel tipping time: (A) median of unit estimates with a sign-test interval, (B) window-wise cross-sectional median, then a median line
C  single series with MA(1) or heavy-tailed innovations: plain AR(1) inversion versus augmented (ADF-type) inversion
M  contaminated panels: median aggregation versus calibrated mode aggregation
"""
import json
import sys
import time

import numpy as np
from scipy import stats
from scipy.signal import lfilter

import r1_sim as r1
import stage2_sim as s2

SEED = 20261222
rng = np.random.default_rng(SEED)
OUT = {"seed": SEED}
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------- Part P
def panel_ramp(R, lam0s, n_obs, t_c):
    """R panels of len(lam0s) independent units sharing the tipping time t_c."""
    t = np.arange(n_obs + 1)
    rho = np.exp(-lam0s[:, None] * np.sqrt(1 - t / t_c)[None, :])
    x = np.empty((R, len(lam0s), n_obs + 1))
    x[:, :, 0] = rng.standard_normal((R, len(lam0s))) / np.sqrt(1 - rho[:, 0] ** 2)
    for k in range(n_obs):
        x[:, :, k + 1] = rho[:, k] * x[:, :, k] + rng.standard_normal((R, len(lam0s)))
    return x


def part_p(R=600, n_boot=200):
    rows = []
    scen = [("far from critical", 2000, 1600, 0.20, 200), ("close to critical", 2000, 1600, 0.05, 200),
            ("short record", 500, 400, 0.20, 100), ("short record, close", 500, 400, 0.05, 100),
            ("short record, unit-specific lambda0 in [0.05, 0.2]", 500, 400, None, 100)]
    for name, t_c, n_obs, lam0, w in scen:
        for N in (10, 30, 100):
            lam0s = np.full(N, lam0) if lam0 is not None else np.linspace(0.05, 0.2, N)
            x = panel_ramp(R, lam0s, n_obs, t_c)
            centers, _, lm = s2.window_lams(x.reshape(R * N, -1), n_obs, w)
            del x
            kap = n_obs / t_c
            # (A) unit-level median-line estimates, cross-sectional median, sign-test interval
            a0, b = s2.line_lad(lm ** 2, centers)
            k_unit = s2.kappa_hat(a0, b, n_obs).reshape(R, N)
            k_a = np.median(k_unit, 1)
            j = int(stats.binom.ppf(0.05, N, 0.5))
            srt = np.sort(k_unit, 1)
            lo_a, hi_a = srt[:, j - 1], srt[:, N - j]
            # (B) cross-sectional median per window, then one median line; unit bootstrap for the interval
            lm3 = lm.reshape(R, N, -1)
            a0, b = s2.line_lad(np.median(lm3, 1) ** 2, centers)
            k_b = s2.kappa_hat(a0, b, n_obs)
            boot = np.empty((n_boot, R))
            for i in range(n_boot):
                idx = rng.integers(0, N, (R, N))
                a0, b = s2.line_lad(np.median(np.take_along_axis(lm3, idx[:, :, None], 1), 1) ** 2, centers)
                boot[i] = s2.kappa_hat(a0, b, n_obs)
            lo_b, hi_b = np.quantile(boot, 0.05, 0), np.quantile(boot, 0.95, 0)
            row = {"scenario": name, "t_c": t_c, "n_obs": n_obs, "N": N, "kappa": kap}
            for key, k, lo, hi in (("A_median_of_units", k_a, lo_a, hi_a), ("B_window_median_then_line", k_b, lo_b, hi_b)):
                e = s2.tc_summary(k, n_obs, t_c)
                e.update({"kappa_rmse": float(np.sqrt(((np.clip(k, -1, 2) - kap) ** 2).mean())),
                          "coverage90": float(((lo <= kap) & (kap <= hi)).mean()),
                          "median_kappa_lo": float(np.median(lo)), "median_kappa_hi": float(np.median(hi)),
                          "cannot_exclude_no_approach": float((lo <= 0).mean()), "cannot_exclude_already_past": float((hi >= 1).mean())})
                row[key] = e
            rows.append(row)
            log(f"P {name} N={N}: " + "; ".join(
                f"{k[0]}: t_c median {row[k]['median']:.0f}, cov {row[k]['coverage90']:.3f}, kappa CI [{row[k]['median_kappa_lo']:.2f}, {row[k]['median_kappa_hi']:.2f}], "
                f"no-approach {row[k]['cannot_exclude_no_approach']:.2f}" for k in ("A_median_of_units", "B_window_median_then_line")))
            OUT["P"] = rows
            save()


# ---------------------------------------------------------------- Part C
def adf_fit(y, p):
    """Regression of dy_t on (1, y_{t-1}, dy_{t-1..p}); returns the coefficient on y_{t-1}, its standard error and 1 - sum of lag coefficients."""
    dy = np.diff(y, axis=1)
    m = dy.shape[1] - p
    cols = [np.ones((y.shape[0], m)), y[:, p:-1]] + [dy[:, p - j:dy.shape[1] - j] for j in range(1, p + 1)]
    D = np.stack(cols, 2)
    z = dy[:, p:]
    G = D.transpose(0, 2, 1) @ D
    Gi = np.linalg.inv(G)
    beta = (Gi @ (D.transpose(0, 2, 1) @ z[..., None]))[..., 0]
    res = z - (D @ beta[..., None])[..., 0]
    s2_ = (res ** 2).sum(1) / (m - p - 2)
    return beta[:, 1], np.sqrt(s2_ * Gi[:, 1, 1]), 1 - beta[:, 2:].sum(1)


def adf_table(n, p, B=20000):
    """Quantiles of the augmented statistic itself under white-noise AR(1), on the same grid as the plain tables."""
    cs = r1.c_grid(n)
    rhos = 1 - cs / n
    q = np.empty((len(cs), 3))
    for i, rho in enumerate(rhos):
        pi, se_pi, b1 = adf_fit(r1.ar1_paths(B, n, rho, rng), p)
        t = (pi - (rho - 1) * b1) / se_pi
        q[i] = [np.quantile(t, 0.025), np.quantile(t, 0.975), np.median(1 + pi / b1)]
    o = np.argsort(rhos)
    return {"rho": rhos[o], "t_lo": q[o, 0], "t_hi": q[o, 1], "med": np.maximum.accumulate(q[o, 2])}


def part_c(R=5000, p=4):
    rows = []
    for n in (100, 300):
        tb = r1.table(n)
        ta = adf_table(n, p)
        for c in (5.0, 20.0):
            rho = float(np.exp(-c / n))
            for label, theta, heavy in (("white Gaussian", 0.0, False), ("MA(1) theta=+0.4", 0.4, False), ("MA(1) theta=-0.4", -0.4, False), ("t(3) innovations", 0.0, True)):
                e = rng.standard_t(3, (R, n + 502)) / np.sqrt(3.0) if heavy else rng.standard_normal((R, n + 502))
                u = e[:, 1:] + theta * e[:, :-1]
                y = lfilter([1.0], [1.0, -rho], u, axis=1)[:, 500:]
                r, se = r1.ols(y)
                pi, se_pi, b1 = adf_fit(y, p)
                t_adf = (pi - (rho - 1) * b1) / se_pi
                cov_adf = (t_adf >= np.interp(rho, tb["rho"], tb["t_lo"])) & (t_adf <= np.interp(rho, tb["rho"], tb["t_hi"]))
                c_plain = -n * np.log(np.clip(r1.median_unbiased(r, n), 1e-9, 1.0))
                c_adf = -n * np.log(np.clip(r1.median_unbiased(1 + pi / b1, n), 1e-9, 1.0))
                cov_own = (t_adf >= np.interp(rho, ta["rho"], ta["t_lo"])) & (t_adf <= np.interp(rho, ta["rho"], ta["t_hi"]))
                c_own = -n * np.log(np.clip(np.interp(1 + pi / b1, ta["med"], ta["rho"]), 1e-9, 1.0))
                rows.append({"n": n, "c": c, "noise": label,
                             "augmented_own_table_coverage": float(cov_own.mean()), "augmented_own_table_median_c": float(np.median(c_own)),
                             "plain_coverage": float(r1.covers(r, se, n, rho).mean()), "plain_normal_coverage": float((np.abs(r - rho) <= 1.96 * se).mean()),
                             "plain_median_c": float(np.median(c_plain)),
                             "augmented_coverage": float(cov_adf.mean()), "augmented_median_c": float(np.median(c_adf))})
                log(f"C n={n} c={c} {label}: plain cov {rows[-1]['plain_coverage']:.3f} (c {rows[-1]['plain_median_c']:.2f}), "
                    f"augmented cov {rows[-1]['augmented_coverage']:.3f} (c {rows[-1]['augmented_median_c']:.2f}), "
                    f"augmented with own table cov {rows[-1]['augmented_own_table_coverage']:.3f} (c {rows[-1]['augmented_own_table_median_c']:.2f})")
    OUT["C"] = rows
    save()


# ---------------------------------------------------------------- Part M
def kde_mode(v):
    R, N = v.shape
    med = np.median(v, 1, keepdims=True)
    h = 0.9 * (np.median(np.abs(v - med), 1, keepdims=True) / 0.6745 + 1e-9) * N ** -0.2
    g = v.min(1, keepdims=True) + (v.max(1, keepdims=True) - v.min(1, keepdims=True)) * np.linspace(0, 1, 201)[None, :]
    out = np.empty(R)
    for s in range(0, R, 200):
        d = np.exp(-0.5 * ((g[s:s + 200, :, None] - v[s:s + 200, None, :]) / h[s:s + 200, :, None]) ** 2).sum(2)
        out[s:s + 200] = g[s:s + 200][np.arange(d.shape[0]), d.argmax(1)]
    return out


def unit_rhos(R, N, n, c):
    return r1.ols(r1.ar1_paths(R * N, n, float(np.exp(-c / n)), rng))[0].reshape(R, N)


def part_m(n=100, c=5.0, R=1000):
    rows = []
    cs = r1.c_grid(n)
    ptab = s2.pooled_table(n)
    for N in (30, 100, 300):
        mode_med = np.minimum.accumulate(np.array([np.median(kde_mode(unit_rhos(400, N, n, cc))) for cc in cs]))
        log(f"M mode function for N={N} calibrated")
        for eps in (0.0, 0.1, 0.3):
            m = round(eps * N)
            parts = [r1.ar1_paths(R * (N - m), n, float(np.exp(-c / n)), rng).reshape(R, N - m, -1)]
            if m:
                parts.append(r1.ar1_paths(R * m, n, float(np.exp(-40 / n)), rng).reshape(R, m, -1))
            x = np.concatenate(parts, 1)
            r = r1.ols(x.reshape(R * N, -1))[0].reshape(R, N)
            c_med = np.median(-n * np.log(np.clip(r1.median_unbiased(r.ravel(), n), 1e-9, 1.0)).reshape(R, N), 1)
            c_mode = np.interp(kde_mode(r), mode_med[::-1], cs[::-1])
            xc = x[:, :, :-1] - x[:, :, :-1].mean(2, keepdims=True)
            zc = x[:, :, 1:] - x[:, :, 1:].mean(2, keepdims=True)
            c_pool = np.interp((xc * zc).sum((1, 2)) / (xc ** 2).sum((1, 2)), ptab[0], ptab[1])
            row = {"N": N, "contaminated_share": eps}
            for k, v in (("median_of_mu", c_med), ("mode_inverted", c_mode), ("pooled_inverted", c_pool)):
                row[k] = {"median": float(np.median(v)), "rmse": float(np.sqrt(((v - c) ** 2).mean()))}
            rows.append(row)
            log(f"M N={N} eps={eps}: " + ", ".join(f"{k} {row[k]['median']:.2f} (rmse {row[k]['rmse']:.2f})" for k in ("median_of_mu", "mode_inverted", "pooled_inverted")))
    OUT["M"] = rows
    save()


def save():
    with open(f"stage3_results_{''.join(PARTS)}.json", "w", encoding="utf-8") as f:
        json.dump(OUT, f, indent=1)


if __name__ == "__main__":
    PARTS = sys.argv[1:] or ["P", "C", "M"]
    for part in PARTS:
        {"P": part_p, "C": part_c, "M": part_m}[part]()
    log("done")
