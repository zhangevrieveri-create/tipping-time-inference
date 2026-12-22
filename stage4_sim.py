"""Stage 4 for R1: head-to-head with the strong competitors.

H1  interval for rho: normal, parametric percentile bootstrap, parametric bootstrap-t, test inversion (ours)
H2  single-series tipping time: full-sample maximum likelihood of the ramp model with a profile-likelihood interval
    and a parametric-bootstrap percentile interval, against the median line / quantile inversion (ours, stage 2)
H3  panel tipping time: pooled maximum likelihood with a profile-likelihood interval against window-wise medians (ours)
"""
import json
import sys
import time

import numpy as np

import r1_sim as r1
import stage2_sim as s2
import stage3_sim as s3

SEED = 20261223
rng = np.random.default_rng(SEED)
OUT = {"seed": SEED}
T0 = time.time()
CHI2_90 = 2.705543


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def ar1_vec(rho, n):
    """One AR(1) path per entry of rho (stationary start, random walk from zero when rho >= 1)."""
    x = np.empty((len(rho), n + 1))
    r = np.minimum(rho, 1.0)
    x[:, 0] = np.where(r < 1, rng.standard_normal(len(r)) / np.sqrt(np.maximum(1 - r ** 2, 1e-12)), 0.0)
    for k in range(n):
        x[:, k + 1] = r * x[:, k] + rng.standard_normal(len(r))
    return x


# ---------------------------------------------------------------- H1
def part_h1(n=100, R=2000, B=399):
    rows = []
    for c in (1.0, 5.0, 20.0):
        rho = float(np.exp(-c / n))
        y = r1.ar1_paths(R, n, rho, rng)
        r, se = r1.ols(y)
        rb, seb = r1.ols(ar1_vec(np.repeat(r, B), n))
        rb, tb = rb.reshape(R, B), ((rb - np.repeat(r, B)) / seb).reshape(R, B)
        lo_p, hi_p = np.quantile(rb, 0.025, 1), np.quantile(rb, 0.975, 1)
        lo_t, hi_t = r - np.quantile(tb, 0.975, 1) * se, r - np.quantile(tb, 0.025, 1) * se
        lo_g, hi_g, _ = r1.grid_t_interval(r, se, n)
        row = {"n": n, "c": c, "rho": rho}
        for k, lo, hi in (("normal", r - 1.96 * se, r + 1.96 * se), ("bootstrap_percentile", lo_p, hi_p), ("bootstrap_t", lo_t, hi_t)):
            row[k] = {"coverage": float(((lo <= rho) & (rho <= hi)).mean()), "miss_truth_above": float((hi < rho).mean()),
                      "median_length": float(np.median(np.minimum(hi, 1.0) - np.minimum(lo, 1.0)))}
        row["test_inversion"] = {"coverage": float(r1.covers(r, se, n, rho).mean()), "miss_truth_above": float((hi_g < rho).mean()),
                                 "median_length": float(np.nanmedian(hi_g - lo_g))}
        rows.append(row)
        log(f"H1 c={c}: " + ", ".join(f"{k} {v['coverage']:.3f} (len {v['median_length']:.3f})" for k, v in row.items() if isinstance(v, dict)))
    OUT["H1"] = rows
    save()


# ---------------------------------------------------------------- maximum likelihood for the ramp model
def ml_grid(n_obs, lam_grid, kap_grid):
    t = np.arange(n_obs)
    return np.exp(-lam_grid[:, None, None] * np.sqrt(1 - kap_grid[None, :, None] * t[None, None, :] / n_obs)).reshape(-1, n_obs)


def ml_ssr(x, RHO, chunk=2000):
    """Residual sum of squares of x_{k+1} - mu = rho_k (x_k - mu) + e_k with mu profiled out, for every parameter on the grid."""
    W = 1 - RHO
    sww = (W ** 2).sum(1)[None, :]
    out = np.empty((x.shape[0], RHO.shape[0]))
    for s in range(0, x.shape[0], chunk):
        x0, x1 = x[s:s + chunk, :-1], x[s:s + chunk, 1:]
        saa = (x1 ** 2).sum(1)[:, None] - 2 * (x1 * x0) @ RHO.T + (x0 ** 2) @ (RHO ** 2).T
        saw = x1 @ W.T - x0 @ (RHO * W).T
        out[s:s + chunk] = saa - saw ** 2 / sww
    return out


def ml_summary(ssr, lam_grid, kap_grid, n_eff, kap_true):
    R = ssr.shape[0]
    ssr = ssr.reshape(R, len(lam_grid), len(kap_grid))
    flat = ssr.reshape(R, -1).argmin(1)
    lam_hat, kap_hat = lam_grid[flat // len(kap_grid)], kap_grid[flat % len(kap_grid)]
    prof = ssr.min(1)
    acc = n_eff * np.log(prof / prof.min(1, keepdims=True)) <= CHI2_90
    lo = kap_grid[acc.argmax(1)]
    hi = kap_grid[len(kap_grid) - 1 - acc[:, ::-1].argmax(1)]
    return lam_hat, kap_hat, lo, hi


def ramp_vec(lam0, kap, n_obs):
    x = np.empty((len(lam0), n_obs + 1))
    x[:, 0] = rng.standard_normal(len(lam0)) / np.sqrt(1 - np.exp(-2 * lam0))
    for k in range(n_obs):
        x[:, k + 1] = np.exp(-lam0 * np.sqrt(1 - kap * k / n_obs)) * x[:, k] + rng.standard_normal(len(lam0))
    return x


LAM_FINE = np.geomspace(0.008, 0.8, 60)
KAP_FINE = np.arange(0.0, 0.9876, 0.0125)
LAM_COARSE = np.geomspace(0.008, 0.8, 30)
KAP_COARSE = np.arange(0.0, 0.9876, 0.025)


def interval_stats(k_hat, lo, hi, kap, n_obs, t_c):
    e = s2.tc_summary(k_hat, n_obs, t_c)
    e.update({"kappa_rmse": float(np.sqrt(((k_hat - kap) ** 2).mean())), "kappa_mad": float(np.median(np.abs(k_hat - kap))),
              "coverage90": float(((lo <= kap + 1e-9) & (kap <= hi + 1e-9)).mean()),
              "median_kappa_lo": float(np.median(lo)), "median_kappa_hi": float(np.median(hi)), "median_length": float(np.median(hi - lo)),
              "cannot_exclude_no_approach": float((lo <= 1e-9).mean())})
    return e


def part_h2(R=4000, R_boot=200, B=199):
    rows = []
    scen = [("far from critical", 2000, 1600, 0.20, 200), ("close to critical", 2000, 1600, 0.05, 200),
            ("short record", 500, 400, 0.20, 100), ("short record, close", 500, 400, 0.05, 100),
            ("halfway", 3200, 1600, 0.20, 200), ("halfway, close", 3200, 1600, 0.05, 200)]
    for name, t_c, n_obs, lam0, w in scen:
        kap = n_obs / t_c
        x, _ = r1.ramp_paths(R, n_obs, t_c, lam0, rng)
        lam_hat, k_ml, lo, hi = ml_summary(ml_ssr(x, ml_grid(n_obs, LAM_FINE, KAP_FINE)), LAM_FINE, KAP_FINE, n_obs, kap)
        row = {"scenario": name, "t_c": t_c, "n_obs": n_obs, "lam0": lam0, "kappa": kap,
               "ml_profile_likelihood": interval_stats(k_ml, lo, hi, kap, n_obs, t_c)}
        row["ml_profile_likelihood"]["share_at_upper_bound"] = float((k_ml >= KAP_FINE[-1] - 1e-9).mean())
        row["ml_profile_likelihood"]["median_lam0"] = float(np.median(lam_hat))
        # the same paths through our median-line estimator, for a paired comparison of the point estimates
        centers, _, lm = s2.window_lams(x, n_obs, w)
        a0, b = s2.line_lad(lm ** 2, centers)
        k_ours = s2.kappa_hat(a0, b, n_obs)
        e = s2.tc_summary(k_ours, n_obs, t_c)
        e.update({"kappa_rmse": float(np.sqrt(((np.clip(k_ours, 0, 1) - kap) ** 2).mean())), "kappa_mad": float(np.median(np.abs(k_ours - kap)))})
        row["ours_median_line"] = e
        # parametric bootstrap percentile interval around the ML fit
        RHOc = ml_grid(n_obs, LAM_COARSE, KAP_COARSE)
        xb = ramp_vec(np.repeat(lam_hat[:R_boot], B), np.repeat(k_ml[:R_boot], B), n_obs)
        _, kb, _, _ = ml_summary(ml_ssr(xb, RHOc), LAM_COARSE, KAP_COARSE, n_obs, kap)
        kb = kb.reshape(R_boot, B)
        row["ml_bootstrap_percentile"] = interval_stats(k_ml[:R_boot], np.quantile(kb, 0.05, 1), np.quantile(kb, 0.95, 1), kap, n_obs, t_c)
        rows.append(row)
        log(f"H2 {name}: ML t_c median {row['ml_profile_likelihood']['median']:.0f} (kappa rmse {row['ml_profile_likelihood']['kappa_rmse']:.3f}, mad {row['ml_profile_likelihood']['kappa_mad']:.3f}), "
            f"LR cov {row['ml_profile_likelihood']['coverage90']:.3f} [{row['ml_profile_likelihood']['median_kappa_lo']:.2f}, {row['ml_profile_likelihood']['median_kappa_hi']:.2f}] "
            f"no-approach {row['ml_profile_likelihood']['cannot_exclude_no_approach']:.2f}; bootstrap cov {row['ml_bootstrap_percentile']['coverage90']:.3f} "
            f"[{row['ml_bootstrap_percentile']['median_kappa_lo']:.2f}, {row['ml_bootstrap_percentile']['median_kappa_hi']:.2f}]; "
            f"ours t_c median {e['median']:.0f} (rmse {e['kappa_rmse']:.3f}, mad {e['kappa_mad']:.3f})")
        OUT["H2"] = rows
        save()


# ---------------------------------------------------------------- H3
def part_h3(R=300, n_boot=200):
    rows = []
    n_obs, t_c, w = 400, 500, 100
    kap = n_obs / t_c
    RHO = ml_grid(n_obs, LAM_FINE, KAP_FINE)
    for name, lam_of in (("short record", lambda N: np.full(N, 0.20)), ("short record, close", lambda N: np.full(N, 0.05)),
                         ("short record, unit-specific lambda0 in [0.05, 0.2]", lambda N: np.linspace(0.05, 0.2, N)),
                         ("short record, 20% of units not approaching", None)):
        for N in (30, 100):
            if lam_of is not None:
                x = s3.panel_ramp(R, lam_of(N), n_obs, t_c)
            else:
                m = round(0.2 * N)
                x = np.concatenate([s3.panel_ramp(R, np.full(N - m, 0.2), n_obs, t_c), s3.panel_ramp(R, np.full(m, 0.2), n_obs, np.inf)], 1)
            flat = x.reshape(R * N, -1)
            ssr = ml_ssr(flat, RHO).reshape(R, N, -1).sum(1)
            _, k_ml, lo, hi = ml_summary(ssr, LAM_FINE, KAP_FINE, N * n_obs, kap)
            row = {"scenario": name, "N": N, "kappa": kap, "pooled_ml_profile_likelihood": interval_stats(k_ml, lo, hi, kap, n_obs, t_c)}
            centers, _, lm = s2.window_lams(flat, n_obs, w)
            lm3 = lm.reshape(R, N, -1)
            a0, b = s2.line_lad(np.median(lm3, 1) ** 2, centers)
            k_b = s2.kappa_hat(a0, b, n_obs)
            boot = np.empty((n_boot, R))
            for i in range(n_boot):
                idx = rng.integers(0, N, (R, N))
                a0, b = s2.line_lad(np.median(np.take_along_axis(lm3, idx[:, :, None], 1), 1) ** 2, centers)
                boot[i] = s2.kappa_hat(a0, b, n_obs)
            row["ours_window_median"] = interval_stats(np.clip(k_b, -1, 2), np.quantile(boot, 0.05, 0), np.quantile(boot, 0.95, 0), kap, n_obs, t_c)
            rows.append(row)
            log(f"H3 {name} N={N}: " + "; ".join(
                f"{k}: kappa median {row[k]['median_kappa']:.3f}, rmse {row[k]['kappa_rmse']:.3f}, cov {row[k]['coverage90']:.3f}, "
                f"interval [{row[k]['median_kappa_lo']:.2f}, {row[k]['median_kappa_hi']:.2f}]" for k in ("pooled_ml_profile_likelihood", "ours_window_median")))
            OUT["H3"] = rows
            save()


# ---------------------------------------------------------------- H4: quantile inversion applied to the pooled ML estimator
def part_h4(R=300, P=300):
    from scipy.interpolate import RegularGridInterpolator
    rows = []
    n_obs, t_c = 400, 500
    kap = n_obs / t_c
    RHO = ml_grid(n_obs, LAM_FINE, KAP_FINE)
    LT = np.geomspace(0.03, 0.3, 5)
    KT = np.array([0.3, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95])
    kf = np.linspace(KT[0], KT[-1], 131)

    def pooled(lam0s, tc, n_panels):
        x = s3.panel_ramp(n_panels, lam0s, n_obs, tc)
        ssr = ml_ssr(x.reshape(n_panels * len(lam0s), -1), RHO).reshape(n_panels, len(lam0s), -1).sum(1)
        return ml_summary(ssr, LAM_FINE, KAP_FINE, len(lam0s) * n_obs, kap)

    for N in (30, 100):
        tab = {k: np.empty((len(LT), len(KT))) for k in ("med", "q05", "q95")}
        for i, l0 in enumerate(LT):
            for j, kp in enumerate(KT):
                k = pooled(np.full(N, l0), n_obs / kp, P)[1]
                tab["q05"][i, j], tab["med"][i, j], tab["q95"][i, j] = np.quantile(k, [0.05, 0.5, 0.95])
        fn = {k: RegularGridInterpolator((np.log(LT), KT), v) for k, v in tab.items()}
        log(f"H4 table for N={N} done")
        for name, lam0s in (("short record", np.full(N, 0.20)), ("short record, close", np.full(N, 0.05)),
                            ("short record, unit-specific lambda0 in [0.05, 0.2]", np.linspace(0.05, 0.2, N))):
            lam_hat, k_ml, lo, hi = pooled(lam0s, t_c, R)
            ll = np.log(np.clip(lam_hat, LT[0], LT[-1]))
            pts = np.column_stack([np.repeat(ll, len(kf)), np.tile(kf, R)])
            med = fn["med"](pts).reshape(R, -1)
            k_mu = kf[np.abs(med - k_ml[:, None]).argmin(1)]
            acc = (fn["q05"](pts).reshape(R, -1) <= k_ml[:, None]) & (k_ml[:, None] <= fn["q95"](pts).reshape(R, -1))
            some = acc.any(1)
            lo_i = np.where(some, kf[acc.argmax(1)], k_mu)
            hi_i = np.where(some, kf[len(kf) - 1 - acc[:, ::-1].argmax(1)], k_mu)
            tp = np.column_stack([ll, np.full(R, kap)])
            cov = (fn["q05"](tp) <= k_ml) & (k_ml <= fn["q95"](tp))
            rows.append({"scenario": name, "N": N,
                         "pooled_ml": {"median_kappa": float(np.median(k_ml)), "kappa_rmse": float(np.sqrt(((k_ml - kap) ** 2).mean())),
                                       "lr_coverage90": float(((lo <= kap + 1e-9) & (kap <= hi + 1e-9)).mean()), "lr_median_length": float(np.median(hi - lo))},
                         "pooled_ml_calibrated": {"median_kappa": float(np.median(k_mu)), "kappa_rmse": float(np.sqrt(((k_mu - kap) ** 2).mean())),
                                                  "coverage90": float(cov.mean()), "median_kappa_lo": float(np.median(lo_i)), "median_kappa_hi": float(np.median(hi_i)),
                                                  "median_length": float(np.median(hi_i - lo_i)), "share_empty": float(1 - some.mean())}})
            r = rows[-1]
            log(f"H4 {name} N={N}: pooled ML kappa {r['pooled_ml']['median_kappa']:.3f} rmse {r['pooled_ml']['kappa_rmse']:.3f} LR cov {r['pooled_ml']['lr_coverage90']:.3f} len {r['pooled_ml']['lr_median_length']:.3f}; "
                f"calibrated kappa {r['pooled_ml_calibrated']['median_kappa']:.3f} rmse {r['pooled_ml_calibrated']['kappa_rmse']:.3f} cov {r['pooled_ml_calibrated']['coverage90']:.3f} "
                f"[{r['pooled_ml_calibrated']['median_kappa_lo']:.2f}, {r['pooled_ml_calibrated']['median_kappa_hi']:.2f}] len {r['pooled_ml_calibrated']['median_length']:.3f}")
            OUT["H4"] = rows
            save()


def save():
    with open(f"stage4_results_{''.join(PARTS)}.json", "w", encoding="utf-8") as f:
        json.dump(OUT, f, indent=1)


if __name__ == "__main__":
    PARTS = sys.argv[1:] or ["H1", "H2", "H3", "H4"]
    for part in PARTS:
        {"H1": part_h1, "H2": part_h2, "H3": part_h3, "H4": part_h4}[part]()
    log("done")
