"""R1 pure simulation: inference on the AR(1) root near one, as used for critical-slowing-down early warnings.

Part 0  calibration tables (quantiles of the OLS estimator and its t statistic as functions of rho, by simulation)
Part A  static coverage and length: normal-theory interval vs interval obtained by inverting the t test on a grid
Part B  span versus sampling frequency: interval for the restoring rate at fixed observation span
Part C  tipping-time extrapolation from rolling windows: OLS vs median-unbiased estimates
Part D  size of the rolling-window Kendall tau trend test with AR(1) surrogates
"""
import json
import sys
import time

import numpy as np
from scipy.signal import lfilter

SEED = 20261219
rng = np.random.default_rng(SEED)
OUT = {}
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def ar1_paths(R, n, rho, rng):
    """R stationary AR(1) paths with n+1 points and unit innovation variance; random walk from 0 when rho = 1."""
    e = rng.standard_normal((R, n + 1))
    y0 = e[:, 0] / np.sqrt(1 - rho ** 2) if rho < 1 else np.zeros(R)
    y = np.empty((R, n + 1))
    y[:, 0] = y0
    y[:, 1:] = lfilter([1.0], [1.0, -rho], e[:, 1:], axis=1, zi=(rho * y0)[:, None])[0]
    return y


def ols(y):
    """OLS of y_t on (1, y_{t-1}); returns slope and its conventional standard error."""
    x, z = y[:, :-1], y[:, 1:]
    xc = x - x.mean(1, keepdims=True)
    zc = z - z.mean(1, keepdims=True)
    sxx = (xc ** 2).sum(1)
    r = (xc * zc).sum(1) / sxx
    res = zc - r[:, None] * xc
    se = np.sqrt((res ** 2).sum(1) / (x.shape[1] - 2) / sxx)
    return r, se


# ---------------------------------------------------------------- Part 0: calibration
def c_grid(n, rho_min=0.2):
    g = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0]
    while n * (1 - rho_min) > g[-1]:
        g.append(g[-1] * 1.35)
    return np.array(g)


def calibrate(n, B=20000):
    cs = c_grid(n)
    rhos = 1 - cs / n
    q = np.empty((len(cs), 5))
    for i, rho in enumerate(rhos):
        y = ar1_paths(B, n, rho, rng)
        r, se = ols(y)
        t = (r - rho) / se
        q[i] = [np.quantile(t, 0.025), np.quantile(t, 0.975), np.median(r), np.quantile(t, 0.05), np.quantile(t, 0.95)]
    order = np.argsort(rhos)
    return {"rho": rhos[order], "t_lo": q[order, 0], "t_hi": q[order, 1], "med": q[order, 2], "t05": q[order, 3], "t95": q[order, 4]}


TABLES = {}


def table(n):
    if n not in TABLES:
        TABLES[n] = calibrate(n)
        log(f"calibrated n={n} ({len(TABLES[n]['rho'])} grid points)")
    return TABLES[n]


def median_unbiased(r, n):
    """Invert the median function of the OLS estimator (Andrews 1993), capped at one."""
    tb = table(n)
    med, rho = np.maximum.accumulate(tb["med"]), tb["rho"]
    out = np.interp(r, med, rho)
    below = r < med[0]
    out[below] = np.minimum(r[below] + (1 + 3 * r[below]) / n, rho[0])
    return out


def grid_t_interval(r, se, n, fine=801):
    """Confidence interval {rho <= 1 : q_lo(rho) <= (r - rho)/se <= q_hi(rho)} (grid-t, Hansen 1999 style, simulated quantiles)."""
    tb = table(n)
    g = np.linspace(tb["rho"][0], 1.0, fine)
    qlo = np.interp(g, tb["rho"], tb["t_lo"])
    qhi = np.interp(g, tb["rho"], tb["t_hi"])
    t = (r[:, None] - g[None, :]) / se[:, None]
    acc = (t >= qlo[None, :]) & (t <= qhi[None, :])
    any_acc = acc.any(1)
    lo = np.where(any_acc, g[acc.argmax(1)], np.nan)
    hi = np.where(any_acc, g[fine - 1 - acc[:, ::-1].argmax(1)], np.nan)
    # below the grid the t statistic is close to normal: extend the lower end with the normal interval
    lo = np.where(any_acc & (lo <= g[0] + 1e-12), np.minimum(lo, r - 1.96 * se), lo)
    return lo, hi, any_acc


def covers(r, se, n, rho0):
    tb = table(n)
    t = (r - rho0) / se
    return (t >= np.interp(rho0, tb["rho"], tb["t_lo"])) & (t <= np.interp(rho0, tb["rho"], tb["t_hi"]))


# ---------------------------------------------------------------- Part A
def part_a(R=20000):
    rows = []
    for n in (50, 100, 300):
        for rho in (0.5, 0.8, 0.9, 0.95, 0.98, 0.995, 1.0):
            y = ar1_paths(R, n, rho, rng)
            r, se = ols(y)
            lo_n, hi_n = r - 1.96 * se, r + 1.96 * se
            lo_g, hi_g, ok = grid_t_interval(r, se, n)
            mu = median_unbiased(r, n)
            rows.append({
                "n": n, "rho": rho,
                "cov_normal": float(((lo_n <= rho) & (rho <= hi_n)).mean()),
                "cov_normal_capped_len": float(np.median(np.minimum(hi_n, 1.0) - lo_n)),
                "miss_normal_too_stable": float((hi_n < rho).mean()),
                "miss_normal_too_unstable": float((lo_n > rho).mean()),
                "cov_grid": float(covers(r, se, n, rho).mean()),
                "len_grid": float(np.nanmedian(hi_g - lo_g)),
                "empty_grid": float(1 - ok.mean()),
                "upper_end_is_one": float((hi_g >= 1 - 1e-9).mean()),
                "med_bias_ols": float(np.median(r) - rho),
                "med_bias_mu": float(np.median(mu) - rho),
            })
            log(f"A n={n} rho={rho}: normal {rows[-1]['cov_normal']:.3f}, grid {rows[-1]['cov_grid']:.3f}")
    OUT["A"] = rows


# ---------------------------------------------------------------- Part B
def part_b(R=10000, c=5.0):
    """Fixed observation span, finer sampling: rho = exp(-c/n); interval for c = restoring rate x span."""
    rows = []
    for n in (100, 400, 1600):
        rho = float(np.exp(-c / n))
        y = ar1_paths(R, n, rho, rng)
        r, se = ols(y)
        lo, hi, ok = grid_t_interval(r, se, n)
        c_hi = -n * np.log(np.clip(lo, 1e-9, 1.0))
        c_lo = -n * np.log(np.clip(hi, 1e-9, 1.0))
        rows.append({
            "n": n, "c": c, "rho": rho,
            "cov": float(covers(r, se, n, rho).mean()),
            "median_c_lo": float(np.nanmedian(c_lo)), "median_c_hi": float(np.nanmedian(c_hi)),
            "share_interval_reaches_zero": float((c_lo <= 1e-9).mean()),
            "normal_cov": float(((r - 1.96 * se <= rho) & (rho <= r + 1.96 * se)).mean()),
        })
        log(f"B n={n}: c interval [{rows[-1]['median_c_lo']:.2f}, {rows[-1]['median_c_hi']:.2f}]")
    OUT["B"] = rows


# ---------------------------------------------------------------- Part C
def ramp_paths(R, n_obs, t_c, lam0, rng):
    """Linearised saddle-node approach: x_{t+1} = rho_t x_t + e_t with restoring rate lam_t = lam0 * sqrt(1 - t/t_c)."""
    t = np.arange(n_obs + 1)
    lam = lam0 * np.sqrt(1 - t / t_c)
    rho = np.exp(-lam)
    x = np.empty((R, n_obs + 1))
    x[:, 0] = rng.standard_normal(R) / np.sqrt(1 - rho[0] ** 2)
    e = rng.standard_normal((R, n_obs))
    for k in range(n_obs):
        x[:, k + 1] = rho[k] * x[:, k] + e[:, k]
    return x, lam


def part_c(R=4000):
    rows = []
    scen = [("far from critical", 2000, 1600, 0.20, 200), ("close to critical", 2000, 1600, 0.05, 200),
            ("short record", 500, 400, 0.20, 100), ("short record, close", 500, 400, 0.05, 100)]
    for name, t_c, n_obs, lam0, w in scen:
        x, lam = ramp_paths(R, n_obs, t_c, lam0, rng)
        starts = np.arange(0, n_obs - w + 1, w // 4)
        centers = starts + w / 2
        L_ols = np.empty((R, len(starts)))
        L_mu = np.empty_like(L_ols)
        for j, s in enumerate(starts):
            r, _ = ols(x[:, s:s + w + 1])
            L_ols[:, j] = -np.log(np.clip(r, 1e-6, 1.0))
            L_mu[:, j] = -np.log(np.clip(median_unbiased(r, w), 1e-6, 1.0))

        def extrapolate(L):
            # lam^2 is linear in time under the saddle-node scaling; its zero is the tipping time
            y = L ** 2
            tc = centers - centers.mean()
            slope = (y * tc).sum(1) / (tc ** 2).sum()
            icpt = y.mean(1)
            with np.errstate(divide="ignore", invalid="ignore"):
                est = centers.mean() - icpt / slope
            bad = ~(slope < 0)                       # no downward trend: no finite tipping time
            return np.where(bad, np.inf, est), bad

        row = {"scenario": name, "t_c": t_c, "n_obs": n_obs, "lam0": lam0, "window": w,
               "true_lam_last_window": float(lam[int(centers[-1])])}
        for key, L in (("ols", L_ols), ("mu", L_mu)):
            est, bad = extrapolate(L)
            q = np.quantile(est, [0.25, 0.5, 0.75])
            row[key] = {"median_last_window_lam": float(np.median(L[:, -1])),
                        "q25": float(q[0]), "median": float(q[1]), "q75": float(q[2]),
                        "share_no_tipping": float(bad.mean()),
                        "share_later_than_truth": float((est > t_c).mean()),
                        "share_already_past": float((est <= n_obs).mean())}
        rows.append(row)
        log(f"C {name}: true t_c={t_c}; median OLS {row['ols']['median']:.0f}, median MU {row['mu']['median']:.0f}")
    OUT["C"] = rows


# ---------------------------------------------------------------- Part D
def rolling_rho(x, w, step):
    starts = np.arange(0, x.shape[1] - w, step)
    out = np.empty((x.shape[0], len(starts)))
    for j, s in enumerate(starts):
        out[:, j] = ols(x[:, s:s + w + 1])[0]
    return out


def kendall_tau_time(a):
    d = np.sign(a[:, None, :] - a[:, :, None])           # d[b, i, j] = sign(a_j - a_i)
    iu = np.triu_indices(a.shape[1], 1)
    return d[:, iu[0], iu[1]].mean(1)


def part_d(R=1000, S=200):
    rows = []
    for n, rho in ((300, 0.90), (300, 0.98), (1000, 0.98), (1000, 0.995)):
        w, step = n // 2, max(n // 60, 1)
        y = ar1_paths(R, n, rho, rng)
        tau = kendall_tau_time(rolling_rho(y, w, step))
        r_full, _ = ols(y)
        mu_full = median_unbiased(r_full, n)
        rej = {"ols": 0, "mu": 0, "oracle": 0}
        for i in range(R):
            for key, rr in (("ols", r_full[i]), ("mu", mu_full[i]), ("oracle", rho)):
                rr = min(float(rr), 0.9999)
                s = ar1_paths(S, n, rr, rng)
                ts = kendall_tau_time(rolling_rho(s, w, step))
                rej[key] += tau[i] > np.quantile(ts, 0.95)
        rows.append({"n": n, "rho": rho, "window": w, "step": step,
                     "size_surrogate_ols": rej["ols"] / R, "size_surrogate_mu": rej["mu"] / R, "size_surrogate_oracle": rej["oracle"] / R,
                     "sd_tau_null": float(tau.std())})
        log(f"D n={n} rho={rho}: size OLS-surrogates {rows[-1]['size_surrogate_ols']:.3f}, MU {rows[-1]['size_surrogate_mu']:.3f}, oracle {rows[-1]['size_surrogate_oracle']:.3f}")
    OUT["D"] = rows


if __name__ == "__main__":
    parts = sys.argv[1:] or ["A", "B", "C", "D"]
    for p in parts:
        {"A": part_a, "B": part_b, "C": part_c, "D": part_d}[p]()
    OUT["seed"] = SEED
    with open(f"r1_results_{''.join(parts)}.json", "w", encoding="utf-8") as f:
        json.dump(OUT, f, indent=1)
    log("done")
