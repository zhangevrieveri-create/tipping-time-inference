"""Stage 2: do quantile aggregation, robust fitting and factor adjustment repair the weak spots of stage 1?

F  tipping time: median/Huber lines through window estimates, and inversion of the estimator's quantile functions
E  panel of units: median aggregation of median-unbiased estimates, sign-test interval, contamination, factor adjustment
G  reservoir readout: surrogate-target test for a spurious fit (surrogates from OLS, median-unbiased and true roots)
H  reservoir readout: Huber readout, removal of slow directions, differenced target
"""
import json
import sys
import time

import numpy as np
from scipy import stats
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import lfilter

import na_sim as na
import r1_sim as r1

SEED = 20261221
rng = np.random.default_rng(SEED)
OUT = {}
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------- Part F: tipping time
LAM0 = np.array([0.03, 0.05, 0.08, 0.12, 0.2, 0.3])
KAP = np.array([0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.97])     # kappa = n_obs / t_c, share of the way to tipping


def window_lams(x, n_obs, w):
    starts = np.arange(0, n_obs - w + 1, w // 4)
    lo = np.empty((x.shape[0], len(starts)))
    lm = np.empty_like(lo)
    for j, s in enumerate(starts):
        r, _ = r1.ols(x[:, s:s + w + 1])
        lo[:, j] = -np.log(np.clip(r, 1e-6, 1.0))
        lm[:, j] = -np.log(np.clip(r1.median_unbiased(r, w), 1e-6, 1.0))
    return starts + w / 2, lo, lm


def line_ols(y, t):
    tc = t - t.mean()
    slope = (y * tc).sum(1) / (tc ** 2).sum()
    return y.mean(1) - slope * t.mean(), slope


def line_lad(y, t, chunk=400):
    """Exact median regression line: the best line through two of the points."""
    i, j = np.triu_indices(len(t), 1)
    a0 = np.empty(len(y))
    b = np.empty(len(y))
    for s in range(0, len(y), chunk):
        yy = y[s:s + chunk]
        sl = (yy[:, j] - yy[:, i]) / (t[j] - t[i])
        ic = yy[:, i] - sl * t[i]
        loss = np.abs(yy[:, None, :] - ic[:, :, None] - sl[:, :, None] * t[None, None, :]).sum(2)
        k = loss.argmin(1)
        idx = np.arange(len(yy))
        a0[s:s + chunk], b[s:s + chunk] = ic[idx, k], sl[idx, k]
    return a0, b


def line_huber(y, t, iters=30):
    a0, b = line_ols(y, t)
    for _ in range(iters):
        res = y - a0[:, None] - b[:, None] * t[None, :]
        s = np.median(np.abs(res - np.median(res, 1, keepdims=True)), 1, keepdims=True) / 0.6745 + 1e-12
        wgt = np.minimum(1.0, 1.345 * s / np.maximum(np.abs(res), 1e-15))
        sw = wgt.sum(1)
        tm, ym = (wgt * t).sum(1) / sw, (wgt * y).sum(1) / sw
        b = (wgt * (t - tm[:, None]) * (y - ym[:, None])).sum(1) / (wgt * (t - tm[:, None]) ** 2).sum(1)
        a0 = ym - b * tm
    return a0, b


def kappa_hat(a0, b, n_obs):
    with np.errstate(divide="ignore", invalid="ignore"):
        k = -b * n_obs / a0
    return np.where(a0 > 0, k, 0.0)


def tc_table(n_obs, w, B=20000):
    """Quantile functions of (fitted lambda^2 at t=0, kappa_hat) for the MU-input OLS-line estimator."""
    tab = {k: np.empty((len(LAM0), len(KAP))) for k in ("a0_med", "k_med", "k_q05", "k_q95")}
    for i, l0 in enumerate(LAM0):
        for j, kp in enumerate(KAP):
            x, _ = r1.ramp_paths(B, n_obs, n_obs / kp if kp > 0 else np.inf, l0, rng)
            centers, _, lm = window_lams(x, n_obs, w)
            a0, b = line_ols(lm ** 2, centers)
            k = kappa_hat(a0, b, n_obs)
            tab["a0_med"][i, j] = np.median(a0)
            tab["k_med"][i, j], tab["k_q05"][i, j], tab["k_q95"][i, j] = np.quantile(k, [0.5, 0.05, 0.95])
    return {k: RegularGridInterpolator((LAM0, KAP), v) for k, v in tab.items()}


def invert(tab, a0, k_obs):
    lam = np.clip(np.sqrt(np.clip(a0, 1e-8, None)), LAM0[0], LAM0[-1])
    kp = np.clip(k_obs, 0.0, KAP[-1])
    for _ in range(15):
        pts = np.column_stack([lam, kp])
        lam = np.clip(np.sqrt(np.clip(lam ** 2 + 0.7 * (a0 - tab["a0_med"](pts)), 1e-8, None)), LAM0[0], LAM0[-1])
        kp = np.clip(kp + 0.7 * (k_obs - tab["k_med"](pts)), 0.0, KAP[-1])
    return lam, kp


def tc_summary(k, n_obs, t_c):
    with np.errstate(divide="ignore"):
        est = np.where(k > 0, n_obs / np.where(k > 0, k, 1.0), np.inf)
    q = np.quantile(est, [0.25, 0.5, 0.75])
    return {"q25": float(q[0]), "median": float(q[1]), "q75": float(q[2]), "share_no_tipping": float((k <= 0).mean()),
            "share_later_than_truth": float((est > t_c).mean()), "median_kappa": float(np.median(k))}


def part_f(R=20000):
    rows = []
    tabs = {}
    scen = [("far from critical", 2000, 1600, 0.20, 200), ("close to critical", 2000, 1600, 0.05, 200),
            ("short record", 500, 400, 0.20, 100), ("short record, close", 500, 400, 0.05, 100),
            ("halfway", 3200, 1600, 0.20, 200), ("halfway, close", 3200, 1600, 0.05, 200)]
    kf = np.linspace(0.0, KAP[-1], 98)
    for name, t_c, n_obs, lam0, w in scen:
        if (n_obs, w) not in tabs:
            tabs[(n_obs, w)] = tc_table(n_obs, w)
            log(f"F table for n_obs={n_obs}, window={w} done")
        tab = tabs[(n_obs, w)]
        x, _ = r1.ramp_paths(R, n_obs, t_c, lam0, rng)
        centers, lo, lm = window_lams(x, n_obs, w)
        row = {"scenario": name, "t_c": t_c, "n_obs": n_obs, "lam0": lam0, "window": w, "kappa": n_obs / t_c}
        for key, L, fit in (("ols_inputs_ols_line", lo, line_ols), ("mu_inputs_ols_line", lm, line_ols),
                            ("mu_inputs_lad_line", lm, line_lad), ("mu_inputs_huber_line", lm, line_huber)):
            a0, b = fit(L ** 2, centers)
            row[key] = tc_summary(kappa_hat(a0, b, n_obs), n_obs, t_c)
        a0, b = line_ols(lm ** 2, centers)
        k_obs = kappa_hat(a0, b, n_obs)
        lam_hat, k_inv = invert(tab, a0, k_obs)
        row["quantile_inversion"] = tc_summary(k_inv, n_obs, t_c)
        row["quantile_inversion"]["median_lam0"] = float(np.median(lam_hat))
        row["quantile_inversion"]["share_at_lower_bound"] = float((k_inv <= 0).mean())
        row["quantile_inversion"]["share_at_upper_bound"] = float((k_inv >= KAP[-1]).mean())
        row["table_kappa_median_at_true_lam0"] = [float(v) for v in tab["k_med"](np.column_stack([np.full(len(KAP), lam0), KAP]))]
        true_pts = np.column_stack([lam_hat, np.full(R, n_obs / t_c)])
        cover = (tab["k_q05"](true_pts) <= k_obs) & (k_obs <= tab["k_q95"](true_pts))
        pts = np.column_stack([np.repeat(lam_hat, len(kf)), np.tile(kf, R)])
        acc = ((tab["k_q05"](pts) <= np.repeat(k_obs, len(kf))) & (np.repeat(k_obs, len(kf)) <= tab["k_q95"](pts))).reshape(R, -1)
        some = acc.any(1)
        k_lo = np.where(some, kf[acc.argmax(1)], np.where(k_obs > 0.5, kf[-1], 0.0))
        k_hi = np.where(some, kf[len(kf) - 1 - acc[:, ::-1].argmax(1)], np.where(k_obs > 0.5, kf[-1], 0.0))
        row["interval90"] = {"coverage": float(cover.mean()), "median_kappa_lo": float(np.median(k_lo)), "median_kappa_hi": float(np.median(k_hi)),
                             "median_tc_lo": float(n_obs / np.median(k_hi)), "median_tc_hi": float(n_obs / max(np.median(k_lo), 1e-9)),
                             "share_cannot_exclude_no_approach": float((k_lo <= 1e-9).mean()), "share_empty": float(1 - some.mean())}
        rows.append(row)
        log(f"F {name}: true {t_c}; medians " + ", ".join(f"{k.split('_line')[0]} {row[k]['median']:.0f}" for k in row if isinstance(row[k], dict) and "median" in row[k])
            + f"; interval coverage {row['interval90']['coverage']:.3f}")
    OUT["F"] = rows


# ---------------------------------------------------------------- Part E: panels
def ar1_gen(e, rho, burn):
    return lfilter([1.0], [1.0, -rho], e, axis=-1)[..., burn:]


def pooled_table(n, B=20000):
    cs = r1.c_grid(n)
    g = []
    for c in cs:
        y = r1.ar1_paths(B, n, float(np.exp(-c / n)), rng)
        xc = y[:, :-1] - y[:, :-1].mean(1, keepdims=True)
        zc = y[:, 1:] - y[:, 1:].mean(1, keepdims=True)
        g.append((xc * zc).sum() / (xc ** 2).sum())
    g = np.minimum.accumulate(np.array(g))
    return g[::-1], cs[::-1]


def huber_loc(v, iters=30):
    m = np.median(v, 1, keepdims=True)
    s = np.median(np.abs(v - m), 1, keepdims=True) / 0.6745 + 1e-9
    for _ in range(iters):
        wgt = np.minimum(1.0, 1.345 * s / np.maximum(np.abs(v - m), 1e-12))
        m = (wgt * v).sum(1, keepdims=True) / wgt.sum(1, keepdims=True)
    return m[:, 0]


def panel_summary(x, n, c_true, ptab):
    R, N, _ = x.shape
    r, _ = r1.ols(x.reshape(R * N, -1))
    ci = (-n * np.log(np.clip(r1.median_unbiased(r, n), 1e-9, 1.0))).reshape(R, N)
    xc = x[:, :, :-1] - x[:, :, :-1].mean(2, keepdims=True)
    zc = x[:, :, 1:] - x[:, :, 1:].mean(2, keepdims=True)
    rho_pool = (xc * zc).sum((1, 2)) / (xc ** 2).sum((1, 2))
    est = {"pooled_raw": -n * np.log(np.clip(rho_pool, 1e-9, 1.0)), "pooled_inverted": np.interp(rho_pool, ptab[0], ptab[1]),
           "mean_of_mu": ci.mean(1), "median_of_mu": np.median(ci, 1), "huber_of_mu": huber_loc(ci)}
    out = {}
    for k, v in est.items():
        out[k] = {"median": float(np.median(v)), "rmse": float(np.sqrt(((v - c_true) ** 2).mean()))}
    k = int(stats.binom.ppf(0.025, N, 0.5))
    srt = np.sort(ci, 1)
    lo, hi = srt[:, k - 1], srt[:, N - k]
    out["sign_interval"] = {"coverage": float(((lo <= c_true) & (c_true <= hi)).mean()), "median_lo": float(np.median(lo)),
                            "median_hi": float(np.median(hi)), "share_reaching_zero": float((lo <= 1e-9).mean())}
    return out


def part_e(n=100, c=5.0):
    rows = []
    rho = float(np.exp(-c / n))
    ptab = pooled_table(n)
    sd_stat = 1 / np.sqrt(1 - rho ** 2)

    def idio(R, N, extra=0, rho_units=None):
        if rho_units is None:
            return r1.ar1_paths(R * N, n + extra, rho, rng).reshape(R, N, -1)
        return np.concatenate([r1.ar1_paths(R * m, n + extra, rr, rng).reshape(R, m, -1) for m, rr in rho_units], 1)

    for N in (10, 30, 100):
        rows.append({"case": "homogeneous units", "N": N, **panel_summary(idio(2000, N), n, c, ptab)})
    for N in (30, 100):
        m = round(0.1 * N)
        x = idio(2000, N, rho_units=[(m, float(np.exp(-40 / n))), (N - m, rho)])
        rows.append({"case": "10% of units far from critical (c=40)", "N": N, **panel_summary(x, n, c, ptab)})
    for N in (30, 100):
        e = rng.standard_t(3, (2000, N, n + 1 + 500)) / np.sqrt(3.0)
        rows.append({"case": "t(3) innovations", "N": N, **panel_summary(ar1_gen(e, rho, 500), n, c, ptab)})
    for N in (30, 100):                                   # common nuisance factor on top of idiosyncratic critical components
        R = 1000
        e = idio(R, N, extra=1)
        f = ar1_gen(rng.standard_normal((R, n + 2 + 200)), 0.5, 200) * np.sqrt(0.75) * np.sqrt(0.5) * sd_stat
        x = e + rng.normal(1.0, 0.3, (R, N, 1)) * f[:, None, :]
        d = np.diff(x, axis=2).transpose(0, 2, 1)             # intercept-only model: differences are not demeaned before cumulating
        v = np.linalg.svd(d, full_matrices=False)[2][:, 0, :]
        fhat = np.cumsum((d @ v[..., None])[..., 0], 1)
        ehat = x[:, :, 1:] - v[:, :, None] * fhat[:, None, :]
        for label, data in (("common factor, unadjusted", x[:, :, 1:]), ("common factor, factor-adjusted", ehat), ("common factor, oracle", e[:, :, 1:])):
            rows.append({"case": label, "N": N, **panel_summary(data, n, c, ptab)})
    for r in rows:
        log(f"E {r['case']} N={r['N']}: median-of-MU {r['median_of_mu']['median']:.2f} (rmse {r['median_of_mu']['rmse']:.2f}), "
            f"pooled-inv {r['pooled_inverted']['median']:.2f} (rmse {r['pooled_inverted']['rmse']:.2f}), mean-of-MU {r['mean_of_mu']['median']:.2f}, "
            f"sign CI cov {r['sign_interval']['coverage']:.3f} [{r['sign_interval']['median_lo']:.2f}, {r['sign_interval']['median_hi']:.2f}]")
    OUT["E"] = rows

    rows2 = []
    for N in (30, 100):                                   # the critical component is the common factor, units add white noise
        R = 2000
        F = r1.ar1_paths(R, n, rho, rng)
        x = rng.normal(1.0, 0.3, (R, N, 1)) * F[:, None, :] + rng.standard_normal((R, N, n + 1)) * np.sqrt(0.5) * sd_stat
        xl = x.transpose(0, 2, 1)
        xl = xl - xl.mean(1, keepdims=True)
        v = np.linalg.svd(xl, full_matrices=False)[2][:, 0, :]
        pc = (xl @ v[..., None])[..., 0]
        row = {"N": N}
        for label, s in (("single unit", x[:, 0, :]), ("first principal component", pc), ("oracle factor", F)):
            r, se = r1.ols(s)
            lo, hi, _ = r1.grid_t_interval(r, se, n)
            row[label] = {"median_c": float(np.median(-n * np.log(np.clip(r1.median_unbiased(r, n), 1e-9, 1.0)))),
                          "coverage": float(r1.covers(r, se, n, rho).mean()),
                          "median_c_lo": float(np.nanmedian(-n * np.log(np.clip(hi, 1e-9, 1.0)))),
                          "median_c_hi": float(np.nanmedian(-n * np.log(np.clip(lo, 1e-9, 1.0))))}
        rows2.append(row)
        log(f"E2 N={N}: " + "; ".join(f"{k}: c {v_['median_c']:.2f}, cov {v_['coverage']:.3f}" for k, v_ in row.items() if isinstance(v_, dict)))
    OUT["E2"] = rows2


# ---------------------------------------------------------------- Part G: surrogate-target test
def r2_batch(Xs, P, Y):
    Yc = Y - Y.mean(1, keepdims=True)
    A = Xs.transpose(0, 2, 1) @ Yc
    return (A * (P @ A)).sum(1) / (Yc ** 2).sum(1)


def ar1_surrogates(rho, T, S):
    y = rng.standard_normal((len(rho), T, S))
    r = np.minimum(rho, 1.0)[:, None]
    y[:, 0] = np.where(r < 1, y[:, 0] / np.sqrt(np.maximum(1 - r ** 2, 1e-12)), 0.0)
    for t in range(1, T):
        y[:, t] += r * y[:, t - 1]
    return y


def surrogate_p(ro, y, rho, S=200, chunk=50):
    obs = r2_batch(ro.Xs, ro.P, y[..., None])[:, 0]
    p = np.empty(len(y))
    for s in range(0, len(y), chunk):
        sl = slice(s, s + chunk)
        sur = r2_batch(ro.Xs[sl], ro.P[sl], ar1_surrogates(rho[sl], y.shape[1], S))
        p[sl] = (1 + (sur >= obs[sl, None]).sum(1)) / (S + 1)
    return p


def std(a):
    a = a - a.mean(1, keepdims=True)
    return a / a.std(1, keepdims=True)


def real_plus_states(design, rho, T):
    if design != "gauss":
        X = na.states(design, rho, T)[0]
        return X
    X, _, cls, _, _ = na.states(design, rho, T, n_w=120, r_per_w=10)
    return X[cls == "real+"]


def part_g():
    rows = []
    for T in (500, 2000):
        for design, rlabel, rho in [(d, f"c={c}", 1 - c / T) for d in ("single_real", "orth_real", "gauss") for c in (1, 5)] + [("single_real", "rho=0.9", 0.9)]:
            X = real_plus_states(design, rho, T)
            R = X.shape[0]
            ro = na.Readout(X)
            rw = np.cumsum(rng.standard_normal((R, T)), 1)
            sig = std(((X - X.mean(1, keepdims=True)) @ rng.standard_normal((R, na.N, 1)))[..., 0])
            row = {"T": T, "design": design, "radius": rlabel, "reps": R}
            for tname, y in (("null", rw), ("signal 10%", np.sqrt(0.9) * std(rw) + np.sqrt(0.1) * sig), ("signal 30%", np.sqrt(0.7) * std(rw) + np.sqrt(0.3) * sig)):
                r, _ = r1.ols(y)
                roots = {"ols": np.minimum(r, 1.0), "mu": r1.median_unbiased(r, T - 1)}
                if tname == "null":
                    roots["true"] = np.ones(R)
                    _, _, r2 = ro.fit(y)
                    F = (r2 / ro.rank) / ((1 - r2) / (T - ro.rank - 1))
                    row["null: F test"] = float((stats.f.sf(F, ro.rank, T - ro.rank - 1) < 0.05).mean())
                for k, rr in roots.items():
                    row[f"{tname}: surrogates from {k} root"] = float((surrogate_p(ro, y, rr) <= 0.05).mean())
            rows.append(row)
            log(f"G T={T} {design} {rlabel} ({R} reps): " + ", ".join(f"{k} {v:.3f}" for k, v in row.items() if ":" in k))
            del X, ro
    OUT["G"] = rows


# ---------------------------------------------------------------- Part H: Huber readout, slow-direction removal, differencing
def huber_r2(Xs, y, iters=15):
    R, T, N = Xs.shape
    Xa = np.concatenate([np.ones((R, T, 1)), Xs], 2)
    yc = y - y.mean(1, keepdims=True)
    wgt = np.ones((R, T))
    for _ in range(iters):
        G = (Xa * wgt[..., None]).transpose(0, 2, 1) @ Xa
        G += 1e-8 * np.trace(G, axis1=1, axis2=2)[:, None, None] / (N + 1) * np.eye(N + 1)[None]
        b = np.linalg.solve(G, (Xa * wgt[..., None]).transpose(0, 2, 1) @ yc[..., None])
        res = yc - (Xa @ b)[..., 0]
        s = np.median(np.abs(res), 1, keepdims=True) / 0.6745 + 1e-12
        wgt = np.minimum(1.0, 1.345 * s / np.maximum(np.abs(res), 1e-15))
    return 1 - (res ** 2).sum(1) / (yc ** 2).sum(1)


def part_h():
    rows = []
    for T in (500, 2000):
        for design in ("single_real", "orth_real", "gauss"):
            for c in (1, 5):
                X = real_plus_states(design, 1 - c / T, T)
                R = X.shape[0]
                ro = na.Readout(X)
                y = np.cumsum(rng.standard_normal((R, T)), 1)
                yc = y - y.mean(1, keepdims=True)
                _, _, r2 = ro.fit(y)
                rank = ro.rank
                rej = stats.f.sf((r2 / rank) / ((1 - r2) / (T - rank - 1)), rank, T - rank - 1) < 0.05
                lam, V = np.linalg.eigh(ro.Xs.transpose(0, 2, 1) @ ro.Xs)
                keep = lam > 1e-10 * lam[:, -1:]
                Z = ro.Xs @ (V * np.where(keep, 1 / np.sqrt(np.where(keep, lam, 1.0)), 0.0)[:, None, :])
                G1 = Z[:, :-1].transpose(0, 2, 1) @ Z[:, 1:]
                ev, U = np.linalg.eigh((G1 + G1.transpose(0, 2, 1)) / 2)
                coef = ((Z @ U).transpose(0, 2, 1) @ yc[..., None])[..., 0]
                slow = ev > 1 - 25 / T
                df = np.maximum(rank - slow.sum(1), 1)
                r2a = (coef ** 2 * ~slow).sum(1) / (yc ** 2).sum(1)
                reja = stats.f.sf((r2a / df) / ((1 - r2a) / (T - df - 1)), df, T - df - 1) < 0.05
                ro_d = na.Readout(X[:, 1:])
                _, _, r2d = ro_d.fit(np.diff(y, axis=1))
                rejd = stats.f.sf((r2d / ro_d.rank) / ((1 - r2d) / (T - 1 - ro_d.rank - 1)), ro_d.rank, T - 1 - ro_d.rank - 1) < 0.05
                rows.append({"T": T, "design": design, "c": c, "reps": R,
                             "ols_r2_median": float(np.median(r2)), "ols_F_reject": float(rej.mean()),
                             "huber_r2_median": float(np.median(huber_r2(ro.Xs, y))),
                             "slow_removed_mean": float(slow.sum(1).mean()), "adjusted_r2_median": float(np.median(r2a)), "adjusted_F_reject": float(reja.mean()),
                             "differenced_r2_median": float(np.median(r2d)), "differenced_F_reject": float(rejd.mean())})
                log(f"H T={T} {design} c={c}: " + ", ".join(f"{k} {v:.3f}" for k, v in rows[-1].items() if isinstance(v, float)))
                del X, ro, Z
    OUT["H"] = rows


if __name__ == "__main__":
    parts = sys.argv[1:] or ["F", "E", "G", "H"]
    OUT["seed"] = SEED
    for p in parts:
        {"F": part_f, "E": part_e, "G": part_g, "H": part_h}[p]()
        with open(f"stage2_results_{''.join(parts)}.json", "w", encoding="utf-8") as f:
            json.dump(OUT, f, indent=1)
    log("done")
