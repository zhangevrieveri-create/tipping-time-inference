"""Stage 6 ROB: Combining robust statistics (Mode + Tukey/Huber M-step, IRLS Huber/Tukey reweighted profile likelihood,
and penalized two-group likelihood) with quantile/bootstrap calibration under heavy contamination.

Part 1 (ROB_C): Static near-unit-root panel (c = 5, n = 100, N = 30 & 100) under 0%, 20%, 30%, 40% contamination (c_out = 40).
  Compares: Median-MU + sign, Calibrated Mode + boot, Mode-initialized Huber/Tukey + calibrated boot.
Part 2 (ROB_K): Dynamic tipping-time panel (kappa = 0.8, n_obs = 400, N = 30 & 100, het lam0 in [0.05, 0.2]) under
  0%, 20%, 40% non-approaching (kappa = 0) and 30% shifted outliers (kappa in [0, 0.3]).
  Compares: Unit ML + sign, IRLS Tukey-reweighted profile likelihood + boot, IRLS Huber-reweighted likelihood + boot,
            AIC-penalized two-group ML + boot (pi in [0.35, 1.0]), raw two-group ML + boot.
"""
import json
import sys
import time

import numpy as np
from scipy import stats

import r1_sim as r1
import stage2_sim as s2
import stage3_sim as s3
import stage4_sim as s4
import stage5_sim as s5

SEED = 20261227
rng = np.random.default_rng(SEED)
T0 = time.time()
OUT = {"seed": SEED}


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def fmt_c(d):
    return f"med {d['median']:.2f} rmse {d['rmse']:.2f} cov95 {d['cov95']:.3f} [{d['lo']:.2f},{d['hi']:.2f}]"


def fmt_k(d):
    return f"kap {d['median_kappa']:.3f} rmse {d['kappa_rmse']:.3f} cov90 {d['coverage90']:.3f} [{d['median_kappa_lo']:.2f},{d['median_kappa_hi']:.2f}]"


# ================================================================ Part 1: Static c (Mode + Huber/Tukey combo + CIs)
def tukey_mode_vec(vals, grid, bw=2.5, c_t=3.0, n_iter=4):
    """Vectorized Mode-initialized Tukey biweight using local-peak (left-half / bounded) scale so 40% one-sided
    contamination cannot inflate the scale estimate."""
    z = (grid[None, :, None] - vals[:, None, :]) / bw
    mu = grid[np.exp(-0.5 * z * z).sum(2).argmax(1)].copy()
    # Local scale: MAD computed only on points within 3*bw of the initial mode (immune to distant 40% outliers)
    near = np.abs(vals - mu[:, None]) <= 3.0 * bw
    scale = np.empty(vals.shape[0])
    for i in range(vals.shape[0]):
        d = np.abs(vals[i, near[i]] - mu[i]) if near[i].sum() >= 5 else np.abs(vals[i] - mu[i])
        scale[i] = max(1.4826 * np.median(d), 1.5)
    scale = scale[:, None]
    for _ in range(n_iter):
        u = (vals - mu[:, None]) / (c_t * scale)
        w = np.where(np.abs(u) < 1.0, (1.0 - u * u) ** 2, 0.0)
        sw = w.sum(1)
        mu = np.where(sw > 1e-9, (w * vals).sum(1) / np.where(sw > 1e-9, sw, 1.0), mu)
    return mu


def huber_mode_vec(vals, grid, bw=2.5, k_h=1.345, n_iter=5):
    """Vectorized Mode-initialized Huber M-estimator (bounded to main cluster via initial mode) on vals (M, N)."""
    z = (grid[None, :, None] - vals[:, None, :]) / bw
    mu = grid[np.exp(-0.5 * z * z).sum(2).argmax(1)].copy()
    mad = np.median(np.abs(vals - mu[:, None]), axis=1)
    scale = np.maximum(1.4826 * mad, 1.5)[:, None]
    for _ in range(n_iter):
        r = (vals - mu[:, None]) / scale
        ar = np.abs(r)
        w = np.where(ar <= k_h, 1.0, k_h / np.maximum(ar, 1e-9))
        mu = (w * vals).sum(1) / w.sum(1)
    return mu


def kde_mode_vec(vals, grid, bw=2.5):
    z = (grid[None, :, None] - vals[:, None, :]) / bw
    return grid[np.exp(-0.5 * z * z).sum(2).argmax(1)]


def c_mu_from_paths(x, n):
    b, _ = r1.ols(x)
    rho_mu = r1.median_unbiased(b, n)
    return -n * np.log(np.clip(rho_mu, 1e-6, 1.0))


def build_static_cal_curve(n, N_ref, P=1500):
    """Calibrate raw Mode and Mode+Tukey back to median-unbiased on c in [0, 35] under clean data."""
    cs = np.array([0.0, 1.0, 2.5, 5.0, 8.0, 12.0, 18.0, 25.0, 35.0])
    grid = np.linspace(-2.0, 45.0, 236)
    med_m, med_t, med_h = np.empty(len(cs)), np.empty(len(cs)), np.empty(len(cs))
    for i, c in enumerate(cs):
        x = r1.ar1_paths(P * N_ref, n, np.exp(-c / n), rng)
        c_mu = c_mu_from_paths(x, n).reshape(P, N_ref)
        med_m[i] = np.median(kde_mode_vec(c_mu, grid))
        med_t[i] = np.median(tukey_mode_vec(c_mu, grid))
        med_h[i] = np.median(huber_mode_vec(c_mu, grid))
    return cs, np.maximum.accumulate(med_m), np.maximum.accumulate(med_t), np.maximum.accumulate(med_h)


def inv_cal(val, cs, curve):
    return np.interp(val, curve, cs, left=0.0, right=cs[-1])


def eval_static_c(R_panels=400, B=250):
    n, c_true = 100, 5.0
    grid = np.linspace(-2.0, 45.0, 236)
    rows = []
    for N in (30, 100):
        cs, cm, ct, ch = build_static_cal_curve(n, N, P=800 if N == 30 else 400)
        for share in (0.0, 0.2, 0.3, 0.4):
            m = round(share * N)
            x1 = r1.ar1_paths(R_panels * (N - m), n, np.exp(-c_true / n), rng)
            c1 = c_mu_from_paths(x1, n).reshape(R_panels, N - m)
            if m:
                x2 = r1.ar1_paths(R_panels * m, n, np.exp(-40.0 / n), rng)
                c2 = c_mu_from_paths(x2, n).reshape(R_panels, m)
                c_mu = np.concatenate([c1, c2], axis=1)
            else:
                c_mu = c1
            # 1. Median + exact sign interval (95%)
            j = int(stats.binom.ppf(0.025, N, 0.5))
            sc = np.sort(c_mu, axis=1)
            pt_med = np.median(c_mu, axis=1)
            lo_med, hi_med = sc[:, max(j - 1, 0)], sc[:, min(N - j, N - 1)]
            # 2. Calibrated Mode, 3. Calibrated Mode+Tukey, 4. Calibrated Mode+Huber (with unit bootstrap 95% CIs)
            pt_m = inv_cal(kde_mode_vec(c_mu, grid), cs, cm)
            pt_t = inv_cal(tukey_mode_vec(c_mu, grid), cs, ct)
            pt_h = inv_cal(huber_mode_vec(c_mu, grid), cs, ch)
            lo_m, hi_m = np.empty(R_panels), np.empty(R_panels)
            lo_t, hi_t = np.empty(R_panels), np.empty(R_panels)
            lo_h, hi_h = np.empty(R_panels), np.empty(R_panels)
            for r in range(R_panels):
                vb = c_mu[r][rng.integers(0, N, size=(B, N))]
                bm = inv_cal(kde_mode_vec(vb, grid), cs, cm)
                bt = inv_cal(tukey_mode_vec(vb, grid), cs, ct)
                bh = inv_cal(huber_mode_vec(vb, grid), cs, ch)
                lo_m[r], hi_m[r] = np.quantile(bm, [0.025, 0.975])
                lo_t[r], hi_t[r] = np.quantile(bt, [0.025, 0.975])
                lo_h[r], hi_h[r] = np.quantile(bh, [0.025, 0.975])

            def pack(pt, lo, hi):
                return {"median": float(np.median(pt)), "rmse": float(np.sqrt(((pt - c_true) ** 2).mean())),
                        "cov95": float(((lo <= c_true) & (hi >= c_true)).mean()),
                        "lo": float(np.median(lo)), "hi": float(np.median(hi))}

            row = {"N": N, "share": share, "R": R_panels,
                   "median_sign": pack(pt_med, lo_med, hi_med),
                   "mode_cal": pack(pt_m, lo_m, hi_m),
                   "mode_tukey_cal": pack(pt_t, lo_t, hi_t),
                   "mode_huber_cal": pack(pt_h, lo_h, hi_h)}
            rows.append(row)
            log(f"ROB_C N={N} contam={share:.0%} | med: {fmt_c(row['median_sign'])} | mode: {fmt_c(row['mode_cal'])} | "
                f"m+tuk: {fmt_c(row['mode_tukey_cal'])} | m+hub: {fmt_c(row['mode_huber_cal'])}")
            OUT["ROB_C"] = rows
            save()


# ================================================================ Part 2: Dynamic kappa (IRLS Huber/Tukey LL & Penalized 2-group ML)
def unit_profiles(x, RHO, batch=None):
    R, N, n1 = x.shape
    n_obs = n1 - 1
    if batch is None:
        batch = max(1, 2000 // N)
    nK = len(s5.KAP)
    ll = np.empty((R, N, nK))
    k_i = np.empty((R, N))
    lam_r = np.empty((R, N, nK))
    for s in range(0, R, batch):
        e = min(R, s + batch)
        m = e - s
        su = s5.unit_ssr(x[s:e], RHO, len(s5.LAM))
        prof, lr_lam = s5.refine_min(su.reshape(m * N, len(s5.LAM), nK), s5.LAM)
        ll[s:e] = -0.5 * n_obs * np.log(prof).reshape(m, N, nK)
        k_i[s:e] = s5.KAP[prof.argmin(1)].reshape(m, N)
        lam_r[s:e] = lr_lam.reshape(m, N, nK)
    return ll, k_i, lam_r


def irls_reweighted_ll_one(ll_one, kind="tukey", c_cut=2.5, n_iter=6):
    """IRLS robust reweighted profile likelihood on one panel ll_one (N, K).
    Starts from high-breakdown upper-quantile / upper-trimmed likelihood peak, then updates unit weights
    w_i based on each unit's likelihood-ratio deviance D_i = 2 * (max_k ll_i(k) - ll_i(k_hat)).
    """
    N, nK = ll_one.shape
    rel = ll_one - ll_one.max(1, keepdims=True)  # <= 0, deviance = -2 * rel >= 0
    dev = -2.0 * rel
    # High-breakdown initialization: maximize the sum of the best 60% of units' relative log-likelihoods
    # or equivalently, for each kappa, count how many units have dev_i(kappa) <= c_cut^2 (mode in likelihood space!)
    w_init = np.exp(-0.5 * dev / (c_cut * 0.7))
    ki = int(np.argmax(w_init.sum(0)))
    for _ in range(n_iter):
        d = np.sqrt(np.maximum(dev[:, ki], 0.0))  # LR distance >= 0
        if kind == "tukey":
            u = d / c_cut
            w = np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)
        else:  # huber
            w = np.where(d <= c_cut, 1.0, c_cut / np.maximum(d, 1e-9))
        if w.sum() <= 1e-9:
            break
        ki_new = int(np.argmax(w @ ll_one))
        if ki_new == ki:
            break
        ki = ki_new
    return s5.KAP[ki]


def irls_ll_method(ll, kap, kind="tukey", c_cut=2.5, B=250):
    R, N, nK = ll.shape
    k_pt = np.empty(R)
    lo, hi = np.empty(R), np.empty(R)
    for r in range(R):
        k_pt[r] = irls_reweighted_ll_one(ll[r], kind=kind, c_cut=c_cut)
        kb = np.empty(B)
        # Fast vectorized IRLS across all B bootstrap panels simultaneously
        idx = rng.integers(0, N, size=(B, N))
        ll_b = ll[r][idx]                                   # (B, N, K)
        dev_b = -2.0 * (ll_b - ll_b.max(2, keepdims=True))  # (B, N, K)
        ki = np.exp(-0.5 * dev_b / (c_cut * 0.7)).sum(1).argmax(1)  # (B,)
        b_idx = np.arange(B)
        for _ in range(5):
            d = np.sqrt(np.maximum(dev_b[b_idx, :, ki], 0.0))  # (B, N)
            if kind == "tukey":
                u = d / c_cut
                w = np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)
            else:
                w = np.where(d <= c_cut, 1.0, c_cut / np.maximum(d, 1e-9))
            sw = w.sum(1)
            scores = np.einsum("bn,bnk->bk", w, ll_b)
            ki = np.where(sw > 1e-9, scores.argmax(1), ki)
        kb = s5.KAP[ki]
        lo[r], hi[r] = np.quantile(kb, [0.05, 0.95])
    cov = (lo <= kap + 1e-9) & (hi >= kap - 1e-9)
    return s5.summarize(k_pt, lo, hi, cov, kap)


def pen_two_group_method(ll, kap, pen=1.0, B=250):
    """Two-group mixture likelihood with pi in [0.35, 1.0] and AIC-like penalty `pen` for pi < 1, + unit bootstrap CI."""
    R, N, nK = ll.shape
    PI = np.arange(0.35, 1.0001, 0.05)
    d = np.clip(ll - ll[:, :, :1], -700, 700)
    k_pt, pi_hat = np.empty(R), np.empty(R)
    lo, hi = np.empty(R), np.empty(R)
    for r in range(R):
        ed = np.exp(d[r])
        U = np.empty((len(PI), N, nK))
        for j, pi in enumerate(PI):
            U[j] = d[r] if pi >= 0.999 else np.log(pi * ed + (1.0 - pi))
        sc = U.sum(1)
        sc[:-1] -= pen
        prof = sc.max(0)
        ki = int(np.argmax(prof))
        k_pt[r] = s5.KAP[ki]
        pi_hat[r] = float(PI[int(np.argmax(sc[:, ki]))])
        w = rng.multinomial(N, np.full(N, 1.0 / N), size=B)
        tot = np.einsum("bn,pnk->bpk", w, U)
        tot[:, :-1, :] -= pen
        kb = s5.KAP[tot.max(1).argmax(1)]
        lo[r], hi[r] = np.quantile(kb, [0.05, 0.95])
    cov = (lo <= kap + 1e-9) & (hi >= kap - 1e-9)
    res = s5.summarize(k_pt, lo, hi, cov, kap)
    res["median_pi"] = float(np.median(pi_hat))
    return res


def sign_from_unit(k_i, lam_r, tab1, kap):
    R, N = k_i.shape
    med_i = tab1.ev("med", lam_r, s5.KAP[None, None, :])
    below = (k_i[:, :, None] < med_i - 1e-9).sum(1)
    at_or_below = (k_i[:, :, None] <= med_i + 1e-9).sum(1)
    j = int(stats.binom.ppf(0.05, N, 0.5))
    acc = (at_or_below >= j) & (below <= N - j)
    k_pt = s5.KAP[np.abs(0.5 * (below + at_or_below) - N / 2).argmin(1)]
    lo, hi, _ = s5.hull(acc, s5.KAP, k_pt)
    return s5.summarize(k_pt, lo, hi, acc[:, s5.kidx(kap)], kap)


def sim_panel_shifted_outlier(R, N, share, n_obs, kap_main=0.8):
    m = round(share * N)
    lam_main = np.linspace(0.05, 0.2, N - m)
    x_main = s5.sim_panel(R, lam_main, n_obs, kap_main)
    if m == 0:
        return x_main
    x_out = np.empty((R, m, n_obs + 1))
    k_outs = np.linspace(0.0, 0.3, m)
    lam_outs = np.linspace(0.05, 0.2, m)
    for j in range(m):
        x_out[:, j:j + 1, :] = s5.sim_panel(R, [lam_outs[j]], n_obs, k_outs[j])
    return np.concatenate([x_main, x_out], axis=1)


def eval_dynamic_k(R30=250, R100=200):
    n_obs, kap = 400, 0.8
    RHO = s4.ml_grid(n_obs, s5.LAM, s5.KAP)
    tab1 = s5.Table(1, n_obs, 4000)
    rows = []
    for N, R in ((30, R30), (100, R100)):
        lam_het = np.linspace(0.05, 0.2, N)
        m20, m40 = round(0.2 * N), round(0.4 * N)
        scen = [
            ("0% contam (het lam0)", lambda: s5.sim_panel(R, lam_het, n_obs, kap)),
            ("20% not approaching (kap=0)", lambda: np.concatenate([s5.sim_panel(R, lam_het[:N - m20], n_obs, kap), s5.sim_panel(R, lam_het[N - m20:], n_obs, 0.0)], 1)),
            ("40% not approaching (kap=0)", lambda: np.concatenate([s5.sim_panel(R, lam_het[:N - m40], n_obs, kap), s5.sim_panel(R, lam_het[N - m40:], n_obs, 0.0)], 1)),
            ("30% shifted outliers (kap in [0,0.3])", lambda: sim_panel_shifted_outlier(R, N, 0.30, n_obs, kap)),
        ]
        for name, gen in scen:
            x = gen()
            ll, k_i, lam_r = unit_profiles(x, RHO)
            r_sign = sign_from_unit(k_i, lam_r, tab1, kap)
            r_tuk = irls_ll_method(ll, kap, kind="tukey", c_cut=2.5)
            r_hub = irls_ll_method(ll, kap, kind="huber", c_cut=1.0)
            r_aic = pen_two_group_method(ll, kap, pen=1.0)
            r_raw2 = pen_two_group_method(ll, kap, pen=0.0)
            row = {"N": N, "R": R, "scenario": name, "kappa": kap,
                   "unit_ml_sign": r_sign, "irls_tukey_ll": r_tuk, "irls_huber_ll": r_hub,
                   "aic_two_group": r_aic, "raw_two_group": r_raw2}
            rows.append(row)
            log(f"ROB_K N={N} {name}:\n"
                f"   sign:   {fmt_k(r_sign)}\n"
                f"   tuk_ll: {fmt_k(r_tuk)}\n"
                f"   hub_ll: {fmt_k(r_hub)}\n"
                f"   aic_2g: {fmt_k(r_aic)} (pi={r_aic['median_pi']:.2f})\n"
                f"   raw_2g: {fmt_k(r_raw2)} (pi={r_raw2['median_pi']:.2f})")
            OUT["ROB_K"] = rows
            save()


def save():
    with open("stage6_results_ROB.json", "w", encoding="utf-8") as f:
        json.dump(OUT, f, indent=1)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    if mode == "dry":
        eval_static_c(R_panels=40, B=150)
        eval_dynamic_k(R30=25, R100=15)
    elif mode == "c":
        eval_static_c(R_panels=500, B=250)
    elif mode == "k":
        eval_dynamic_k(R30=300, R100=200)
    else:
        eval_static_c(R_panels=500, B=250)
        eval_dynamic_k(R30=300, R100=200)
    log("done")
