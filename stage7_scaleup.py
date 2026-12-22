"""Stage 7 scale-up: upgrade all Stage 6 large-N extension tables to R = 500
and add panel record-length sensitivity across n_obs in {200, 800}.

Parts (runnable in parallel):
  FAC500   S6-FAC at N=100 upgraded to R=500 (N=30 already R=500)
  MIS500   S6-MIS at N=100 upgraded to R=500 (N=1 is 1000, N=30 is 500)
  ROBK500  S6-ROB-K at N=30 and N=100 upgraded to R=500
  UA500    S6-UA at N=30 and N=100 upgraded to R=500 (reuses table6_arma_N1_n400_P1500.npz)
  SDE500   S6-SDE at N=30 and N=100 upgraded to R=500 (N=1 already 600)
  LEN500   Panel record-length comparison for n_obs in {200, 800}, N in {1, 30, 100}, R=1000/500/500
"""
import json
import sys
import time
import zlib

import numpy as np

import stage3_sim as s3
import stage4_sim as s4
import stage5_sim as s5
import stage6_sim as s6
import stage6_robust as sr

SEED = 20261229
T0 = time.time()
PARTS = []
OUT = {"seed": SEED}


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def save():
    with open(f"stage7_results_{''.join(PARTS)}.json", "w", encoding="utf-8") as f:
        json.dump(OUT, f, indent=1)


def part_fac500():
    n_obs, kap, N, R = 400, 0.8, 100, 500
    RHO = s4.ml_grid(n_obs, s5.LAM, s5.KAP)
    tab1 = s5.Table(1, n_obs, 4000)
    lam0s = np.linspace(0.05, 0.2, N)
    scen = [
        ("independent control (r = 0)", lambda: s5.sim_panel(R, lam0s, n_obs, kap)),
        ("common innovation shock (r = 0.15)", lambda: s6.sim_panel_factor_innov(R, lam0s, n_obs, kap, 0.15)),
        ("common innovation shock (r = 0.35)", lambda: s6.sim_panel_factor_innov(R, lam0s, n_obs, kap, 0.35)),
        ("additive stationary common factor (rho_F = 0.7)", lambda: s6.sim_panel_additive_factor(R, lam0s, n_obs, kap, 0.7, 2.0)),
        ("additive near-unit common factor (rho_F = 0.95)", lambda: s6.sim_panel_additive_factor(R, lam0s, n_obs, kap, 0.95, 1.5)),
        ("no approach + common shock (kap = 0, r = 0.35)", lambda: s6.sim_panel_factor_innov(R, lam0s, n_obs, 0.0, 0.35)),
    ]
    rows = []
    for name, gen in scen:
        kt = 0.0 if "kap = 0" in name else kap
        x = gen()
        raw = s6.sign_eval(x, RHO, tab1, kt)
        adj = s6.sign_eval(s6.pca_defactor(x, k=1), RHO, tab1, kt)
        rows.append({"N": N, "R": R, "scenario": name, "kappa": kt, "sign_raw": raw, "sign_pca1": adj})
        log(f"FAC500 N={N} {name} | raw: {s6.fmt(raw)} | pca1: {s6.fmt(adj)}")
        OUT["FAC500"] = rows
        save()


def part_mis500():
    n_obs, kap, N, R = 400, 0.8, 100, 500
    RHO = s4.ml_grid(n_obs, s5.LAM, s5.KAP)
    tab1 = s5.Table(1, n_obs, 4000)
    tab100 = s5.Table(100, n_obs, 500)
    betas = [0.5, 1.0, 0.25]
    RHO_b = {b: s6.ml_grid_beta(n_obs, s5.LAM, s5.KAP, b) for b in betas}
    rows = []
    for b in betas:
        lam0s = np.full(N, 0.2)
        x = s6.sim_panel_beta(R, lam0s, n_obs, kap, b)
        _, cal = s6.pooled_eval(x, RHO, tab100, n_obs, kap)
        sgn = s6.sign_eval(x, RHO, tab1, kap)
        mins = np.empty((R, len(betas)))
        batch = max(1, 2000 // N)
        for bi, bc in enumerate(betas):
            for s in range(0, R, batch):
                e = min(R, s + batch)
                ssr = s5.unit_ssr(x[s:e], RHO_b[bc], len(s5.LAM)).sum(1)
                mins[s:e, bi] = ssr.reshape(e - s, -1).min(1)
        pick = mins.argmin(1)
        id_share = {str(bc): float((pick == bi).mean()) for bi, bc in enumerate(betas)}
        rows.append({"true_beta": b, "N": N, "R": R, "kappa": kap, "unit_ml_sign": sgn, "pooled_ml_cal": cal, "beta_id_share": id_share})
        log(f"MIS500 beta={b:.2f} N={N} | sign: {s6.fmt(sgn)} | pooled: {s6.fmt(cal)} | id={id_share}")
        OUT["MIS500"] = rows
        save()


def part_robk500():
    n_obs, kap, R = 400, 0.8, 500
    RHO = s4.ml_grid(n_obs, s5.LAM, s5.KAP)
    tab1 = s5.Table(1, n_obs, 4000)
    rows = []
    for N in (30, 100):
        lam_het = np.linspace(0.05, 0.2, N)
        m20, m40 = round(0.2 * N), round(0.4 * N)
        scen = [
            ("0% contam (het lam0)", lambda: s5.sim_panel(R, lam_het, n_obs, kap)),
            ("20% not approaching (kap=0)", lambda: np.concatenate([s5.sim_panel(R, lam_het[:N - m20], n_obs, kap), s5.sim_panel(R, lam_het[N - m20:], n_obs, 0.0)], 1)),
            ("40% not approaching (kap=0)", lambda: np.concatenate([s5.sim_panel(R, lam_het[:N - m40], n_obs, kap), s5.sim_panel(R, lam_het[N - m40:], n_obs, 0.0)], 1)),
            ("30% shifted outliers (kap in [0,0.3])", lambda: sr.sim_panel_shifted_outlier(R, N, 0.30, n_obs, kap)),
        ]
        for name, gen in scen:
            x = gen()
            ll, k_i, lam_r = sr.unit_profiles(x, RHO)
            r_sign = sr.sign_from_unit(k_i, lam_r, tab1, kap)
            r_tuk = sr.irls_ll_method(ll, kap, kind="tukey", c_cut=2.5)
            r_hub = sr.irls_ll_method(ll, kap, kind="huber", c_cut=1.0)
            r_aic = sr.pen_two_group_method(ll, kap, pen=1.0)
            r_raw2 = sr.pen_two_group_method(ll, kap, pen=0.0)
            rows.append({"N": N, "R": R, "scenario": name, "kappa": kap,
                         "unit_ml_sign": r_sign, "irls_tukey_ll": r_tuk, "irls_huber_ll": r_hub,
                         "aic_two_group": r_aic, "raw_two_group": r_raw2})
            log(f"ROBK500 N={N} {name} | sign: {sr.fmt_k(r_sign)} | tuk: {sr.fmt_k(r_tuk)} | hub: {sr.fmt_k(r_hub)} | aic2g: {sr.fmt_k(r_aic)} (pi={r_aic['median_pi']:.2f})")
            OUT["ROBK500"] = rows
            save()


def part_ua500():
    n_obs, R = 400, 500
    RHO = s4.ml_grid(n_obs, s5.LAM, s5.KAP)
    tab1 = s5.Table(1, n_obs, 4000)
    tab_ua = s6.ArmaTable1(n_obs, P=1500)
    rows = []
    for N in (30, 100):
        lam0s = np.linspace(0.05, 0.2, N)
        scen = [
            ("het lam0, white noise (theta = 0)", 0.8, np.zeros(N)),
            ("het lam0, positive MA (theta = +0.4)", 0.8, np.full(N, 0.4)),
            ("het lam0, negative MA / obs noise (theta = -0.4)", 0.8, np.full(N, -0.4)),
            ("het lam0 & het theta in [-0.4, +0.4]", 0.8, np.linspace(-0.4, 0.4, N)),
            ("no approach, het lam0, theta = -0.4", 0.0, np.full(N, -0.4)),
        ]
        for name, kap, ths in scen:
            x = s6.sim_panel_ma_het(R, lam0s, ths, n_obs, kap)
            plain = s6.sign_eval(x, RHO, tab1, kap)
            arma = s6.arma_sign_eval(x, RHO, tab_ua, kap)
            rows.append({"N": N, "R": R, "scenario": name, "kappa": kap, "plain_sign": plain, "arma_sign": arma})
            log(f"UA500 N={N} {name} | plain: {s6.fmt(plain)} | arma: {s6.fmt(arma)}")
            OUT["UA500"] = rows
            save()


def part_sde500():
    n_obs, R = 400, 500
    RHO = s4.ml_grid(n_obs, s5.LAM, s5.KAP)
    tab1 = s5.Table(1, n_obs, 4000)
    tab30 = s5.Table(30, n_obs, 1000)
    tab100 = s5.Table(100, n_obs, 500)
    tab_ua = s6.ArmaTable1(n_obs, P=1500)
    systems = [
        ("fold_sde_kap0.8", 0.8, False, lambda R_, N_: s6.sim_fold_sde(R_, N_, n_obs, 0.8, lam0=0.2, sigma=0.003), 0.0025),
        ("fold_sde_kap0.0", 0.0, False, lambda R_, N_: s6.sim_fold_sde(R_, N_, n_obs, 0.0, lam0=0.2, sigma=0.003), 0.0025),
        ("scheffer_sde_kap0.8", 0.8, False, lambda R_, N_: s6.sim_scheffer_sde(R_, N_, n_obs, 0.8, c0=2.0, dt_obs=0.4, sigma=0.05), 0.025),
        ("scheffer_sde_kap0.0", 0.0, False, lambda R_, N_: s6.sim_scheffer_sde(R_, N_, n_obs, 0.0, c0=2.0, dt_obs=0.4, sigma=0.05), 0.025),
        ("scheffer_sde_het_kap0.8", 0.8, True, lambda R_, N_: s6.sim_scheffer_sde_het(R_, N_, n_obs, 0.8), 0.025),
    ]
    rows = []
    for sname, kap, is_het, gen, obs_sd in systems:
        for N in (30, 100):
            x_raw, eq, esc = gen(R, N)
            x_eq = x_raw - (eq[None, :, :] if is_het else eq[None, None, :])
            x_poly = s6.detrend_poly(x_raw, deg=2)
            row = {"system": sname, "N": N, "R": R, "kappa": kap, "escaped_unit_share": esc}
            row["eq_sign"] = s6.sign_eval(x_eq, RHO, tab1, kap)
            row["poly2_sign"] = s6.sign_eval(x_poly, RHO, tab1, kap)
            base_for_obs = x_poly if is_het else (x_raw - x_raw.mean(axis=1, keepdims=True))
            if not is_het:
                tabN = tab30 if N == 30 else tab100
                row["cmean_sign"] = s6.sign_eval(base_for_obs, RHO, tab1, kap)
                _, row["cmean_pooled_cal"] = s6.pooled_eval(base_for_obs, RHO, tabN, n_obs, kap)
            x_noisy = base_for_obs + obs_sd * s6.rng.standard_normal(base_for_obs.shape)
            row["obsnoise_plain_sign"] = s6.sign_eval(x_noisy, RHO, tab1, kap)
            row["obsnoise_arma_sign"] = s6.arma_sign_eval(x_noisy, RHO, tab_ua, kap)
            msg = (f"eq: {s6.fmt(row['eq_sign'])} | poly2: {s6.fmt(row['poly2_sign'])} | "
                   f"obs_plain: {s6.fmt(row['obsnoise_plain_sign'])} | obs_arma: {s6.fmt(row['obsnoise_arma_sign'])}")
            if not is_het:
                msg = f"cmean: {s6.fmt(row['cmean_sign'])} | " + msg
            log(f"SDE500 {sname} N={N} esc={esc:.4f} | " + msg)
            rows.append(row)
            OUT["SDE500"] = rows
            save()


def part_len500():
    """Panel record-length comparison for n_obs in {200, 800}, N in {1, 30, 100}."""
    rows = []
    for n_obs, P_tab in ((200, 4000), (800, 3000)):
        tab1 = s5.Table(1, n_obs, P_tab)
        RHO = s4.ml_grid(n_obs, s5.LAM, s5.KAP)
        for N, R in ((1, 1000), (30, 500), (100, 500)):
            if N == 1:
                scens = [
                    ("homogeneous, lambda0 = 0.2", 0.8, np.array([0.2])),
                    ("homogeneous, lambda0 = 0.05", 0.8, np.array([0.05])),
                    ("no approach, lambda0 = 0.2", 0.0, np.array([0.2])),
                ]
            else:
                scens = [
                    ("homogeneous, lambda0 = 0.2", 0.8, np.full(N, 0.2)),
                    ("heterogeneous, lambda0 in [0.05, 0.2]", 0.8, np.linspace(0.05, 0.2, N)),
                    ("no approach, het lambda0 in [0.05, 0.2]", 0.0, np.linspace(0.05, 0.2, N)),
                ]
            for name, kap, lam0s in scens:
                x = s5.sim_panel(R, lam0s, n_obs, kap)
                row = {"n_obs": n_obs, "N": N, "R": R, "scenario": name, "kappa": kap}
                if N == 1:
                    raw, cal = s6.pooled_eval(x, RHO, tab1, n_obs, kap)
                    row["ml_chi2"] = raw
                    row["ml_calibrated"] = cal
                    log(f"LEN500 n={n_obs} N=1 {name} | chi2: {s6.fmt(raw)} | cal: {s6.fmt(cal)}")
                else:
                    # Pooled chi2 directly from SSR without needing panel table
                    batch = max(1, 2000 // N)
                    ssr_all = np.empty((R, len(s5.LAM), len(s5.KAP)))
                    for s in range(0, R, batch):
                        e = min(R, s + batch)
                        ssr_all[s:e] = s5.unit_ssr(x[s:e], RHO, len(s5.LAM)).sum(1)
                    k_hat, lr, _, _ = s5.lr_stats(ssr_all, N * n_obs, s5.LAM, s5.KAP)
                    lo, hi, _ = s5.hull(lr <= s5.CHI, s5.KAP, k_hat)
                    chi2_res = s5.summarize(k_hat, lo, hi, lr[:, s5.kidx(kap)] <= s5.CHI, kap)
                    chi2_res["power_reject_no_approach"] = float(1.0 - chi2_res["cannot_exclude_no_approach"])
                    sgn_res = s6.sign_eval(x, RHO, tab1, kap)
                    row["pooled_ml_chi2"] = chi2_res
                    row["unit_ml_sign"] = sgn_res
                    log(f"LEN500 n={n_obs} N={N} {name} | chi2: {s6.fmt(chi2_res)} | sign: {s6.fmt(sgn_res)}")
                rows.append(row)
                OUT["LEN500"] = rows
                save()


if __name__ == "__main__":
    PARTS = sys.argv[1:] or ["FAC500", "MIS500", "ROBK500", "UA500", "SDE500", "LEN500"]
    off = zlib.crc32("".join(PARTS).encode())
    s3.rng = np.random.default_rng([SEED, off, 3])
    s4.rng = np.random.default_rng([SEED, off, 4])
    s5.rng = np.random.default_rng([SEED, off, 5])
    s6.rng = np.random.default_rng([SEED, off, 6])
    sr.rng = np.random.default_rng([SEED, off, 7])
    dispatch = {
        "FAC500": part_fac500,
        "MIS500": part_mis500,
        "ROBK500": part_robk500,
        "UA500": part_ua500,
        "SDE500": part_sde500,
        "LEN500": part_len500,
    }
    for p in PARTS:
        dispatch[p]()
    log("done")
