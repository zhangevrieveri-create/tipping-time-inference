"""Real-world empirical applications for R1 across four published benchmark datasets:

E1  AMOC fingerprint (Ditlevsen & Ditlevsen 2023, Nat. Commun., 2024 corrected archive):
    Single-series static AR(1) intervals (normal vs test inversion) & dynamic tipping-time 90% CIs
    (chi2 LR vs calibrated LR vs calibrated ARMA(1,1) LR) on 1870-2020 and 1924-2020.
E2  Paleoclimate transitions (Dakos et al. 2008, PNAS, 8 major historical transitions):
    Single-series static near-unit-root intervals & pre-transition dynamic tipping-time CIs.
E3  Mediterranean marine anoxia panel (Hennekam et al. 2020, GRL, 13 pre-transition sediment records
    across 8 independent sapropel events S1-S9):
    Single-record vs panel (N=13 & N=8) static & dynamic 2000-yr-ahead backtest (true kappa = 0.80),
    with plain ML+sign, ARMA(1,1) ML+sign (real negative MA noise), and AIC two-group ML (S1 non-slowing records).
E4  Daphnia magna extinction experiment (Drake & Griffen 2010, Nature, N=30 deteriorating vs N=25 control):
    Single replicate vs panel static near-critical distance (cross-sectional mean detrending vs linear detrending)
    and real-data heavy contamination test (mixing 33%/40% real control populations: median vs mode+Huber vs mode+local-Tukey).
"""
import csv
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
from scipy import stats
from scipy.interpolate import RegularGridInterpolator

import r1_sim as r1
import stage4_sim as s4
import stage5_sim as s5
import stage6_sim as s6
import stage6_robust as sr

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "empirical_data")
SEED = 20261228
rng = np.random.default_rng(SEED)
T0 = time.time()
OUT = {"seed": SEED}


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def save(tag=""):
    fn = f"empirical_results_{tag}.json" if tag else "empirical_results.json"
    with open(fn, "w", encoding="utf-8") as f:
        json.dump(OUT, f, indent=1)


def detrend_linear(y):
    t = np.arange(len(y), dtype=float)
    coef = np.polyfit(t, y, 1)
    return y - np.polyval(coef, t)


def static_ar1_compare(y, n_tab=None):
    """Compare normal 95% CI vs grid-t test-inversion 95% CI and median-unbiased estimate for one series y."""
    y = np.asarray(y, float)
    n = len(y) - 1
    b, se = r1.ols(y[None, :])
    b, se = float(b[0]), float(se[0])
    lo_inv, hi_inv, any_acc = r1.grid_t_interval(np.array([b]), np.array([se]), n)
    rho_mu = float(r1.median_unbiased(np.array([b]), n)[0])
    lo_norm, hi_norm = b - 1.96 * se, min(1.0, b + 1.96 * se)
    li = float(lo_inv[0]) if any_acc[0] else float(lo_norm)
    hi = float(hi_inv[0]) if any_acc[0] else float(hi_norm)
    e = y[1:] - y.mean() - b * (y[:-1] - y.mean())
    resid_ac1 = float((e[:-1] * e[1:]).sum() / max((e[:-1] ** 2).sum(), 1e-12))
    return {
        "n": n, "ols_rho": b, "se": se, "rho_mu": rho_mu, "c_mu": float(-n * np.log(max(rho_mu, 1e-6))),
        "resid_ac1": resid_ac1,
        "normal_ci95": [float(lo_norm), float(hi_norm)],
        "inversion_ci95": [li, hi],
        "c_normal_ci95": [float(-n * np.log(max(hi_norm, 1e-6))), float(-n * np.log(max(lo_norm, 1e-6)))],
        "c_inversion_ci95": [float(-n * np.log(max(hi, 1e-6))), float(-n * np.log(max(li, 1e-6)))],
    }


def single_series_ml_cal(y, P_cal=1500, do_arma=True, cache_tag=""):
    """Exact single-series ML + calibrated LR 90% CI (and optional ARMA(1,1) calibrated LR 90% CI) for exact len(y)-1."""
    y = np.asarray(y, float)
    n_obs = len(y) - 1
    RHO = s4.ml_grid(n_obs, s5.LAM, s5.KAP)
    # Build or load exact N=1 table for this n_obs
    tpath = f"emp_tab_N1_n{n_obs}_P{P_cal}.npz"
    if os.path.exists(tpath):
        d = np.load(tpath)
        med, q90 = d["med"], d["q90"]
    else:
        med = np.empty((len(s5.LT), len(s5.KT)))
        q90 = np.empty_like(med)
        for i, l0 in enumerate(s5.LT):
            for j, kp in enumerate(s5.KT):
                ssr = s5.unit_ssr(s5.sim_panel(P_cal, [l0], n_obs, kp), RHO, len(s5.LAM)).sum(1)
                k, lr, _, _ = s5.lr_stats(ssr, n_obs, s5.LAM, s5.KAP)
                med[i, j], q90[i, j] = np.median(k), np.quantile(lr[:, s5.kidx(kp)], 0.9)
        np.savez(tpath, med=med, q90=q90)
    f_med = RegularGridInterpolator((np.log(s5.LT), s5.KT), med)
    f_q90 = RegularGridInterpolator((np.log(s5.LT), s5.KT), q90)

    def ev(fn, lam, kap):
        la, ka = np.broadcast_arrays(np.log(np.clip(lam, s5.LT[0], s5.LT[-1])), np.clip(kap, s5.KT[0], s5.KT[-1]))
        return fn(np.column_stack([la.ravel(), ka.ravel()])).reshape(la.shape)

    ssr = s5.unit_ssr(y[None, None, :], RHO, len(s5.LAM)).sum(1)
    k_hat, lr, lam_r, lam_hat = s5.lr_stats(ssr, n_obs, s5.LAM, s5.KAP)
    lo_chi, hi_chi, _ = s5.hull(lr <= s5.CHI, s5.KAP, k_hat)
    crit = ev(f_q90, lam_r, s5.KAP[None, :])
    lo_cal, hi_cal, _ = s5.hull(lr <= crit, s5.KAP, k_hat)
    kf = np.linspace(0.0, s5.KT[-1], 157)
    k_mu = float(kf[np.abs(ev(f_med, lam_hat[:, None], kf[None, :]) - k_hat[:, None]).argmin(1)[0]])
    out = {
        "n_obs": n_obs,
        "lam0_hat": float(lam_hat[0]),
        "kappa_mle": float(k_hat[0]),
        "kappa_mu": k_mu,
        "chi2_ci90": [float(lo_chi[0]), float(hi_chi[0])],
        "cal_ci90": [float(lo_cal[0]), float(hi_cal[0])],
        "excludes_no_approach_cal": bool(lo_cal[0] > 1e-9),
        "excludes_no_approach_chi2": bool(lo_chi[0] > 1e-9),
    }

    if do_arma:
        S = s5.ml_ssr_arma(y[None, :], RHO, chunk=1)
        prof_th, th_best = s6.profile_theta_fast(S)
        S2 = prof_th.reshape(1, len(s5.LAM), len(s5.KAP))
        k_a, lr_a, lam_ra, lam_ha = s5.lr_stats(S2, n_obs, s5.LAM, s5.KAP)
        th2 = th_best.reshape(1, len(s5.LAM), len(s5.KAP))
        li = S2.argmin(1)
        th_at_lam = np.take_along_axis(th2, li[:, None, :], 1)[0, 0, :]
        th_hat = float(th_at_lam[s5.kidx(k_a[0])])
        # Calibrate ARMA LR critical value at each kappa using white-noise + estimated theta_hat (fast P=600 at fitted lam_ha, th_hat)
        # Specifically simulate LR(kappa0) under (lam0=lam_ha, theta=th_hat) at 6 kappa anchors and interpolate
        ka_anc = np.array([0.0, 0.25, 0.5, 0.7, 0.85, 0.95])
        q90_a = np.empty(len(ka_anc))
        P_a = 600
        l0_use = float(np.clip(lam_ha[0], 0.02, 0.5))
        th_use = float(np.clip(th_hat, -0.5, 0.5))
        for j, kp in enumerate(ka_anc):
            tc = n_obs / kp if kp > 0 else np.inf
            xs = s5.ramp_ma(P_a, n_obs, tc, l0_use, th_use)
            Sa = s5.ml_ssr_arma(xs, RHO, chunk=300)
            ptha, _ = s6.profile_theta_fast(Sa)
            _, lrs, _, _ = s5.lr_stats(ptha.reshape(P_a, len(s5.LAM), len(s5.KAP)), n_obs, s5.LAM, s5.KAP)
            q90_a[j] = np.quantile(lrs[:, s5.kidx(kp)], 0.9)
        crit_a = np.interp(s5.KAP, ka_anc, q90_a)[None, :]
        lo_ac, hi_ac, _ = s5.hull(lr_a <= s5.CHI, s5.KAP, k_a)
        lo_aa, hi_aa, _ = s5.hull(lr_a <= crit_a, s5.KAP, k_a)
        out["arma"] = {
            "lam0_hat": float(lam_ha[0]), "theta_hat": th_hat, "kappa_mle": float(k_a[0]),
            "chi2_ci90": [float(lo_ac[0]), float(hi_ac[0])],
            "cal_ci90": [float(lo_aa[0]), float(hi_aa[0])],
            "excludes_no_approach_cal": bool(lo_aa[0] > 1e-9),
        }
    return out


# ================================================================ E1: AMOC (Ditlevsen & Ditlevsen 2023)
def run_e1_amoc():
    log("=== E1: AMOC (Ditlevsen & Ditlevsen 2023, Nat. Commun.) ===")
    rows = [l.split() for l in open(os.path.join(BASE, "amoc_erda.txt"), encoding="utf-8").read().strip().splitlines()[1:]]
    arr = np.array([[float(x) for x in r] for r in rows])
    t, a0, a1, a2 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]

    res = {"static": {}, "dynamic": {}}
    # Static AR(1) intervals on halves and recent 50 years
    for name, y in [
        ("AMOC2_1870_1945", a2[t < 1945.5]),
        ("AMOC2_1945_2020", a2[t >= 1945.5]),
        ("AMOC2_1971_2020", a2[t >= 1971.0]),
        ("AMOC1_1971_2020", a1[t >= 1971.0]),
    ]:
        st = static_ar1_compare(y)
        res["static"][name] = st
        log(f"  Static {name} (n={st['n']}): ols={st['ols_rho']:.3f} mu={st['rho_mu']:.3f} "
            f"norm95=[{st['normal_ci95'][0]:.3f},{st['normal_ci95'][1]:.3f}] "
            f"inv95=[{st['inversion_ci95'][0]:.3f},{st['inversion_ci95'][1]:.3f}] resid_ac1={st['resid_ac1']:+.3f}")

    # Dynamic tipping time on 1870-2020 and 1924-2020 (both raw and linearly detrended)
    def to_year(t0, span, k):
        return float(t0 + span / k) if k > 1e-9 else None

    for name, mask, y_all, det in [
        ("AMOC2_1870_2020_raw", np.ones(len(t), bool), a2, False),
        ("AMOC2_1870_2020_lin", np.ones(len(t), bool), a2, True),
        ("AMOC2_1924_2020_raw", t >= 1924.0, a2, False),
        ("AMOC2_1924_2020_lin", t >= 1924.0, a2, True),
        ("AMOC1_1924_2020_raw", t >= 1924.0, a1, False),
    ]:
        tt, yy = t[mask], y_all[mask]
        if det:
            yy = detrend_linear(yy)
        t0, span = float(tt[0]), float(tt[-1] - tt[0])
        r = single_series_ml_cal(yy, P_cal=1500, do_arma=True)
        r["t0"], r["t_end"], r["span_years"] = t0, float(tt[-1]), span
        r["tc_year_mle"] = to_year(t0, span, r["kappa_mle"])
        r["tc_year_mu"] = to_year(t0, span, r["kappa_mu"])
        r["tc_year_cal_ci90"] = [to_year(t0, span, r["cal_ci90"][1]), to_year(t0, span, r["cal_ci90"][0])]
        r["tc_year_chi2_ci90"] = [to_year(t0, span, r["chi2_ci90"][1]), to_year(t0, span, r["chi2_ci90"][0])]
        r["arma"]["tc_year_mle"] = to_year(t0, span, r["arma"]["kappa_mle"])
        r["arma"]["tc_year_cal_ci90"] = [to_year(t0, span, r["arma"]["cal_ci90"][1]), to_year(t0, span, r["arma"]["cal_ci90"][0])]
        res["dynamic"][name] = r
        y_lo = f"{r['tc_year_cal_ci90'][0]:.1f}" if r['tc_year_cal_ci90'][0] else "inf"
        y_hi = f"{r['tc_year_cal_ci90'][1]:.1f}" if r['tc_year_cal_ci90'][1] else "inf"
        ya_lo = f"{r['arma']['tc_year_cal_ci90'][0]:.1f}" if r['arma']['tc_year_cal_ci90'][0] else "inf"
        ya_hi = f"{r['arma']['tc_year_cal_ci90'][1]:.1f}" if r['arma']['tc_year_cal_ci90'][1] else "inf"
        log(f"  Dynamic {name} (n={r['n_obs']}): AR1 kap_mu={r['kappa_mu']:.3f} cal90=[{r['cal_ci90'][0]:.2f},{r['cal_ci90'][1]:.2f}] "
            f"tc=[{y_lo},{y_hi}] | ARMA th={r['arma']['theta_hat']:+.2f} kap={r['arma']['kappa_mle']:.3f} "
            f"cal90=[{r['arma']['cal_ci90'][0]:.2f},{r['arma']['cal_ci90'][1]:.2f}] tc=[{ya_lo},{ya_hi}]")

    OUT["E1_AMOC"] = res
    save("E1")


# ================================================================ E2: Paleoclimate (Dakos et al. 2008)
def run_e2_paleo():
    log("=== E2: Paleoclimate 8 transitions (Dakos et al. 2008, PNAS) ===")
    by_rec = defaultdict(list)
    with open(os.path.join(BASE, "paleoclimate_transitions.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_rec[row["Record"]].append((float(row["Age"]), float(row["Proxy"])))
    rows = []
    for rec, vals in sorted(by_rec.items()):
        arr = np.array(vals)
        # Ensure chronological (oldest -> youngest: Age decreasing)
        arr = arr[np.argsort(-arr[:, 0])]
        y = detrend_linear(arr[:, 1])
        h = len(y) // 2
        st_early = static_ar1_compare(y[:h])
        st_late = static_ar1_compare(y[h:])
        # Dynamic on full pre-transition (and 80% early-cutoff if len >= 100)
        dyn_full = single_series_ml_cal(y, P_cal=1000, do_arma=False)
        dyn_80 = single_series_ml_cal(y[:int(0.8 * len(y))], P_cal=1000, do_arma=False) if len(y) >= 100 else None
        row = {"record": rec, "n": len(y), "static_early": st_early, "static_late": st_late,
               "dyn_full": dyn_full, "dyn_80pct": dyn_80}
        rows.append(row)
        d80_str = (f"80% cut: kap_mu={dyn_80['kappa_mu']:.2f} cal90=[{dyn_80['cal_ci90'][0]:.2f},{dyn_80['cal_ci90'][1]:.2f}] "
                   f"rej0={dyn_80['excludes_no_approach_cal']}") if dyn_80 else "short"
        log(f"  {rec:30s} n={len(y):4d} | late rho={st_late['ols_rho']:.3f} norm=[{st_late['normal_ci95'][0]:.3f},{st_late['normal_ci95'][1]:.3f}] "
            f"inv=[{st_late['inversion_ci95'][0]:.3f},{st_late['inversion_ci95'][1]:.3f}] | "
            f"full cal90=[{dyn_full['cal_ci90'][0]:.2f},{dyn_full['cal_ci90'][1]:.2f}] rej0={dyn_full['excludes_no_approach_cal']} | {d80_str}")
    OUT["E2_PALEOCLIMATE"] = rows
    save("E2")


# ================================================================ E3: Mediterranean Anoxia Panel (Hennekam et al. 2020)
def build_unit_table(n_obs, P=2000, arma=False):
    if not arma:
        path = f"emp_tab_N1_n{n_obs}_P{P}.npz"
        if os.path.exists(path):
            d = np.load(path)
            med, q90 = d["med"], d["q90"]
        else:
            RHO = s4.ml_grid(n_obs, s5.LAM, s5.KAP)
            med, q90 = np.empty((len(s5.LT), len(s5.KT))), np.empty((len(s5.LT), len(s5.KT)))
            for i, l0 in enumerate(s5.LT):
                for j, kp in enumerate(s5.KT):
                    ssr = s5.unit_ssr(s5.sim_panel(P, [l0], n_obs, kp), RHO, len(s5.LAM)).sum(1)
                    k, lr, _, _ = s5.lr_stats(ssr, n_obs, s5.LAM, s5.KAP)
                    med[i, j], q90[i, j] = np.median(k), np.quantile(lr[:, s5.kidx(kp)], 0.9)
            np.savez(path, med=med, q90=q90)
        class T1:
            def __init__(self):
                self.f = {"med": RegularGridInterpolator((np.log(s5.LT), s5.KT), med),
                          "q90": RegularGridInterpolator((np.log(s5.LT), s5.KT), q90)}
            def ev(self, name, lam, kap):
                la, ka = np.broadcast_arrays(np.log(np.clip(lam, s5.LT[0], s5.LT[-1])), np.clip(kap, s5.KT[0], s5.KT[-1]))
                return self.f[name](np.column_stack([la.ravel(), ka.ravel()])).reshape(la.shape)
        return T1()
    else:
        return s6.ArmaTable1(n_obs=n_obs, P=P)


def run_e3_anoxia():
    log("=== E3: Mediterranean Anoxia Panel (Hennekam et al. 2020, GRL, 13 records / 8 sapropels) ===")
    by_id = defaultdict(list)
    with open(os.path.join(BASE, "anoxia_transitions.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_id[(row["tsid"], row["Core"], row["ID"], float(row["t_transition_start"]))].append(
                (float(row["Age [ka BP]"]), float(row["Mo [ppm]"])))
    # Strictly pre-transition records (Age >= t_transition_start), interpolated to regular 201-pt grid (10 ka span)
    meta, mat_full, mat_80 = [], [], []
    for k, v in sorted(by_id.items()):
        arr = np.array(v)
        arr = arr[np.argsort(-arr[:, 0])]
        pre = arr[arr[:, 0] >= k[3]]
        # Full 10 ka pre-transition -> 201 points (n_obs = 200)
        tg = np.linspace(pre[0, 0], pre[-1, 0], 201)
        y_full = np.interp(-tg, -pre[:, 0], np.log1p(np.maximum(pre[:, 1], 0)))
        # 2000-yr-ahead early cutoff (first 80% of pre-transition span: true kappa = 0.80!) -> 161 points (n_obs = 160)
        t_cut = pre[0, 0] - 0.80 * (pre[0, 0] - pre[-1, 0])
        tg80 = np.linspace(pre[0, 0], t_cut, 161)
        y_80 = np.interp(-tg80, -pre[:, 0], np.log1p(np.maximum(pre[:, 1], 0)))
        meta.append({"tsid": k[0], "core": k[1], "event": k[2], "t_start": k[3], "pre_n": len(pre)})
        mat_full.append(y_full)
        mat_80.append(y_80)
    mat_full = np.array(mat_full)  # (13, 201)
    mat_80 = np.array(mat_80)      # (13, 161)
    # Deduplicated 8 independent events (pick 64PE or longest core per event S1, S3-S9)
    seen = {}
    for idx, m in enumerate(meta):
        ev = m["event"]
        if ev not in seen or m["pre_n"] > meta[seen[ev]]["pre_n"]:
            seen[ev] = idx
    idx8 = sorted(seen.values())

    # 1. Static panel: first half [0:101] vs second half [100:201] (n = 100!)
    n_st = 100
    c_early = sr.c_mu_from_paths(mat_full[:, :101], n_st)
    c_late = sr.c_mu_from_paths(mat_full[:, 100:201], n_st)
    rho_early = np.exp(-c_early / n_st)
    rho_late = np.exp(-c_late / n_st)

    def sign_ci_static(vals, alpha=0.05):
        N = len(vals)
        sv = np.sort(vals)
        j = int(stats.binom.ppf(alpha / 2, N, 0.5))
        return {"N": N, "median": float(np.median(vals)), "ci95": [float(sv[max(j - 1, 0)]), float(sv[min(N - j, N - 1)])]}

    # Also compute Mode + local Tukey on c_late (since S1 has 2 non-slowing records!)
    cs_cal, cm_cal, ct_cal, ch_cal = sr.build_static_cal_curve(n_st, len(c_late), P=600)
    grid_c = np.linspace(-2.0, 45.0, 236)
    c_late_mt = float(sr.inv_cal(sr.tukey_mode_vec(c_late[None, :], grid_c)[0], cs_cal, ct_cal))

    res = {
        "N_all": len(meta), "N_indep_events": len(idx8),
        "static_panel_N13": {
            "early_c": sign_ci_static(c_early), "late_c": sign_ci_static(c_late),
            "early_rho": sign_ci_static(rho_early), "late_rho": sign_ci_static(rho_late),
            "late_c_mode_tukey_cal": c_late_mt,
            "late_rho_mode_tukey_cal": float(np.exp(-c_late_mt / n_st)),
        },
        "static_panel_N8": {
            "early_c": sign_ci_static(c_early[idx8]), "late_c": sign_ci_static(c_late[idx8]),
            "early_rho": sign_ci_static(rho_early[idx8]), "late_rho": sign_ci_static(rho_late[idx8]),
        },
    }
    log(f"  Static N=13: early rho={res['static_panel_N13']['early_rho']['median']:.3f} {res['static_panel_N13']['early_rho']['ci95']} -> "
        f"late rho={res['static_panel_N13']['late_rho']['median']:.3f} {res['static_panel_N13']['late_rho']['ci95']} "
        f"(late c={res['static_panel_N13']['late_c']['median']:.2f}, mode+Tukey c={c_late_mt:.2f})")

    # 2. Dynamic tipping time: full pre-transition (n_obs=200) and 2000-yr-ahead backtest (n_obs=160, true kappa=0.80!)
    res["dynamic"] = {}
    for label, M_arr, true_kap in [("full_pre_transition_n200", mat_full, 1.0), ("ahead_2000yr_cutoff_n160", mat_80, 0.80)]:
        n_obs = M_arr.shape[1] - 1
        RHO = s4.ml_grid(n_obs, s5.LAM, s5.KAP)
        tab1 = build_unit_table(n_obs, P=2000, arma=False)
        tab_ua = build_unit_table(n_obs, P=1000, arma=True)
        # Single-record calibrated LR intervals (how many of the 13 single records can exclude kappa=0?)
        unit_results = []
        ssr_u = s5.unit_ssr(M_arr[None, :, :], RHO, len(s5.LAM))[0]  # (13, L, K)
        k_u, lr_u, lam_ru, lam_hu = s5.lr_stats(ssr_u, n_obs, s5.LAM, s5.KAP)
        crit_u = tab1.ev("q90", lam_ru, s5.KAP[None, :])
        lo_u, hi_u, _ = s5.hull(lr_u <= crit_u, s5.KAP, k_u)
        for i in range(len(meta)):
            unit_results.append({
                "event": meta[i]["event"], "core": meta[i]["core"],
                "kappa_mle": float(k_u[i]), "cal_ci90": [float(lo_u[i]), float(hi_u[i])],
                "excludes_no_approach": bool(lo_u[i] > 1e-9),
            })
        n_single_rej = sum(u["excludes_no_approach"] for u in unit_results)
        med_single_len = float(np.median([u["cal_ci90"][1] - u["cal_ci90"][0] for u in unit_results]))

        # Panel N=13 and N=8: plain sign, ARMA(1,1) sign, and AIC two-group ML (handles S1 non-slowing!)
        blk = {"n_obs": n_obs, "true_kappa_ref": true_kap,
               "single_unit_reject_count": f"{n_single_rej}/{len(meta)}",
               "single_unit_median_ci90_len": med_single_len,
               "units": unit_results}
        for sub_name, sub_idx in [("panel_N13", list(range(len(meta)))), ("panel_N8_indep", idx8)]:
            X = M_arr[sub_idx][None, :, :]  # (1, N, n_obs+1)
            r_plain = s6.sign_eval(X, RHO, tab1, true_kap)
            r_arma = s6.arma_sign_eval(X, RHO, tab_ua, true_kap)
            ll, _, _ = sr.unit_profiles(X, RHO)
            r_aic = sr.pen_two_group_method(ll, true_kap, pen=1.0, B=500)
            blk[sub_name] = {
                "plain_sign": {"kappa": r_plain["median_kappa"], "ci90": [r_plain["median_kappa_lo"], r_plain["median_kappa_hi"]]},
                "arma_sign": {"kappa": r_arma["median_kappa"], "ci90": [r_arma["median_kappa_lo"], r_arma["median_kappa_hi"]]},
                "aic_two_group": {"kappa": r_aic["median_kappa"], "ci90": [r_aic["median_kappa_lo"], r_aic["median_kappa_hi"]], "pi_hat": r_aic["median_pi"]},
            }
            log(f"  Dynamic {label} {sub_name} (single rej {n_single_rej}/13, med len {med_single_len:.2f}): "
                f"plain_sign={r_plain['median_kappa']:.3f} [{r_plain['median_kappa_lo']:.2f},{r_plain['median_kappa_hi']:.2f}] | "
                f"arma_sign={r_arma['median_kappa']:.3f} [{r_arma['median_kappa_lo']:.2f},{r_arma['median_kappa_hi']:.2f}] | "
                f"aic_2g={r_aic['median_kappa']:.3f} [{r_aic['median_kappa_lo']:.2f},{r_aic['median_kappa_hi']:.2f}] (pi={r_aic['median_pi']:.2f})")
        res["dynamic"][label] = blk

    OUT["E3_ANOXIA"] = res
    save("E3")


# ================================================================ E4: Daphnia magna experiment (Drake & Griffen 2010)
def run_e4_daphnia():
    log("=== E4: Daphnia magna extinction experiment (Drake & Griffen 2010, Nature) ===")
    d = np.load(os.path.join(BASE, "daphnia.npz"), allow_pickle=True)
    cols, v, o, g, sk = list(d["columns"]), d["values"], d["episode_offsets"], d["group"], d["source_kind"]

    def extract(grp_name, i0=10, i1=35):
        ii = np.where((sk == "real") & (g == grp_name))[0]
        arr = [np.log1p(v[o[i]:o[i + 1], cols.index("population")][i0:i1].astype(float)) for i in ii if o[i + 1] - o[i] >= i1]
        return np.array(arr)

    # Days 70 to 245 (indices 10..35, 25 weekly observations, strictly before median extinction day 329)
    crit_raw = extract("critical", 10, 35)      # (30, 25)
    ctrl_raw = extract("nc_baseline", 10, 35)   # (25, 25)
    # Cross-sectional mean detrended (preserves low-freq fluctuations!) vs per-unit linear detrended
    crit_cm = crit_raw - crit_raw.mean(0, keepdims=True)
    ctrl_cm = ctrl_raw - ctrl_raw.mean(0, keepdims=True)
    crit_lin = np.array([detrend_linear(r) for r in crit_raw])
    ctrl_lin = np.array([detrend_linear(r) for r in ctrl_raw])

    # Split into early [0:13] (days 70-154, n=12) and late [12:25] (days 154-245, n=12), plus full [0:25] (n=24)
    def panel_static_summary(M, label):
        n = M.shape[1] - 1
        N = M.shape[0]
        c_mu = sr.c_mu_from_paths(M, n)
        rho_mu = np.exp(-c_mu / n)
        # Single-unit average 95% inversion CI width
        b, se = r1.ols(M)
        lo_u, hi_u, acc_u = r1.grid_t_interval(b, se, n)
        lo_u = np.where(acc_u, lo_u, b - 1.96 * se)
        hi_u = np.where(acc_u, hi_u, np.minimum(1.0, b + 1.96 * se))
        med_u_len = float(np.median(hi_u - lo_u))
        # Panel sign CI (95%)
        sv_r = np.sort(rho_mu)
        sv_c = np.sort(c_mu)
        j = int(stats.binom.ppf(0.025, N, 0.5))
        return {
            "label": label, "N": N, "n": n,
            "single_unit_med_inv95_rho_len": med_u_len,
            "panel_rho_median": float(np.median(rho_mu)),
            "panel_rho_sign_ci95": [float(sv_r[max(j - 1, 0)]), float(sv_r[min(N - j, N - 1)])],
            "panel_c_median": float(np.median(c_mu)),
            "panel_c_sign_ci95": [float(sv_c[max(j - 1, 0)]), float(sv_c[min(N - j, N - 1)])],
            "c_mu_units": [float(x) for x in c_mu],
        }

    res = {"detrend_comparison": {}}
    for tag, cr, ct in [("cmean_detrend", crit_cm, ctrl_cm), ("linear_detrend", crit_lin, ctrl_lin)]:
        e_cr = panel_static_summary(cr[:, :13], f"{tag}_crit_early")
        l_cr = panel_static_summary(cr[:, 12:25], f"{tag}_crit_late")
        e_ct = panel_static_summary(ct[:, :13], f"{tag}_ctrl_early")
        l_ct = panel_static_summary(ct[:, 12:25], f"{tag}_ctrl_late")
        f_cr = panel_static_summary(cr, f"{tag}_crit_full24")
        f_ct = panel_static_summary(ct, f"{tag}_ctrl_full24")
        # Paired change delta_rho = rho_late - rho_early across the 30 critical vs 25 control replicates!
        dr_cr = np.exp(-np.array(l_cr["c_mu_units"]) / 12.0) - np.exp(-np.array(e_cr["c_mu_units"]) / 12.0)
        dr_ct = np.exp(-np.array(l_ct["c_mu_units"]) / 12.0) - np.exp(-np.array(e_ct["c_mu_units"]) / 12.0)
        p_mw = float(stats.mannwhitneyu(dr_cr, dr_ct, alternative="greater").pvalue)
        # Drop unit arrays before storing
        for d_item in (e_cr, l_cr, e_ct, l_ct, f_cr, f_ct):
            d_item.pop("c_mu_units", None)
        res["detrend_comparison"][tag] = {
            "crit_early": e_cr, "crit_late": l_cr, "ctrl_early": e_ct, "ctrl_late": l_ct,
            "crit_full24": f_cr, "ctrl_full24": f_ct,
            "med_delta_rho_crit": float(np.median(dr_cr)), "med_delta_rho_ctrl": float(np.median(dr_ct)),
            "mann_whitney_p_crit_gt_ctrl": p_mw,
        }
        log(f"  Daphnia {tag}: crit rho {e_cr['panel_rho_median']:.3f} {e_cr['panel_rho_sign_ci95']} -> "
            f"{l_cr['panel_rho_median']:.3f} {l_cr['panel_rho_sign_ci95']} (single len {l_cr['single_unit_med_inv95_rho_len']:.2f}) | "
            f"ctrl rho {e_ct['panel_rho_median']:.3f} -> {l_ct['panel_rho_median']:.3f} | delta_rho crit={np.median(dr_cr):+.3f} vs ctrl={np.median(dr_ct):+.3f} (p={p_mw:.4f})")

    # Real-data heavy contamination test on full 24-week trajectories (raw log-pop: crit has near-unit-root slowing, ctrl stationary!)
    # Compare pure crit (N=30) vs contaminated panels mixing 33% (15 ctrl) and 40% (20 ctrl) real control replicates!
    n_f = 24
    c_crit_raw = sr.c_mu_from_paths(crit_raw, n_f)
    c_ctrl_raw = sr.c_mu_from_paths(ctrl_raw, n_f)
    grid_c = np.linspace(-2.0, 35.0, 186)
    contam_rows = []
    for m_ctrl, label in [(0, "0% contam (30 crit)"), (15, "33% contam (30 crit + 15 real ctrl)"), (20, "40% contam (30 crit + 20 real ctrl)")]:
        vals = np.concatenate([c_crit_raw, c_ctrl_raw[:m_ctrl]]) if m_ctrl else c_crit_raw.copy()
        N = len(vals)
        cs_cal, cm_cal, ct_cal, ch_cal = sr.build_static_cal_curve(n_f, N, P=600)
        sv = np.sort(vals)
        j = int(stats.binom.ppf(0.025, N, 0.5))
        med_pt = float(np.median(vals))
        med_ci = [float(sv[max(j - 1, 0)]), float(sv[min(N - j, N - 1)])]
        # Bootstrap CIs for mode, mode+Huber, mode+local-Tukey
        B = 400
        vb = vals[rng.integers(0, N, size=(B, N))]
        m_pt = float(sr.inv_cal(sr.kde_mode_vec(vals[None, :], grid_c, bw=2.0)[0], cs_cal, cm_cal))
        t_pt = float(sr.inv_cal(sr.tukey_mode_vec(vals[None, :], grid_c, bw=2.0)[0], cs_cal, ct_cal))
        h_pt = float(sr.inv_cal(sr.huber_mode_vec(vals[None, :], grid_c, bw=2.0)[0], cs_cal, ch_cal))
        m_ci = [float(x) for x in np.quantile(sr.inv_cal(sr.kde_mode_vec(vb, grid_c, bw=2.0), cs_cal, cm_cal), [0.025, 0.975])]
        t_ci = [float(x) for x in np.quantile(sr.inv_cal(sr.tukey_mode_vec(vb, grid_c, bw=2.0), cs_cal, ct_cal), [0.025, 0.975])]
        h_ci = [float(x) for x in np.quantile(sr.inv_cal(sr.huber_mode_vec(vb, grid_c, bw=2.0), cs_cal, ch_cal), [0.025, 0.975])]
        row = {"label": label, "N": N, "median_sign": {"c": med_pt, "ci95": med_ci},
               "mode_cal": {"c": m_pt, "ci95": m_ci}, "mode_huber_cal": {"c": h_pt, "ci95": h_ci},
               "mode_tukey_cal": {"c": t_pt, "ci95": t_ci}}
        contam_rows.append(row)
        log(f"  Daphnia real contam {label}: med={med_pt:.2f} {med_ci} | mode={m_pt:.2f} | m+hub={h_pt:.2f} | m+tuk={t_pt:.2f} {t_ci}")
    res["real_contamination_test"] = contam_rows
    OUT["E4_DAPHNIA"] = res
    save("E4")


if __name__ == "__main__":
    parts = sys.argv[1:] or ["E1", "E2", "E3", "E4"]
    dispatch = {"E1": run_e1_amoc, "E2": run_e2_paleo, "E3": run_e3_anoxia, "E4": run_e4_daphnia}
    for p in parts:
        dispatch[p]()
    log("all empirical analyses done")
