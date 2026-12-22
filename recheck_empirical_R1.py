"""Independent empirical audit & leak-fix script for R1 (does not modify any original files).

Outputs:
  - empirical_checked_R1.json

Checks performed:
  1. E3 (Mediterranean marine anoxia, Hennekam et al. 2020):
     - Fixes 2 ka-ahead backtest interpolation leakage: strictly truncates raw records at
       Age >= t_transition_start + 2.0 BEFORE interpolating to 161 points (n_obs = 160)
       within the retained observed span.
     - Deduplicates N=8 independent events by retained point count (pre_cut_n).
     - Recomputes single-record, N=13, and N=8 results (plain_sign, arma_sign, aic_two_group),
       reusing existing cached tables (emp_tab_N1_n160_P2000.npz, emp_tab_N1_n200_P2000.npz,
       table6_arma_N1_n160_P1000.npz, table6_arma_N1_n200_P1000.npz).
     - Audits sign-test ties, acceptance-set contiguity (holes), empty acceptance sets
       (some_acc=False hull fallback), ARMA theta boundary clipping, and AIC pi_hat bounds
       for both n_obs=160 (old leaky vs new strict) and n_obs=200 (full pre-transition).
  2. E4 (Daphnia magna, Drake & Griffen 2010):
     - Audits exact calendar days, 10-day spacing anomalies, boundary overlap at Day 154,
       early extinctions (pop == 0 inside slice 10:35), and the 5 excluded control_extinct replicates.
     - Compares cmean_detrend vs linear_full_then_split (original) vs linear_per_window
       (separate linear fit per window, no look-ahead) vs raw_no_detrend, on both [10:35]
       and non-overlapping [10:36], plus sensitivity checks (N=27 strictly pre-extinction
       critical replicates; N=30 all controls; raw contamination test boundary diagnostics).
  3. E1 (AMOC, Ditlevsen & Ditlevsen 2023) & E2 (Paleoclimate, Dakos et al. 2008):
     - E1: checks t >= 1924.0 vs t > 1924.0 indexing, static halves raw vs per-half linear
       detrended, and KAP[-1] = 0.9875 lower-year floor.
     - E2: checks look-ahead linear detrending in 80% early-cutoff backtest (reusing cached
       emp_tab_N1_n*_P1000.npz tables), unequal spacing / duplicate ages / age-fraction mismatch
       at 80% point cutoff, static_late ols_rho > 1 CI fallback bug, and residual AC1.
"""
import csv
import json
import os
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

ROOT = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(ROOT, "empirical_data")
OUT_JSON = os.path.join(ROOT, "empirical_checked_R1.json")
SEED = 20261228
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def detrend_linear(y):
    t = np.arange(len(y), dtype=float)
    coef = np.polyfit(t, y, 1)
    return y - np.polyval(coef, t)


def load_cached_t1(n_obs, P):
    path = os.path.join(ROOT, f"emp_tab_N1_n{n_obs}_P{P}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Expected cached table not found: {path}")
    d = np.load(path)
    med, q90 = d["med"], d["q90"]

    class CachedT1:
        def __init__(self):
            self.path = path
            self.f = {
                "med": RegularGridInterpolator((np.log(s5.LT), s5.KT), med),
                "q90": RegularGridInterpolator((np.log(s5.LT), s5.KT), q90),
            }

        def ev(self, name, lam, kap):
            la, ka = np.broadcast_arrays(
                np.log(np.clip(lam, s5.LT[0], s5.LT[-1])),
                np.clip(kap, s5.KT[0], s5.KT[-1]),
            )
            return self.f[name](np.column_stack([la.ravel(), ka.ravel()])).reshape(la.shape)

    return CachedT1()


def load_cached_arma_t1(n_obs, P):
    path = os.path.join(ROOT, f"table6_arma_N1_n{n_obs}_P{P}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Expected cached ARMA table not found: {path}")
    med = np.load(path)["med"]

    class CachedArmaT1:
        def __init__(self):
            self.path = path
            self.f = RegularGridInterpolator((np.log(s6.LT_UA), s6.TH_UA, s6.KT_UA), med)

        def ev(self, lam, th, kap):
            la, th_, ka = np.broadcast_arrays(
                np.log(np.clip(lam, s6.LT_UA[0], s6.LT_UA[-1])),
                np.clip(th, s6.TH_UA[0], s6.TH_UA[-1]),
                np.clip(kap, s6.KT_UA[0], s6.KT_UA[-1]),
            )
            return self.f(np.column_stack([la.ravel(), th_.ravel(), ka.ravel()])).reshape(la.shape)

    return CachedArmaT1()


def sign_diagnostics(X, RHO, tab, true_kap, arma=False):
    """Run sign-test inversion and expose full diagnostics for ties, holes, and empty acceptance sets."""
    N = X.shape[1]
    if not arma:
        su = s5.unit_ssr(X, RHO, len(s5.LAM))
        k_i, _, lam_r, _ = s5.lr_stats(su.reshape(N, len(s5.LAM), -1), 1, s5.LAM, s5.KAP)
        med_i = tab.ev("med", lam_r, s5.KAP[None, :])
        th_hat_units = None
    else:
        k_i, lam_r, th_r = s6.arma_unit_fit(X.reshape(N, -1), RHO)
        med_i = tab.ev(lam_r, th_r, s5.KAP[None, :])
        th_hat_units = [float(th_r[u, s5.kidx(k_i[u])]) for u in range(N)]

    below = (k_i[:, None] < med_i - 1e-9).sum(0)
    aob = (k_i[:, None] <= med_i + 1e-9).sum(0)
    ties = aob - below
    j = int(stats.binom.ppf(0.05, N, 0.5))
    acc = (aob >= j) & (below <= N - j)
    mid = 0.5 * (below + aob)
    dist = np.abs(mid - N / 2.0)
    min_dist = float(dist.min())
    tied_idx = np.where(np.abs(dist - min_dist) < 1e-12)[0]
    all_mid_lt_half = bool((mid < N / 2.0).all())
    k_pt_orig = float(s5.KAP[-1]) if all_mid_lt_half else float(s5.KAP[int(np.argmin(dist))])
    k_pt_tie_mid = float(s5.KAP[-1]) if all_mid_lt_half else float(0.5 * (s5.KAP[tied_idx[0]] + s5.KAP[tied_idx[-1]]))

    lo, hi, some = s5.hull(acc[None, :], s5.KAP, np.array([k_pt_orig]))
    acc_idx = np.where(acc)[0]
    has_hole = bool(len(acc_idx) > 0 and (acc_idx[-1] - acc_idx[0] + 1 != len(acc_idx)))
    # Direction when empty acceptance set
    empty_reason = None
    if not bool(some[0]):
        if bool((aob < j).all()):
            empty_reason = "all_below_j_rejected_from_below_above_grid_ceiling"
        elif bool((below > N - j).all()):
            empty_reason = "all_above_N_minus_j_rejected_from_above"
        else:
            empty_reason = "mixed_empty"

    out = {
        "N": int(N),
        "j_binom_005": int(j),
        "kappa_pt_orig_argmin": k_pt_orig,
        "kappa_pt_tie_midpoint": k_pt_tie_mid,
        "hull_ci90": [float(lo[0]), float(hi[0])],
        "some_acc": bool(some[0]),
        "n_acc_grid": int(acc.sum()),
        "n_grid_total": int(len(s5.KAP)),
        "has_hole_in_acc": has_hole,
        "empty_acc_reason": empty_reason,
        "covers_true_kap_ref": bool(acc[s5.kidx(true_kap)]),
        "all_mid_lt_half": all_mid_lt_half,
        "min_abs_mid_minus_halfN": min_dist,
        "n_tied_argmin_kappas": int(len(tied_idx)),
        "tied_argmin_kappa_range": [float(s5.KAP[tied_idx[0]]), float(s5.KAP[tied_idx[-1]])],
        "max_ties_at_any_kappa": int(ties.max()),
        "at_kappa_0": {
            "below": int(below[0]),
            "at_or_below": int(aob[0]),
            "ties": int(ties[0]),
            "mid": float(mid[0]),
            "acc": bool(acc[0]),
        },
        "at_kappa_080": {
            "below": int(below[s5.kidx(0.80)]),
            "at_or_below": int(aob[s5.kidx(0.80)]),
            "ties": int(ties[s5.kidx(0.80)]),
            "mid": float(mid[s5.kidx(0.80)]),
            "acc": bool(acc[s5.kidx(0.80)]),
        },
        "at_kappa_max": {
            "below": int(below[-1]),
            "at_or_below": int(aob[-1]),
            "ties": int(ties[-1]),
            "mid": float(mid[-1]),
            "acc": bool(acc[-1]),
        },
        "unit_kappa_mles": [float(x) for x in k_i],
        "n_units_kappa_eq_0": int((k_i <= 1e-9).sum()),
        "n_units_kappa_eq_max": int((k_i >= s5.KAP[-1] - 1e-9).sum()),
    }
    if th_hat_units is not None:
        out["unit_theta_hats"] = th_hat_units
        out["n_units_theta_at_lower_bound_m06"] = int(sum(th <= -0.599 for th in th_hat_units))
        out["n_units_theta_below_table_clip_m04"] = int(sum(th < -0.400 for th in th_hat_units))
    return out


# ==============================================================================
# 1. E3: Mediterranean Anoxia (Hennekam et al. 2020)
# ==============================================================================
def check_e3():
    log("=== Checking E3: Mediterranean Anoxia (strict 2 ka truncation + sign/hull audit) ===")
    by_id = defaultdict(list)
    with open(os.path.join(BASE, "anoxia_transitions.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_id[(row["tsid"], row["Core"], row["ID"], float(row["t_transition_start"]))].append(
                (float(row["Age [ka BP]"]), float(row["Mo [ppm]"]))
            )

    records_meta = []
    mat_full, mat_80_old_leaky, mat_80_strict = [], [], []
    for k, v in sorted(by_id.items()):
        arr = np.array(v, dtype=float)
        arr = arr[np.argsort(-arr[:, 0])]  # oldest -> youngest (Age decreasing)
        t_start = k[3]

        # Full pre-transition: Age >= t_transition_start
        pre = arr[arr[:, 0] >= t_start]
        tg_full = np.linspace(pre[0, 0], pre[-1, 0], 201)
        y_full = np.interp(-tg_full, -pre[:, 0], np.log1p(np.maximum(pre[:, 1], 0.0)))

        # Original (leaky) 2ka-ahead interpolation
        t_cut_old = pre[0, 0] - 0.80 * (pre[0, 0] - pre[-1, 0])
        tg80_old = np.linspace(pre[0, 0], t_cut_old, 161)
        y_80_old = np.interp(-tg80_old, -pre[:, 0], np.log1p(np.maximum(pre[:, 1], 0.0)))

        # Fixed (strict, leak-free): truncate raw Age >= t_transition_start + 2.0 FIRST,
        # then interpolate within retained observed span [pre_cut[0,0], pre_cut[-1,0]] to 161 pts.
        pre_cut = arr[arr[:, 0] >= t_start + 2.0]
        tg80_strict = np.linspace(pre_cut[0, 0], pre_cut[-1, 0], 161)
        y_80_strict = np.interp(-tg80_strict, -pre_cut[:, 0], np.log1p(np.maximum(pre_cut[:, 1], 0.0)))

        leaked_into_2ka = bool(t_cut_old < pre_cut[-1, 0])
        span_full = float(pre[0, 0] - pre[-1, 0])
        span_cut = float(pre_cut[0, 0] - pre_cut[-1, 0])
        kappa_true_strict = float(span_cut / (pre_cut[0, 0] - t_start))

        records_meta.append({
            "tsid": k[0],
            "core": k[1],
            "event": k[2],
            "t_transition_start": float(t_start),
            "pre_n": int(len(pre)),
            "pre_cut_n": int(len(pre_cut)),
            "age_full_range_ka": [float(pre[0, 0]), float(pre[-1, 0])],
            "age_cut_range_ka": [float(pre_cut[0, 0]), float(pre_cut[-1, 0])],
            "span_full_ka": span_full,
            "span_cut_ka": span_cut,
            "t_cut_old_ka": float(t_cut_old),
            "t_start_plus_2_ka": float(t_start + 2.0),
            "old_leaked_below_youngest_retained": leaked_into_2ka,
            "kappa_true_strict": kappa_true_strict,
            "max_abs_diff_old_vs_strict": float(np.max(np.abs(y_80_old - y_80_strict))),
            "endpoint_diff_old_minus_strict": float(y_80_old[-1] - y_80_strict[-1]),
        })
        mat_full.append(y_full)
        mat_80_old_leaky.append(y_80_old)
        mat_80_strict.append(y_80_strict)

    mat_full = np.array(mat_full)
    mat_80_old_leaky = np.array(mat_80_old_leaky)
    mat_80_strict = np.array(mat_80_strict)

    # N=8 selection: by pre_n (full) vs by pre_cut_n (strict 2 ka)
    seen_full, seen_cut = {}, {}
    for i, m in enumerate(records_meta):
        ev = m["event"]
        if ev not in seen_full or m["pre_n"] > records_meta[seen_full[ev]]["pre_n"]:
            seen_full[ev] = i
        if ev not in seen_cut or m["pre_cut_n"] > records_meta[seen_cut[ev]]["pre_cut_n"]:
            seen_cut[ev] = i
    idx8_full = sorted(seen_full.values())
    idx8_cut = sorted(seen_cut.values())

    # Load cached tables (no rebuilding)
    RHO160 = s4.ml_grid(160, s5.LAM, s5.KAP)
    tab1_160 = load_cached_t1(160, P=2000)
    tab_ua_160 = load_cached_arma_t1(160, P=1000)

    RHO200 = s4.ml_grid(200, s5.LAM, s5.KAP)
    tab1_200 = load_cached_t1(200, P=2000)
    tab_ua_200 = load_cached_arma_t1(200, P=1000)

    def eval_dynamic_block(M_arr, RHO, tab1, tab_ua, n_obs, true_kap, idx8):
        # Single-record AR(1) calibrated LR + ARMA(1,1) unit MLE/theta
        ssr_u = s5.unit_ssr(M_arr[None, :, :], RHO, len(s5.LAM))[0]
        k_u, lr_u, lam_ru, lam_hu = s5.lr_stats(ssr_u, n_obs, s5.LAM, s5.KAP)
        crit_u = tab1.ev("q90", lam_ru, s5.KAP[None, :])
        lo_u, hi_u, some_u = s5.hull(lr_u <= crit_u, s5.KAP, k_u)
        k_ua, lam_rua, th_rua = s6.arma_unit_fit(M_arr, RHO)

        units = []
        for i, m in enumerate(records_meta):
            th_h = float(th_rua[i, s5.kidx(k_ua[i])])
            units.append({
                "tsid": m["tsid"],
                "event": m["event"],
                "core": m["core"],
                "in_N8": bool(i in idx8),
                "pre_cut_n": m["pre_cut_n"],
                "ar1_lam0_hat": float(lam_hu[i]),
                "ar1_kappa_mle": float(k_u[i]),
                "ar1_cal_ci90": [float(lo_u[i]), float(hi_u[i])],
                "ar1_some_acc": bool(some_u[i]),
                "ar1_excludes_no_approach": bool(lo_u[i] > 1e-9),
                "arma_kappa_mle": float(k_ua[i]),
                "arma_theta_hat": th_h,
            })

        n_rej_13 = sum(u["ar1_excludes_no_approach"] for u in units)
        n_rej_8 = sum(u["ar1_excludes_no_approach"] for u in units if u["in_N8"])
        med_len_13 = float(np.median([u["ar1_cal_ci90"][1] - u["ar1_cal_ci90"][0] for u in units]))
        med_len_8 = float(np.median([u["ar1_cal_ci90"][1] - u["ar1_cal_ci90"][0] for u in units if u["in_N8"]]))

        blk = {
            "n_obs": int(n_obs),
            "true_kappa_ref": float(true_kap),
            "single_unit_reject_count_N13": f"{n_rej_13}/13",
            "single_unit_reject_count_N8": f"{n_rej_8}/8",
            "single_unit_median_ci90_len_N13": med_len_13,
            "single_unit_median_ci90_len_N8": med_len_8,
            "units": units,
        }

        sr.rng = np.random.default_rng(SEED)
        for sub_name, sub_idx in [("panel_N13", list(range(len(records_meta)))), ("panel_N8_indep", idx8)]:
            X = M_arr[sub_idx][None, :, :]
            d_plain = sign_diagnostics(X, RHO, tab1, true_kap, arma=False)
            d_arma = sign_diagnostics(X, RHO, tab_ua, true_kap, arma=True)
            ll, _, _ = sr.unit_profiles(X, RHO)
            r_aic = sr.pen_two_group_method(ll, true_kap, pen=1.0, B=500)
            blk[sub_name] = {
                "plain_sign": d_plain,
                "arma_sign": d_arma,
                "aic_two_group": {
                    "kappa": float(r_aic["median_kappa"]),
                    "ci90": [float(r_aic["median_kappa_lo"]), float(r_aic["median_kappa_hi"])],
                    "pi_hat": float(r_aic["median_pi"]),
                    "pi_at_lower_bound_035": bool(r_aic["median_pi"] <= 0.35 + 1e-9),
                },
            }
            log(
                f"  E3 n={n_obs} {sub_name}: plain={d_plain['kappa_pt_orig_argmin']:.4f} "
                f"(tie_mid={d_plain['kappa_pt_tie_midpoint']:.4f}, ties={d_plain['n_tied_argmin_kappas']}) "
                f"hull={d_plain['hull_ci90']} acc={d_plain['n_acc_grid']}/80 | "
                f"arma={d_arma['kappa_pt_orig_argmin']:.4f} (tie_mid={d_arma['kappa_pt_tie_midpoint']:.4f}, ties={d_arma['n_tied_argmin_kappas']}) "
                f"hull={d_arma['hull_ci90']} acc={d_arma['n_acc_grid']}/80 | "
                f"aic2g={r_aic['median_kappa']:.4f} [{r_aic['median_kappa_lo']:.4f},{r_aic['median_kappa_hi']:.4f}] pi={r_aic['median_pi']:.2f}"
            )
        return blk

    return {
        "cache_files_reused": [
            "emp_tab_N1_n160_P2000.npz",
            "table6_arma_N1_n160_P1000.npz",
            "emp_tab_N1_n200_P2000.npz",
            "table6_arma_N1_n200_P1000.npz",
        ],
        "n_records_leaked_in_original_2ka": int(sum(m["old_leaked_below_youngest_retained"] for m in records_meta)),
        "idx8_by_full_pre_n": idx8_full,
        "idx8_by_strict_pre_cut_n": idx8_cut,
        "idx8_selection_identical": bool(idx8_full == idx8_cut),
        "N8_selected_records": [
            {"event": records_meta[i]["event"], "core": records_meta[i]["core"],
             "pre_n": records_meta[i]["pre_n"], "pre_cut_n": records_meta[i]["pre_cut_n"]}
            for i in idx8_cut
        ],
        "records_metadata": records_meta,
        "ahead_2ka_strict_fixed_n160": eval_dynamic_block(mat_80_strict, RHO160, tab1_160, tab_ua_160, 160, 0.80, idx8_cut),
        "ahead_2ka_original_leaky_n160": eval_dynamic_block(mat_80_old_leaky, RHO160, tab1_160, tab_ua_160, 160, 0.80, idx8_full),
        "full_pre_transition_n200_audit": eval_dynamic_block(mat_full, RHO200, tab1_200, tab_ua_200, 200, 1.0, idx8_full),
    }


# ==============================================================================
# 2. E4: Daphnia magna (Drake & Griffen 2010)
# ==============================================================================
def check_e4():
    log("=== Checking E4: Daphnia magna (actual dates, early extinctions, per-window linear detrending) ===")
    d = np.load(os.path.join(BASE, "daphnia.npz"), allow_pickle=True)
    cols, v, o, g, sk = list(d["columns"]), d["values"], d["episode_offsets"], d["group"], d["source_kind"]
    ti, pi, rdi = cols.index("time"), cols.index("population"), cols.index("rel_distance_to_crit")

    # Audit dates, spacing, and extinctions across all real groups
    group_audit = {}
    for grp in ["critical", "nc_baseline", "control_extinct"]:
        ii = np.where((sk == "real") & (g == grp))[0]
        ref_t = v[o[ii[0]]:o[ii[0] + 1], ti][10:35]
        diff_time_eps = []
        ext_in_10_35 = []
        ext_in_10_36 = []
        ext_days_all = []
        for i in ii:
            ep = v[o[i]:o[i + 1]]
            ep_id = int(ep[0, 0])
            t_seg = ep[10:35, ti]
            if not np.allclose(t_seg, ref_t):
                diff_time_eps.append({
                    "episode_id": ep_id,
                    "day_idx10": float(t_seg[0]),
                    "day_idx22": float(t_seg[12]),
                    "day_idx34": float(t_seg[-1]),
                    "unique_dt_in_10_35": [float(x) for x in np.unique(np.diff(t_seg))],
                })
            zeros = np.where(ep[:, pi] == 0)[0]
            if len(zeros):
                z0 = int(zeros[0])
                ext_days_all.append(float(ep[z0, ti]))
                if z0 < 35:
                    ext_in_10_35.append({"episode_id": ep_id, "idx": z0, "day": float(ep[z0, ti])})
                if z0 < 36:
                    ext_in_10_36.append({"episode_id": ep_id, "idx": z0, "day": float(ep[z0, ti])})
        group_audit[grp] = {
            "N_real": int(len(ii)),
            "standard_days_idx10_22_34_35": [
                float(ref_t[0]), float(ref_t[12]), float(ref_t[-1]),
                float(v[o[ii[0]] + 35, ti]),
            ],
            "unique_day_idx10": sorted(set(float(v[o[i] + 10, ti]) for i in ii)),
            "unique_day_idx22": sorted(set(float(v[o[i] + 22, ti]) for i in ii)),
            "unique_day_idx34": sorted(set(float(v[o[i] + 34, ti]) for i in ii)),
            "unique_day_idx35": sorted(set(float(v[o[i] + 35, ti]) for i in ii)),
            "n_episodes_with_10day_gap_in_10_35": int(len(diff_time_eps)),
            "episodes_with_nonstandard_grid": diff_time_eps,
            "n_extinct_ever": int(len(ext_days_all)),
            "extinction_day_min_med_max": (
                [float(min(ext_days_all)), float(np.median(ext_days_all)), float(max(ext_days_all))]
                if ext_days_all else None
            ),
            "extinct_inside_10_35": ext_in_10_35,
            "extinct_inside_10_36": ext_in_10_36,
        }

    def extract(grp_name, i0=10, i1=35, exclude_extinct_in_window=False):
        ii = np.where((sk == "real") & (g == grp_name))[0]
        arr = []
        for i in ii:
            ep = v[o[i]:o[i + 1]]
            if len(ep) < i1:
                continue
            seg = ep[i0:i1, pi].astype(float)
            if exclude_extinct_in_window and np.any(seg == 0):
                continue
            arr.append(np.log1p(seg))
        return np.array(arr)

    def panel_static_summary(M):
        n = M.shape[1] - 1
        N = M.shape[0]
        c_mu = sr.c_mu_from_paths(M, n)
        rho_mu = np.exp(-c_mu / n)
        b, se = r1.ols(M)
        lo_u, hi_u, acc_u = r1.grid_t_interval(b, se, n)
        lo_u = np.where(acc_u, lo_u, b - 1.96 * se)
        hi_u = np.where(acc_u, hi_u, np.minimum(1.0, b + 1.96 * se))
        sv_r, sv_c = np.sort(rho_mu), np.sort(c_mu)
        j = int(stats.binom.ppf(0.025, N, 0.5))
        ci_r = [float(sv_r[max(j - 1, 0)]), float(sv_r[min(N - j, N - 1)])]
        ci_c = [float(sv_c[max(j - 1, 0)]), float(sv_c[min(N - j, N - 1)])]
        return {
            "N": int(N),
            "n": int(n),
            "ols_rho_median": float(np.median(b)),
            "single_unit_med_inv95_rho_len": float(np.median(hi_u - lo_u)),
            "panel_rho_median": float(np.median(rho_mu)),
            "panel_rho_sign_ci95": ci_r,
            "panel_rho_sign_ci95_len": float(ci_r[1] - ci_r[0]),
            "panel_c_median": float(np.median(c_mu)),
            "panel_c_sign_ci95": ci_c,
            "frac_rho_mu_at_1": float((rho_mu >= 1.0 - 1e-9).mean()),
            "_rho_units": rho_mu,
        }

    def compare_pair(ce, cl, te, tl, label):
        e_cr, l_cr = panel_static_summary(ce), panel_static_summary(cl)
        e_ct, l_ct = panel_static_summary(te), panel_static_summary(tl)
        dr_cr = l_cr.pop("_rho_units") - e_cr.pop("_rho_units")
        dr_ct = l_ct.pop("_rho_units") - e_ct.pop("_rho_units")
        p_mw = float(stats.mannwhitneyu(dr_cr, dr_ct, alternative="greater").pvalue)
        p_wilc_cr = float(stats.wilcoxon(dr_cr, alternative="greater").pvalue)
        log(
            f"  E4 {label}: CRIT {e_cr['panel_rho_median']:.3f} {np.round(e_cr['panel_rho_sign_ci95'],3).tolist()} -> "
            f"{l_cr['panel_rho_median']:.3f} {np.round(l_cr['panel_rho_sign_ci95'],3).tolist()} | "
            f"CTRL {e_ct['panel_rho_median']:.3f} -> {l_ct['panel_rho_median']:.3f} | "
            f"dr_med crit={np.median(dr_cr):+.3f} vs ctrl={np.median(dr_ct):+.3f} (MW p={p_mw:.4f})"
        )
        return {
            "crit_early": e_cr,
            "crit_late": l_cr,
            "ctrl_early": e_ct,
            "ctrl_late": l_ct,
            "med_delta_rho_crit": float(np.median(dr_cr)),
            "mean_delta_rho_crit": float(np.mean(dr_cr)),
            "med_delta_rho_ctrl": float(np.median(dr_ct)),
            "mean_delta_rho_ctrl": float(np.mean(dr_ct)),
            "mann_whitney_p_crit_gt_ctrl": p_mw,
            "wilcoxon_p_crit_gt_0": p_wilc_cr,
        }

    # Main slice 10:35 (Days 70..238/241; early [0:13] Days 70-154, late [12:25] Days 154-238/241, overlapping at Day 154)
    crit_25 = extract("critical", 10, 35)
    ctrl_25 = extract("nc_baseline", 10, 35)
    crit_25_cm = crit_25 - crit_25.mean(0, keepdims=True)
    ctrl_25_cm = ctrl_25 - ctrl_25.mean(0, keepdims=True)
    crit_25_lf = np.array([detrend_linear(r) for r in crit_25])
    ctrl_25_lf = np.array([detrend_linear(r) for r in ctrl_25])
    crit_25_le = np.array([detrend_linear(r) for r in crit_25[:, :13]])
    crit_25_ll = np.array([detrend_linear(r) for r in crit_25[:, 12:25]])
    ctrl_25_le = np.array([detrend_linear(r) for r in ctrl_25[:, :13]])
    ctrl_25_ll = np.array([detrend_linear(r) for r in ctrl_25[:, 12:25]])

    comp_10_35 = {
        "cmean_detrend": compare_pair(crit_25_cm[:, :13], crit_25_cm[:, 12:25], ctrl_25_cm[:, :13], ctrl_25_cm[:, 12:25], "10:35 cmean"),
        "linear_full_then_split_original": compare_pair(crit_25_lf[:, :13], crit_25_lf[:, 12:25], ctrl_25_lf[:, :13], ctrl_25_lf[:, 12:25], "10:35 lin_full"),
        "linear_per_window_control": compare_pair(crit_25_le, crit_25_ll, ctrl_25_le, ctrl_25_ll, "10:35 lin_per_win"),
        "raw_no_detrend": compare_pair(crit_25[:, :13], crit_25[:, 12:25], ctrl_25[:, :13], ctrl_25[:, 12:25], "10:35 raw"),
    }

    # Non-overlapping slice 10:36 (early [0:13] Days 70-154 n=12, late [13:26] Days 161-245/248 n=12)
    crit_26 = extract("critical", 10, 36)
    ctrl_26 = extract("nc_baseline", 10, 36)
    crit_26_cm = crit_26 - crit_26.mean(0, keepdims=True)
    ctrl_26_cm = ctrl_26 - ctrl_26.mean(0, keepdims=True)
    crit_26_lf = np.array([detrend_linear(r) for r in crit_26])
    ctrl_26_lf = np.array([detrend_linear(r) for r in ctrl_26])
    crit_26_le = np.array([detrend_linear(r) for r in crit_26[:, :13]])
    crit_26_ll = np.array([detrend_linear(r) for r in crit_26[:, 13:26]])
    ctrl_26_le = np.array([detrend_linear(r) for r in ctrl_26[:, :13]])
    ctrl_26_ll = np.array([detrend_linear(r) for r in ctrl_26[:, 13:26]])

    comp_10_36_nonoverlap = {
        "cmean_detrend": compare_pair(crit_26_cm[:, :13], crit_26_cm[:, 13:26], ctrl_26_cm[:, :13], ctrl_26_cm[:, 13:26], "10:36 nonov cmean"),
        "linear_full_then_split": compare_pair(crit_26_lf[:, :13], crit_26_lf[:, 13:26], ctrl_26_lf[:, :13], ctrl_26_lf[:, 13:26], "10:36 nonov lin_full"),
        "linear_per_window": compare_pair(crit_26_le, crit_26_ll, ctrl_26_le, ctrl_26_ll, "10:36 nonov lin_per_win"),
    }

    # Sensitivity A: Exclude 3 critical replicates that hit pop==0 inside [10:35] -> N=27 strictly pre-extinction
    crit_27 = extract("critical", 10, 35, exclude_extinct_in_window=True)
    crit_27_cm = crit_27 - crit_27.mean(0, keepdims=True)
    crit_27_le = np.array([detrend_linear(r) for r in crit_27[:, :13]])
    crit_27_ll = np.array([detrend_linear(r) for r in crit_27[:, 12:25]])
    sens_pre_extinct_N27 = {
        "cmean_detrend": compare_pair(crit_27_cm[:, :13], crit_27_cm[:, 12:25], ctrl_25_cm[:, :13], ctrl_25_cm[:, 12:25], "N27 pre-ext cmean"),
        "linear_per_window": compare_pair(crit_27_le, crit_27_ll, ctrl_25_le, ctrl_25_ll, "N27 pre-ext lin_per_win"),
    }

    # Sensitivity B: Include all 30 controls (25 nc_baseline + 5 control_extinct)
    ctrl_all30 = np.vstack([ctrl_25, extract("control_extinct", 10, 35)])
    ctrl_all30_cm = ctrl_all30 - ctrl_all30.mean(0, keepdims=True)
    ctrl_all30_le = np.array([detrend_linear(r) for r in ctrl_all30[:, :13]])
    ctrl_all30_ll = np.array([detrend_linear(r) for r in ctrl_all30[:, 12:25]])
    sens_all30_controls = {
        "cmean_detrend": compare_pair(crit_25_cm[:, :13], crit_25_cm[:, 12:25], ctrl_all30_cm[:, :13], ctrl_all30_cm[:, 12:25], "all30 ctrl cmean"),
        "linear_per_window": compare_pair(crit_25_le, crit_25_ll, ctrl_all30_le, ctrl_all30_ll, "all30 ctrl lin_per_win"),
    }

    # Contamination test diagnostic (why original raw n=24 gave c=0.0 for every estimator)
    c_crit_raw24 = sr.c_mu_from_paths(crit_25, 24)
    c_ctrl_raw24 = sr.c_mu_from_paths(ctrl_25, 24)
    contam_diag = {
        "n_obs": 24,
        "crit_raw_c_mu_quantiles_0_25_50_75_100": [float(x) for x in np.quantile(c_crit_raw24, [0, 0.25, 0.5, 0.75, 1.0])],
        "crit_raw_frac_c_eq_0": float((c_crit_raw24 <= 1e-9).mean()),
        "ctrl_raw_c_mu_quantiles_0_25_50_75_100": [float(x) for x in np.quantile(c_ctrl_raw24, [0, 0.25, 0.5, 0.75, 1.0])],
        "ctrl_raw_frac_c_eq_0": float((c_ctrl_raw24 <= 1e-9).mean()),
    }

    return {
        "group_and_date_audit": group_audit,
        "slice_10_35_days_70_to_238_overlap_at_154": comp_10_35,
        "slice_10_36_days_70_to_245_nonoverlapping": comp_10_36_nonoverlap,
        "sensitivity_strict_pre_extinction_N27_crit": sens_pre_extinct_N27,
        "sensitivity_all_30_controls_incl_5_extinct": sens_all30_controls,
        "raw_contamination_test_diagnostic": contam_diag,
    }


# ==============================================================================
# 3. E1 (AMOC) & E2 (Paleoclimate) Quick Methodology Check
# ==============================================================================
def check_e1():
    log("=== Checking E1: AMOC definitions & boundary checks ===")
    rows = [l.split() for l in open(os.path.join(BASE, "amoc_erda.txt"), encoding="utf-8").read().strip().splitlines()[1:]]
    arr = np.array([[float(x) for x in r] for r in rows])
    t, a1, a2 = arr[:, 0], arr[:, 2], arr[:, 3]

    # Static halves: raw vs per-half linear detrended
    static_check = {}
    for name, y in [
        ("AMOC2_1870_1945_raw", a2[t < 1945.5]),
        ("AMOC2_1870_1945_lin", detrend_linear(a2[t < 1945.5])),
        ("AMOC2_1945_2020_raw", a2[t >= 1945.5]),
        ("AMOC2_1945_2020_lin", detrend_linear(a2[t >= 1945.5])),
    ]:
        n = len(y) - 1
        b, se = r1.ols(y[None, :])
        lo, hi, acc = r1.grid_t_interval(b, se, n)
        mu = r1.median_unbiased(b, n)
        static_check[name] = {
            "n": int(n),
            "ols_rho": float(b[0]),
            "rho_mu": float(mu[0]),
            "inv_ci95": [float(lo[0]), float(hi[0])],
        }

    # Dynamic: compare t >= 1924.0 (includes Dec 1923, n_obs=1164) vs t > 1924.0 (Jan 1924..Dec 2020, n_obs=1163)
    # Using cached n=1164 table for calibrated CI on n_obs=1164 and direct chi2 LR comparison for n_obs=1163
    tab1164 = load_cached_t1(1164, P=1500)
    dyn_check = {}
    for label, mask, y_all, det in [
        ("AMOC2_t_ge_1924_raw", t >= 1924.0, a2, False),
        ("AMOC2_t_gt_1924_raw", t > 1924.0, a2, False),
        ("AMOC2_t_ge_1924_lin", t >= 1924.0, a2, True),
        ("AMOC2_t_gt_1924_lin", t > 1924.0, a2, True),
        ("AMOC1_t_ge_1924_raw", t >= 1924.0, a1, False),
        ("AMOC1_t_gt_1924_raw", t > 1924.0, a1, False),
    ]:
        tt, yy = t[mask], y_all[mask]
        if det:
            yy = detrend_linear(yy)
        n_obs = len(yy) - 1
        RHO = s4.ml_grid(n_obs, s5.LAM, s5.KAP)
        ssr = s5.unit_ssr(yy[None, None, :], RHO, len(s5.LAM)).sum(1)
        k_hat, lr, lam_r, lam_hat = s5.lr_stats(ssr, n_obs, s5.LAM, s5.KAP)
        lo_chi, hi_chi, _ = s5.hull(lr <= s5.CHI, s5.KAP, k_hat)
        # Apply cached n=1164 critical values (exact for n_obs=1164, 1-step neighbor for n_obs=1163)
        crit = tab1164.ev("q90", lam_r, s5.KAP[None, :])
        lo_cal, hi_cal, _ = s5.hull(lr <= crit, s5.KAP, k_hat)
        t0, t_end = float(tt[0]), float(tt[-1])
        span = t_end - t0
        to_yr = lambda k: float(t0 + span / k) if k > 1e-9 else None
        dyn_check[label] = {
            "n_obs": int(n_obs),
            "t0": t0,
            "t_end": t_end,
            "span_years": float(span),
            "grid_ceiling_min_tc_year": to_yr(float(s5.KAP[-1])),
            "lam0_hat": float(lam_hat[0]),
            "kappa_mle": float(k_hat[0]),
            "chi2_ci90": [float(lo_chi[0]), float(hi_chi[0])],
            "cal_ci90_using_n1164_tab": [float(lo_cal[0]), float(hi_cal[0])],
            "tc_year_cal_ci90": [to_yr(float(hi_cal[0])), to_yr(float(lo_cal[0]))],
        }

    return {
        "n_rows": int(len(t)),
        "t_first_last": [float(t[0]), float(t[-1])],
        "note_1924_indexing": "1870.0833=Jan 1870, 2021.0=Dec 2020; t>=1924.0 includes 1924.0 (Dec 1923, n_obs=1164) while t>1924.0 starts 1924.0833 (Jan 1924, n_obs=1163).",
        "static_halves_raw_vs_lin": static_check,
        "dynamic_1924_boundary_check": dyn_check,
    }


def check_e2():
    log("=== Checking E2: Paleoclimate 8 transitions (look-ahead detrending, spacing, rho>1 CI) ===")
    by_rec = defaultdict(list)
    with open(os.path.join(BASE, "paleoclimate_transitions.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_rec[row["Record"]].append((float(row["Age"]), float(row["Proxy"])))

    rows = []
    n_rej_leak, n_rej_clean = 0, 0
    for rec, vals in sorted(by_rec.items()):
        arr = np.array(vals, dtype=float)
        arr = arr[np.argsort(-arr[:, 0])]
        ages, y_raw = arr[:, 0], arr[:, 1]
        dt = -np.diff(ages)
        n_tot = len(y_raw)
        h = n_tot // 2

        # Static late: original (full detrend then slice) vs separate-half linear detrend
        y_late_full = detrend_linear(y_raw)[h:]
        y_late_sep = detrend_linear(y_raw[h:])

        def stat_brief(y):
            n = len(y) - 1
            b, se = r1.ols(y[None, :])
            b, se = float(b[0]), float(se[0])
            lo, hi, any_acc = r1.grid_t_interval(np.array([b]), np.array([se]), n)
            lo_n, hi_n = b - 1.96 * se, min(1.0, b + 1.96 * se)
            e = y[1:] - y.mean() - b * (y[:-1] - y.mean())
            rac1 = float((e[:-1] * e[1:]).sum() / max((e[:-1] ** 2).sum(), 1e-12))
            return {
                "n": int(n),
                "ols_rho": b,
                "se": se,
                "resid_ac1": rac1,
                "any_acc_in_le1": bool(any_acc[0]),
                "normal_ci95_raw_buggy_if_gt1": [float(lo_n), float(hi_n)],
                "inversion_ci95_if_acc": [float(lo[0]), float(hi[0])] if any_acc[0] else None,
            }

        item = {
            "record": rec,
            "n_points": int(n_tot),
            "age_range": [float(ages[0]), float(ages[-1])],
            "dt_min_med_max": [float(dt.min()), float(np.median(dt)), float(dt.max())],
            "n_duplicate_ages": int((dt == 0).sum()),
            "static_late_full_detrend_orig": stat_brief(y_late_full),
            "static_late_per_half_detrend": stat_brief(y_late_sep),
        }

        if n_tot >= 100:
            m80 = int(0.8 * n_tot)
            n_obs = m80 - 1
            age_frac_at_80pct_pts = float((ages[0] - ages[m80 - 1]) / (ages[0] - ages[-1]))
            RHO = s4.ml_grid(n_obs, s5.LAM, s5.KAP)
            tab = load_cached_t1(n_obs, P=1000)

            def dyn_eval(y_seg):
                ssr = s5.unit_ssr(y_seg[None, None, :], RHO, len(s5.LAM)).sum(1)
                k_h, lr, lam_r, lam_h = s5.lr_stats(ssr, n_obs, s5.LAM, s5.KAP)
                crit = tab.ev("q90", lam_r, s5.KAP[None, :])
                lo, hi, some = s5.hull(lr <= crit, s5.KAP, k_h)
                return {
                    "n_obs": int(n_obs),
                    "kappa_mle": float(k_h[0]),
                    "cal_ci90": [float(lo[0]), float(hi[0])],
                    "some_acc": bool(some[0]),
                    "excludes_no_approach": bool(lo[0] > 1e-9),
                }

            d_leak = dyn_eval(detrend_linear(y_raw)[:m80])
            d_clean = dyn_eval(detrend_linear(y_raw[:m80]))
            n_rej_leak += int(d_leak["excludes_no_approach"])
            n_rej_clean += int(d_clean["excludes_no_approach"])
            item["cutoff_80pct_pts"] = {
                "m80_points": int(m80),
                "actual_age_fraction_at_80pct_pts": age_frac_at_80pct_pts,
                "full_detrend_then_cut_orig_leaky": d_leak,
                "cut_then_detrend_clean": d_clean,
                "decision_flipped": bool(d_leak["excludes_no_approach"] != d_clean["excludes_no_approach"]),
            }
            log(
                f"  E2 {rec:28s} ageFrac={age_frac_at_80pct_pts:.3f} | "
                f"orig_leak={d_leak['cal_ci90']} (rej0={d_leak['excludes_no_approach']}) | "
                f"clean={d_clean['cal_ci90']} (rej0={d_clean['excludes_no_approach']})"
            )
        else:
            item["cutoff_80pct_pts"] = None
        rows.append(item)

    return {
        "n_records_total": int(len(rows)),
        "n_records_ge100": 7,
        "rej0_count_orig_leaky_detrend": f"{n_rej_leak}/7",
        "rej0_count_clean_prefix_detrend": f"{n_rej_clean}/7",
        "records": rows,
    }


def main():
    out = {
        "seed": SEED,
        "created_by": "recheck_empirical_R1.py",
        "E3_ANOXIA_CHECK": check_e3(),
        "E4_DAPHNIA_CHECK": check_e4(),
        "E1_AMOC_CHECK": check_e1(),
        "E2_PALEOCLIMATE_CHECK": check_e2(),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    log(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
