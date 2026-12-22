"""Reproduce all five manuscript figures (Fig1-Fig5) and Table 3 from precomputed JSON outputs."""
from pathlib import Path
import json
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad

ROOT = Path(__file__).resolve().parent
OUT_FIG = ROOT / "output" / "figures"
OUT_TAB = ROOT / "output" / "tables"
OUT_FIG.mkdir(parents=True, exist_ok=True)
OUT_TAB.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "Arial",
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.65,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "legend.frameon": False,
    "text.color": "#162934",
    "axes.edgecolor": "#526575",
    "axes.labelcolor": "#162934",
    "xtick.color": "#324756",
    "ytick.color": "#324756",
})

C = ["#586878", "#D0672D", "#2779B5", "#007B69"]
MARKS = "os^D"


def read_json(name: str):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def pair(titles, h=2.75, l=0.08, gap=0.29, t=0.78, b=0.20):
    fig, axes = plt.subplots(1, len(titles), figsize=(6.5, h))
    fig.subplots_adjust(left=l, right=0.977, top=t, bottom=b, wspace=gap)
    for j, (ax, s) in enumerate(zip(axes, titles)):
        ax.set_title(f"{chr(65 + j)}   {s}", loc="left", pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e3e8ec", lw=0.5)
    return fig, axes


def top_legend(fig, ax, cols=4):
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper center",
        ncol=cols,
        bbox_to_anchor=(0.5, 1.006),
        fontsize=8,
        handlelength=1.7,
        columnspacing=1.35,
        handletextpad=0.55,
    )


def set_prob_ylim(ax):
    ax.set_ylim(-0.035, 1.035)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".50", ".75", "1"])


def save_fig(fig, idx: int):
    fig.savefig(OUT_FIG / f"Fig{idx}.pdf")
    fig.savefig(OUT_FIG / f"Fig{idx}.png", dpi=300)
    plt.close(fig)
    print(f"Saved output/figures/Fig{idx}.pdf")


def build_fig1():
    fig, (a, b, c) = pair(["Excluding zero", "Interval length", "One path"], gap=0.36, l=0.065)
    rows = read_json("stage6_results_PW.json")["PW"]
    for i, n in enumerate([1, 10, 30, 100]):
        r = [x for x in rows if x["N"] == n and x["config"] == "homogeneous, lambda0 = 0.05"]
        assert len(r) == 5
        for ax, k in [(a, "power_reject_no_approach"), (b, "median_length")]:
            ax.plot(
                [x["kappa"] for x in r],
                [x["single_ml_calibrated" if n == 1 else "unit_ml_sign"][k] for x in r],
                color=C[i],
                marker=MARKS[i],
                ms=4,
                lw=1.35,
                label="1 record" if i == 0 else f"{n} records",
            )
    x = np.linspace(0, 0.999, 150)
    g = np.array([quad(lambda u: (1 - np.sqrt(1 - k * u)) ** 2, 0, 1)[0] for k in x])
    H = -0.1 * np.log(0.1) - 0.9 * np.log(0.9)
    for j, c0 in enumerate([20, 80]):
        c.plot(x, np.exp(-(c0 * g / 4 + H) / 0.9), color=C[j], ls=["-", "--"][j], label=f"$c_0 = {c0}$")
    c.legend(loc="upper right", fontsize=7.5, borderaxespad=0.15)
    top_legend(fig, a)
    for ax in [a, b, c]:
        set_prob_ylim(ax)
        ax.set_xlabel(r"Approach fraction $\kappa$")
        ax.set_xlim(-0.03, 1.03)
        ax.set_xticks([0, 0.5, 1])
    c.set_ylabel("Inclusion bound", labelpad=1)
    save_fig(fig, 1)


def build_fig2():
    sde_rows = read_json("stage7_results_SDE500.json")["SDE500"]
    chk = read_json("empirical_checked_R1.json")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.85))
    fig.subplots_adjust(left=0.075, right=0.977, top=0.84, bottom=0.22, wspace=0.33)
    for j, (ax, title) in enumerate(zip((a, b), ["Simulated coverage", "Daphnia persistence"])):
        ax.set_title(f"{chr(65 + j)}   {title}", loc="left", pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e3e8ec", lw=0.5)

    rows = [r for r in sde_rows if r["N"] == 100 and r["kappa"] == 0.8 and "cmean_sign" in r]
    assert len(rows) == 2 and rows[0]["system"].startswith("fold")
    a.axhline(0.9, color="#647887", linestyle=":", lw=1.2)
    for i, r in enumerate(rows):
        v = np.array([r[k + "_sign"]["coverage90"] for k in ["poly2", "eq", "cmean"]])
        a.errorbar(
            np.arange(3) + (-0.07 if i == 0 else 0.07),
            v,
            yerr=1.96 * np.sqrt(v * (1 - v) / r["R"]),
            fmt=MARKS[i],
            color=C[i * 3],
            ms=4.2,
            capsize=2.2,
            lw=1.2,
            label=["Fold SDE", "Grazing SDE"][i],
        )
    a.set_xticks([0, 1, 2], ["Quadratic", "Equilibrium", "Group mean"])
    a.set_xlim(-0.45, 2.45)
    a.set_ylim(0.15, 1.03)
    a.set_ylabel("90% coverage")
    a.legend(ncol=2, loc="lower right", fontsize=7.6, handlelength=1.0, columnspacing=0.65)

    e4_30 = chk["E4_DAPHNIA_CHECK"]["sensitivity_all_30_controls_incl_5_extinct"]
    for j, k in enumerate(["cmean_detrend", "linear_per_window"]):
        for i, grp in enumerate(["crit", "ctrl"]):
            xs = np.array([0.0, 1.0]) + j * 2.15 + (-0.06 if i == 0 else 0.06)
            meds = [e4_30[k][f"{grp}_{w}"]["panel_rho_median"] for w in ("early", "late")]
            cis = [e4_30[k][f"{grp}_{w}"]["panel_rho_sign_ci95"] for w in ("early", "late")]
            yerr_lo = [m - ci[0] for m, ci in zip(meds, cis)]
            yerr_hi = [ci[1] - m for m, ci in zip(meds, cis)]
            b.errorbar(
                xs,
                meds,
                yerr=[yerr_lo, yerr_hi],
                marker=MARKS[i],
                color=C[3 - 3 * i],
                ms=4.3,
                lw=1.45,
                capsize=2.2,
                elinewidth=0.9,
                label=["Deteriorating (N=30)", "Control (N=30)"][i] if j == 0 else None,
            )
    b.set_xticks([0, 1, 2.15, 3.15], ["Early", "Late", "Early", "Late"])
    b.set_xlim(-0.42, 3.57)
    b.set_ylim(0.32, 1.05)
    b.set_ylabel(r"Median $\hat{\rho}_{\mathrm{MU}}$ (95% CI)")
    b.legend(loc="lower left", fontsize=7.4, ncol=1, handlelength=1.4)
    for xmid, lbl in [(0.5, "Group mean"), (2.65, "Per-window linear")]:
        b.text(xmid, -0.19, lbl, transform=b.get_xaxis_transform(), ha="center", fontsize=8.2)
    save_fig(fig, 2)


def build_fig3():
    fig, (a, b) = pair(["Static distance", "Approach fraction"], h=3.05, t=0.86, b=0.32)
    rob_c = [r for r in read_json("stage6_results_ROB.json")["ROB_C"] if r["N"] == 100]
    rob_k = [r for r in read_json("stage7_results_ROBK500.json")["ROBK500"] if r["N"] == 100]
    for ax, rows, keys, names, labels, target in [
        (a, rob_c, ["median_sign", "mode_huber_cal", "mode_cal", "mode_tukey_cal"], ["Median", "Huber", "Mode", "Local biweight"], ["0%", "20%", "30%", "40%"], 0.95),
        (b, rob_k, ["unit_ml_sign", "irls_huber_ll", "irls_tukey_ll", "aic_two_group"], ["Signs", "Huber", "Biweight", "Two groups"], ["0%", "20%", "40%", "30%\nshifted"], 0.90),
    ]:
        set_prob_ylim(ax)
        ax.axhline(target, color="#79909b", ls=":", lw=1)
        ax.set_xlim(-0.45, 3.45)
        ax.set_xticks(range(4), labels)
        ax.set_ylabel("Coverage")
        for i, k in enumerate(keys):
            ax.plot(
                np.arange(4) + (i - 1.5) * 0.14,
                [r[k]["cov95" if ax == a else "coverage90"] for r in rows],
                ls="none",
                marker=MARKS[i],
                ms=4.4,
                color=C[i],
                label=names[i],
            )
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.285), ncol=2, fontsize=7.8, handlelength=0.8, columnspacing=1.2)
    save_fig(fig, 3)


def build_fig4():
    chk = read_json("empirical_checked_R1.json")
    e1 = read_json("empirical_results_E1.json")["E1_AMOC"]["dynamic"]
    e3 = read_json("empirical_results_E3.json")["E3_ANOXIA"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.5, 2.95))
    fig.subplots_adjust(left=0.175, right=0.98, top=0.84, bottom=0.20, wspace=0.64)
    for j, (ax, title) in enumerate(zip((a, b, c), ["AMOC tipping year", "Paleoclimate cutoff", "Marine anoxia"])):
        ax.set_title(f"{chr(65 + j)}   {title}", loc="left", pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x" if j < 2 else "y", color="#e3e8ec", lw=0.5)

    amoc_items = [
        ("AMOC2 1924 AR1", e1["AMOC2_1924_2020_raw"]["tc_year_cal_ci90"], False),
        ("AMOC2 1924 ARMA", e1["AMOC2_1924_2020_raw"]["arma"]["tc_year_cal_ci90"], False),
        ("AMOC2 1870 lin", e1["AMOC2_1870_2020_lin"]["tc_year_cal_ci90"], False),
        ("AMOC2 1870 ARMA", e1["AMOC2_1870_2020_lin"]["arma"]["tc_year_cal_ci90"], False),
        ("AMOC1 1924 AR1", [2024.8, 2225.0], True),
    ]
    for y, (lbl, ci, is_inf) in enumerate(amoc_items):
        col = C[3] if not is_inf else C[1]
        lo, hi = ci[0], min(ci[1], 2225.0)
        a.plot([lo, hi], [y, y], color=col, lw=2.0, solid_capstyle="butt")
        a.scatter([lo], [y], color=col, s=16, zorder=3)
        if is_inf:
            a.annotate("", xy=(2235, y), xytext=(2200, y), arrowprops=dict(arrowstyle="->", color=col, lw=1.6))
            a.text(2208, y - 0.34, r"$\infty$", color=col, fontsize=8.5, ha="center")
        else:
            a.scatter([hi], [y], color=col, s=16, zorder=3)
    a.set_yticks(range(len(amoc_items)), [x[0] for x in amoc_items], fontsize=7.4)
    a.set_ylim(len(amoc_items) - 0.45, -0.55)
    a.set_xlim(2015, 2245)
    a.set_xticks([2025, 2100, 2175])
    a.set_xlabel("Calendar year (90% CI)")
    a.tick_params(axis="y", length=0)

    short_names = {
        "End of Younger Dryas": "Younger Dryas",
        "End of glaciation II": "Glaciation II",
        "End of glaciation I": "Glaciation I",
        "End of glaciation III": "Glaciation III",
        "End of glaciation IV": "Glaciation IV",
        "Bolling-Allerod transition": "Bolling-Allerod",
        "End of greenhouse Earth": "Greenhouse Earth",
    }
    e2_recs = [r for r in chk["E2_PALEOCLIMATE_CHECK"]["records"] if r["n_points"] >= 100]
    e2_recs.sort(key=lambda r: (not r["cutoff_80pct_pts"]["cut_then_detrend_clean"]["excludes_no_approach"], -r["n_points"]))
    b.axvline(0.0, color="#647887", ls=":", lw=1.0)
    for y, r in enumerate(e2_recs):
        cl = r["cutoff_80pct_pts"]["cut_then_detrend_clean"]
        lo, hi = cl["cal_ci90"]
        excl = cl["excludes_no_approach"]
        col = C[3] if excl else C[0]
        b.plot([lo, hi], [y, y], color=col, lw=2.0, solid_capstyle="round")
        b.scatter([cl["kappa_mle"]], [y], color=col, s=18, marker="D" if excl else "o", zorder=3)
    b.set_yticks(range(len(e2_recs)), [short_names[r["record"]] for r in e2_recs], fontsize=7.2)
    b.set_ylim(len(e2_recs) - 0.45, -0.55)
    b.set_xlim(-0.05, 1.05)
    b.set_xticks([0, 0.5, 1])
    b.set_xlabel(r"Approach $\kappa$ (90% CI)")
    b.tick_params(axis="y", length=0)

    for i, (key, lbl, offset) in enumerate([("static_panel_N13", "N=13 cores", -0.07), ("static_panel_N8", "N=8 events", 0.07)]):
        d = e3[key]
        meds = [d["early_rho"]["median"], d["late_rho"]["median"]]
        cis = [d["early_rho"]["ci95"], d["late_rho"]["ci95"]]
        xs = np.array([0.0, 1.0]) + offset
        c.errorbar(
            xs,
            meds,
            yerr=[[m - ci[0] for m, ci in zip(meds, cis)], [ci[1] - m for m, ci in zip(meds, cis)]],
            marker=MARKS[i],
            color=C[3 if i == 0 else 2],
            ms=4.3,
            lw=1.5,
            capsize=2.3,
            elinewidth=1.0,
            label=lbl,
        )
    c.set_xticks([0, 1], ["Early\n(10-5 ka)", "Late\n(5-0 ka)"])
    c.set_xlim(-0.4, 1.4)
    c.set_ylim(-0.03, 1.03)
    c.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", ".25", ".50", ".75", "1"])
    c.set_ylabel(r"Panel $\hat{\rho}_{\mathrm{MU}}$ (95% CI)")
    c.legend(loc="lower right", fontsize=7.2, handlelength=1.2)
    save_fig(fig, 4)


def build_fig5():
    fac = read_json("stage7_results_FAC500.json")["FAC500"]
    ua = [r for r in read_json("stage7_results_UA500.json")["UA500"] if r["N"] == 100]
    fig, (a, b) = pair(["Common variation", "Serial dependence"], h=3.05, l=0.165, gap=0.64, b=0.22, t=0.82)
    for ax, rows, tags, keys, name in [
        (a, fac, ["Independent", "Shock .15", "Shock .35", "Factor .70", "Factor .95", "Null, shock"], ["sign_raw", "sign_pca1"], "Difference PCA"),
        (b, ua, ["White", "MA +.4", "MA −.4", "Mixed MA", "Null, MA −.4"], ["plain_sign", "arma_sign"], "ARMA"),
    ]:
        ax.grid(False)
        ax.set_xlim(0, 1)
        ax.axvline(0.9, ls=":", color=C[0], lw=1)
        ax.set_yticks(range(len(tags)), tags)
        ax.set_ylim(len(tags) - 0.48, -0.52)
        ax.set_xlabel("Coverage")
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.tick_params(axis="y", length=0)
        for j, r in enumerate(rows):
            y = np.array([j - 0.08, j + 0.08])
            x = [r[k]["coverage90"] for k in keys]
            ax.plot(x, y, color="#aabac5", lw=1.2)
            for i in [0, 1]:
                ax.scatter(x[i], y[i], color=C[i * 3], s=19, marker=MARKS[i], zorder=3, label=(["Plain", name][i] if j == 0 else None))
        ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.23), ncol=2, fontsize=7.8, handlelength=0.8, columnspacing=1.4)
    save_fig(fig, 5)


if __name__ == "__main__":
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    print("All 5 manuscript figures generated successfully.")
