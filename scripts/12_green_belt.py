"""
12_green_belt.py  -  surface temperature of the Astana green belt against stable steppe, 1986-2025,
from the export of gee/10_green_belt.js.

Usage (from the repository root, inside .venv):
  python scripts/12_green_belt.py data/green_belt/astana_green_belt_acq.csv \
         data/green_belt/astana_green_belt_totals.csv out/green_belt --min-valid 0.5 --boot 5000 --seed 42

Steps
  1. An acquisition enters a cohort comparison only if at least --min-valid of the pixels of the
     cohort and of the control are clear.
  2. Within each acquisition: dT = LST(cohort) - LST(control), dNDVI likewise. The difference removes
     the weather of the day and the offset between Landsat 5, 7 and 8/9.
  3. Periods: before the programme 1986-1996, then 1997-2004, 2005-2012, 2013-2019, 2020-2025.
     Change of the mean dT against 1986-1996: Mann-Whitney test on acquisitions, bootstrap 95 % CI by
     year (years resampled within each period, --boot resamples); Holm correction over all tests.
  4. Trend of the annual mean dT, 1997-2025: Theil-Sen slope with 95 % CI and Kendall's tau.
  5. Sensor check: mean dT of Landsat 5 and Landsat 7 in the years both flew (Mann-Whitney).
  6. Dose-response: annual dT against annual dNDVI over all cohorts (Theil-Sen).
  7. Cohort against cohort (no steppe): within each acquisition LST(a) - LST(b) for every pair of
     cohorts, change against 1986-1996 with the bootstrap by year. Drought or warming of the steppe
     control cancels, so a change here comes from the different timing of greening.
  8. Control-temperature adjustment: per cohort, OLS of dT on period dummies and the control LST of
     the acquisition (centred); period effects minus 1986-1996 at equal control LST, bootstrap by year.
Output: belt_pairs.csv, belt_adjusted.csv, belt_by_acq.csv, belt_by_year.csv, belt_periods.csv, belt_tests.csv, belt_sensor_check.csv,
belt_trend.csv, belt_values.tex, run_info.json, fig_green_belt.pdf/.png.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

COHORTS = {"early": "greened by 1998-2003", "mid": "greened by 2007-2011", "late": "greened by 2019-2025"}
PERIODS = [(1986, 1996, "1986-1996"), (1997, 2004, "1997-2004"), (2005, 2012, "2005-2012"),
           (2013, 2019, "2013-2019"), (2020, 2025, "2020-2025")]


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj, run, m = np.empty_like(p), 0.0, len(p)
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def period_of(y):
    for a, b, lab in PERIODS:
        if a <= y <= b:
            return lab
    return None


def boot_diff_by_year(pre, post, n, rng):
    """CI of mean(post) - mean(pre); years resampled within each period, acquisitions kept with their year."""
    gp, gq = [g.to_numpy() for _, g in pre.groupby("year")["dT"]], [g.to_numpy() for _, g in post.groupby("year")["dT"]]
    out = np.empty(n)
    for i in range(n):
        a = np.concatenate([gp[j] for j in rng.integers(0, len(gp), len(gp))])
        b = np.concatenate([gq[j] for j in rng.integers(0, len(gq), len(gq))])
        out[i] = b.mean() - a.mean()
    return np.percentile(out, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("acq_csv")
    ap.add_argument("totals_csv")
    ap.add_argument("out")
    ap.add_argument("--min-valid", type=float, default=0.5)
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    acq = pd.read_csv(a.acq_csv)
    tot = pd.read_csv(a.totals_csv).set_index("class")["n_total"]
    print("class sizes (pixels):", tot.to_dict())
    rows = []
    for c in list(COHORTS) + ["ctrl"]:
        acq[f"valid_{c}"] = acq[f"n_{c}"] / tot[c]
    for c in COHORTS:
        ok = (acq[f"valid_{c}"] >= a.min_valid) & (acq["valid_ctrl"] >= a.min_valid)
        s = acq[ok]
        rows.append(pd.DataFrame({"acq_key": s["acq_key"], "sensor": s["sensor"], "date": s["date"],
                                  "year": s["year"], "cohort": c,
                                  "dT": s[f"lst_{c}"] - s["lst_ctrl"], "dNDVI": s[f"ndvi_{c}"] - s["ndvi_ctrl"],
                                  "valid": s[f"valid_{c}"], "valid_ctrl": s["valid_ctrl"],
                                  "lst_ctrl": s["lst_ctrl"]}))
    b = pd.concat(rows, ignore_index=True).dropna(subset=["dT"])
    b["period"] = b["year"].map(period_of)
    b.round(4).to_csv(out / "belt_by_acq.csv", index=False)
    print(b.groupby(["cohort", "sensor"]).size().unstack(fill_value=0))

    yr = b.groupby(["cohort", "year"]).agg(n=("dT", "size"), dT=("dT", "mean"), dNDVI=("dNDVI", "mean"),
                                           sensors=("sensor", lambda s: "+".join(sorted(set(s))))).reset_index()
    yr.round(4).to_csv(out / "belt_by_year.csv", index=False)

    per = b.groupby(["cohort", "period"]).agg(n_acq=("dT", "size"), n_years=("year", "nunique"),
                                              dT=("dT", "mean"), dNDVI=("dNDVI", "mean")).reset_index()
    per.round(4).to_csv(out / "belt_periods.csv", index=False)
    print(per.round(3).to_string(index=False))

    tests = []
    for c in COHORTS:
        s = b[b["cohort"] == c]
        pre = s[s["period"] == PERIODS[0][2]]
        if len(pre) < 3 or pre["year"].nunique() < 2:
            print(f"! {c}: fewer than 3 acquisitions or 2 years before 1997, no before-after test")
            continue
        for _, _, lab in PERIODS[1:]:
            post = s[s["period"] == lab]
            if len(post) < 3 or post["year"].nunique() < 2:
                continue
            lo, hi = boot_diff_by_year(pre, post, a.boot, rng)
            tests.append({"cohort": c, "period": lab, "n_pre": len(pre), "n_post": len(post),
                          "dT_pre": pre["dT"].mean(), "dT_post": post["dT"].mean(),
                          "change": post["dT"].mean() - pre["dT"].mean(), "ci_lo_year": lo, "ci_hi_year": hi,
                          "dNDVI_change": post["dNDVI"].mean() - pre["dNDVI"].mean(),
                          "p_mw": stats.mannwhitneyu(post["dT"], pre["dT"], alternative="two-sided").pvalue})
    tests = pd.DataFrame(tests)
    if len(tests):
        tests["p_holm"] = holm(tests["p_mw"])
    tests.round(5).to_csv(out / "belt_tests.csv", index=False)
    if len(tests):
        print(tests.round(3).to_string(index=False))

    trend = []
    for c in COHORTS:
        s = yr[(yr["cohort"] == c) & (yr["year"] >= 1997)]
        if len(s) >= 5:
            sl, ic, lo, hi = stats.theilslopes(s["dT"], s["year"])
            kt = stats.kendalltau(s["year"], s["dT"])
            trend.append({"cohort": c, "years": len(s), "slope_per_decade": sl * 10, "lo": lo * 10, "hi": hi * 10,
                          "kendall_tau": kt.statistic if hasattr(kt, "statistic") else kt[0], "p": kt.pvalue})
    s = yr.dropna(subset=["dNDVI"])
    if len(s) >= 5:
        sl, ic, lo, hi = stats.theilslopes(s["dT"], s["dNDVI"])
        trend.append({"cohort": "all (dT vs dNDVI, per 0.1)", "years": len(s), "slope_per_decade": sl / 10,
                      "lo": lo / 10, "hi": hi / 10, "kendall_tau": stats.kendalltau(s["dNDVI"], s["dT"])[0],
                      "p": stats.kendalltau(s["dNDVI"], s["dT"])[1]})
    pd.DataFrame(trend).round(4).to_csv(out / "belt_trend.csv", index=False)
    print(pd.DataFrame(trend).round(3).to_string(index=False))

    sc = []
    for c in COHORTS:
        s = b[(b["cohort"] == c)]
        both = set(s[s.sensor == "L5"]["year"]) & set(s[s.sensor == "L7"]["year"])
        s = s[s["year"].isin(both)]
        l5, l7 = s[s.sensor == "L5"]["dT"], s[s.sensor == "L7"]["dT"]
        if len(l5) >= 3 and len(l7) >= 3:
            sc.append({"cohort": c, "years": len(both), "n_L5": len(l5), "n_L7": len(l7),
                       "dT_L5": l5.mean(), "dT_L7": l7.mean(), "diff_L7_minus_L5": l7.mean() - l5.mean(),
                       "p_mw": stats.mannwhitneyu(l7, l5).pvalue})
    pd.DataFrame(sc).round(4).to_csv(out / "belt_sensor_check.csv", index=False)

    # ---------------------------------------------------------------- 7. cohort against cohort
    pairs = []
    names = list(COHORTS)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ca, cb = names[i], names[j]
            ok = (acq[f"valid_{ca}"] >= a.min_valid) & (acq[f"valid_{cb}"] >= a.min_valid)
            s = acq[ok].copy()
            s["dT"] = s[f"lst_{ca}"] - s[f"lst_{cb}"]
            s["dN"] = s[f"ndvi_{ca}"] - s[f"ndvi_{cb}"]
            s = s.dropna(subset=["dT"])
            s["period"] = s["year"].map(period_of)
            pre = s[s["period"] == PERIODS[0][2]]
            for _, _, lab in PERIODS:
                post = s[s["period"] == lab]
                row = {"pair": f"{ca}-{cb}", "period": lab, "n": len(post), "dT": post["dT"].mean(),
                       "dNDVI": post["dN"].mean()}
                if lab != PERIODS[0][2] and len(pre) >= 3 and len(post) >= 3 and post["year"].nunique() >= 2:
                    lo, hi = boot_diff_by_year(pre, post, a.boot, rng)
                    row.update({"change": post["dT"].mean() - pre["dT"].mean(), "ci_lo_year": lo, "ci_hi_year": hi,
                                "dNDVI_change": post["dN"].mean() - pre["dN"].mean(),
                                "p_mw": stats.mannwhitneyu(post["dT"], pre["dT"]).pvalue})
                pairs.append(row)
    pairs = pd.DataFrame(pairs)
    if "p_mw" in pairs:
        m = pairs["p_mw"].notna()
        pairs.loc[m, "p_holm"] = holm(pairs.loc[m, "p_mw"])
    pairs.round(4).to_csv(out / "belt_pairs.csv", index=False)
    print("\ncohort against cohort:\n" + pairs.round(3).to_string(index=False))

    # ---------------------------------------------------------------- 8. control-temperature adjustment
    adj = []
    labs = [p[2] for p in PERIODS]
    for c in COHORTS:
        s = b[b["cohort"] == c].dropna(subset=["lst_ctrl"]).copy()
        if s["period"].nunique() < 2:
            continue
        mc = s["lst_ctrl"].mean()
        def fit(df):
            X = np.column_stack([(df["period"] == l).to_numpy(float) for l in labs] + [df["lst_ctrl"] - mc])
            keep = X[:, :-1].sum(0) > 0
            X = X[:, list(np.flatnonzero(keep)) + [X.shape[1] - 1]]
            coef = np.linalg.lstsq(X, df["dT"].to_numpy(), rcond=None)[0]
            eff = dict(zip([l for l, k in zip(labs, keep) if k], coef[:-1]))
            return eff, coef[-1]
        eff, beta = fit(s)
        years = s["year"].unique()
        groups = {y: g for y, g in s.groupby("year")}
        boots = []
        for _ in range(min(a.boot, 2000)):
            bs = pd.concat([groups[y] for y in rng.choice(years, len(years))])
            e2, _ = fit(bs)
            boots.append(e2)
        for l in labs[1:]:
            if l in eff and labs[0] in eff:
                v = [e.get(l, np.nan) - e.get(labs[0], np.nan) for e in boots]
                adj.append({"cohort": c, "period": l, "beta_per_degC_ctrl": beta,
                            "change_adjusted": eff[l] - eff[labs[0]],
                            "ci_lo_year": np.nanpercentile(v, 2.5), "ci_hi_year": np.nanpercentile(v, 97.5)})
    adj = pd.DataFrame(adj)
    adj.round(4).to_csv(out / "belt_adjusted.csv", index=False)
    print("\nadjusted for control LST:\n" + adj.round(3).to_string(index=False))

    vals = {}
    if len(tests):
        last = tests[tests["period"] == PERIODS[-1][2]].set_index("cohort")
        for c in last.index:
            k = c.capitalize()
            vals[f"Belt{k}Pre"] = f"${last.loc[c, 'dT_pre']:+.2f}$"
            vals[f"Belt{k}Post"] = f"${last.loc[c, 'dT_post']:+.2f}$"
            vals[f"Belt{k}Chg"] = f"${last.loc[c, 'change']:+.2f}$"
            vals[f"Belt{k}CI"] = f"${last.loc[c, 'ci_lo_year']:+.2f}$ to ${last.loc[c, 'ci_hi_year']:+.2f}$"
    for c in tot.index:
        if c in COHORTS or c == "ctrl":
            vals[f"Belt{c.capitalize()}Km"] = f"{tot[c] * 900 / 1e6:.0f}"
    (out / "belt_values.tex").write_text("% written by scripts/12_green_belt.py\n" + "\n".join(
        f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in vals.items()) + "\n", encoding="utf-8")
    plot(out, yr, per)
    (out / "run_info.json").write_text(json.dumps({k: getattr(a, k) for k in vars(a)}, indent=2), encoding="utf-8")
    print("done:", out)


def plot(out, yr, per):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    col = {"early": "#1b5e20", "mid": "#43a047", "late": "#9ccc65"}
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.5))
    for c, lab in COHORTS.items():
        s = yr[yr["cohort"] == c]
        ax[0].plot(s["year"], s["dT"], "o-", ms=2.5, lw=0.8, color=col[c], label=lab)
        ax[1].plot(s["year"], s["dNDVI"], "o-", ms=2.5, lw=0.8, color=col[c])
    for i in range(2):
        ax[i].axvspan(1986, 1996.5, color="0.9", lw=0)
        ax[i].axhline(0, color="0.5", lw=0.6)
        ax[i].axvline(2012.5, color="0.6", lw=0.5, ls=":")
        ax[i].set_xlabel("Year")
    ax[0].text(1991, ax[0].get_ylim()[1], "before\nprogramme", ha="center", va="top", fontsize=7.5)
    ax[0].set_ylabel("LST belt minus steppe (°C)")
    ax[1].set_ylabel("NDVI belt minus steppe")
    ax[0].set_title("(a) Surface temperature", fontsize=9)
    ax[1].set_title("(b) Vegetation", fontsize=9)
    ax[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out / "fig_green_belt.pdf", bbox_inches="tight")
    fig.savefig(out / "fig_green_belt.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()