"""
10_ndvi_dose_response.py  -  city-wide dose-response of surface temperature to vegetation change
(and, with the same design, to albedo change), from astana_dataset.parquet.

Usage (from the repository root, inside .venv):
  python scripts/10_ndvi_dose_response.py out/astana_dataset.parquet out/dose_response \
         --cells results/priority/cells.csv
  quick trial (about a minute):  ... --boot 100 --quick

Design
  1. Target as in 04: LST anomaly within each acquisition (pixel LST minus the acquisition median).
     The anomaly removes the weather of each overpass, so a change of the period mean anomaly is a
     change relative to the whole study window.
  2. For every sample pixel: mean anomaly T, LOO NDVI N, LOO NDBI B and LOO albedo A in the early
     (default 2013-2016) and the late period (default 2021-2025), each from at least --min-acq
     acquisitions. dX = late - early. Pixels with FRAC_WATER > --max-water are dropped.
  3. Scope: by default the 300 cells of 1 km of the contiguous urban area (results/priority/cells.csv,
     both strata inside them); --scope all uses the whole window.
  4. Difference-in-differences with matched controls.
       vegetation : treated dN >= +--treat (greening) or dN <= -treat (loss);
                    controls |dN| < --stable, |dB| < --stable and |dA| < --treat-alb (stable NDVI,
                    built-up index and albedo; without the albedo condition new buildings on bare land,
                    whose NDVI hardly changes, enter the controls and bias the effect).
       albedo     : treated dA >= +--treat-alb with |dN| < --stable;
                    controls |dA| < --stable-alb and |dN| < --stable.
     Each treated pixel is matched, with replacement, to the --k nearest controls in the standardised
     space of the early-period covariates (N, B, A, elevation, distance to water) among controls of the
     same stratum (built-up / other) within --radius-km. Effect_i = dT_i - mean dT of its controls.
     Balance before and after matching is written as standardised mean differences.
  5. Uncertainty: block bootstrap over the 4 x 4 km blocks of the treated pixels (--boot resamples).
  6. Dose-response
       a. effect against dN in bins of 0.05 (greening and loss together) and a linear slope per +0.1 NDVI;
       b. greening pixels: effect against the late NDVI in bins of 0.05 and a hinge model
              effect = a + b * max(0, N_late - tau),  tau on a grid 0.15-0.70 (step 0.01),
          with a block-bootstrap CI of tau. a is the effect below the threshold, b the slope above it.
          A second, model-free threshold: the lowest bin from which this and every higher bin has an
          upper 95 % bound below zero.
       c. albedo: effect against dA in bins of 0.01 and a slope per +0.01 albedo.
  7. Placebo (pre-trend): with the same matches, the change between 2013-2014 and 2015-2016 (at least
     two acquisitions in each). Greening that happened after 2016 should show no effect here.

Output (in the output folder): pixels.csv, matches_veg.csv, matches_alb.csv, balance.csv, att.csv,
bins_dndvi.csv, bins_final_ndvi.csv, bins_dalb.csv, hinge.csv, hinge_grid.csv, run_info.json,
dose_values.tex (LaTeX macros), fig_dose_response.pdf/.png.
The effect is correlational: matching on early covariates and nearby controls removes the regional
trend and much of the confounding, but not development next to a pixel that the controls do not share.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

X0, Y0 = 642000.0, 5706000.0
COVS = ["N0", "B0", "A0", "ELEV", "DIST_WATER_M"]
SITES = {"BG": {"dN": 0.53 - 0.30, "eff": -5.70, "Nlate": 0.53},     # Table IV: Landsat NDVI, change of dT_ctrl
         "GL": {"dN": 0.19 - 0.51, "eff": +2.89, "Nlate": 0.19}}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ------------------------------------------------------------------ per-pixel periods
def period_means(d, y0, y1, min_acq, tag):
    s = d[d["year"].between(y0, y1)]
    g = s.groupby("pixel_id").agg(T=("anom", "mean"), N=("LOO_NDVI", "mean"), B=("LOO_NDBI", "mean"),
                                  A=("LOO_ALBEDO", "mean"), n=("anom", "size"))
    g = g[g["n"] >= min_acq]
    return g.add_suffix(tag)


# ------------------------------------------------------------------ matching
def match(tr, ct, k, radius_m, caliper, sd):
    """k nearest controls (standardised early covariates) of the same stratum within radius_m."""
    from scipy.spatial import cKDTree
    rows = []
    for s in (0, 1):
        t = tr[tr["urban_stratum"] == s]
        c = ct[ct["urban_stratum"] == s]
        if len(t) == 0 or len(c) == 0:
            continue
        tree = cKDTree(c[["x", "y"]].to_numpy())
        Zc = (c[COVS].to_numpy() - sd["mean"]) / sd["sd"]
        Zt = (t[COVS].to_numpy() - sd["mean"]) / sd["sd"]
        cand = tree.query_ball_point(t[["x", "y"]].to_numpy(), radius_m)
        cdT, cdTp = c["dT"].to_numpy(), c["dT_pre"].to_numpy()
        cC = c[COVS].to_numpy()
        for i, idx in enumerate(cand):
            if not idx:
                continue
            idx = np.asarray(idx)
            dist = np.sqrt(((Zc[idx] - Zt[i]) ** 2).sum(1))
            o = np.argsort(dist)[:k]
            o = o[dist[o] <= caliper]
            if len(o) == 0:
                continue
            j = idx[o]
            rows.append((t.index[i], len(j), float(dist[o].mean()), float(cdT[j].mean()),
                         float(np.nanmean(cdTp[j])) if np.isfinite(cdTp[j]).any() else np.nan,
                         *cC[j].mean(0)))
    m = pd.DataFrame(rows, columns=["pixel_id", "n_ctrl", "zdist", "ctrl_dT", "ctrl_dT_pre"]
                     + [f"ctrl_{c}" for c in COVS]).set_index("pixel_id")
    m = tr.join(m, how="inner")
    m["effect"] = m["dT"] - m["ctrl_dT"]
    m["effect_pre"] = m["dT_pre"] - m["ctrl_dT_pre"]
    return m


def balance(tr, ct_all, m, label):
    out = []
    for c in COVS:
        vt, vc = tr[c].var(), ct_all[c].var()
        pooled = np.sqrt((vt + vc) / 2) if (vt + vc) > 0 else np.nan
        out.append({"analysis": label, "covariate": c,
                    "smd_before": (tr[c].mean() - ct_all[c].mean()) / pooled,
                    "smd_after": (m[c].mean() - m[f"ctrl_{c}"].mean()) / pooled})
    return out


# ------------------------------------------------------------------ block bootstrap
class Boot:
    """Block-bootstrap weights: one row of block draw counts per resample."""

    def __init__(self, blocks, n_boot, rng):
        self.ub, self.inv = np.unique(blocks, return_inverse=True)
        nb = len(self.ub)
        self.W = np.stack([np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(n_boot)]).astype(float)

    def row_w(self):
        return self.W[:, self.inv]          # n_boot x n_rows

    def mean_ci(self, v):
        v = np.asarray(v, float)
        ok = np.isfinite(v)
        if ok.sum() < 3:
            return np.nan, np.nan, np.nan
        nb = len(self.ub)
        s = np.bincount(self.inv[ok], v[ok], nb)
        n = np.bincount(self.inv[ok], minlength=nb).astype(float)
        bm = (self.W @ s) / np.maximum(self.W @ n, 1e-9)
        return float(v[ok].mean()), float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))

    def slope_ci(self, x, y):
        Wr = self.row_w()
        def fit(w):
            sw = w.sum(-1); mx = (w * x).sum(-1) / sw; my = (w * y).sum(-1) / sw
            return ((w * (x - mx[..., None]) * (y - my[..., None])).sum(-1)
                    / (w * (x - mx[..., None]) ** 2).sum(-1))
        b = fit(np.ones_like(x))
        bb = fit(Wr)
        return float(b), float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))


def bins_table(df, xcol, edges, boot_rng, n_boot, label):
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = df[(df[xcol] >= lo) & (df[xcol] < hi)]
        if len(s) < 20:
            continue
        bt = Boot(s["block_id"].to_numpy(), n_boot, boot_rng)
        m, l, u = bt.mean_ci(s["effect"].to_numpy())
        rows.append({"analysis": label, "bin_lo": round(lo, 3), "bin_hi": round(hi, 3), "n": len(s),
                     "blocks": s["block_id"].nunique(), "effect": m, "ci_lo": l, "ci_hi": u,
                     "x_mean": s[xcol].mean()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ hinge model
def hinge_fit(x, y, grid, W=None):
    """effect = a + b*max(0, x - tau). Returns SSE, a, b on the grid; W: n_boot x n weights."""
    H = np.maximum(0.0, x[:, None] - grid[None, :])            # n x G
    if W is None:
        W = np.ones((1, len(x)))
    Sw = W.sum(1)[:, None]
    Sh, Shh = W @ H, W @ (H ** 2)
    Sy, Syy = (W @ y)[:, None], (W @ (y ** 2))[:, None]
    Shy = W @ (H * y[:, None])
    den = Sw * Shh - Sh ** 2
    b = np.where(den > 1e-12, (Sw * Shy - Sh * Sy) / np.where(den > 1e-12, den, 1), 0.0)
    a = (Sy - b * Sh) / Sw
    sse = Syy - a * Sy - b * Shy
    return sse, a, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("out")
    ap.add_argument("--cells", default="results/priority/cells.csv",
                    help="cells.csv of 09_priority_map.py (columns cx, cy) for --scope city")
    ap.add_argument("--scope", choices=["city", "all"], default="city")
    ap.add_argument("--early", type=int, nargs=2, default=[2013, 2016])
    ap.add_argument("--late", type=int, nargs=2, default=[2021, 2025])
    ap.add_argument("--min-acq", type=int, default=3)
    ap.add_argument("--max-water", type=float, default=0.2)
    ap.add_argument("--treat", type=float, default=0.10)
    ap.add_argument("--stable", type=float, default=0.05)
    ap.add_argument("--treat-alb", type=float, default=0.02)
    ap.add_argument("--stable-alb", type=float, default=0.01)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--radius-km", type=float, default=3.0)
    ap.add_argument("--caliper", type=float, default=1.0, help="max standardised covariate distance")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quick", action="store_true", help="every 4th pixel only, for testing")
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    # ---------------------------------------------------------------- 1. data
    want = ["pixel_id", "x", "y", "block_id", "urban_stratum", "acq_key", "year", "LST_C",
            "LOO_NDVI", "LOO_NDBI", "LOO_ALBEDO", "ELEV", "DIST_WATER_M", "FRAC_WATER"]
    import pyarrow.parquet as pq
    have = set(pq.ParquetFile(a.parquet).schema.names)
    cols = [c for c in want if c in have]
    if "FRAC_WATER" not in have:
        log("! FRAC_WATER not in the table: water pixels are not removed")
    log("reading the table ...")
    d = pd.read_parquet(a.parquet, columns=cols)
    d["acq_key"] = d["acq_key"].astype("category")
    for c in d.columns:
        if d[c].dtype == np.float64:
            d[c] = d[c].astype(np.float32)
    d["anom"] = d["LST_C"] - d.groupby("acq_key", observed=True)["LST_C"].transform("median")
    if a.quick:
        keep = d["pixel_id"].drop_duplicates().iloc[::4]
        d = d[d["pixel_id"].isin(keep)]
    log(f"rows {len(d)}, pixels {d['pixel_id'].nunique()}")

    # ---------------------------------------------------------------- 2. periods
    static_cols = [c for c in ["x", "y", "block_id", "urban_stratum", "ELEV", "DIST_WATER_M", "FRAC_WATER"] if c in d]
    st = d.groupby("pixel_id")[static_cols].first()
    e = period_means(d, *a.early, a.min_acq, "0")
    l = period_means(d, *a.late, a.min_acq, "1")
    p1 = period_means(d, a.early[0], a.early[0] + 1, 2, "p1")[["Tp1"]]
    p2 = period_means(d, a.early[0] + 2, a.early[0] + 3, 2, "p2")[["Tp2"]]
    del d
    px = st.join(e, how="inner").join(l, how="inner").join(p1).join(p2)
    if "FRAC_WATER" in px:
        px = px[~(px["FRAC_WATER"] > a.max_water)]
    px = px.dropna(subset=["T0", "T1", "N0", "N1", "B0", "B1", "A0", "A1", "ELEV", "DIST_WATER_M"])
    px["cx"] = np.floor((px["x"] - X0) / 1000).astype(int)
    px["cy"] = np.floor((Y0 - px["y"]) / 1000).astype(int)
    if a.scope == "city":
        cells = pd.read_csv(a.cells)[["cx", "cy"]]
        px = px.reset_index().merge(cells, on=["cx", "cy"]).set_index("pixel_id")
    for v in "TNBA":
        px[f"d{v}"] = px[f"{v}1"] - px[f"{v}0"]
    px["dT_pre"] = px["Tp2"] - px["Tp1"]
    px["N_late"] = px["N1"]
    log(f"pixels with both periods in scope '{a.scope}': {len(px)} "
        f"(built-up {int((px['urban_stratum'] == 1).sum())})")
    px.round(5).to_csv(out / "pixels.csv")

    sd = {"mean": px[COVS].mean().to_numpy(), "sd": px[COVS].std().to_numpy()}
    R = a.radius_km * 1000

    # ---------------------------------------------------------------- 3. vegetation DiD
    stable_n = px["dN"].abs() < a.stable
    ct_v = px[stable_n & (px["dB"].abs() < a.stable) & (px["dA"].abs() < a.treat_alb)]
    tr_v = px[px["dN"].abs() >= a.treat]
    log(f"vegetation: treated {len(tr_v)} (greening {int((tr_v['dN'] > 0).sum())}, "
        f"loss {int((tr_v['dN'] < 0).sum())}), controls {len(ct_v)}")
    mv = match(tr_v, ct_v, a.k, R, a.caliper, sd)
    log(f"  matched {len(mv)} of {len(tr_v)}")
    mv.round(5).to_csv(out / "matches_veg.csv")

    # ---------------------------------------------------------------- 4. albedo DiD
    ct_a = px[stable_n & (px["dA"].abs() < a.stable_alb)]
    tr_a = px[stable_n & (px["dA"] >= a.treat_alb)]
    log(f"albedo: treated {len(tr_a)}, controls {len(ct_a)}")
    ma = match(tr_a, ct_a, a.k, R, a.caliper, sd)
    log(f"  matched {len(ma)} of {len(tr_a)}")
    ma.round(5).to_csv(out / "matches_alb.csv")

    bal = []
    g, ls = mv[mv["dN"] > 0], mv[mv["dN"] < 0]
    bal += balance(tr_v[tr_v["dN"] > 0], ct_v, g, "greening")
    bal += balance(tr_v[tr_v["dN"] < 0], ct_v, ls, "loss")
    bal += balance(tr_a, ct_a, ma, "albedo")
    pd.DataFrame(bal).round(3).to_csv(out / "balance.csv", index=False)

    # ---------------------------------------------------------------- 5. average effects
    att = []
    for lab, s in [("greening", g), ("loss", ls), ("albedo", ma),
                   ("greening_builtup", g[g["urban_stratum"] == 1]), ("greening_other", g[g["urban_stratum"] == 0])]:
        if len(s) < 20:
            continue
        bt = Boot(s["block_id"].to_numpy(), a.boot, rng)
        m, lo, hi = bt.mean_ci(s["effect"].to_numpy())
        mp, lop, hip = bt.mean_ci(s["effect_pre"].to_numpy())
        att.append({"analysis": lab, "n": len(s), "blocks": s["block_id"].nunique(),
                    "mean_dx": float((s["dN"] if lab != "albedo" else s["dA"]).mean()),
                    "effect": m, "ci_lo": lo, "ci_hi": hi,
                    "n_placebo": int(s["effect_pre"].notna().sum()), "placebo": mp,
                    "placebo_lo": lop, "placebo_hi": hip})
    att = pd.DataFrame(att)
    att.round(4).to_csv(out / "att.csv", index=False)
    log("\n" + att.round(3).to_string(index=False))

    # ---------------------------------------------------------------- 6. dose-response
    b_dn = bins_table(mv, "dN", np.round(np.arange(-0.50, 0.551, 0.05), 3), rng, a.boot, "dNDVI")
    b_dn.round(4).to_csv(out / "bins_dndvi.csv", index=False)
    slope = Boot(mv["block_id"].to_numpy(), a.boot, rng).slope_ci(mv["dN"].to_numpy(), mv["effect"].to_numpy())
    b_fn = bins_table(g, "N_late", np.round(np.arange(0.05, 0.851, 0.05), 3), rng, a.boot, "final_NDVI")
    b_fn.round(4).to_csv(out / "bins_final_ndvi.csv", index=False)
    b_da = bins_table(ma, "dA", np.round(np.arange(0.02, 0.121, 0.01), 3), rng, a.boot, "dAlbedo")
    b_da.round(4).to_csv(out / "bins_dalb.csv", index=False)
    slope_a = (Boot(ma["block_id"].to_numpy(), a.boot, rng).slope_ci(ma["dA"].to_numpy() * 100, ma["effect"].to_numpy())
               if len(ma) >= 20 else (np.nan,) * 3)

    # hinge on the greening pixels
    grid = np.round(np.arange(0.15, 0.701, 0.01), 3)
    x, y = g["N_late"].to_numpy(float), g["effect"].to_numpy(float)
    sse, ah, bh = hinge_fit(x, y, grid)
    j = int(np.argmin(sse[0]))
    tau, a0, b0 = grid[j], float(ah[0, j]), float(bh[0, j])
    bt = Boot(g["block_id"].to_numpy(), a.boot, rng)
    sseb, ab, bb = hinge_fit(x, y, grid, bt.row_w())
    jb = np.argmin(sseb, 1)
    taub = grid[jb]
    ab_, bb_ = ab[np.arange(len(jb)), jb], bb[np.arange(len(jb)), jb]
    n = len(y)
    sse_lin = float(((y - np.polyval(np.polyfit(x, y, 1), x)) ** 2).sum())
    dbic = n * np.log(sse[0, j] / n) + 3 * np.log(n) - (n * np.log(sse_lin / n) + 2 * np.log(n))
    # model-free threshold: lowest bin from which every bin has an upper bound below zero
    thr_free = np.nan
    if len(b_fn):
        neg = (b_fn["ci_hi"] < 0).to_numpy()
        for i in range(len(neg)):
            if neg[i:].all():
                thr_free = float(b_fn["bin_lo"].iloc[i]); break
    hinge = {"n": n, "blocks": int(g["block_id"].nunique()), "tau": float(tau),
             "tau_lo": float(np.percentile(taub, 2.5)), "tau_hi": float(np.percentile(taub, 97.5)),
             "a_below": a0, "a_lo": float(np.percentile(ab_, 2.5)), "a_hi": float(np.percentile(ab_, 97.5)),
             "b_above_per_0.1": b0 / 10, "b_lo": float(np.percentile(bb_, 2.5)) / 10,
             "b_hi": float(np.percentile(bb_, 97.5)) / 10, "dBIC_hinge_minus_linear": float(dbic),
             "threshold_model_free": thr_free,
             "slope_dNDVI_per_0.1": slope[0] / 10, "slope_lo": slope[1] / 10, "slope_hi": slope[2] / 10,
             "slope_albedo_per_0.01": slope_a[0], "slope_alb_lo": slope_a[1], "slope_alb_hi": slope_a[2]}
    pd.DataFrame([hinge]).round(4).to_csv(out / "hinge.csv", index=False)
    pd.DataFrame({"tau": grid, "sse": sse[0], "a": ah[0], "b": bh[0],
                  "boot_share": [(taub == t).mean() for t in grid]}).round(5).to_csv(out / "hinge_grid.csv", index=False)
    log(f"hinge: tau={tau:.2f} ({hinge['tau_lo']:.2f}-{hinge['tau_hi']:.2f}), a={a0:+.2f}, "
        f"b={b0 / 10:+.2f} per 0.1 NDVI, dBIC={dbic:.1f}; model-free threshold {thr_free}")

    # ---------------------------------------------------------------- 7. LaTeX macros and figure
    f2 = lambda v: f"{v:.2f}"
    s2 = lambda v: f"${v:+.2f}$"
    A = att.set_index("analysis")
    vals = {"DRPix": f"{len(px):,}".replace(",", "{,}"),
            "DRGreenN": f"{len(g):,}".replace(",", "{,}"), "DRLossN": f"{len(ls):,}".replace(",", "{,}"),
            "DRAlbN": f"{len(ma):,}".replace(",", "{,}"),
            "DRTau": f2(tau), "DRTauLo": f2(hinge["tau_lo"]), "DRTauHi": f2(hinge["tau_hi"]),
            "DRBelow": s2(a0), "DRAbove": s2(b0 / 10), "DRThrFree": f2(thr_free) if np.isfinite(thr_free) else "--",
            "DRSlope": s2(slope[0] / 10), "DRSlopeLo": s2(slope[1] / 10), "DRSlopeHi": s2(slope[2] / 10),
            "DRSlopeAlb": s2(slope_a[0]) if np.isfinite(slope_a[0]) else "--"}
    for lab, key in [("greening", "Green"), ("loss", "Loss"), ("albedo", "Alb")]:
        if lab in A.index:
            vals[f"DR{key}Eff"] = s2(A.loc[lab, "effect"])
            vals[f"DR{key}CI"] = f"{s2(A.loc[lab, 'ci_lo'])} to {s2(A.loc[lab, 'ci_hi'])}"
            vals[f"DR{key}Pla"] = s2(A.loc[lab, "placebo"]) if np.isfinite(A.loc[lab, "placebo"]) else "--"
    tex = ["% written by scripts/10_ndvi_dose_response.py; do not edit by hand"]
    tex += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in vals.items()]
    (out / "dose_values.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    plot(out, b_dn, b_fn, b_da, grid, tau, a0, b0, hinge)

    info = {k: getattr(a, k) for k in vars(a)}
    info.update({"n_pixels": int(len(px)), "n_greening": int(len(g)), "n_loss": int(len(ls)),
                 "n_albedo": int(len(ma)), "hinge": hinge, "runtime_min": round((time.time() - t0) / 60, 1)})
    (out / "run_info.json").write_text(json.dumps(info, indent=2, default=float), encoding="utf-8")
    log(f"done in {info['runtime_min']} min, results in {out}")


def plot(out, b_dn, b_fn, b_da, grid, tau, a0, b0, hinge):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.45))

    def errbar(axi, b, col="0.2"):
        x = (b["bin_lo"] + b["bin_hi"]) / 2
        axi.errorbar(x, b["effect"], yerr=[b["effect"] - b["ci_lo"], b["ci_hi"] - b["effect"]],
                     fmt="o", ms=3, color=col, ecolor="0.6", elinewidth=0.8, capsize=0)
        axi.axhline(0, color="0.5", lw=0.6)

    errbar(ax[0], b_dn)
    for lab, s in SITES.items():
        ax[0].scatter(s["dN"], s["eff"], marker="*", s=60, color="tab:green", edgecolor="black", lw=0.4, zorder=5)
        ax[0].annotate(lab, (s["dN"], s["eff"]), xytext=(4, 2), textcoords="offset points", fontsize=8)
    ax[0].set_xlabel(r"$\Delta$NDVI, 2021--25 minus 2013--16".replace("--", "–"))
    ax[0].set_ylabel(r"$\Delta$LST vs matched controls (°C)")
    ax[0].set_title("(a) NDVI change", fontsize=9)

    errbar(ax[1], b_fn)
    xx = np.linspace(grid.min(), grid.max(), 100)
    ax[1].plot(xx, a0 + b0 * np.maximum(0, xx - tau), color="tab:red", lw=1.1)
    ax[1].axvspan(hinge["tau_lo"], hinge["tau_hi"], color="tab:red", alpha=0.12, lw=0)
    ax[1].axvline(tau, color="tab:red", lw=0.6, ls="--")
    ax[1].annotate(f"τ = {tau:.2f}", (tau, ax[1].get_ylim()[0]), xytext=(3, 4), textcoords="offset points",
                   fontsize=8, color="tab:red")
    ax[1].set_xlabel("NDVI after greening (2021–25)")
    ax[1].set_title("(b) Greening pixels", fontsize=9)

    if len(b_da):
        errbar(ax[2], b_da)
    ax[2].set_xlabel(r"$\Delta$albedo (stable NDVI)")
    ax[2].set_title("(c) Albedo increase", fontsize=9)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(out / "fig_dose_response.pdf", bbox_inches="tight")
    fig.savefig(out / "fig_dose_response.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
