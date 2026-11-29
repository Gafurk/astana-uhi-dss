"""
11_importance_collinearity.py  -  is the small importance of NDVI an artefact of its collinearity with NDBI?

Usage (from the repository root, inside .venv):
  python scripts/11_importance_collinearity.py out/astana_dataset.parquet out/feature_groups.json out/importance_check
  quick trial:  ... --quick

All checks use the main configuration of 04_train_models.py and the same five spatial folds
(GroupKFold by 4 x 4 km block on 2013-2023, the same training and test subsamples: the random
generator of each fold is seeded as in 04). The evaluation is on the held-out blocks of each fold,
whereas the SHAP and permutation values of 04 were computed on randomly drawn records.

  1. Collinearity: Pearson and Spearman correlations of the predictors and variance inflation
     factors (VIF) on the development records.
  2. Grouped permutation importance (RF and XGBoost): the columns of a group are permuted together
     with one row permutation, which keeps their joint distribution. Groups: each predictor alone,
     NDVI+NDBI, NDVI+NDBI+albedo (surface) and the four structural predictors.
  3. Drop-column importance: the model is refitted without NDBI, without NDVI and without both;
     increase of the held-out MAE against the full model. For XGBoost the mean |SHAP| of NDVI in the
     model without NDBI is also given.
  4. Accumulated local effects (ALE, first order, 20 quantile bins) and partial dependence (PDP) of
     NDVI, NDBI and albedo, for all held-out records and separately for built-up and other pixels.
     ALE is not distorted by correlated predictors, PDP is; a large gap between them is a sign of
     extrapolation. Reported as the range of the curve between the 5th and 95th percentile.

Output: correlation.csv, vif.csv, grouped_permutation.csv, drop_column.csv, shap_without_ndbi.csv,
ale_pdp.csv, effect_ranges.csv, run_info.json, fig_ale.pdf/.png.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

GROUPS_EXTRA = {"NDVI+NDBI": ["LOO_NDVI", "LOO_NDBI"],
                "surface (NDVI+NDBI+albedo)": ["LOO_NDVI", "LOO_NDBI", "LOO_ALBEDO"],
                "structural": ["ELEV", "POP_DENS", "DIST_WATER_M", "DIST_GREEN_M"]}
DROPS = {"without NDBI": ["LOO_NDBI"], "without NDVI": ["LOO_NDVI"], "without NDVI and NDBI": ["LOO_NDVI", "LOO_NDBI"]}
CURVES = ["LOO_NDVI", "LOO_NDBI", "LOO_ALBEDO"]


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def make(name, seed, quick):
    if name == "rf":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=50 if quick else 300, min_samples_leaf=5,
                                     max_features=0.5, n_jobs=-1, random_state=seed)
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=150 if quick else 800, learning_rate=0.05, max_depth=8,
                        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                        tree_method="hist", n_jobs=-1, random_state=seed)


def mae(y, p):
    return float(np.mean(np.abs(p - y)))


def ale(model, X, j, k=20):
    """First-order ALE of column j on quantile bins; returns edges, centred ALE, counts."""
    x = X[:, j]
    z = np.unique(np.quantile(x, np.linspace(0, 1, k + 1)))
    idx = np.clip(np.searchsorted(z, x, side="left"), 1, len(z) - 1)
    lo, hi = X.copy(), X.copy()
    lo[:, j], hi[:, j] = z[idx - 1], z[idx]
    with np.errstate(all="ignore"):
        dlt = model.predict(hi) - model.predict(lo)
    nb = len(z) - 1
    cnt = np.bincount(idx - 1, minlength=nb).astype(float)
    mean_d = np.bincount(idx - 1, dlt, nb) / np.maximum(cnt, 1)
    f = np.concatenate([[0.0], np.cumsum(mean_d)])
    mid = (f[:-1] + f[1:]) / 2
    f -= (mid * cnt).sum() / cnt.sum()
    return z, f, cnt


def pdp(model, X, j, grid):
    out = []
    Xg = X.copy()
    for v in grid:
        Xg[:, j] = v
        with np.errstate(all="ignore"):
            out.append(model.predict(Xg).mean())
    out = np.asarray(out)
    return out - out.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("groups")
    ap.add_argument("out")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--test-years", type=int, nargs="+", default=[2024, 2025])
    ap.add_argument("--models", nargs="+", default=["rf", "xgb"])
    ap.add_argument("--max-train", type=int, default=300_000)
    ap.add_argument("--max-test", type=int, default=150_000)
    ap.add_argument("--n-eval", type=int, default=20_000, help="held-out records per fold for permutation, ALE, PDP")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--no-drop", action="store_true", help="skip the refits without NDVI/NDBI")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.max_train, a.max_test, a.n_eval, a.repeats, a.folds = 30_000, 15_000, 3_000, 2, 3
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    feats = json.loads(Path(a.groups).read_text(encoding="utf-8"))["configs"]["main"]
    groups = {f: [f] for f in feats}
    groups.update(GROUPS_EXTRA)

    # ---------------------------------------------------------------- data, as in 04
    log("reading the table ...")
    cols = sorted(set(["pixel_id", "block_id", "urban_stratum", "acq_key", "year", "LST_C"] + feats))
    d = pd.read_parquet(a.parquet, columns=cols)
    d["acq_key"] = d["acq_key"].astype("category")
    for c in d.columns:
        if d[c].dtype == np.float64:
            d[c] = d[c].astype(np.float32)
    d["y"] = (d["LST_C"] - d.groupby("acq_key", observed=True)["LST_C"].transform("median")).astype(np.float32)
    dc = d.dropna(subset=feats)
    del d
    yrs, blk = dc["year"].to_numpy(), dc["block_id"].to_numpy()
    dev_pos = np.flatnonzero(~np.isin(yrs, a.test_years))
    log(f"development records {len(dev_pos)}")

    # ---------------------------------------------------------------- 1. collinearity
    sm = dc.iloc[np.random.default_rng(a.seed).choice(dev_pos, min(500_000, len(dev_pos)), replace=False)][feats]
    pear, spear = sm.corr(), sm.corr(method="spearman")
    corr = pear.stack().rename("pearson").to_frame().join(spear.stack().rename("spearman"))
    corr.index.names = ["a", "b"]
    corr.round(3).to_csv(out / "correlation.csv")
    # VIF = diagonal of the inverse correlation matrix, in float64 (a float32 regression gave wrong R2 on macOS)
    inv = np.linalg.inv(sm.astype(np.float64).corr().to_numpy())
    vif = [{"feature": f, "R2_on_others": 1 - 1 / inv[i, i], "VIF": inv[i, i]} for i, f in enumerate(feats)]
    pd.DataFrame(vif).round(3).to_csv(out / "vif.csv", index=False)
    log(f"NDVI-NDBI: Pearson {pear.loc['LOO_NDVI', 'LOO_NDBI']:.2f}, Spearman {spear.loc['LOO_NDVI', 'LOO_NDBI']:.2f}; "
        "VIF " + ", ".join("%s=%.1f" % (v["feature"], v["VIF"]) for v in vif))

    # ---------------------------------------------------------------- folds
    from sklearn.model_selection import GroupKFold
    splits = []
    for k, (itr, ite) in enumerate(GroupKFold(n_splits=a.folds).split(dev_pos, groups=blk[dev_pos])):
        splits.append((f"spatial_f{k + 1}", dev_pos[itr], dev_pos[ite]))
    perm_rows, drop_rows, shap_rows, curve_rows = [], [], [], []
    jf = {f: feats.index(f) for f in feats}
    for i, (sname, ptr, pte) in enumerate(splits, start=1):
        srng = np.random.default_rng(a.seed + i)           # as in 04 (main is the first configuration)
        te = dc.iloc[np.sort(srng.choice(pte, min(a.max_test, len(pte)), replace=False))]
        tr = dc.iloc[np.sort(srng.choice(ptr, min(a.max_train, len(ptr)), replace=False))]
        ev = te.sample(n=min(a.n_eval, len(te)), random_state=a.seed)
        Xtr, ytr = tr[feats].to_numpy(np.float32), tr["y"].to_numpy(np.float32)
        Xev, yev = ev[feats].to_numpy(np.float32), ev["y"].to_numpy(np.float32)
        Xte, yte = te[feats].to_numpy(np.float32), te["y"].to_numpy(np.float32)
        urb = ev["urban_stratum"].to_numpy()
        prng = np.random.default_rng(a.seed + 100 + i)
        for mname in a.models:
            t1 = time.time()
            with np.errstate(all="ignore"):
                m = make(mname, a.seed, a.quick).fit(Xtr, ytr)
                base_te = mae(yte, m.predict(Xte))
                base = mae(yev, m.predict(Xev))
            # 2. grouped permutation
            for gname, gcols in groups.items():
                js = [jf[c] for c in gcols]
                inc = []
                for _ in range(a.repeats):
                    Xp = Xev.copy()
                    perm = prng.permutation(len(Xp))
                    Xp[:, js] = Xev[perm][:, js]
                    with np.errstate(all="ignore"):
                        inc.append(mae(yev, m.predict(Xp)) - base)
                perm_rows.append({"model": mname, "fold": sname, "group": gname, "n_cols": len(gcols),
                                  "mae_increase": float(np.mean(inc))})
            # 4. ALE and PDP
            for f in CURVES:
                j = jf[f]
                for lab, sel in [("all", np.ones(len(Xev), bool)), ("built-up", urb == 1), ("other", urb == 0)]:
                    if sel.sum() < 500:
                        continue
                    z, fa, cnt = ale(m, Xev[sel], j)
                    fp = pdp(m, Xev[sel], j, z)
                    for q, (zz, va, vp) in enumerate(zip(z, fa, fp)):
                        curve_rows.append({"model": mname, "fold": sname, "feature": f, "subset": lab, "q": q,
                                           "x": float(zz), "ale": float(va), "pdp": float(vp)})
            # 3. drop-column and SHAP without NDBI
            drop_rows.append({"model": mname, "fold": sname, "variant": "full", "mae": base_te, "mae_increase": 0.0})
            if not a.no_drop:
                for vname, dcols in DROPS.items():
                    keep = [c for c in feats if c not in dcols]
                    kj = [jf[c] for c in keep]
                    with np.errstate(all="ignore"):
                        m2 = make(mname, a.seed, a.quick).fit(Xtr[:, kj], ytr)
                        e2 = mae(yte, m2.predict(Xte[:, kj]))
                    drop_rows.append({"model": mname, "fold": sname, "variant": vname, "mae": e2,
                                      "mae_increase": e2 - base_te})
                    if mname == "xgb" and vname == "without NDBI":
                        import xgboost as xgb
                        c2 = m2.get_booster().predict(xgb.DMatrix(Xev[:, kj]), pred_contribs=True)[:, :-1]
                        c1 = m.get_booster().predict(xgb.DMatrix(Xev), pred_contribs=True)[:, :-1]
                        for f in keep:
                            shap_rows.append({"fold": sname, "feature": f,
                                              "shap_full": float(np.abs(c1[:, jf[f]]).mean()),
                                              "shap_without_ndbi": float(np.abs(c2[:, keep.index(f)]).mean())})
            log(f"  {sname} {mname}: MAE {base_te:.3f} ({time.time() - t1:.0f} s)")

    # ---------------------------------------------------------------- summaries
    pr = pd.DataFrame(perm_rows)
    pr.round(5).to_csv(out / "grouped_permutation_folds.csv", index=False)
    ps = (pr.groupby(["model", "group"]).agg(n_cols=("n_cols", "first"), mean=("mae_increase", "mean"),
                                              sd_folds=("mae_increase", "std")).reset_index())
    single = ps[ps["n_cols"] == 1].set_index(["model", "group"])["mean"]
    def sum_single(row):
        cs = GROUPS_EXTRA.get(row["group"], [row["group"]])
        return sum(single.get((row["model"], c), np.nan) for c in cs)
    ps["sum_of_single"] = ps.apply(sum_single, axis=1)
    ps.sort_values(["model", "mean"], ascending=[True, False]).round(4).to_csv(out / "grouped_permutation.csv", index=False)
    log("\n" + ps.round(3).to_string(index=False))

    dr = pd.DataFrame(drop_rows)
    dr.round(5).to_csv(out / "drop_column_folds.csv", index=False)
    ds = dr.groupby(["model", "variant"]).agg(mae=("mae", "mean"), mae_increase=("mae_increase", "mean"),
                                              sd_folds=("mae_increase", "std"),
                                              folds_worse=("mae_increase", lambda v: int((v > 0).sum()))).reset_index()
    ds.round(4).to_csv(out / "drop_column.csv", index=False)
    log("\n" + ds.round(3).to_string(index=False))
    if shap_rows:
        sh = pd.DataFrame(shap_rows).groupby("feature")[["shap_full", "shap_without_ndbi"]].mean()
        sh.sort_values("shap_without_ndbi", ascending=False).round(4).to_csv(out / "shap_without_ndbi.csv")
        log("\n" + sh.round(3).to_string())

    cr = pd.DataFrame(curve_rows)
    cm = (cr.groupby(["model", "feature", "subset", "q"])[["x", "ale", "pdp"]].mean().reset_index())
    cm.round(5).to_csv(out / "ale_pdp.csv", index=False)
    rng_rows = []
    for (mname, f, lab), s in cm.groupby(["model", "feature", "subset"]):
        s = s.sort_values("q")
        n = len(s)
        q5, q95 = int(round(0.05 * (n - 1))), int(round(0.95 * (n - 1)))
        sub = s.iloc[q5:q95 + 1]
        rng_rows.append({"model": mname, "feature": f, "subset": lab,
                         "x_p5": s["x"].iloc[q5], "x_p95": s["x"].iloc[q95],
                         "ale_range": float(sub["ale"].max() - sub["ale"].min()),
                         "ale_p95_minus_p5": float(s["ale"].iloc[q95] - s["ale"].iloc[q5]),
                         "pdp_range": float(sub["pdp"].max() - sub["pdp"].min())})
    rr = pd.DataFrame(rng_rows)
    rr.round(3).to_csv(out / "effect_ranges.csv", index=False)
    log("\n" + rr.round(2).to_string(index=False))

    plot(out, cm, a.models)
    info = {k: getattr(a, k) for k in vars(a)}
    info.update({"features": feats, "runtime_min": round((time.time() - t0) / 60, 1),
                 "pearson_ndvi_ndbi": float(pear.loc["LOO_NDVI", "LOO_NDBI"]),
                 "spearman_ndvi_ndbi": float(spear.loc["LOO_NDVI", "LOO_NDBI"])})
    (out / "run_info.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    log(f"done in {info['runtime_min']} min, results in {out}")


def plot(out, cm, models):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    names = {"LOO_NDVI": "NDVI", "LOO_NDBI": "NDBI", "LOO_ALBEDO": "Albedo"}
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.3), sharey=True)
    col = {"rf": "tab:blue", "xgb": "tab:orange"}
    for i, f in enumerate(CURVES):
        for mname in models:
            s = cm[(cm.model == mname) & (cm.feature == f) & (cm.subset == "all")].sort_values("q")
            if not len(s):
                continue
            s = s.iloc[1:-1]                       # drop the extreme quantiles
            ax[i].plot(s["x"], s["ale"], color=col.get(mname, "k"), lw=1.2, label=f"ALE, {mname.upper()}")
            ax[i].plot(s["x"], s["pdp"], color=col.get(mname, "k"), lw=0.9, ls="--", label=f"PDP, {mname.upper()}")
        ax[i].axhline(0, color="0.6", lw=0.5)
        ax[i].set_xlabel(names[f] + " (LOO composite)")
        ax[i].set_title(f"({'abc'[i]}) {names[f]}", fontsize=9)
    ax[0].set_ylabel("Effect on LST anomaly (°C)")
    ax[0].legend(fontsize=7, frameon=False)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(out / "fig_ale.pdf", bbox_inches="tight")
    fig.savefig(out / "fig_ale.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
