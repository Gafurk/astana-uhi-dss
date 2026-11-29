"""
13_fig_greening_evidence.py  -  figure of the article with the city-wide dose-response and the green belt
cohorts, drawn from the tables of 10_ndvi_dose_response.py and 12_green_belt.py (no recomputation).

Usage (from the repository root, inside .venv):
  python scripts/13_fig_greening_evidence.py out/dose_response out/green_belt out/figures

Panels
  (a) city-wide: LST change against matched stable-NDVI controls by NDVI change (bins_dndvi.csv);
  (b) greening pixels: the same effect by NDVI after greening, with the hinge model (bins_final_ndvi.csv,
      hinge.csv);
  (c) green belt: LST of one cohort minus another, change against 1986-1996 by period (belt_pairs.csv).
Output: fig_greening_evidence.pdf/.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    dose, belt, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    b_dn = pd.read_csv(dose / "bins_dndvi.csv")
    b_fn = pd.read_csv(dose / "bins_final_ndvi.csv")
    h = pd.read_csv(dose / "hinge.csv").iloc[0]
    pairs = pd.read_csv(belt / "belt_pairs.csv")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.55), gridspec_kw={"width_ratios": [1, 1, 1.15]})

    def errbar(axi, b, col="0.15"):
        x = (b["bin_lo"] + b["bin_hi"]) / 2
        axi.errorbar(x, b["effect"], yerr=[b["effect"] - b["ci_lo"], b["ci_hi"] - b["effect"]],
                     fmt="o", ms=3, color=col, ecolor="0.6", elinewidth=0.8, capsize=0)
        axi.axhline(0, color="0.5", lw=0.6)

    errbar(ax[0], b_dn)
    ax[0].set_xlabel("NDVI change, 2021–25 minus 2013–16")
    ax[0].set_ylabel("LST change vs controls (°C)")
    ax[0].set_title("(a) City, all changed pixels", fontsize=9)

    errbar(ax[1], b_fn)
    tau, a0, b0 = float(h["tau"]), float(h["a_below"]), float(h["b_above_per_0.1"]) * 10
    xx = np.linspace(0.1, max(0.75, b_fn["bin_hi"].max()), 100)
    ax[1].axvspan(h["tau_lo"], h["tau_hi"], color="tab:red", alpha=0.12, lw=0)
    ax[1].plot(xx, a0 + b0 * np.maximum(0, xx - tau), color="tab:red", lw=1.1)
    ax[1].text(tau + 0.01, ax[1].get_ylim()[0] + 0.05 * np.diff(ax[1].get_ylim())[0], f"τ = {tau:.2f}",
               fontsize=8, color="tab:red")
    ax[1].set_xlabel("NDVI after greening, 2021–25")
    ax[1].set_title("(b) City, greening pixels", fontsize=9)

    p = pairs.dropna(subset=["change"])
    show = {"early-late": ("Early minus late", "#1b5e20", "o"), "mid-late": ("Mid minus late", "#66bb6a", "s")}
    periods = list(dict.fromkeys(pairs["period"]))[1:]
    xpos = {per: i for i, per in enumerate(periods)}
    for k, (pair, (lab, col, mk)) in enumerate(show.items()):
        s = p[p["pair"] == pair]
        x = np.array([xpos[v] for v in s["period"]]) + (k - 0.5) * 0.32
        ax[2].errorbar(x, s["change"], yerr=[s["change"] - s["ci_lo_year"], s["ci_hi_year"] - s["change"]],
                       fmt=mk, ms=3.5, color=col, ecolor=col, elinewidth=0.8, capsize=0, label=lab)
        for xi, yi, dn in zip(x, s["ci_lo_year"], s["dNDVI_change"]):
            dn = 0.0 if abs(dn) < 0.005 else dn
            ax[2].text(xi, yi - 0.12, f"{dn:+.2f}", ha="center", va="top", fontsize=6.5, color=col)
    ax[2].axhline(0, color="0.5", lw=0.6)
    ax[2].set_xticks(range(len(periods)))
    ax[2].set_xticklabels([v.replace("-", "–") for v in periods], fontsize=7.5)
    ax[2].set_xlabel("Period (change vs 1986–1996)")
    ax[2].set_ylabel("LST difference change (°C)")
    ax[2].set_title("(c) Green belt, cohort vs cohort", fontsize=9)
    ax[2].legend(fontsize=7, frameon=False, loc="lower right", handletextpad=0.2)
    lo = min(p["ci_lo_year"].min() - 1.4, ax[2].get_ylim()[0])
    ax[2].set_ylim(lo, ax[2].get_ylim()[1])
    fig.tight_layout(w_pad=0.9)
    fig.savefig(out / "fig_greening_evidence.pdf", bbox_inches="tight")
    fig.savefig(out / "fig_greening_evidence.png", dpi=200, bbox_inches="tight")
    print("written", out / "fig_greening_evidence.pdf")


if __name__ == "__main__":
    main()
