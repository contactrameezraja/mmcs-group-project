"""Key numbers and charts from the cleaned data (run clean_data.py first).

Version 2 (2 November 2026): Tuesdays kept, 2025 onwards treated as the current system,
base case = the client's farm is last in line (wf_unsold_A_MW).

Writes outputs/key_numbers.json and four charts in figures/.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

HERE = Path(__file__).parent
OUT, FIG = HERE / "outputs", HERE / "figures"
FIG.mkdir(exist_ok=True)
BLUE, ORANGE, GREY, BAND, INK, QUIET, GRID = "#1f6fd1", "#c2580e", "#a6a6a6", "#e4e4e4", "#222222", "#666666", "#ececec"
# Calibri (or its free twin Carlito) if installed, otherwise matplotlib's own font, so no font warnings
_installed = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
FONT = next((f for f in ("Calibri", "Carlito") if f in _installed), "DejaVu Sans")
plt.rcParams.update({"font.family": [FONT], "font.size": 9.5, "axes.edgecolor": "#9a9a9a",
                     "axes.linewidth": 0.6, "xtick.color": "#555555", "ytick.color": "#555555", "axes.labelcolor": "#333333",
                     "xtick.major.size": 0, "ytick.major.size": 0})
DAYNAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def tidy(ax):
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)


def longest(mask):
    best, cur, st, span = 0, 0, None, (None, None)
    for d, v in mask.items():
        if v:
            cur += 1
            st = d if cur == 1 else st
            if cur > best:
                best, span = cur, (st, d)
        else:
            cur = 0
    return [best, str(span[0].date()) if span[0] is not None else None, str(span[1].date()) if span[1] is not None else None]


def stats(t, m):
    """Headline numbers for the days selected by mask m (dropout days already excluded)."""
    s = t["gen_total_MW"] >= t["demand_MW"]
    w = t.loc[m, "wind_farm_MW"]
    k = {"days": int(m.sum()), "surplus_day_pct": round(100 * s[m].mean(), 1),
         "surplus_by_weekday_pct": s[m].groupby(t.index[m].dayofweek).mean().mul(100).round(0).astype(int).tolist(),
         "surplus_by_month_pct": s[m].groupby(t.index[m].month).mean().mul(100).round(0).astype(int).tolist(),
         "wf_mean_MW": round(float(w.mean()), 0), "price_mean": round(float(t.loc[m, "price_GBP_per_MWh"].mean()), 1),
         "price_by_weekday": t.loc[m, "price_GBP_per_MWh"].groupby(t.index[m].dayofweek).mean().round(1).tolist(),
         "price_surplus_days": round(float(t.loc[m & s, "price_GBP_per_MWh"].mean()), 1),
         "price_other_days": round(float(t.loc[m & ~s, "price_GBP_per_MWh"].mean()), 1),
         "demand_by_weekday_GW": (t.loc[m, "demand_MW"].groupby(t.index[m].dayofweek).mean() / 1000).round(2).tolist(),
         "gen_by_weekday_GW": (t.loc[m, "gen_total_MW"].groupby(t.index[m].dayofweek).mean() / 1000).round(2).tolist()}
    yrs = m.sum() / 365.25
    for r in ("A", "B"):
        u = t.loc[m, f"wf_unsold_{r}_MW"]
        k[f"unsold_{r}_pct"] = round(100 * u.sum() / w.sum(), 1)
        k[f"unsold_{r}_GWh_per_year"] = round(float(u.mean() * 24 * 365.25 / 1000), 0)
        k[f"unsold_{r}_by_weekday_pct"] = (u.groupby(u.index.dayofweek).sum() / w.groupby(w.index.dayofweek).sum()).mul(100).round(0).astype(int).tolist()
        k[f"unsold_{r}_days_per_year"] = round(float((u > 0.5).sum() / yrs), 0)
        k[f"unsold_{r}_tuesday_share_pct"] = round(100 * u[u.index.dayofweek == 1].sum() / u.sum(), 0)
        q = u[u > 0.5]
        k[f"unsold_{r}_MW_median_on_unsold_days"] = round(float(q.median()), 0)
    return k


def main():
    t = pd.read_csv(OUT / "daily_clean.csv", parse_dates=["date"], index_col="date")
    ok = ~t["flag_gen_dropout"]
    cur = t["current_system"].astype(bool)
    k = {"days": len(t), "dropout_days": int(t["flag_gen_dropout"].sum()),
         "all_years": stats(t, ok), "current_system": stats(t, ok & cur), "years_2020_2024": stats(t, ok & ~cur)}
    w, s = t.loc[ok, "wind_farm_MW"], (t["gen_total_MW"] >= t["demand_MW"])
    for r in ("A", "B"):
        u = t.loc[ok, f"wf_unsold_{r}_MW"]
        k[f"unsold_{r}_by_year_pct"] = (u.groupby(u.index.year).sum() / w.groupby(w.index.year).sum()).mul(100).round(1).to_dict()
    k["surplus_by_year_pct"] = s[ok].groupby(t.index[ok].year).mean().mul(100).round(0).astype(int).to_dict()
    k["offshore_by_year_MW"] = t["gen_Wind_Offshore"].groupby(t.index.year).mean().round(0).to_dict()
    k["gap_by_year_MW"] = (t.loc[ok, "demand_MW"] - t.loc[ok, "gen_total_MW"]).groupby(t.index[ok].year).mean().round(0).to_dict()
    k["wf_peak_MW"] = float(t["wind_farm_MW"].max())
    k["wf_by_month_MW"] = t["wind_farm_MW"].groupby(t.index.month).mean().round(0).to_dict()
    k["wf_longest_below_10pct_all"] = longest(t["wind_farm_MW"] < 0.1 * t["wind_farm_MW"].max())
    k["wf_longest_below_10pct_current"] = longest(t.loc[cur, "wind_farm_MW"] < 0.1 * t["wind_farm_MW"].max())
    k["longest_no_unsold_A_current"] = longest((t.loc[cur & ok, "wf_unsold_A_MW"] <= 0.5))
    k["hydrogen_value_GBP_per_MWh_at_9_5"] = round(9.5 / 55.9 * 1000, 0)
    (OUT / "key_numbers.json").write_text(json.dumps(k, indent=1, default=str))
    c = k["current_system"]
    x = np.arange(7)

    # Figure 1 - Tuesdays in the current system
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.4), dpi=220)
    a = axes[0]
    a.bar(x - 0.19, c["demand_by_weekday_GW"], 0.36, color=ORANGE)
    a.bar(x + 0.19, c["gen_by_weekday_GW"], 0.36, color=BLUE)
    a.set_ylim(0, 40); a.set_xticks(x); a.set_xticklabels(DAYNAMES)
    a.set_title("Average UK demand and generation (GW)", fontsize=9.5, color=INK, loc="left", pad=6)
    tidy(a)
    a.legend([Patch(facecolor=ORANGE), Patch(facecolor=BLUE)], ["Demand", "Generation"], loc="upper right", ncol=2, frameon=False,
             fontsize=8.5, handlelength=1.2)
    b = axes[1]
    vals = c["unsold_A_by_weekday_pct"]
    b.bar(x, vals, 0.6, color=[BLUE if i == 1 else GREY for i in range(7)])
    for i, v in enumerate(vals):
        b.text(i, v + 1.5, f"{v}%", ha="center", fontsize=8, color=INK)
    b.set_ylim(0, 105); b.set_xticks(x); b.set_xticklabels(DAYNAMES)
    b.set_title("Farm output that cannot be sold (%)", fontsize=9.5, color=INK, loc="left", pad=6)
    tidy(b)
    fig.tight_layout(pad=0.3, w_pad=1.6)
    fig.savefig(FIG / "fig1_tuesday.png"); plt.close(fig)

    # Figure 2 - generation and demand, weekly, raw against rebuilt, with the current system marked
    wk = t[["demand_MW", "gen_total_MW", "gen_total_raw_MW"]].resample("W").mean() / 1000
    fig, ax = plt.subplots(figsize=(6.2, 2.6), dpi=220)
    bad = t.index[t["flag_gen_dropout"]]
    spans, prev = [], None
    for d in bad:
        if prev is not None and (d - prev).days == 1:
            spans[-1][1] = d
        else:
            spans.append([d, d])
        prev = d
    for s0, s1 in spans:
        ax.axvspan(s0 - pd.Timedelta(days=3), s1 + pd.Timedelta(days=3), color=BAND, lw=0, zorder=0)
    ax.axvline(pd.Timestamp("2025-01-01"), color=QUIET, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax.text(pd.Timestamp("2025-01-20"), 43.5, "Current system", fontsize=8.5, color=QUIET, va="center")
    ax.plot(wk.index, wk["gen_total_raw_MW"], color=GREY, lw=1.0, zorder=2)
    ax.plot(wk.index, wk["demand_MW"], color=ORANGE, lw=1.3, zorder=3)
    ax.plot(wk.index, wk["gen_total_MW"], color=BLUE, lw=1.3, zorder=4)
    ax.set_ylim(0, 46); ax.set_yticks([0, 10, 20, 30, 40]); ax.set_ylabel("GW, weekly average")
    ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(pd.Timestamp("2019-12-20"), pd.Timestamp("2026-12-31"))
    tidy(ax)
    handles = [Line2D([], [], color=ORANGE, lw=1.6), Line2D([], [], color=BLUE, lw=1.6), Line2D([], [], color=GREY, lw=1.2), Patch(facecolor=BAND)]
    ax.legend(handles, ["Demand", "Generation (cleaned)", "Generation (raw)", "Dropout spells"], loc="upper left", ncol=4,
              frameon=False, fontsize=8.5, bbox_to_anchor=(0, 1.14), handlelength=1.5, columnspacing=1.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "fig2_gen_demand.png"); plt.close(fig)

    # Figure 3 - share of the farm's output that cannot be sold, by year, base case and alternative
    yrs = sorted(k["unsold_A_by_year_pct"])
    fig, ax = plt.subplots(figsize=(6.2, 2.45), dpi=220)
    xa = np.arange(len(yrs))
    ax.axvspan(4.5, len(yrs) - 0.5, color=BAND, lw=0, zorder=0)
    va = [k["unsold_A_by_year_pct"][y] for y in yrs]
    vb = [k["unsold_B_by_year_pct"][y] for y in yrs]
    ax.bar(xa - 0.19, va, 0.36, color=BLUE, zorder=2)
    ax.bar(xa + 0.19, vb, 0.36, color=ORANGE, zorder=2)
    for i in range(len(yrs)):
        ax.text(xa[i] - 0.19, va[i] + 1.2, f"{va[i]:.0f}", ha="center", fontsize=8, color=INK)
        ax.text(xa[i] + 0.19, vb[i] + 1.2, f"{vb[i]:.0f}", ha="center", fontsize=8, color=INK)
    ax.text(5.5, 66, "Current system", ha="center", fontsize=8.5, color=QUIET)
    ax.set_xticks(xa); ax.set_xticklabels([str(y) if y != 2026 else "2026*" for y in yrs])
    ax.set_ylim(0, 70); ax.set_ylabel("% of the farm's output")
    tidy(ax)
    ax.legend([Patch(facecolor=BLUE), Patch(facecolor=ORANGE)],
              ["Base case, farm is last in line", "Alternative, cut shared by all wind"], loc="upper left", frameon=False, fontsize=8.5,
              ncol=2, bbox_to_anchor=(0, 1.13), handlelength=1.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "fig3_unsold_by_year.png"); plt.close(fig)

    # Figure 4 - duration curve of the unsold output in the current system
    fig, ax = plt.subplots(figsize=(6.2, 2.4), dpi=220)
    m = ok & cur
    yearsN = m.sum() / 365.25
    for r, col, lab in (("A", BLUE, "Base case, last in line"), ("B", ORANGE, "Alternative, shared cut")):
        u = np.sort(t.loc[m, f"wf_unsold_{r}_MW"].values)[::-1]
        u = u[u > 0.5]
        ax.plot(np.arange(1, len(u) + 1) / yearsN, u, color=col, lw=1.5, label=lab)
    ax.set_xlabel("Days per year with at least this much unsold output (current system)")
    ax.set_ylabel("Unsold output (MW)")
    ax.set_xlim(0, 160); ax.set_ylim(0, 1200)
    tidy(ax)
    ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "fig4_duration.png"); plt.close(fig)
    print(json.dumps(k, indent=1, default=str))


if __name__ == "__main__":
    main()
