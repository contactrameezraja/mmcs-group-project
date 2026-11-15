"""
make_price_figure.py

Figure for the data section: the brief price against the real APX price, 2025 to 2026.

Run from the repo root:
    python3 elexon/make_price_figure.py

Reads  elexon/price_comparison.csv
Writes figures/price_brief_vs_real.png  (and .pdf)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

# Same chart style as tier1_model.ipynb
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK_2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
    "text.color": INK, "legend.frameon": False, "font.size": 9, "lines.linewidth": 1.4,
})

cmp = pd.read_csv(ROOT / "elexon" / "price_comparison.csv", parse_dates=["date"]).sort_values("date")
brief = cmp["price_GBP_per_MWh"]
real = cmp["price_volume_weighted"]
ratio = brief / real

# weekly means so the lines are readable over 20 months
wk = cmp.set_index("date")[["price_GBP_per_MWh", "price_volume_weighted"]].resample("W").mean()

fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})

ax.plot(wk.index, wk["price_volume_weighted"], color=PALETTE[1], label="Real APX price (Elexon)")
ax.plot(wk.index, wk["price_GBP_per_MWh"], color=PALETTE[0], label="Price in the brief")
ax.plot(wk.index, wk["price_volume_weighted"] / 2, color=PALETTE[1], ls=":", lw=1, label="Real price ÷ 2")
ax.set_ylabel("£/MWh, weekly mean")
ax.set_title("The brief price is half the real market price, 2025–2026")
ax.legend(loc="upper left", ncol=3)
ax.set_ylim(0, None)

ax2.scatter(cmp["date"], ratio, s=6, color=INK_2, alpha=0.5, label="Daily ratio")
tue = cmp["weekday"].eq("Tue")
ax2.scatter(cmp.loc[tue, "date"], ratio[tue], s=8, color=PALETTE[3], label="Tuesdays")
ax2.axhline(0.5, color=MUTED, lw=1, ls="--")
ax2.set_ylim(0.3, 0.7)
ax2.set_ylabel("Brief ÷ real")
ax2.text(cmp["date"].iloc[-1], 0.5, " 0.5", va="center", color=INK_2)
ax2.legend(loc="upper left", ncol=2)
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))

med_all, med_tue = ratio.median(), ratio[tue].median()
ax2.text(0.99, 0.08, f"median ratio {med_all:.3f}, Tuesdays {med_tue:.3f}",
         transform=ax2.transAxes, ha="right", color=INK_2)

plt.tight_layout()
plt.savefig(OUT / "price_brief_vs_real.png", dpi=200, bbox_inches="tight")
plt.savefig(OUT / "price_brief_vs_real.pdf", bbox_inches="tight")
print(f"Saved figures/price_brief_vs_real.png and .pdf. Median ratio {med_all:.3f}, Tuesdays {med_tue:.3f}, "
      f"mean brief £{brief.mean():.1f}, mean real £{real.mean():.1f}")
