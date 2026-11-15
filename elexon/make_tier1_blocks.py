"""
make_tier1_blocks.py

Builds the Tier 1 inputs with real Elexon prices and intraday blocks.

Run from the repo root:
    python3 elexon/make_tier1_blocks.py

Reads
    tier1_inputs/tier1_input.csv         the daily Tier 1 input (project prices)
    elexon/elexon_blocks_4.csv           real prices in 4 blocks per day
    elexon/elexon_daily_by_provider.csv  real daily prices

Writes to tier1_inputs/
    tier1_input_realprice.csv   same rows and columns as tier1_input.csv, price replaced by the real
                                daily price (volume weighted APX). Drop-in replacement for the model.
    tier1_input_blocks.csv      one row per day per block (4 blocks), for the intraday model.
    tier1_parameters_v2.csv     parameters with CRF inputs, hydrogen price range and efficiency bins.
    model_checks_realprice.csv  value of doing nothing and of fixed electrolyser sizes at real prices.
    README_blocks.txt           what the files are and how the prices were corrected.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
IN = ROOT / "tier1_inputs"
EX = ROOT / "elexon"

BLOCKS = ["overnight", "morning", "afternoon", "evening"]     # 00-06, 06-12, 12-18, 18-24
HOURS = {"overnight": 6, "morning": 6, "afternoon": 6, "evening": 6}

H2_PRICE = 9.5          # £/kg, brief core case
KWH_PER_KG = 55.9
H2_VALUE = H2_PRICE * 1000 / KWH_PER_KG     # £/MWh of electricity as hydrogen


def crf(r, n):
    return r * (1 + r) ** n / ((1 + r) ** n - 1)


def main():
    daily = pd.read_csv(IN / "tier1_input.csv", parse_dates=["date"])
    real = pd.read_csv(EX / "elexon_daily_by_provider.csv", parse_dates=["date"])
    blk = pd.read_csv(EX / "elexon_blocks_4.csv", parse_dates=["date"])

    # 1. Daily file with the real price swapped in
    rp = daily.merge(real[["date", "price_volume_weighted"]], on="date", how="left")
    missing = rp["price_volume_weighted"].isna().sum()
    if missing:
        print(f"Warning: {missing} days have no Elexon price, keeping the project price for those")
        rp["price_volume_weighted"] = rp["price_volume_weighted"].fillna(rp["price_GBP_per_MWh"] * 2)
    rp["price_project_GBP_per_MWh"] = daily["price_GBP_per_MWh"]
    rp["price_GBP_per_MWh"] = rp["price_volume_weighted"].round(2)
    rp = rp.drop(columns="price_volume_weighted")
    rp.to_csv(IN / "tier1_input_realprice.csv", index=False, lineterminator="\n")
    ratio = (rp["price_project_GBP_per_MWh"] / rp["price_GBP_per_MWh"]).median()
    print(f"tier1_input_realprice.csv: {len(rp)} days, mean real price £{rp['price_GBP_per_MWh'].mean():.1f}/MWh "
          f"(project £{rp['price_project_GBP_per_MWh'].mean():.1f}), median project/real ratio {ratio:.3f}")

    # 2. Block file: one row per day per block. Farm output and room are split in proportion to block
    #    hours (the data is daily, so within-day shape of wind and demand is not known). Prices are real.
    price_cols = [f"price_{b}" for b in BLOCKS]
    b = blk[["date"] + price_cols].copy()
    long = daily.merge(b, on="date", how="inner")
    rows = []
    for _, r in long.iterrows():
        for i, name in enumerate(BLOCKS):
            share = HOURS[name] / 24
            rows.append({
                "date": r["date"].date(), "weekday": r["weekday"], "block": name, "block_index": i + 1,
                "hours": HOURS[name],
                "farm_MWh": round(r["farm_MWh"] * share, 3),
                "room_MWh": round(r["room_MWh"] * share, 3),
                "room_shared_MWh": round(r["room_shared_MWh"] * share, 3),
                "unsold_MWh": round(r["unsold_MWh"] * share, 3),
                "unsold_shared_MWh": round(r["unsold_shared_MWh"] * share, 3),
                "price_GBP_per_MWh": round(r[f"price_{name}"], 2),
                "follows_gap": r["follows_gap"],
            })
    out = pd.DataFrame(rows)
    out.to_csv(IN / "tier1_input_blocks.csv", index=False, lineterminator="\n")
    spread = out.groupby("date")["price_GBP_per_MWh"].agg(lambda s: s.max() - s.min())
    above = (out["price_GBP_per_MWh"] > H2_VALUE).mean() * 100
    print(f"tier1_input_blocks.csv: {len(out)} rows ({out['date'].nunique()} days x 4 blocks), "
          f"mean within-day spread £{spread.mean():.1f}/MWh, {above:.1f}% of blocks price above hydrogen value £{H2_VALUE:.0f}/MWh")

    # 3. Parameters v2
    base = pd.read_csv(IN / "tier1_parameters.csv")
    extra = pd.DataFrame([
        # costs, central with low/high in the note (NESO, Modo/Ember, HAR1, Green Book)
        ("electrolyser_capex_GBP_per_kW", 2010, "£/kW", "NESO LCOH data portal, PEM build 2025 (low 1100, high 2500 from IEA range)"),
        ("electrolyser_fixed_opex_pct_capex", 2.75, "% of capex per year", "NESO"),
        ("electrolyser_lifetime_years", 25, "years", "NESO (low 20, high 30)"),
        ("battery_capex_GBP_per_MWh", 245000, "£/MWh", "Brief €288k/MWh at 0.85 £/€ (low 95000 Ember 2025, high 290000)"),
        ("battery_fixed_opex_pct_capex", 2.5, "% of capex per year", "Team assumption"),
        ("battery_lifetime_years", 15, "years", "Team assumption (low 10, high 20)"),
        ("discount_rate", 0.08, "fraction", "Commercial WACC (low 0.03 Green Book, high 0.12)"),
        ("crf_electrolyser", round(crf(0.08, 25), 5), "per year", "r(1+r)^n/((1+r)^n-1), r=0.08, n=25"),
        ("crf_battery", round(crf(0.08, 15), 5), "per year", "r=0.08, n=15"),
        ("annual_cost_electrolyser_GBP_per_MW", round((crf(0.08, 25) + 0.0275) * 2010 * 1000), "£/MW/year", "capex x (CRF + fixed opex)"),
        ("annual_cost_battery_GBP_per_MWh", round((crf(0.08, 15) + 0.025) * 245000), "£/MWh/year", "capex x (CRF + fixed opex)"),
        # hydrogen price range
        ("hydrogen_price_central_GBP_per_kg", 9.5, "£/kg", "Brief, HAR1 strike price £241/MWh"),
        ("hydrogen_price_low_GBP_per_kg", 4.0, "£/kg", "RenewableUK target below £100/MWh"),
        ("hydrogen_price_high_GBP_per_kg", 12.0, "£/kg", "Upper bound for sensitivity"),
        ("hydrogen_value_central_GBP_per_MWh", round(H2_VALUE, 1), "£/MWh electricity", "9.5 x 1000 / 55.9"),
        # electrolyser efficiency bins (Kit meeting, piecewise linear) - placeholder shares to confirm with a source
        ("electrolyser_min_load_brief", 0.20, "fraction of capacity", "Brief"),
        ("electrolyser_min_load_industry", 0.60, "fraction of capacity", "Kit meeting, typical operating floor"),
        ("efficiency_bin_20_40_pct_load", 0.80, "relative H2 yield", "Piecewise linear bin, to confirm"),
        ("efficiency_bin_40_60_pct_load", 0.90, "relative H2 yield", "Piecewise linear bin, to confirm"),
        ("efficiency_bin_60_100_pct_load", 1.00, "relative H2 yield", "Piecewise linear bin, to confirm"),
        # price correction
        ("price_correction_factor", 2.0, "multiplier", "Project prices are the mean of APX and a dead N2EX feed (ratio 0.494)"),
        ("real_price_source", "Elexon Insights API, market index (APX, volume weighted)", "", "elexon/pull_elexon_prices.py"),
    ], columns=["parameter", "value", "unit", "source"])
    pd.concat([base, extra], ignore_index=True).to_csv(IN / "tier1_parameters_v2.csv", index=False, lineterminator="\n")
    print(f"tier1_parameters_v2.csv: {len(base)} original + {len(extra)} new parameters")

    # 4. Check table at real prices, daily model, no battery, last in line
    W, R, p = rp["farm_MWh"].to_numpy(), rp["room_MWh"].to_numpy(), rp["price_GBP_per_MWh"].to_numpy()
    scale = 365 / len(rp)
    rows = []
    for size in [0, 20, 50, 100, 200, 400, 800]:
        if size == 0:
            h2 = np.zeros_like(W)
        else:
            # hydrogen is no longer always better than selling, so take the better of on and off each day
            lo, hi = 24 * 0.2 * size, np.minimum(24 * size, W)
            can = hi >= lo
            off = np.maximum(p, 0) * np.minimum(W, R)
            best_h = np.zeros_like(W)
            best_v = off.copy()
            for h in [np.full_like(W, lo), hi, np.clip(W - R, lo, hi)]:
                v = H2_VALUE * h + np.maximum(p, 0) * np.minimum(W - h, R)
                better = can & (v > best_v)
                best_v = np.where(better, v, best_v)
                best_h = np.where(better, h, best_h)
            h2 = best_h
        sold = np.minimum(W - h2, R)
        rows.append({
            "electrolyser_MW": size,
            "power_income_GBPm_per_year": round((sold * p).sum() * scale / 1e6, 2),
            "hydrogen_income_GBPm_per_year": round((h2 * H2_VALUE).sum() * scale / 1e6, 2),
            "total_income_GBPm_per_year": round(((sold * p).sum() + (h2 * H2_VALUE).sum()) * scale / 1e6, 2),
            "hydrogen_tonnes_per_year": int(round(h2.sum() / KWH_PER_KG * scale)),
            "days_hydrogen_beats_selling_pct": round(100 * (p < H2_VALUE).mean(), 1),
            "wasted_GWh_per_year": round((W - h2 - sold).sum() * scale / 1000, 1),
        })
    chk = pd.DataFrame(rows)
    chk.to_csv(IN / "model_checks_realprice.csv", index=False, lineterminator="\n")
    print("\nmodel_checks_realprice.csv (daily, last in line, no battery):")
    print(chk.to_string(index=False))

    (IN / "README_blocks.txt").write_text(f"""Tier 1 inputs with real prices and intraday blocks (15 November 2026)

Made by elexon/make_tier1_blocks.py from tier1_input.csv and the Elexon pull in elexon/.

Price correction
  The project prices are the mean of two Elexon market index providers, APX and N2EX. N2EX reported zero
  on 99.7% of settlement periods in 2025-26, so the project price is half the real market price on every day
  (median project / real = 0.494). Tuesdays were a further 10% low (0.446). The Tuesday dip in the project
  data is therefore a processing artefact, not a market pattern. Real prices here are the APX market index,
  volume weighted, from the Elexon Insights API.

tier1_input_realprice.csv
  Same 580 rows and columns as tier1_input.csv. price_GBP_per_MWh is now the real daily price and the old
  value is kept in price_project_GBP_per_MWh. Drop-in replacement for the daily model.

tier1_input_blocks.csv
  One row per day per block, 4 blocks of 6 hours (overnight 00-06, morning 06-12, afternoon 12-18,
  evening 18-24). Energy columns are the daily values split in proportion to block hours, because the data
  is daily and the within-day shape of wind and demand is not known. Prices are the real block means.
  All energy in MWh per block. This is the input for the intraday battery model.

tier1_parameters_v2.csv
  tier1_parameters.csv plus the cost inputs (capex, opex, lifetime, discount rate), the capital recovery
  factors and annualised costs, the hydrogen price range, the electrolyser efficiency bins from the Kit
  meeting (yields to confirm against a source) and the price correction.

model_checks_realprice.csv
  What the daily model should give at real prices with no battery and the electrolyser size fixed, last in
  line. At real prices hydrogen at £{H2_VALUE:.0f}/MWh no longer beats selling on every day, so the check takes
  the better of on and off each day.
""")
    print("\nREADME_blocks.txt written. Done.")


if __name__ == "__main__":
    main()
