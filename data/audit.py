"""Audit of the five MMCS project data files: coverage, gaps, time stamps, day alignment,
units, outliers and consistency. Prints a report; changes nothing."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

RAW = Path(__file__).parent / "raw"
pd.set_option("display.width", 160)


def load():
    fuel = pd.read_csv(RAW / "daily_generation_by_fuel.csv", parse_dates=["date"])
    total = pd.read_csv(RAW / "daily_generation_total.csv", parse_dates=["date"])
    dem = pd.read_csv(RAW / "daily_demand.csv")
    wf = pd.read_csv(RAW / "wind_farm_generation.csv", parse_dates=["date"])
    price = pd.read_csv(RAW / "daily_market_index_price.csv", parse_dates=["date"])
    return fuel, total, dem, wf, price


def gap_runs(missing):
    runs, prev = [], None
    for d in missing:
        if prev is not None and (d - prev).days == 1:
            runs[-1][1] = d
        else:
            runs.append([d, d])
        prev = d
    return runs


def main():
    fuel, total, dem, wf, price = load()
    print("=== 1. Demand time stamps")
    ts = dem["startTime"].str.slice(11)
    print("time-of-day values:", ts.value_counts().to_dict(), " recordType:", dem["recordType"].unique().tolist())
    dem["date"] = pd.to_datetime(dem["startTime"].str.slice(0, 10))

    print("\n=== 2. Coverage, duplicates and gaps")
    series = {"fuel": fuel, "total": total, "demand": dem, "wind farm": wf, "price": price}
    for name, df in series.items():
        d = df["date"]
        full = pd.date_range(d.min(), d.max(), freq="D")
        miss = full.difference(pd.DatetimeIndex(d.unique()))
        dup = d.duplicated().sum() if name != "fuel" else df.duplicated(["date", "psrType"]).sum()
        runs = gap_runs(miss)
        longest = max(((b - a).days + 1 for a, b in runs), default=0)
        print(f"{name:10s} {d.min().date()} to {d.max().date()}  days {d.nunique()}  duplicates {dup}  missing {len(miss)}"
              f"  gap runs {len(runs)}  longest gap {longest} days")

    print("\n=== 3. Fuel file structure")
    piv = fuel.pivot_table(index="date", columns="psrType", values="MW", aggfunc="sum")
    print("fuels:", list(piv.columns))
    print("missing fuel cells:", int(piv.isna().sum().sum()), " negative values:", int((fuel["MW"] < 0).sum()))
    chk = total.set_index("date")["total_MW"].to_frame().join(piv.sum(axis=1).rename("sum"))
    print("total minus sum of fuels, max abs:", float((chk["total_MW"] - chk["sum"]).abs().max()))
    yearly = piv.groupby(piv.index.year).mean().round(0)
    print("yearly mean MW by fuel:\n", yearly.T.to_string())
    coal = piv["Fossil Hard coal"]
    print("last day with coal above 50 MW:", coal[coal > 50].index.max().date())

    print("\n=== 4. Day alignment (correlation of weekly patterns at lags -2..+2)")
    dm = dem.set_index("date")["demand"].astype(float)
    tot = total.set_index("date")["total_MW"].astype(float)
    pr = price.set_index("date")["avg_price_£_per_MWh"].astype(float)
    wfs = wf.set_index("date")["wind_farm_MW"].astype(float)
    ukwind = piv["Wind Offshore"] + piv["Wind Onshore"]
    idx = pd.date_range("2020-01-01", "2026-09-17")

    def detrend(s):
        s = s.reindex(idx)
        return s - s.rolling(7, center=True, min_periods=5).mean()

    pairs = [("demand vs total generation", dm, tot), ("demand vs price", dm, pr),
             ("wind farm vs UK wind", wfs, ukwind), ("UK wind vs price", ukwind, pr)]
    for lab, a, b in pairs:
        da, db = detrend(a), detrend(b)
        cs = {lag: round(da.corr(db.shift(lag)), 3) for lag in range(-2, 3)}
        best = max(cs, key=lambda k: abs(cs[k]))
        print(f"{lab:28s} {cs}  strongest at lag {best}")
    wd = pd.DataFrame({"demand": dm, "generation": tot, "price": pr}).reindex(idx)
    print("mean by weekday (Mon=0):\n", wd.groupby(wd.index.dayofweek).mean().round(0).T.to_string())

    print("\n=== 5. Outliers")
    disp_cols = [c for c in piv.columns if c not in ("Solar", "Wind Offshore", "Wind Onshore")]
    disp = piv[disp_cols].sum(axis=1)
    ref = disp.rolling(365, center=True, min_periods=30).median()
    low = disp[disp < 0.3 * ref]
    print(f"days where non-wind, non-solar generation < 30% of its yearly median: {len(low)}")
    for a, b in gap_runs(low.index):
        seg = piv.loc[a:b]
        print(f"   {a.date()} to {b.date()} ({(b - a).days + 1} days)  gas {seg['Fossil Gas'].mean():.0f}  nuclear {seg['Nuclear'].mean():.0f}"
              f"  biomass {seg['Biomass'].mean():.0f}  wind {(seg['Wind Offshore'] + seg['Wind Onshore']).mean():.0f}  solar {seg['Solar'].mean():.0f}")
    # does every non-renewable fuel drop together?
    share = (piv.loc[low.index, disp_cols].sum() / piv[disp_cols].mean() / len(low)).round(3)
    print("   each fuel's level in those days as a share of its normal mean:", share.to_dict())

    # single-day spikes per fuel (robust z against a 15-day rolling median), outside the spells
    print("single-day spikes by fuel (|robust z| > 8, outside the spells):")
    for c in piv.columns:
        s = piv[c].drop(low.index, errors="ignore")
        med = s.rolling(15, center=True, min_periods=7).median()
        mad = (s - med).abs().rolling(61, center=True, min_periods=20).median()
        z = (s - med) / (1.4826 * mad.replace(0, np.nan))
        hits = z[z.abs() > 8].dropna()
        if len(hits):
            print(f"   {c:32s} {len(hits)} days, e.g. " + ", ".join(f"{d.date()} ({piv.at[d, c]:.0f})" for d in hits.index[:4]))
    med = dm.rolling(31, center=True, min_periods=10).median()
    odd = dm[(dm < 0.6 * med) | (dm > 1.4 * med)]
    print("demand days far from their 31-day median:", {str(k.date()): int(v) for k, v in odd.items()})
    print("demand range excluding those:", int(dm.drop(odd.index).min()), "to", int(dm.max()))

    print("\n=== 6. Wind farm")
    print(f"peak {wfs.max():.1f} MW, mean {wfs.mean():.1f} MW, capacity factor {wfs.mean() / wfs.max():.3f}")
    print("days at exactly 0:", int((wfs == 0).sum()), " days at the 1125 MW cap:", int((wfs >= 1124.99).sum()),
          " days below 10% of peak:", int((wfs < 112.5).sum()))
    lowrun, best, cur, start = 0, (0, None, None), 0, None
    for d, v in wfs.items():
        if v < 112.5:
            cur += 1
            start = d if cur == 1 else start
            if cur > best[0]:
                best = (cur, start, d)
        else:
            cur = 0
    print(f"longest run below 10% of peak: {best[0]} days, {best[1].date()} to {best[2].date()}")
    print("corr with UK wind:", round(wfs.corr(ukwind), 3), " share of UK wind (mean):", round((wfs / ukwind).median(), 3))

    print("\n=== 7. Price")
    print("ratio of the MW-day column to the MWh column:", price["avg_price_£_per_MW_day"].div(price["avg_price_£_per_MWh"]).round(6).unique()[:5])
    print("negative days:", {str(d.date()): round(v, 1) for d, v in pr[pr < 0].items()})
    print("top 5 days:", {str(d.date()): round(v, 1) for d, v in pr.nlargest(5).items()})
    print("mean by year:", pr.groupby(pr.index.year).mean().round(1).to_dict())

    print("\n=== 8. Generation against demand")
    g = pd.DataFrame({"gap": dm - tot}).dropna().drop(low.index, errors="ignore")
    print("demand minus generation, mean by year (clean days):", g.groupby(g.index.year)["gap"].mean().round(0).to_dict())


if __name__ == "__main__":
    main()
