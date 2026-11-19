"""
pull_elexon_prices.py

Pulls half-hourly wholesale prices from the Elexon Insights API (market index data, MID),
checks the two-provider theory, builds intraday price blocks and compares with the project prices.

Run from the repo root:
    pip install requests pandas
    python data/elexon/pull_elexon_prices.py

Writes, next to this script:
    elexon_mid_halfhourly.csv      raw half-hourly prices, one row per settlement period per provider
    elexon_daily_by_provider.csv   daily mean price per provider, plus the mean across both
    elexon_blocks_4.csv            daily prices in 4 blocks (overnight, morning, afternoon, evening)
    elexon_blocks_5.csv            daily prices in 5 blocks (overnight, morning, midday, afternoon, evening)
    price_comparison.csv           project price vs Elexon price, day by day (if the project file is found)

No API key is needed.
"""
from pathlib import Path
from datetime import date, timedelta
import sys
import time

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
START = date(2020, 1, 1)         # Tier 2B: the whole brief period (was 2025-01-01). 2020-01-01 -> 2025-01-01
                                 # is exactly 261 weeks, so the weekly cache files already pulled are reused
END = date(2026, 9, 18)          # exclusive
URL = "https://data.elexon.co.uk/bmrs/api/v1/balancing/pricing/market-index"
# The brief's daily data for the whole period (tier1_input.csv only covers 2025-26 and has the dropout
# days removed). The first of these paths that exists is used; add yours if it lives elsewhere.
PROJECT_CANDIDATES = [folder / name
                      for name in ("daily_clean.csv", "clean_daily_data.csv")
                      for folder in (HERE, HERE.parent, Path.cwd())]
PROJECT_PRICE_COL = "price_raw_GBP_per_MWh"   # the price exactly as supplied in the brief
PROJECT_PRICE_COL_FIXED = "price_GBP_per_MWh"  # after the team's fixes (flag_price_fixed)

BLOCKS_4 = {"overnight": (0, 6), "morning": (6, 12), "afternoon": (12, 18), "evening": (18, 24)}
BLOCKS_5 = {"overnight": (0, 7), "morning": (7, 11), "midday": (11, 15), "afternoon": (15, 19), "evening": (19, 24)}


CACHE = HERE / "cache"


def fetch(start, end):
    """One API call. The endpoint accepts a window of a few days, so pull a week at a time.
    Retries on timeouts and server errors, waiting longer each time."""
    params = {"from": f"{start}T00:00Z", "to": f"{end}T00:00Z", "format": "json"}
    last = None
    for attempt in range(6):
        try:
            r = requests.get(URL, params=params, timeout=120)
            if r.status_code == 200:
                return r.json().get("data", [])
            last = f"{r.status_code} {r.text[:200]}"
        except requests.exceptions.RequestException as e:
            last = str(e)[:200]
        wait = 5 * (attempt + 1)
        print(f"    retry {attempt + 1} for {start} after {wait}s ({last[:60]})", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"Elexon API failed for {start} to {end}: {last}")


def pull_all():
    """Pulls a week at a time and saves each week to cache/, so a rerun only fetches what is missing."""
    CACHE.mkdir(exist_ok=True)
    rows, d = [], START
    while d < END:
        e = min(d + timedelta(days=7), END)
        f = CACHE / f"{d}.csv"
        if f.exists():
            week = pd.read_csv(f)
        else:
            week = pd.DataFrame(fetch(d, e))
            week.to_csv(f, index=False)
        rows.append(week)
        print(f"  {d} to {e}: {sum(len(w) for w in rows):,} rows so far", flush=True)
        d = e
    df = pd.concat(rows, ignore_index=True)
    df = df.rename(columns={"dataProvider": "provider", "settlementDate": "date",
                            "settlementPeriod": "period", "startTime": "start"})
    df["start"] = pd.to_datetime(df["start"], utc=True).dt.tz_convert("Europe/London")
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["hour"] = df["start"].dt.hour
    return df[["date", "period", "start", "hour", "provider", "price", "volume"]].sort_values(["date", "period", "provider"])


def daily_by_provider(df):
    daily = df.pivot_table(index="date", columns="provider", values="price", aggfunc="mean")
    daily.columns = [f"price_{c}" for c in daily.columns]
    daily["price_mean_both_providers"] = daily.mean(axis=1)
    # volume weighted price across providers, the sensible single number
    vw = df.assign(pv=df["price"] * df["volume"]).groupby("date").agg(pv=("pv", "sum"), v=("volume", "sum"))
    daily["price_volume_weighted"] = vw["pv"] / vw["v"]
    daily["weekday"] = pd.to_datetime(daily.index).strftime("%a")
    return daily.reset_index()


def blocks(df, spec):
    """Daily mean price per block, volume weighted across providers and periods."""
    df = df.copy()
    df["block"] = None
    for name, (lo, hi) in spec.items():
        df.loc[(df["hour"] >= lo) & (df["hour"] < hi), "block"] = name
    df["pv"] = df["price"] * df["volume"]
    g = df.groupby(["date", "block"]).agg(pv=("pv", "sum"), v=("volume", "sum"))
    g["price"] = g["pv"] / g["v"]
    out = g["price"].unstack("block")[list(spec)]
    out.columns = [f"price_{c}" for c in out.columns]
    hours = pd.Series({f"hours_{k}": hi - lo for k, (lo, hi) in spec.items()})
    for k, v in hours.items():
        out[k] = v
    return out.reset_index()


def compare(daily):
    found = [p for p in PROJECT_CANDIDATES if p.exists()]
    if not found:
        print("daily_clean.csv / clean_daily_data.csv not found in", [str(p) for p in PROJECT_CANDIDATES], "- skipping comparison")
        return None
    print(f"\nComparing with {found[0]}")
    proj = pd.read_csv(found[0], parse_dates=["date"])
    proj["date"] = proj["date"].dt.date
    if PROJECT_PRICE_COL not in proj.columns:
        raise KeyError(f"{PROJECT_PRICE_COL} not in {found[0].name}; columns are {list(proj.columns)}")
    cmp = proj[["date", PROJECT_PRICE_COL]].merge(daily, on="date", how="inner")
    cmp["ratio_project_to_elexon"] = cmp[PROJECT_PRICE_COL] / cmp["price_volume_weighted"]
    cmp["ratio_project_to_mean_both"] = cmp[PROJECT_PRICE_COL] / cmp["price_mean_both_providers"]
    cmp["year"] = pd.to_datetime(cmp["date"]).dt.year

    # The key check for Tier 2B: is the brief price still about half the real price before 2025?
    # ~0.49 in a year -> brief price is half the real one that year; ~1.0 -> brief price is about right.
    print("\nMedian ratio by year (project price / Elexon):")
    print(cmp.groupby("year")[["ratio_project_to_elexon", "ratio_project_to_mean_both"]].median().round(3).to_string())
    print("\nMedian ratio by weekday (project price / Elexon volume weighted):")
    print(cmp.groupby("weekday")["ratio_project_to_elexon"].median().round(3).to_string())

    # Is the zero-price provider a 2025-26 feature only? Share of days each provider's daily mean is zero.
    zero_cols = [c for c in daily.columns if c.startswith("price_") and c not in
                 ("price_mean_both_providers", "price_volume_weighted")]
    z = cmp.groupby("year")[zero_cols].agg(lambda s: (s.fillna(0) == 0).mean()).round(3)
    print("\nShare of days with a zero daily price, by provider and year:")
    print(z.to_string())
    return cmp


def main():
    print("Pulling Elexon market index prices...")
    df = pull_all()
    df.to_csv(HERE / "elexon_mid_halfhourly.csv", index=False)
    print(f"\n{len(df):,} half-hourly rows, providers: {df['provider'].unique().tolist()}")

    print("\nShare of zero or missing prices by provider (Tom's theory):")
    z = df.groupby("provider").agg(rows=("price", "size"), zero=("price", lambda s: (s == 0).mean()),
                                   mean_price=("price", "mean"), mean_volume=("volume", "mean"))
    print(z.round(3).to_string())

    daily = daily_by_provider(df)
    daily.to_csv(HERE / "elexon_daily_by_provider.csv", index=False)
    print("\nDaily mean price by weekday (volume weighted):")
    print(daily.groupby("weekday")["price_volume_weighted"].mean().round(1).to_string())

    blocks(df, BLOCKS_4).to_csv(HERE / "elexon_blocks_4.csv", index=False)
    blocks(df, BLOCKS_5).to_csv(HERE / "elexon_blocks_5.csv", index=False)
    b4 = blocks(df, BLOCKS_4)
    print("\nMean price by 4-hour block (£/MWh):")
    print(b4[[c for c in b4.columns if c.startswith("price_")]].mean().round(1).to_string())
    spread = b4[[c for c in b4.columns if c.startswith("price_")]]
    print(f"\nMean within-day spread (max block minus min block): £{(spread.max(axis=1) - spread.min(axis=1)).mean():.1f}/MWh")

    cmp = compare(daily)
    if cmp is not None:
        cmp.to_csv(HERE / "price_comparison.csv", index=False)
    print("\nDone. Files written to", HERE)


if __name__ == "__main__":
    sys.exit(main())