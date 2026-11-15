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
START = date(2025, 1, 1)
END = date(2026, 9, 18)          # exclusive
URL = "https://data.elexon.co.uk/bmrs/api/v1/balancing/pricing/market-index"
PROJECT_PRICES = HERE.parent / "tier1_inputs" / "tier1_input.csv"   # adjust if the file lives elsewhere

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
    if not PROJECT_PRICES.exists():
        print(f"Project price file not found at {PROJECT_PRICES}, skipping comparison")
        return None
    proj = pd.read_csv(PROJECT_PRICES, parse_dates=["date"])
    proj["date"] = proj["date"].dt.date
    cmp = proj[["date", "weekday", "price_GBP_per_MWh"]].merge(daily, on="date", how="inner", suffixes=("", "_elexon"))
    cmp["ratio_project_to_elexon"] = cmp["price_GBP_per_MWh"] / cmp["price_volume_weighted"]
    print("\nProject price / Elexon volume weighted price")
    print(f"  median ratio all days: {cmp['ratio_project_to_elexon'].median():.3f}")
    print(cmp.groupby("weekday")["ratio_project_to_elexon"].median().round(3).to_string())
    print("\nMedian ratio of project price to the mean of both providers:",
          round((cmp["price_GBP_per_MWh"] / cmp["price_mean_both_providers"]).median(), 3))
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
