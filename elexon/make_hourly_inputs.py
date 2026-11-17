"""
make_hourly_inputs.py

Builds an hourly Tier 1 input from the daily file, using the real within-day shape of
national wind, demand and generation from the Elexon Insights API.

    farm_hourly  = farm_daily  x (national wind in that hour / national wind that day)
    room_hourly  = max(0, demand_hourly - gen_hourly), with demand and generation each scaled
                   so that their daily sums match the brief's daily values
    price_hourly = real APX market index price in that hour (from the earlier Elexon pull)

Every day's farm output sums exactly to the daily file. Room is shaped by the real hourly
demand and generation profiles but rescaled so the daily totals agree with the brief.

Run from the repo root:
    python3 elexon/make_hourly_inputs.py

Reads
    tier1_inputs/tier1_input.csv
    elexon/elexon_mid_halfhourly.csv          (from pull_elexon_prices.py)
    data/outputs/daily_clean.csv              (daily demand_MW and gen_total_MW) [adjust path if needed]
Writes
    tier1_inputs/tier1_input_hourly.csv       580 days x 24 hours
    tier1_inputs/tier1_input_blocks_shaped.csv  4 blocks per day with the real shape
    elexon/cache_hourly/                      raw API pulls, so reruns are instant
"""
from pathlib import Path
from datetime import date, timedelta
import sys, time
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
IN = ROOT / "tier1_inputs"
EX = ROOT / "elexon"
CACHE = EX / "cache_hourly"
CLEAN = ROOT / "data" / "outputs" / "daily_clean.csv"      # daily demand and generation from the brief

START, END = date(2025, 1, 1), date(2026, 9, 18)
BASE = "https://data.elexon.co.uk/bmrs/api/v1"
BLOCKS = {"overnight": (0, 6), "morning": (6, 12), "afternoon": (12, 18), "evening": (18, 24)}


def get(url, params):
    last = None
    for attempt in range(6):
        try:
            r = requests.get(url, params=params, timeout=120)
            if r.status_code == 200:
                return r.json()
            last = f"{r.status_code} {r.text[:150]}"
        except requests.exceptions.RequestException as e:
            last = str(e)[:150]
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"API failed {url} {params}: {last}")


def pull_weeks(name, fetch_week):
    """Pull a week at a time with a cache, return one DataFrame."""
    CACHE.mkdir(parents=True, exist_ok=True)
    parts, d = [], START
    while d < END:
        e = min(d + timedelta(days=7), END)
        f = CACHE / f"{name}_{d}.csv"
        if f.exists():
            parts.append(pd.read_csv(f))
        else:
            week = fetch_week(d, e)
            week.to_csv(f, index=False)
            parts.append(week)
        print(f"  {name} {d} to {e}", flush=True)
        d = e
    return pd.concat(parts, ignore_index=True)


def fetch_fuel(d, e):
    """Half-hourly generation by fuel type (actual, per type)."""
    js = get(f"{BASE}/generation/actual/per-type", {"from": f"{d}T00:00Z", "to": f"{e}T00:00Z", "format": "json"})
    rows = []
    for rec in js.get("data", []):
        for item in rec.get("data", []):
            rows.append({"start": rec["startTime"], "psr": item["psrType"], "mw": item["quantity"]})
    return pd.DataFrame(rows)


def fetch_demand(d, e):
    """Half-hourly initial national demand outturn (INDO)."""
    js = get(f"{BASE}/demand/outturn", {"settlementDateFrom": str(d), "settlementDateTo": str(e - timedelta(days=1)), "format": "json"})
    rows = [{"start": r["startTime"], "demand_mw": r["initialDemandOutturn"]} for r in js.get("data", [])]
    return pd.DataFrame(rows)


def to_hourly(df, col):
    df = df.copy()
    df["start"] = pd.to_datetime(df["start"], utc=True).dt.tz_convert("Europe/London")
    df["date"] = df["start"].dt.date
    df["hour"] = df["start"].dt.hour
    return df.groupby(["date", "hour"])[col].mean().reset_index()


def main():
    daily = pd.read_csv(IN / "tier1_input.csv", parse_dates=["date"])
    daily["date"] = daily["date"].dt.date
    days = set(daily["date"])

    print("Pulling half-hourly generation by fuel...")
    fuel = pull_weeks("fuel", fetch_fuel)
    wind = fuel[fuel["psr"].str.contains("Wind", case=False)].groupby("start", as_index=False)["mw"].sum()
    gen = fuel.groupby("start", as_index=False)["mw"].sum().rename(columns={"mw": "gen_mw"})
    wind_h = to_hourly(wind.rename(columns={"mw": "wind_mw"}), "wind_mw")
    gen_h = to_hourly(gen, "gen_mw")

    print("Pulling half-hourly demand...")
    try:
        dem = pull_weeks("demand", fetch_demand)
        dem_h = to_hourly(dem, "demand_mw")
        have_demand = True
    except Exception as e:
        print(f"  demand pull failed ({e}); room will be shaped by wind only")
        have_demand = False

    # real hourly prices from the earlier pull (APX only, volume weighted)
    mid = pd.read_csv(EX / "elexon_mid_halfhourly.csv")
    mid = mid[mid["provider"] == "APXMIDP"].copy()
    mid["start"] = pd.to_datetime(mid["start"], utc=True).dt.tz_convert("Europe/London")
    mid["date"] = mid["start"].dt.date
    mid["hour"] = mid["start"].dt.hour
    price_h = mid.groupby(["date", "hour"])["price"].mean().reset_index().rename(columns={"price": "price_GBP_per_MWh"})

    # hourly frame for the 580 days
    h = wind_h.merge(gen_h, on=["date", "hour"], how="outer")
    if have_demand:
        h = h.merge(dem_h, on=["date", "hour"], how="outer")
    h = h.merge(price_h, on=["date", "hour"], how="left")
    h = h[h["date"].isin(days)].sort_values(["date", "hour"]).reset_index(drop=True)

    # fill the odd missing hour within a day from its neighbours (clock changes, API gaps)
    for c in [c for c in ["wind_mw", "gen_mw", "demand_mw", "price_GBP_per_MWh"] if c in h]:
        h[c] = h.groupby("date")[c].transform(lambda s: s.interpolate(limit_direction="both"))
    full = h.groupby("date").size()
    bad = full[full != 24]
    if len(bad):
        print(f"  warning: {len(bad)} days do not have 24 hours after filling, e.g. {bad.head(3).to_dict()}")

    # --- shape the farm: daily total spread by the national wind profile ---
    wind_share = h["wind_mw"] / h.groupby("date")["wind_mw"].transform("sum")
    wind_share = wind_share.fillna(1 / 24)
    h = h.merge(daily[["date", "weekday", "follows_gap", "farm_MWh", "room_MWh", "room_shared_MWh", "unsold_MWh"]], on="date", how="left")
    h["farm_MWh"] = h["farm_MWh"] * wind_share

    # --- shape the room: hourly demand minus generation, rescaled to the brief's daily totals ---
    if have_demand and CLEAN.exists():
        clean = pd.read_csv(CLEAN, parse_dates=["date"])
        clean["date"] = clean["date"].dt.date
        clean = clean[["date", "demand_MW", "gen_total_MW"]]
        h = h.merge(clean, on="date", how="left")
        # scale each hourly profile so its daily mean equals the brief's daily value
        for src, tgt in [("demand_mw", "demand_MW"), ("gen_mw", "gen_total_MW")]:
            day_mean = h.groupby("date")[src].transform("mean")
            h[src + "_scaled"] = h[src] * h[tgt] / day_mean
        h["room_MWh"] = np.maximum(0.0, h["demand_mw_scaled"] - h["gen_mw_scaled"])   # MW for one hour = MWh
        method = "hourly demand minus generation, each rescaled to the brief's daily values"
    else:
        # fallback: spread the daily room evenly across hours
        h["room_MWh"] = h["room_MWh"] / 24
        method = "daily room spread evenly (hourly demand not available)"
    h["room_shared_MWh"] = h["room_shared_MWh"] * wind_share          # shared cut follows the farm's own output
    h["unsold_MWh"] = np.maximum(0.0, h["farm_MWh"] - h["room_MWh"])

    out = h[["date", "weekday", "hour", "follows_gap", "farm_MWh", "room_MWh", "room_shared_MWh", "unsold_MWh", "price_GBP_per_MWh"]].copy()
    for c in ["farm_MWh", "room_MWh", "room_shared_MWh", "unsold_MWh", "price_GBP_per_MWh"]:
        out[c] = out[c].round(3)
    out.to_csv(IN / "tier1_input_hourly.csv", index=False, lineterminator="\n")

    # --- checks ---
    chk = out.groupby("date")["farm_MWh"].sum().reset_index().merge(daily[["date", "farm_MWh"]], on="date", suffixes=("_hourly", "_daily"))
    err = (chk["farm_MWh_hourly"] - chk["farm_MWh_daily"]).abs().max()
    room_d = out.groupby("date")["room_MWh"].sum().reset_index().merge(daily[["date", "room_MWh"]], on="date", suffixes=("_hourly", "_daily"))
    print(f"\ntier1_input_hourly.csv: {len(out):,} rows, {out['date'].nunique()} days")
    print(f"  farm daily totals match the daily file to {err:.4f} MWh")
    print(f"  room method: {method}")
    print(f"  room daily total, hourly file vs daily file: mean {room_d['room_MWh_hourly'].mean():,.0f} vs {room_d['room_MWh_daily'].mean():,.0f} MWh")
    zero_days = (daily["room_MWh"] == 0).sum()
    hours_with_room_on_zero_days = out[out["date"].isin(daily.loc[daily["room_MWh"] == 0, "date"]) & (out["room_MWh"] > 0)]
    print(f"  days with no room in the daily file: {zero_days}; of those, hours with some room at hourly level: {len(hours_with_room_on_zero_days):,}")
    print(f"  mean hourly price £{out['price_GBP_per_MWh'].mean():.1f}/MWh, mean daily spread (max hour minus min hour) £{out.groupby('date')['price_GBP_per_MWh'].agg(lambda s: s.max()-s.min()).mean():.1f}/MWh")

    # --- 4 block version with the real shape ---
    out["block"] = pd.cut(out["hour"], bins=[-1, 5, 11, 17, 23], labels=list(BLOCKS))
    agg = out.groupby(["date", "block"], observed=True).agg(
        weekday=("weekday", "first"), follows_gap=("follows_gap", "first"),
        farm_MWh=("farm_MWh", "sum"), room_MWh=("room_MWh", "sum"), room_shared_MWh=("room_shared_MWh", "sum"),
        unsold_MWh=("unsold_MWh", "sum"), price_GBP_per_MWh=("price_GBP_per_MWh", "mean")).reset_index()
    agg["hours"] = 6
    agg.to_csv(IN / "tier1_input_blocks_shaped.csv", index=False, lineterminator="\n")
    print(f"tier1_input_blocks_shaped.csv: {len(agg):,} rows (4 blocks per day, real within-day shape)")
    print("\nDone.")


if __name__ == "__main__":
    sys.exit(main())
