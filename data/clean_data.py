"""Cleans the five MMCS project data files into one daily table, logs every changed value,
and tests each repair rule on days where the true value is known.

Version 2 (2 November 2026), following Kit's answers:
  - Tuesdays are a regular pattern of this system, not outliers, so Tuesday demand and price are KEPT.
    Only the two broken Tuesday demand values (one missing, one impossible) are repaired.
  - 2025 onwards is treated as the current system (column current_system).
  - The base case is that the client's farm is last in line (wf_unsold_A_MW); the shared-cut
    reading (wf_unsold_B_MW) is kept as an alternative.

Run:  python clean_data.py        (reads raw/, writes outputs/)

Outputs
  outputs/daily_clean.csv       one row per day, 1 Jan 2020 to 17 Sep 2026, cleaned values + flags
  outputs/adjustments_log.csv   every value we changed: date, series, raw value, new value, reason, method
  outputs/validation.txt        how accurate each repair rule is on days where the true value is known

All power values are daily averages in MW (multiply by 24 for MWh); prices are GBP/MWh.
"""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
RAW, OUT = HERE / "raw", HERE / "outputs"
START, END = "2020-01-01", "2026-09-17"          # common window of all five files
CURRENT_FROM = "2025-01-01"                       # start of the current system (Kit's advice)
DAYS = pd.date_range(START, END, freq="D")
RENEWABLE = ["Solar", "Wind Offshore", "Wind Onshore"]
ONE, WEEK = pd.Timedelta(days=1), pd.Timedelta(days=7)


# ---------------------------------------------------------------- load
def load():
    fuel = pd.read_csv(RAW / "daily_generation_by_fuel.csv", parse_dates=["date"])
    fuel = fuel.pivot_table(index="date", columns="psrType", values="MW", aggfunc="sum").reindex(DAYS)
    dem = pd.read_csv(RAW / "daily_demand.csv")
    dem = dem.assign(date=pd.to_datetime(dem["startTime"].str.slice(0, 10))).set_index("date")["demand"].astype(float).reindex(DAYS)
    wf = pd.read_csv(RAW / "wind_farm_generation.csv", parse_dates=["date"]).set_index("date")["wind_farm_MW"].reindex(DAYS)
    price = pd.read_csv(RAW / "daily_market_index_price.csv", parse_dates=["date"]).set_index("date")["avg_price_£_per_MWh"].reindex(DAYS)
    total = pd.read_csv(RAW / "daily_generation_total.csv", parse_dates=["date"]).set_index("date")["total_MW"].reindex(DAYS)
    return fuel, dem, wf, price, total


def runs(dates):
    """Groups sorted dates into runs of consecutive days."""
    out, prev = [], None
    for d in dates:
        if prev is not None and d - prev == ONE:
            out[-1][1] = d
        else:
            out.append([d, d])
        prev = d
    return out


# ---------------------------------------------------------------- repair rules
def neighbours_mean(s, t):
    """Mean of the day before and the day after, skipping a missing one (NaN if both are missing)."""
    return pd.Series([s.get(t - ONE, np.nan), s.get(t + ONE, np.nan)], dtype=float).mean()


def tuesday_rule(s, t, k=8):
    """A broken Tuesday = midpoint of its Monday and Wednesday x the usual Tuesday ratio, taken as the
    median of Tuesday / (Monday + Wednesday)/2 over the k Tuesdays either side. Keeps the Tuesday pattern."""
    ratios = []
    for j in range(1, k + 1):
        for u in (t - j * WEEK, t + j * WEEK):
            m = neighbours_mean(s, u)
            v = s.get(u, np.nan)
            if pd.notna(v) and pd.notna(m) and m > 1:
                ratios.append(v / m)
    return neighbours_mean(s, t) * np.median(ratios)


def fill_non_tuesday_gaps(s):
    """Missing non-Tuesday days: straight line in time between neighbouring non-Tuesday days
    (Tuesdays are left out of the line so their dip does not drag the fill down)."""
    no_tue = s.copy()
    no_tue[no_tue.index.dayofweek == 1] = np.nan
    line = no_tue.interpolate(method="time", limit_area="inside")
    out = s.copy()
    gaps = s.isna() & (s.index.dayofweek != 1)
    out[gaps] = line[gaps]
    return out


def dropout_days(fuel):
    """Days where generation other than wind and solar has dropped out of the data.
    Full dropouts: that generation falls below 30% of its one-year rolling median.
    Partial dropouts on the edge of a spell: nuclear AND biomass both below 60% of their
    31-day median (taken over normal days), next to a full dropout."""
    other = fuel.drop(columns=RENEWABLE).sum(axis=1, min_count=1)
    full = other < 0.3 * other.rolling(365, center=True, min_periods=30).median()

    def rel(s):
        base = s.where(~full)
        return s / base.rolling(31, center=True, min_periods=10).median()

    partial = (rel(fuel["Nuclear"]) < 0.6) & (rel(fuel["Biomass"]) < 0.6) & ~full
    near_full = full.rolling(3, center=True, min_periods=1).max().astype(bool)
    partial &= near_full
    return full[full].index, partial[partial].index


def impute_other_generation(fuel, dem, bad, window=60, tuesday_term=True):
    """Rebuilds generation other than wind and solar on the bad days.
    Fit on normal days within +-window days:
        other = a + b * (demand - wind - solar) + c * [Tuesday]
    The Tuesday term lets the fit see that generation does not follow the Tuesday dip in demand.
    The total is then split across fuels by their average shares on those normal days."""
    other_cols = [c for c in fuel.columns if c not in RENEWABLE]
    other = fuel[other_cols].sum(axis=1, min_count=1)
    resid = dem - fuel[RENEWABLE].sum(axis=1)
    tue = (fuel.index.dayofweek == 1).astype(float)
    good = other.notna() & resid.notna() & ~fuel.index.isin(bad)
    est = pd.DataFrame(index=bad, columns=other_cols, dtype=float)
    fits = []
    for a, b in runs(bad):
        win = (fuel.index >= a - pd.Timedelta(days=window)) & (fuel.index <= b + pd.Timedelta(days=window)) & good
        cols = [np.ones(win.sum()), resid[win].values] + ([tue[win]] if tuesday_term else [])
        coef, *_ = np.linalg.lstsq(np.column_stack(cols), other[win].values, rcond=None)
        span = pd.date_range(a, b)
        xs = [np.ones(len(span)), resid[span].values] + ([tue[fuel.index.isin(span)]] if tuesday_term else [])
        pred = np.maximum(np.column_stack(xs) @ coef, np.percentile(other[win].values, 5))
        shares = fuel.loc[win, other_cols].sum() / fuel.loc[win, other_cols].sum().sum()
        est.loc[span] = np.outer(pred, shares.values)
        fits.append((a, b, int(win.sum()), coef))
    return est, fits


# ---------------------------------------------------------------- validation of the rules
def validate(fuel, dem, price_raw, bad, rng=np.random.default_rng(7)):
    lines = []
    tues = DAYS[(DAYS.dayofweek == 1)][2:-2]
    e = [abs(tuesday_rule(dem, t) / dem[t] - 1) for t in tues if pd.notna(dem[t]) and dem[t] > 5000]
    lines.append(f"Tuesday rule on known Tuesdays, demand: median error {100 * np.median(e):.1f}%, 90% of days within {100 * np.quantile(e, 0.9):.1f}% (n={len(e)})")
    e = np.array([abs(tuesday_rule(price_raw, t) - price_raw[t]) for t in tues if pd.notna(price_raw[t])])
    e = e[~np.isnan(e)]
    lines.append(f"Tuesday rule on known Tuesdays, price: median error GBP {np.median(e):.2f}/MWh (n={len(e)})")
    # straight line for missing non-Tuesday prices, tested by hiding known single days
    known = [d for d in DAYS[1:-1] if d.dayofweek not in (0, 1, 2) and pd.notna(price_raw[d])]
    pick = rng.choice(len(known), 300, replace=False)
    errs = []
    for i in pick:
        d = known[i]
        s = price_raw.copy(); s[d] = np.nan
        errs.append(abs(fill_non_tuesday_gaps(s)[d] - price_raw[d]))
    lines.append(f"Straight line for a missing non-Tuesday price: median error GBP {np.nanmedian(errs):.2f}/MWh (300 hidden days)")

    # dropout rebuild tested on masked windows of normal days, with and without the Tuesday term
    other_cols = [c for c in fuel.columns if c not in RENEWABLE]
    normal = ~fuel.index.isin(bad) & fuel.notna().all(axis=1)
    total = fuel.sum(axis=1, min_count=1)
    lines.append("Dropout rebuild on masked windows of normal days (60 windows per length):")
    for L in (2, 11, 25, 42):
        res = {True: [[], []], False: [[], []]}
        naive, tries, n = [], 0, 0
        while n < 60 and tries < 5000:
            tries += 1
            s0 = DAYS[rng.integers(70, len(DAYS) - L - 70)]
            span = pd.date_range(s0, periods=L)
            if not normal[fuel.index.isin(span)].all():
                continue
            n += 1
            masked = fuel.copy()
            masked.loc[span, other_cols] = np.nan
            truth = total[span]
            for term in (True, False):
                est, _ = impute_other_generation(masked, dem, span, tuesday_term=term)
                rebuilt = est.sum(axis=1) + fuel.loc[span, RENEWABLE].sum(axis=1)
                res[term][0].append(((rebuilt - truth).abs() / truth).mean())
                res[term][1].append(((rebuilt >= dem[span]) == (truth >= dem[span])).mean())
            lin = total.copy(); lin[span] = np.nan; lin = lin.interpolate()
            naive.append(((lin[span] - truth).abs() / truth).mean())
        lines.append(f"  {L:2d} days: mean error {100 * np.mean(res[True][0]):.1f}% with the Tuesday term "
                     f"({100 * np.mean(res[False][0]):.1f}% without, straight line {100 * np.mean(naive):.1f}%), "
                     f"surplus/deficit call right on {100 * np.mean(res[True][1]):.0f}% of days "
                     f"({100 * np.mean(res[False][1]):.0f}% without)")
    return lines


# ---------------------------------------------------------------- main
def main():
    OUT.mkdir(exist_ok=True)
    fuel_raw, dem_raw, wf, price_raw, total_raw = load()
    log = []

    def note(dates, series, raw, new, reason, method):
        for d in dates:
            log.append({"date": d.date(), "series": series, "raw_value": None if pd.isna(raw.get(d)) else round(float(raw.get(d)), 3),
                        "clean_value": round(float(new[d]), 3), "reason": reason, "method": method})

    # 1. Demand: Tuesdays are kept. Only the missing day (7 Jul 2020) and the impossible 636 MW
    #    (2 Aug 2022), both Tuesdays, are repaired with the Tuesday rule.
    dem = dem_raw.copy()
    broken = DAYS[dem_raw.isna() | (dem_raw < 5000)]
    work = dem_raw.where(dem_raw >= 5000)
    for d in broken:
        assert d.dayofweek == 1, "a broken demand value is not on a Tuesday"
        dem[d] = tuesday_rule(work, d)
    for d in broken:
        note([d], "demand_MW", dem_raw, dem, "missing" if pd.isna(dem_raw[d]) else "impossible value (636 MW)",
             "midpoint of Monday and Wednesday x usual Tuesday ratio")
    assert dem.notna().all(), "demand still has gaps"

    # 2. Price: Tuesdays are kept. Missing non-Tuesday days get a straight line between neighbouring
    #    non-Tuesday days; missing Tuesdays get the Tuesday rule.
    miss_p = DAYS[price_raw.isna()]
    price = fill_non_tuesday_gaps(price_raw)
    for d in miss_p:
        if d.dayofweek == 1:
            price[d] = tuesday_rule(price, d)
    for d in miss_p:
        note([d], "price_GBP_per_MWh", price_raw, price, "missing",
             "midpoint of Monday and Wednesday x usual Tuesday ratio" if d.dayofweek == 1 else "straight line between neighbouring days")
    assert price.notna().all(), "price still has gaps"

    # 3. Generation: 30 missing days filled per fuel by straight line, then the dropout spells
    #    rebuilt from demand, wind and solar (with a Tuesday term).
    fuel = fuel_raw.copy()
    miss_g = fuel.index[fuel.isna().all(axis=1)]
    full, partial = dropout_days(fuel_raw)
    bad = full.union(partial)
    assert min(abs((m - b).days) for m in miss_g for b in bad) > 3, "a missing day sits next to a dropout day"
    fuel = fuel.interpolate(method="time", limit_area="inside")
    for c in fuel.columns:
        note(miss_g, f"gen_{c}", fuel_raw[c], fuel[c], "missing", "straight line between neighbouring days")
    est, fits = impute_other_generation(fuel, dem, bad)
    partial_set = set(partial)
    for c in est.columns:
        fuel.loc[bad, c] = est[c].astype(float)
        for d in bad:
            note([d], f"gen_{c}", fuel_raw[c], fuel[c], "partial dropout next to a spell" if d in partial_set else "dropout spell",
                 "rebuilt from demand minus wind and solar")
    gen_total = fuel.sum(axis=1)

    # 4. Assemble the daily table
    t = pd.DataFrame(index=DAYS)
    t.index.name = "date"
    t["weekday"] = DAYS.day_name().str.slice(0, 3)
    t["current_system"] = DAYS >= pd.Timestamp(CURRENT_FROM)
    t["demand_MW"] = dem.round(1)
    t["gen_total_MW"] = gen_total.round(1)
    for c in fuel.columns:
        t["gen_" + c.replace(" ", "_").replace("-", "_")] = fuel[c].round(1)
    t["uk_wind_MW"] = (fuel["Wind Offshore"] + fuel["Wind Onshore"]).round(1)
    t["uk_solar_MW"] = fuel["Solar"].round(1)
    t["wind_farm_MW"] = wf.round(3)
    t["price_GBP_per_MWh"] = price.round(3)
    t["demand_raw_MW"] = dem_raw
    t["gen_total_raw_MW"] = total_raw
    t["price_raw_GBP_per_MWh"] = price_raw
    t["flag_demand_fixed"] = DAYS.isin(broken)
    t["flag_price_fixed"] = DAYS.isin(miss_p)
    t["flag_gen_missing"] = DAYS.isin(miss_g)
    t["flag_gen_dropout"] = DAYS.isin(bad)
    # derived quantities (MW, daily averages)
    t["uk_surplus_MW"] = (t["gen_total_MW"] - t["demand_MW"]).clip(lower=0).round(1)
    head = (t["demand_MW"] - t["gen_total_MW"]).clip(lower=0)
    # Base case (Kit): the client's farm is last in line and sells only into the room left by the rest of the system
    t["wf_unsold_A_MW"] = (t["wind_farm_MW"] - np.minimum(t["wind_farm_MW"], head)).round(3)
    # Alternative: any excess is shared by all wind in proportion to output
    excess = (t["gen_total_MW"] + t["wind_farm_MW"] - t["demand_MW"]).clip(lower=0)
    share = t["wind_farm_MW"] / (t["uk_wind_MW"] + t["wind_farm_MW"])
    t["wf_unsold_B_MW"] = np.minimum(t["wind_farm_MW"], excess * share).round(3)
    t.to_csv(OUT / "daily_clean.csv")

    logdf = pd.DataFrame(log).sort_values(["date", "series"])
    logdf.to_csv(OUT / "adjustments_log.csv", index=False)

    val = validate(fuel_raw, dem, price_raw, bad)
    summary = [
        f"Window {START} to {END}: {len(DAYS)} days (wind farm's extra day, 18 Sep 2026, dropped); current system from {CURRENT_FROM}",
        "Tuesdays kept as they are (a regular pattern of this system, not outliers)",
        f"Demand: {len(broken)} broken Tuesdays repaired ({', '.join(str(d.date()) for d in broken)})",
        f"Price: {len(miss_p)} missing days filled ({sum(d.dayofweek == 1 for d in miss_p)} of them Tuesdays)",
        f"Generation: {len(miss_g)} missing days filled; {len(full)} full and {len(partial)} partial dropout days rebuilt "
        f"({len(bad)} in all, in {len(runs(bad))} spells)",
        "Dropout fits (spell, normal days used, intercept, slope, Tuesday term):",
    ] + [f"  {a.date()} to {b.date()}: n={n}, {c[0]:.0f}, {c[1]:.2f}, {c[2]:+.0f} MW" for a, b, n, c in fits]
    (OUT / "validation.txt").write_text("\n".join(summary + ["", "Accuracy of the repair rules"] + val) + "\n")
    print("\n".join(summary + ["", "Accuracy of the repair rules"] + val))
    print(f"\nWrote {OUT/'daily_clean.csv'} ({len(t)} rows) and {OUT/'adjustments_log.csv'} ({len(logdf)} changed values)")


if __name__ == "__main__":
    main()
