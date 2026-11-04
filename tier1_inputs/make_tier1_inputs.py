"""Builds the Tier 1 model inputs from the cleaned data.

Run from the repo folder:  python data/tier1_inputs/make_tier1_inputs.py
Reads data/outputs/daily_clean.csv and writes, next to this script,
  tier1_input.csv        one row per day for the 580 base-case days (2025 onwards, repaired dropout days left out)
  tier1_parameters.csv   the fixed Tier 1 numbers from the brief, plus cost inputs still to be researched
  model_checks.csv       what the model should give with no investment, and with a fixed electrolyser and no battery
"""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CLEAN = HERE.parent / "outputs" / "daily_clean.csv"

H2_PRICE = 9.5                              # GBP per kg, brief core case
KWH_PER_KG = 55.9                           # kWh of electricity per kg of hydrogen, brief
H2_VALUE = H2_PRICE * 1000 / KWH_PER_KG     # GBP per MWh of electricity used
MIN_LOAD = 0.2                              # electrolyser minimum load when running, brief
SIZES_MW = [20, 50, 100, 200, 400, 600, 800, 1125]


def build_input(t):
    d = t[t["current_system"] & ~t["flag_gen_dropout"]]
    x = pd.DataFrame(index=d.index)
    x["weekday"] = d["weekday"]
    x["follows_gap"] = d.index.to_series().diff().dt.days.fillna(1).gt(1).values
    x["farm_MWh"] = (24 * d["wind_farm_MW"]).round(3)
    x["room_MWh"] = (24 * (d["demand_MW"] - d["gen_total_MW"]).clip(lower=0)).round(3)
    x["price_GBP_per_MWh"] = d["price_GBP_per_MWh"]
    x["unsold_MWh"] = (24 * d["wf_unsold_A_MW"]).round(3)
    x["room_shared_MWh"] = (24 * (d["wind_farm_MW"] - d["wf_unsold_B_MW"])).round(3)
    x["unsold_shared_MWh"] = (24 * d["wf_unsold_B_MW"]).round(3)
    return x


def build_parameters(n_days):
    rows = [
        ("farm_peak_MW", 1125, "MW", "wind_farm_generation.csv"),
        ("battery_duration_hours", 2, "hours", "Brief (a 50 MW battery stores 100 MWh)"),
        ("battery_round_trip_efficiency", 0.9, "fraction", "Brief"),
        ("battery_min_state_of_charge", 0.2, "fraction of size", "Brief"),
        ("battery_max_state_of_charge", 0.8, "fraction of size", "Brief"),
        ("battery_build_cost_EUR_per_MWh", 288000, "EUR per MWh of storage", "Brief (EUR 0.288m per MWh)"),
        ("electrolyser_min_load", MIN_LOAD, "fraction of size", "Brief"),
        ("electrolyser_max_load", 1.0, "fraction of size", "Brief"),
        ("electrolyser_kWh_per_kg", KWH_PER_KG, "kWh of electricity per kg of hydrogen", "Brief"),
        ("electrolyser_reference_size_MW", 20, "MW", "Brief (ITM Power POSEIDON)"),
        ("hydrogen_price_GBP_per_kg", H2_PRICE, "GBP per kg", "Brief core case, close to the UK HAR1 average strike price"),
        ("hydrogen_value_GBP_per_MWh", round(H2_VALUE, 3), "GBP per MWh of electricity used", "hydrogen price x 1000 / kWh per kg"),
        ("days_in_input", n_days, "days", "tier1_input.csv"),
        ("days_per_year", 365.25, "days", "Multiply totals by days_per_year / days_in_input to get a year"),
        ("electrolyser_build_cost_GBP_per_MW", None, "GBP per MW", "To research"),
        ("electrolyser_running_cost_pct_per_year", None, "% of build cost per year", "To research"),
        ("electrolyser_life_years", None, "years", "To research"),
        ("battery_running_cost_pct_per_year", None, "% of build cost per year", "To research"),
        ("battery_life_years", None, "years", "To research"),
        ("EUR_to_GBP", None, "GBP per EUR", "To research"),
        ("discount_rate", None, "fraction per year", "To agree as a team"),
    ]
    df = pd.DataFrame(rows, columns=["parameter", "value", "unit", "source"])
    df["value"] = [("" if pd.isna(v) else f"{v:g}") for v in df["value"]]
    return df


def build_checks(x):
    scale = 365.25 / len(x)
    farm, price = x["farm_MWh"].values, x["price_GBP_per_MWh"].values
    rows = []
    for case, room_col in (("last in line (base case)", "room_MWh"), ("shared cut (sensitivity)", "room_shared_MWh")):
        room = x[room_col].values
        base_income = None
        for size in [0] + SIZES_MW:
            if size == 0:
                h2 = np.zeros_like(farm)
            else:
                # hydrogen beats selling on every day, so the electrolyser runs as hard as the farm allows,
                # and is off when the farm makes less than its 20% minimum
                h2 = np.where(farm >= MIN_LOAD * 24 * size, np.minimum(farm, 24 * size), 0.0)
            sold = np.minimum(farm - h2, room)
            wasted = farm - h2 - sold
            power_income = (sold * price).sum() * scale / 1e6
            h2_income = (h2 * H2_VALUE).sum() * scale / 1e6
            total = power_income + h2_income
            base_income = total if size == 0 else base_income
            rows.append({
                "case": case,
                "electrolyser_MW": size,
                "battery_MWh": 0,
                "power_income_GBPm_per_year": round(power_income, 2),
                "hydrogen_income_GBPm_per_year": round(h2_income, 2),
                "total_income_GBPm_per_year": round(total, 2),
                "gain_over_no_investment_GBPm_per_year": round(total - base_income, 2),
                "power_sold_GWh_per_year": round(sold.sum() * scale / 1000, 1),
                "hydrogen_tonnes_per_year": int(round(h2.sum() / KWH_PER_KG * scale)),
                "electrolyser_load_pct": round(100 * h2.mean() / (24 * size), 1) if size else None,
                "electrolyser_days_off_per_year": round((h2 == 0).sum() * scale, 1) if size else None,
                "wasted_GWh_per_year": round(wasted.sum() * scale / 1000, 1),
            })
    return pd.DataFrame(rows)


def main():
    t = pd.read_csv(CLEAN, parse_dates=["date"], index_col="date")
    x = build_input(t)
    x.to_csv(HERE / "tier1_input.csv", lineterminator="\n")
    build_parameters(len(x)).to_csv(HERE / "tier1_parameters.csv", index=False, lineterminator="\n")
    build_checks(x).to_csv(HERE / "model_checks.csv", index=False, lineterminator="\n")
    print(f"Wrote tier1_input.csv ({len(x)} days), tier1_parameters.csv and model_checks.csv to {HERE.name}/")


if __name__ == "__main__":
    main()
