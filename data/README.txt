MMCS group project - data pack, version 2 (2 November 2026)

WHAT CHANGED IN VERSION 2 (after Kit's answers)
  - Tuesday demand and price are KEPT as they are. The low Tuesdays are a weekly pattern of this
    system, not outliers. Only the two broken Tuesday demand values (one missing, one impossible) are repaired.
  - 2025 onwards is the current system (column current_system).
  - Base case: the client's farm is last in line (wf_unsold_A_MW). The shared cut (wf_unsold_B_MW) is the alternative.
  - The electrolyser may use any of the farm's output, not only the unsold part.

WHAT IS HERE
  raw/                          the five files as supplied, unchanged
  audit.py                      the checks (coverage, gaps, time stamps, day alignment, outliers, consistency)
  clean_data.py                 cleans the data, logs every change and tests each repair rule
  explore.py                    the key numbers and the four charts (run after clean_data.py)
  outputs/daily_clean.csv       one row per day, 1 Jan 2020 to 17 Sep 2026 (2,452 days)
  outputs/adjustments_log.csv   every changed value (1,314 rows) with date, series, raw value, new value, reason, method
  outputs/validation.txt        how accurate each repair rule is on days where the true value is known
  outputs/key_numbers.json      every number quoted in the data audit note, for all years and the current system
  outputs/audit_report.txt      the printed output of audit.py
  figures/                      the four charts

HOW TO RUN (needs pandas, numpy and matplotlib, a few seconds each)
  python clean_data.py
  python explore.py
  python audit.py

COLUMNS IN daily_clean.csv
  All power values are daily averages in MW. Multiply by 24 for the MWh in a day.
  current_system                           True from 1 Jan 2025 (the base case period)
  demand_MW, gen_total_MW, gen_<fuel>      cleaned values (gen_total_MW is the sum of the 11 fuels)
  uk_wind_MW, uk_solar_MW                  UK wind (onshore plus offshore) and solar
  wind_farm_MW                             the client's wind farm, unchanged
  price_GBP_per_MWh                        cleaned wholesale price
  demand_raw_MW, gen_total_raw_MW,
  price_raw_GBP_per_MWh                    the raw values, kept for comparison
  flag_demand_fixed                        one of the two broken Tuesday demand values
  flag_price_fixed                         a missing price that was filled
  flag_gen_missing                         generation was missing and filled with a straight line
  flag_gen_dropout                         generation other than wind and solar rebuilt (119 days)
  uk_surplus_MW                            UK generation above demand, 0 when below
  wf_unsold_A_MW                           base case, farm output that cannot be sold when the farm is last in line
  wf_unsold_B_MW                           alternative, farm output that cannot be sold when all wind shares the cut

FOR TIER 1
  Use the days where current_system is True and flag_gen_dropout is False (580 days), with
  wf_unsold_A_MW as the base case and wf_unsold_B_MW as a sensitivity.
