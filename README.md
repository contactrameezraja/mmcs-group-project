# MMCS group project

Battery and hydrogen investment for a 1,125 MW wind farm. Group project for Methodology, Modelling and Consulting Skills (MATH11007), University of Edinburgh, 2026 to 2027, by Windfall Analytics (Tom Bertrand, Faris Lootah, Rameez Raja, Shayan Rezaei and Mason Taylor).

The client's wind farm often cannot sell its output because recorded generation already meets demand. We size a battery and a hydrogen electrolyser with a mixed-integer programme (Tier 1), then play the design day by day through 2020 to 2026 under a hydrogen contract (Tier 2B).

## Result

We recommend a 360 MW electrolyser with a 21 tonne hydrogen tank, for about £760m, under a flexible contract of about 140 tonnes of hydrogen a day. It adds about £90m a year after capital costs. A battery is never built.

A live simulator of the model is at https://contactrameezraja.github.io/windfarm-simulator/

## What is where

| Path | What it holds |
|---|---|
| `data/raw/` | The five data files as supplied in the brief, never edited |
| `data/*.py` | Scripts that check, clean and summarise the data |
| `data/outputs/` | `daily_clean.csv`, the change log and the validation checks |
| `elexon/` | Scripts and saved copies of the real Elexon prices, by half hour, by day and by 6-hour block |
| `tier1_inputs/` | The 580-day input files, the parameter table and the check tables |
| `tier1_model.ipynb` | The Tier 1 model in FICO Xpress, with validation, sensitivity and robustness |
| `tier2b/` | The Tier 2B model (`tier2b.py`), its tests (`test_tier2b.py`) and the analysis notebook |
| `figures/` | The figures used in the report |
| `docs/` | The data note, which explains every check and fix |

`data/README.txt` explains every column in `daily_clean.csv`.

## How to reproduce the report

1. `pip install -r requirements.txt`
2. Run `python data/clean_data.py`, then `python data/explore.py` and `python data/audit.py` to rebuild the clean data.
3. Run `tier1_model.ipynb` from top to bottom for the Tier 1 results.
4. In `tier2b/`, run `python test_tier2b.py`, then `tier2b_analysis.ipynb` for the Tier 2B results.

The models need a full FICO Xpress licence, because they are larger than the Community edition allows. The licence files (`xpauth_uni.xpr` and `xpauth_server.xpr`) are not in this repository. The Elexon data is saved here as CSV files, so nothing needs to be downloaded again.

## Modelling choices

- The farm is last in line, so it can only sell what demand leaves after all recorded generation.
- 2025 onwards is treated as the current system. Tier 1 uses the 580 reliable days from 1 January 2025 to 17 September 2026.
- The 45 days with faulty generation records in that period are removed in Tier 1 and interpolated in Tier 2B.
- The brief's Tuesday values are kept in the base case. The report tests a Tuesday-adjusted case as a sensitivity.
- The electrolyser may use any of the farm's output, not only what cannot be sold.
