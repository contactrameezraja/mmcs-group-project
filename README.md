# MMCS group project

Battery and hydrogen storage for a Scottish wind farm. Group project for Methodology, Modelling and Consulting Skills (MMCS), University of Edinburgh, 2026.

Our client's wind farm (peak 1,125 MW) often cannot sell all of its output because UK generation already meets demand. We are working out whether a battery, an electrolyser making hydrogen, or both would pay for themselves and how big they should be (Tier 1), then extending the model (Tier 2).

## What is where

| Folder | What it holds |
|---|---|
| `data/raw/` | The five data files as supplied. Never edit these |
| `data/outputs/` | `daily_clean.csv` (the file to model with), the change log, key numbers and accuracy tests |
| `data/figures/` | Charts for the report and slides |
| `data/*.py` | The scripts that check, clean and summarise the data |
| `docs/` | The data note, which explains every check and fix |

`data/README.txt` explains every column in `daily_clean.csv`.

## Getting started

```bash
git clone <link from the green Code button>
cd mmcs-group-project
pip install -r requirements.txt
```

To rebuild the clean data and charts from the raw files, run `python data/clean_data.py` then `python data/explore.py`.

## Decisions so far (Kit, 2 November 2026)

- The base case is that the farm is last in line (`wf_unsold_A_MW`). The shared cut (`wf_unsold_B_MW`) is a sensitivity.
- The low Tuesdays are a real weekly pattern, so they stay in.
- 2025 onwards is the current system. For Tier 1, use the rows where `current_system` is True and `flag_gen_dropout` is False (580 days).
- The electrolyser may use any of the farm's output, not only what can't be sold.

## How we work

- Run `git pull` before you start.
- Make a branch for each piece of work (`git switch -c tier1-battery`) and merge it through a pull request, so someone else looks first.
- Never edit `data/raw/`. Fixes go in `data/clean_data.py`, so they are logged.
- Charts look slightly different on each computer, so only commit new ones when the numbers behind them change.
- Git can't merge Word or PowerPoint edits, so draft the report and slides on OneDrive or Teams and keep finished versions here.
- Never commit passwords, the Xpress licence file (`xpauth.xpr`) or files over 50 MB.
- Never `git push --force` to `main`.
