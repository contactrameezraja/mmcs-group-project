# Tier 2B – a sustainable strategy through time

MMCS project, Tier 2B extension. Takes the Tier 1 model (battery + electrolyser sizing) and plays it
**day by day, in order, over every day from 1 Jan 2020 to 17 Sep 2026**, with a hydrogen tank and a
HAR-style hydrogen supply contract that link one day to the next. It then tests which investment
holds up when the future differs from the past.

Everything here runs from this one folder.

---

## 1. What is in this folder

| File | What it is | Edit it? |
|---|---|---|
| `tier2b.py` | The model: data loading and repair, the chronological MILP (battery, electrolyser in 20 MW modules, tank, contract), rolling-horizon operation, monthly cash, payback, regret | No – treat as the engine |
| `test_tier2b.py` | Checks that the model reproduces the Tier 1 notebook (20 MW modules) and that its bookkeeping adds up. Uses made-up data | No |
| `tier2b_analysis.ipynb` | The full analysis, Steps 0–11, with all settings in the first cell | Yes – this is where you work |
| `pull_elexon_prices.py` | Downloads real half-hourly APX prices from the Elexon API (no key needed) and builds the daily and 6-hour price files | Only the dates/paths at the top |
| `daily_clean.csv` | The brief's daily data (demand, generation, wind farm, price), cleaned, with flag columns | No |
| `elexon_daily_by_provider.csv` | Real daily prices by provider, 2020–2026 (output of the Elexon script) | No |
| `elexon_blocks_4.csv` | Real prices in four 6-hour blocks per day, 2020–2026 (output of the Elexon script) | No |
| `figures/` | PDFs of every chart, written by the notebook (for Overleaf) | Regenerated on each run |

Not in the repository (see `.gitignore`): the licence file, the Elexon cache and raw half-hourly file,
Python caches and notebook checkpoints.

---

## 2. One-time setup

**Python 3.13** (other recent versions should work).

```
python -m pip install pandas numpy matplotlib requests ipykernel "xpress==9.9.1"
```

Use `python -m pip`, not plain `pip`, so packages go into the same Python that runs the notebook.
**Xpress 9.9.1** matters: the university licence covers releases up to 9.9, and the newest package
(10.x) is refused.

**Licence file.** Runs over the full record are larger than the free Community licence allows
(5,000 rows + columns), so the notebook uses the university's licence server. In this folder, create
a file called `xpauth_server.xpr` containing exactly one line:

```
use_server server="xpress-lic.maths.ed.ac.uk" port="27006"
```

On Windows PowerShell, from this folder:

```
Set-Content -Path xpauth_server.xpr -Value 'use_server server="xpress-lic.maths.ed.ac.uk" port="27006"'
```

(Do not create it in Notepad – it silently saves as `xpauth_server.xpr.txt`.)

**Network.** The licence server is only reachable from the university network. Off campus, connect to
**VPN@Ed** first, and stay connected while the notebook runs.

**VS Code.** Open this folder with *File → Open Folder*, open the notebook, and choose the Python 3.13
kernel that has the packages above (*Select Kernel*, top right).

---

## 3. How to run

1. **Check the model on your machine** (about 30 seconds, no licence needed):
   ```
   python -u test_tier2b.py
   ```
   Expect nine `[PASS]` lines and `All checks passed.`

2. **(Optional) Re-download the real prices.** Only needed if the two `elexon_*.csv` files are missing:
   ```
   python pull_elexon_prices.py
   ```
   It pulls a week at a time into `cache/`, so an interrupted run resumes where it stopped. It prints a
   check that the brief's price is about half the real APX price in every year.

3. **Open `tier2b_analysis.ipynb`, restart the kernel, run Setup and Step 0**, then the steps you need.
   Each step's heading says which earlier steps it needs and roughly how long it takes.

| Step | Question | Needs | Time |
|---|---|---|---|
| 0 | Data: one unbroken run of days, switch to real APX prices | Setup | seconds |
| 1 | Does the Tier 1 design (820 MW) hold up day by day? | 0 | ~1 min |
| 2 | What to build when only a contracted volume earns £9.5/kg (2a–2e) | 0 | ~5 min |
| 3 | How much does knowing the future matter? (rolling horizon) | 2a | 10–15 min |
| 4 | Which electrolyser size holds up with no contract? (regret) | 0 | ~5 min |
| 6 | Sizing before the future is known (here-and-now vs hindsight) | 2a | ~10 min |
| 5 | Strategies A, B, C through 2020–26 (**run after Step 6**) | 2a, 2d, 6 | ~5 min |
| 7 | What changes the recommendation? (sensitivity, break-even, tornado; 7b contract size vs penalty) | 6 | 30–90 min |
| 8 | Good use of renewable energy | 5 | seconds |
| 9 | Seasons and the operating rule | 5 | seconds |
| 10 | Changing conditions: wind ±10%, demand ±5%, market-linked hydrogen price | 2a (6) | 10–20 min |
| 11 | Does a battery pay with 6-hour prices? | 0 | 5–10 min |

Every chart is saved as a PDF in `figures/`.

---

## 4. Settings (first code cell of the notebook)

| Setting | Value | Source |
|---|---|---|
| Prices | Real APX (Elexon), all years; brief price kept for Step 1c | Data section: brief price = 0.46–0.49 × APX in every year |
| Electrolyser | Whole **20 MW modules** (`E_unit = 20`): an integer number run each day, each between 20% and 95% of its capacity. Sizes must be multiples of 20 MW. `E_unit=None` gives the earlier single-block model | Tier 1 notebook (ITM POSEIDON module) |
| Tier 1 design | 820 MW (41 modules), no battery; 860 MW at brief prices | Tier 1 optimum |
| Tank cost `kappa_K` | £1,780 per kg of capacity (£167/kg/yr), `f_K = 0` | DESNZ (2023) Hydrogen Transport and Storage Cost Report, Table A2: £1.39/kg stored × 120 cycles/yr ÷ CRF(8%, 25 yr) |
| Uncontracted hydrogen `v_spot` | £2.5/kg | Team estimate: cost of gas-based hydrogen |
| Penalty per kg not delivered `c_pen` | £2.5/kg | Team estimate: cost of buying in replacement hydrogen |
| Strategy B | Flexible contract, 140 t/day | Step 2 / Step 6 |
| Strategy C | Firm contract, 70 t/day, £25/kg penalty | Step 2d |
| Other costs | As Tier 1 (`P` in `tier2b.py`): electrolyser £2.01m/MW (NESO), 8% discount rate, 25-year life | Tier 1 |

To test a different assumption, pass it as an override, e.g. `t2.params(D_H=105e3, c_pen=5.0)`.
Do not edit the defaults in `tier2b.py`.

**Data repairs.** Days with generation dropouts or missing generation (149 days) are kept and
generation is linearly interpolated (Tier 1 dropped them). Days with no APX price (28, all in
2020–21) use the brief price divided by the measured brief/APX ratio. All are flagged `repaired`.

---

## 5. Checks you should see

| Where | Expected |
|---|---|
| `test_tier2b.py` | 9 × PASS |
| Step 0a | 2,452 days, 0 missing dates |
| Step 0d | Mean price by year ≈ £35.5, 116.9, 204.1, 95.9, 73.0, 80.9, 102.4 (2020–26) |
| Step 1b | 580 reliable days of 2025–26 at 820 MW: ΔZ ≈ Tier 1's real-price result (£231m/yr) |
| Step 1c | Brief prices, same days, 860 MW: ΔZ ≈ Tier 1's base case (£305m/yr) |

Tiny differences in the last decimal are normal (solves stop within 0.01% of optimal).

---

## 6. Main results (run of 19 Nov 2026, single-block electrolyser – to be refreshed after the 20 MW module rerun)

- **Recommended:** ~343 MW electrolyser (~£690m), no battery, no tank, selling up to **140 t/day**
  under a flexible HAR-style contract. Size is set by the contract volume.
- **Value:** £85m/yr on average above an 8% cost of capital over 2020–26 (break-even in 2021,
  £179m in 2020); payback 4–5.3 years whichever year it is built. Tier 1 design (A): £151m/yr only if
  every kg sells at £9.5 with no volume limit; −£25m/yr if hydrogen sells at £6/kg.
- **Robust size:** perfect foresight of the future would be worth £0.4m/yr (Step 6); the size holds for
  wind ±10% and demand ±5% (Step 10).
- **What changes it:** contract price below ~£7/kg (no longer worth investing); a higher penalty for
  missed deliveries → smaller contract (≈105 t/day at £5/kg, ≈70 t/day at £10/kg, Step 7b); much
  cheaper electrolysers or a 5% discount rate → bigger plant with a tank.
- **Operating rule:** below ~£213/MWh, or for any output the grid cannot take, run the electrolyser on
  all available output; otherwise sell. Deliveries are missed only on calm days and ~12 very-high-price
  days a year.
- **Weakness:** wastes ~16% of the farm's output (Tier 1 design: 4%); about a third of contract volume
  goes undelivered (summer worst), so the buyer needs a gas-based backup.
- **Battery:** never built until ~€20–50k/MWh, even with 6-hour prices (Step 11).

---

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `Problem has too many rows and columns. The maximum is 5000` | Using the free licence: check `xpauth_server.xpr` exists in this folder and the VPN is on, then restart the kernel |
| `Unidentified error associated with the global environment` on `xp.problem()` | Lost the licence server (VPN dropped or left campus). Reconnect, restart the kernel, rerun Setup and Step 0 |
| `licensing error 21: Your license only authorizes up to release 9.9` | Install `xpress==9.9.1` (see Setup) |
| `E = ... MW is not a whole number of 20 MW modules` | Fixed sizes must be multiples of 20 MW (e.g. 820, not 826) |
| `got an unexpected keyword argument 'start'` or other errors after updating `tier2b.py` | Old copy still loaded: restart the kernel. Check there is no `tier2b (1).py` left from a download |
| `No module named pandas` | Install with `python -m pip install ...` into the same Python the notebook/terminal uses |
| A step runs for a long time | Each solve stops after 15 minutes with its best plan. For a quick version of Steps 7 and 10, set `SENS_DATA = cur` / `COND_DATA = "cur"` (2025–26 only) |
