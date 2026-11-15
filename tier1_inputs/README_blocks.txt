Tier 1 inputs with real prices and intraday blocks (15 November 2026)

Made by elexon/make_tier1_blocks.py from tier1_input.csv and the Elexon pull in elexon/.

Price correction
  The project prices are the mean of two Elexon market index providers, APX and N2EX. N2EX reported zero
  on 99.7% of settlement periods in 2025-26, so the project price is half the real market price on every day
  (median project / real = 0.494). Tuesdays were a further 10% low (0.446). The Tuesday dip in the project
  data is therefore a processing artefact, not a market pattern. Real prices here are the APX market index,
  volume weighted, from the Elexon Insights API.

tier1_input_realprice.csv
  Same 580 rows and columns as tier1_input.csv. price_GBP_per_MWh is now the real daily price and the old
  value is kept in price_project_GBP_per_MWh. Drop-in replacement for the daily model.

tier1_input_blocks.csv
  One row per day per block, 4 blocks of 6 hours (overnight 00-06, morning 06-12, afternoon 12-18,
  evening 18-24). Energy columns are the daily values split in proportion to block hours, because the data
  is daily and the within-day shape of wind and demand is not known. Prices are the real block means.
  All energy in MWh per block. This is the input for the intraday battery model.

tier1_parameters_v2.csv
  tier1_parameters.csv plus the cost inputs (capex, opex, lifetime, discount rate), the capital recovery
  factors and annualised costs, the hydrogen price range, the electrolyser efficiency bins from the Kit
  meeting (yields to confirm against a source) and the price correction.

model_checks_realprice.csv
  What the daily model should give at real prices with no battery and the electrolyser size fixed, last in
  line. At real prices hydrogen at £170/MWh no longer beats selling on every day, so the check takes
  the better of on and off each day.
