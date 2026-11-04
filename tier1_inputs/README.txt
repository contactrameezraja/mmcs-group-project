Tier 1 model inputs (4 November 2026)

Made by make_tier1_inputs.py from data/outputs/daily_clean.csv. Keep this folder inside the data folder of the repo, so the script can find the cleaned data.


tier1_input.csv
One row per day for the 580 base-case days, 1 January 2025 to 17 September 2026, with the 45 repaired dropout days left out. All energy is in MWh per day.

  date                the day
  weekday             Mon to Sun
  follows_gap         True on the 4 days that come straight after left-out days (matters if the battery carries charge from day to day)
  farm_MWh            what the farm produces that day
  room_MWh            how much the farm can sell in the base case (last in line), 24 x max(0, demand - other generation)
  price_GBP_per_MWh   the day's power price
  unsold_MWh          what the farm cannot sell in the base case, max(0, farm_MWh - room_MWh)
  room_shared_MWh     how much the farm can sell if all wind shares the cut (sensitivity)
  unsold_shared_MWh   what the farm cannot sell if all wind shares the cut

For the sensitivity, swap room_MWh for room_shared_MWh. Nothing else changes.


tier1_parameters.csv
The fixed Tier 1 numbers from the brief, with units and sources. The cost inputs still being researched are left blank.


model_checks.csv
What the model should give per year with no investment, and with a fixed electrolyser and no battery, in both cases. Fix the sizes in the model and its numbers should match these.

Hydrogen pays more than selling power on every one of the 580 days (the highest price is 168 GBP/MWh against 170 for hydrogen). So a fixed electrolyser runs as hard as the farm allows, and is off only when the farm makes less than 20% of its size.


Assumptions
  The farm is not part of the nationwide generation figures and sells only into the room left (Kit's worst case)
  The farm is a price taker, the model takes one step per day and knows all 580 days in advance
  The electrolyser can use any of the farm's output (Kit), and only the farm's power, never the grid
  To turn a total over the 580 days into a yearly figure, multiply by 365.25 / 580
