# Equation sheet - Dairy Retail Digital Twin

Part 1 is generated from `models/dairy_sfd_final.mdl` by `scripts/make_equation_sheet.py`; it is the exact Vensim text, and `dtwin/sfd.py` implements it line by line (verified equal to PySD to 1e-12).
Built-ins: `INTEG(f, x0)` stock, Euler dt = 1 day; `SMOOTHI(x, T, x0)` first-order smooth; `DELAY FIXED(x, 7, x0)` pipeline; `SAMPLE IF TRUE(c, x, x0)` hold.

## Part 1 - Stock-and-flow file (358 equations)

Stocks (21): `Collection shortfall`, `Powder stock`, `Plant stock[Product]`, `Kirana stock age 1[Hub,Product]`, `Kirana stock age 2[Hub,Product]`, `Kirana stock age 3[Hub,Product]`, `Kirana stock age 4[Hub,Product]`, `Caution[Hub]`, `Dark store stock[Hub,Product]`, `Modern trade stock[Product]`, `Loyal households[Hub]`, `App households[Hub]`, `Rival households[Hub]`, `Working reefers`, `Broken reefers`, `In transit to Mumbai[Product]`, `Mumbai shelf[Product]`, `Mumbai loyal households`, `Mumbai rival households`, `Mumbai loose milk households`, `Cash`


### Subscripts and calendar

| Variable | Equation | Units | Note |
|---|---|---|---|
| `Hub` | `subscript range:  H1, H2, H3, H4, H5` |  | Pune hubs, 3 PMC wards each (1:1) |
| `Product` | `subscript range:  Curd, Other` |  | product groups: curd, and everything else (pouch milk, paneer, butter) |
| `One day` | `1` | Day | time unit used to turn stocks into daily flows (TIME STEP is 1 day) |
| `Day of week` | `MODULO(Time, 7)` | Day | day 0 is a Monday; Monday = 0, Thursday = 3 |
| `Day of year` | `MODULO(Time, 364)` | Day | 364-day year as in the engine |
| `Monday` | `IF THEN ELSE(Day of week = 0, 1, 0)` | dmnl | 1 on Mondays: regimes switch, the brand sets the weekly plan (B1, B2, C1-C4) |

### Regimes and scenario windows

| Variable | Equation | Units | Note |
|---|---|---|---|
| `Heat wave start` | `126` | Day | [assumed] baseline: one heat wave from the Monday of week 18; S2 hotter summer: 112 (week 16) |
| `Heat wave length` | `14` | Day | [assumed] baseline 2 weeks; S2: 42 (six forced weeks) |
| `Heat wave` | `IF THEN ELSE(Time >= Heat wave start :AND: Time < Heat wave start + Heat wave length, 1, 0)` | dmnl | heat regime (C1), week-aligned like the engine's weekly chain |
| `Festival start` | `294` | Day | [engine] Diwali window weeks 42-44 |
| `Festival length` | `21` | Day | [engine] |
| `Festival` | `IF THEN ELSE(Time >= Festival start :AND: Time < Festival start + Festival length, 1, 0)` | dmnl | festival regime (C3) |
| `Curd spike start` | `91` | Day | [plan] S4: Gudi Padwa curd spike in weeks 13-14 |
| `Curd spike length` | `0` | Day | 0 = off; S4: 14 |
| `Curd spike` | `IF THEN ELSE(Time >= Curd spike start :AND: Time < Curd spike start + Curd spike length, 1, 0)` | dmnl | forced festival demand on curd only (S4) |
| `Lean season` | `IF THEN ELSE(Day of year >= 91 :AND: Day of year < 182, 1, 0)` | dmnl | [engine] weeks 13-25 |
| `Flush season` | `IF THEN ELSE(Day of year >= 308 :OR: Day of year < 63, 1, 0)` | dmnl | [engine] weeks 44-52 and 0-8 |
| `Supply stress start` | `56` | Day | [assumed] window |
| `Supply stress length` | `0` | Day | 0 = off; the engine draws stress at random (C2) |
| `Supply stress` | `IF THEN ELSE(Time >= Supply stress start :AND: Time < Supply stress start + Supply stress length, 1, 0)` | dmnl | supply regime (C2) |
| `Flood start` | `196` | Day | [plan] S1 monsoon flood in July (week 28) |
| `Flood length` | `0` | Day | 0 = no flood; S1: 7 (expressway cut 7 days, W3) |
| `Flood` | `IF THEN ELSE(Time >= Flood start :AND: Time < Flood start + Flood length, 1, 0)` | dmnl | flood days (S1) |
| `Rival promotion start` | `238` | Day | [assumed] window |
| `Rival promotion length` | `0` | Day | 0 = none; a promotion lasts 14 days (V2) |
| `Rival promotion` | `IF THEN ELSE(Time >= Rival promotion start :AND: Time < Rival promotion start + Rival promotion length, 1, 0)` | dmnl | promotion on or off (V2) |
| `Reefer crunch start` | `119` | Day | [plan] S3 in May |
| `Reefer crunch length` | `0` | Day | 0 = off; S3: 31 |
| `Normal reefer failure rate` | `0.01` | 1/Day | [assumed] T2, plan range 1-10% a day |
| `Crunch reefer failure rate` | `0.1` | 1/Day | [plan] S3 |
| `Reefer failure rate` | `IF THEN ELSE(Time >= Reefer crunch start :AND: Time < Reefer crunch start + Reefer crunch length, Crunch reefer failure rate, Normal reefer failure rate)` | 1/Day | T2 |
| `Failed hub` | `0` | dmnl | 0 = none; S5: hub number 1-5 whose vans stop |
| `Hub failure start` | `182` | Day | [assumed] S5 window |
| `Hub failure length` | `14` | Day | [plan] S5: 14 days |
| `Hub number[Hub]` | `1, 2, 3, 4, 5` | dmnl | index of each hub |
| `Hub failed[Hub]` | `IF THEN ELSE(Hub number[Hub] = Failed hub :AND: Time >= Hub failure start :AND: Time < Hub failure start + Hub failure length, 1, 0)` | dmnl | U9: no vans leave this hub |

### Demand

| Variable | Equation | Units | Note |
|---|---|---|---|
| `Per household units[Product]` | `0.12, 0.805` | units/household/Day | [engine] per_capita: curd 0.12; other = milk 0.75 + paneer 0.035 + butter 0.02 |
| `Heat demand multiplier[Product]` | `1.6, 0.944` | dmnl | [engine] heat_mult; other is unit-weighted (0.95, 0.85, 0.9) |
| `Festival demand multiplier[Product]` | `1.1, 1.144` | dmnl | [engine] festival_mult; other unit-weighted (1.08, 2.2, 1.7) |
| `Spike applies[Product]` | `1, 0` | dmnl | the S4 spike is a curd spike |
| `Demand multiplier[Product]` | `(1 + (Heat demand multiplier[Product] - 1) * Heat wave) * (1 + (Festival demand multiplier[Product] - 1) * MAX(Festival, Curd spike * Spike applies[Product]))` | dmnl | heat and festival multipliers on demand, shared by every Pune channel (H0) |
| `Hub share[Hub]` | `0.1625, 0.16666667, 0.22916667, 0.22916667, 0.2125` | dmnl | [assumed stand-in] hub share of Pune households and shops (OpenStreetMap shop counts to replace it) |
| `Initial kirana households` | `60000` | household | [engine] 600,000 real at 1:10 |
| `Native app households total` | `12000` | household | [engine] 120,000 real at 1:10 |
| `Supermarket households` | `15000` | household | [engine] 150,000 real, city-wide, fixed |
| `Native app households[Hub]` | `Native app households total * Hub share[Hub]` | household | app households that never shopped at kiranas (H4 counts only migrants above this) |

### Brand manager: Monday levers and Thursday check (B1-B3)

| Variable | Equation | Units | Note |
|---|---|---|---|
| `Heat aware rule` | `0` | dmnl | POLICY 0 = use the five Monday levers below as set (Habit by default); 1 = Heat-aware rule (weather forecast, +8%, in a heat wave kiranas first and all 5 hubs get a second drop) |
| `Forecast mode` | `0` | dmnl | MONDAY LEVER 1: 0 = last week's orders, 1 = weather-adjusted |
| `Volume margin` | `0.05` | dmnl | MONDAY LEVER 2: menu 0, 0.05, 0.08, 0.16; Habit 0.05 |
| `Kiranas first lever` | `0` | dmnl | MONDAY LEVER 3: 0 = pro rata, 1 = kiranas and staples first |
| `Second drop hubs` | `0` | dmnl | MONDAY LEVER 4: 0 = none, 2 = the 2 riskiest hubs, 5 = all |
| `Mumbai divert` | `0` | dmnl | MONDAY LEVER 5: 0 = hold, 1 = divert 10% of Mumbai's request to Pune |
| `Thursday check on` | `1` | dmnl | 1 = the fixed Thursday rule B3 runs (every policy); 0 only for comparison |
| `Thursday fill threshold` | `0.92` | dmnl | [plan] B3: 3-day Pune kirana fill below 92% |
| `Mumbai divert share` | `0.1` | dmnl | [plan] divert 10% |
| `Heat at Monday` | `SAMPLE IF TRUE(Monday = 1, Heat wave, 0)` | dmnl | the weather the brand sees on Monday (B1) |
| `Weather forecast on` | `IF THEN ELSE(Heat aware rule = 1, 1, Forecast mode)` | dmnl | B2 |
| `Margin in force` | `IF THEN ELSE(Heat aware rule = 1, 0.08, Volume margin)` | dmnl | B2 |
| `Monday second drop hubs` | `IF THEN ELSE(Heat aware rule = 1, 5 * Heat at Monday, Second drop hubs)` | dmnl | B2 |
| `Monday kiranas first` | `IF THEN ELSE(Heat aware rule = 1, Heat at Monday, Kiranas first lever)` | dmnl | B2 |
| `Pune kirana fill` | `SUM(Kirana sales[Hub!,Product!]) / MAX(1, SUM(Kirana demand[Hub!,Product!]))` | dmnl | share of kirana demand served today, all hubs |
| `Pune kirana fill 3 day` | `SMOOTHI(Pune kirana fill, 3, 1)` | dmnl | information the brand reads on Thursday (B3) |
| `Heat wave last week` | `DELAY FIXED(Heat wave, 7, 0)` | dmnl |  |
| `Heat wave started this week` | `Heat wave * (1 - Heat wave last week)` | dmnl | 1 when it is hot now and was not hot 7 days ago |
| `Thursday trigger` | `IF THEN ELSE(Time >= 7 :AND: (Pune kirana fill 3 day < Thursday fill threshold :OR: Heat wave started this week = 1), 1, 0)` | dmnl | B3 condition; week 0 guarded (start-up fill is not a signal) |
| `Thursday sample` | `SAMPLE IF TRUE(Day of week = 3, Thursday trigger, 0)` | dmnl | trigger as read on Thursday, held for the week |
| `Thursday check` | `Thursday check on * IF THEN ELSE(Day of week >= 3, Thursday sample, 0)` | dmnl | B3: 1 from Thursday to Sunday when the trigger fired on Thursday |
| `Hub risk rank[Hub]` | `3, 2, 5, 1, 4` | dmnl | [assumed stand-in] 1 = riskiest hub by its wards' outage risk |
| `Second drop on[Hub]` | `(1 - Hub failed[Hub]) * MAX(Thursday check, IF THEN ELSE(Hub risk rank[Hub] <= Monday second drop hubs, 1, 0))` | dmnl | U5: 55% at dawn, 45% after the cut |
| `Kiranas first` | `MAX(Thursday check, Monday kiranas first)` | dmnl | short-supply rule in force: kiranas, dark stores, supermarkets, then Mumbai; staples first in production (P2, P3) |
| `Mumbai request multiplier` | `1 - Mumbai divert share * Mumbai divert` | dmnl | P3 |

### Milk shed, powder and production (P1, P2, P8, C5)

| Variable | Equation | Units | Note |
|---|---|---|---|
| `Base milk collection` | `82400` | litre/Day | [team figure] 8.2 lakh L a day at 1:10 |
| `Lean milk multiplier` | `0.86` | dmnl | [engine] |
| `Flush milk multiplier` | `1.15` | dmnl | [engine] |
| `Heat milk multiplier` | `0.88` | dmnl | [engine] |
| `Stress milk multiplier` | `0.9` | dmnl | [engine] |
| `Flood milk retained` | `0.19` | dmnl | [plan] Gokul collected 2.5 of 13 lakh L on a flood day |
| `Collection recovery time` | `7` | Day | [assumed] recovers over about 3 weeks (C5) |
| `Flood collection hit` | `Flood * MAX(0, 1 - Flood milk retained - Collection shortfall) / One day` | 1/Day | collection falls to 19% on flood days (C5) |
| `Collection recovery` | `(1 - Flood) * Collection shortfall / Collection recovery time` | 1/Day | C5 |
| `Collection shortfall` | `INTEG(Flood collection hit - Collection recovery, 0)` | dmnl | share of collection lost after a flood |
| `Milk collected` | `Base milk collection * (1 + (Lean milk multiplier - 1) * Lean season + (Flush milk multiplier - 1) * Flush season) * (1 - (1 - Heat milk multiplier) * Heat wave) * (1 - (1 - Stress milk multiplier) * Supply stress) * (1 - Collection shortfall)` | litre/Day | P1 without the lognormal noise |
| `Milk per unit[Product]` | `0.42, 0.5286` | litre/unit | [engine] milk_per_unit; other unit-weighted (0.5, 1.1, 0.6) |
| `Plant capacity[Product]` | `39144, 262591` | units/Day | [engine] 2 x mean demand per product (Pune 87,000 + Mumbai 76,100 households) |
| `Production wanted[Product]` | `MAX(0, MIN(Weekly plan[Product] - Plant stock[Product] / One day, Plant capacity[Product]))` | units/Day | P2: plan minus stock on hand, within capacity |
| `Milk needed` | `SUM(Production wanted[Product!] * Milk per unit[Product!])` | litre/Day | required level for powder (P8) |
| `Litres per kg powder` | `10` | litre/kg | [assumed] P8 |
| `Powder plant capacity` | `5000` | kg/Day | [assumed] P8, drying and reconstitution |
| `Powder dried` | `MIN(Powder plant capacity, MAX(0, Milk collected - Milk needed) / Litres per kg powder)` | kg/Day | P8: milk above the required level is dried |
| `Powder reconstituted` | `MIN(MIN(Powder plant capacity, Powder stock / One day), MAX(0, Milk needed - Milk collected) / Litres per kg powder)` | kg/Day | P8: powder made back into milk when collection is short |
| `Powder stock` | `INTEG(Powder dried - Powder reconstituted, 0)` | kg | skim milk powder; keeps a year |
| `Milk available` | `Milk collected + (Powder reconstituted - Powder dried) * Litres per kg powder` | litre/Day | milk the plant can process today |
| `Milk fill` | `MIN(1, Milk available / MAX(1, Milk needed))` | dmnl | pro rata scaling when milk is short (P2) |
| `Staples ahead[Product]` | `1, 0` | dmnl | staples first: Other (mostly pouch milk) is made before curd |
| `Milk taken by staples[Product]` | `Staples ahead[Product] * MIN(Milk available, Production wanted[Other] * Milk per unit[Other])` | litre/Day | milk already used by products ahead in line |
| `Production[Product]` | `IF THEN ELSE(Kiranas first = 1, MIN(Production wanted[Product], MAX(0, Milk available - Milk taken by staples[Product]) / Milk per unit[Product]), Production wanted[Product] * Milk fill)` | units/Day | P2: staples first under the kiranas-first rule, else every product scaled down evenly |

### Plan, requests and allocation (P3)

| Variable | Equation | Units | Note |
|---|---|---|---|
| `Total orders to plant[Product]` | `SUM(Hub orders to plant[Hub!,Product]) + SUM(Dark store orders[Hub!,Product]) + Modern trade orders[Product] + Mumbai orders[Product] * Mumbai request multiplier` | units/Day | all orders the plant sees tonight |
| `Initial orders[Product]` | `19572, 131296` | units/Day | [derived] reference demand of all channels: 163,100 households x units per household |
| `Smoothed plant orders[Product]` | `SMOOTHI(Total orders to plant[Product], 7, Initial orders[Product])` | units/Day | 7-day orders by product (B1) |
| `Demand multiplier last week[Product]` | `DELAY FIXED(Demand multiplier[Product], 7, 1)` | dmnl | B1 |
| `Plan forecast[Product]` | `Smoothed plant orders[Product] * IF THEN ELSE(Weather forecast on = 1, Demand multiplier[Product] / Demand multiplier last week[Product], 1)` | units/Day | habit or weather-adjusted forecast (B2) |
| `Weekly plan[Product]` | `SAMPLE IF TRUE(Monday = 1, Plan forecast[Product] * (1 + Margin in force), Initial orders[Product] * 1.05)` | units/Day | <plan>: set on Monday, held all week |
| `Available to ship[Product]` | `Plant stock[Product] + Production[Product] * One day` | units | stock on hand plus the morning's production (P3) |
| `Hub orders yesterday[Hub,Product]` | `SMOOTHI(Hub orders to plant[Hub,Product], One day, Reference kirana demand[Hub,Product])` | units/Day | last night's hub order: a one-day information delay |
| `Kirana request[Hub,Product]` | `Hub orders yesterday[Hub,Product] * (1 - Hub failed[Hub])` | units/Day | what the plant ships against; a failed hub ships nothing (U9) |
| `Dark store request[Hub,Product]` | `SMOOTHI(Dark store orders[Hub,Product], One day, Reference app demand[Hub,Product])` | units/Day | last night's dark-store order |
| `Modern trade request[Product]` | `SMOOTHI(Modern trade orders[Product], One day, Reference modern trade demand[Product])` | units/Day | last night's warehouse order |
| `Mumbai request[Product]` | `SMOOTHI(Mumbai orders[Product], One day, Reference Mumbai demand[Product]) * Mumbai request multiplier` | units/Day | last night's Mumbai order, scaled by the plan (P3) |
| `Kirana requests total[Product]` | `SUM(Kirana request[Hub!,Product])` | units/Day |  |
| `Dark store requests total[Product]` | `SUM(Dark store request[Hub!,Product])` | units/Day |  |
| `Total requests[Product]` | `Kirana requests total[Product] + Dark store requests total[Product] + Modern trade request[Product] + Mumbai request[Product]` | units/Day |  |
| `Pro rata fill[Product]` | `MIN(1, Available to ship[Product] / MAX(1, Total requests[Product] * One day))` | dmnl | P3 pro rata over every request |
| `Left after kiranas[Product]` | `MAX(0, Available to ship[Product] - Kirana requests total[Product] * One day)` | units | P3 kiranas first |
| `Left after dark stores[Product]` | `MAX(0, Left after kiranas[Product] - Dark store requests total[Product] * One day)` | units |  |
| `Left after supermarkets[Product]` | `MAX(0, Left after dark stores[Product] - Modern trade request[Product] * One day)` | units |  |
| `Kirana fill rate[Product]` | `IF THEN ELSE(Kiranas first = 1, MIN(1, Available to ship[Product] / MAX(1, Kirana requests total[Product] * One day)), Pro rata fill[Product])` | dmnl | share of kirana requests shipped |
| `Dark store fill rate[Product]` | `IF THEN ELSE(Kiranas first = 1, MIN(1, Left after kiranas[Product] / MAX(1, Dark store requests total[Product] * One day)), Pro rata fill[Product])` | dmnl |  |
| `Modern trade fill rate[Product]` | `IF THEN ELSE(Kiranas first = 1, MIN(1, Left after dark stores[Product] / MAX(1, Modern trade request[Product] * One day)), Pro rata fill[Product])` | dmnl |  |
| `Mumbai fill rate[Product]` | `IF THEN ELSE(Kiranas first = 1, MIN(1, Left after supermarkets[Product] / MAX(1, Mumbai request[Product] * One day)), Pro rata fill[Product])` | dmnl | Mumbai is last in line under kiranas first |
| `Kirana shipments[Hub,Product]` | `Kirana request[Hub,Product] * Kirana fill rate[Product]` | units/Day | <shipment> to each hub |
| `Hub fill share[Hub]` | `SUM(Kirana shipments[Hub,Product!]) / MAX(1, SUM(Hub orders yesterday[Hub,Product!]))` | dmnl | U8: shipped over ordered, sent to shops in the hub notice (no notice from a failed hub, U9) |
| `Average production[Product]` | `SMOOTHI(Production[Product], 7, Initial orders[Product])` | units/Day |  |
| `Plant waste[Product]` | `MAX(0, Available to ship[Product] - (SUM(Kirana deliveries[Hub!,Product]) + SUM(Dark store deliveries[Hub!,Product]) + Modern trade deliveries[Product] + Mumbai dispatch[Product]) * One day - (Shelf life[Product] - 1) * Average production[Product]) / One day` | units/Day | P7: units left at the plant older than shelf life (FIFO: the stock left is the newest) |
| `Initial plant stock[Product]` | `5870, 39390` | units | [assumed] about 0.3 day of dispatch |
| `Plant stock[Product]` | `INTEG(Production[Product] - SUM(Kirana deliveries[Hub!,Product]) - SUM(Dark store deliveries[Hub!,Product]) - Modern trade deliveries[Product] - Mumbai dispatch[Product] - Plant waste[Product], Initial plant stock[Product])` | units | cold store shared by both cities; refused kirana units never leave it (P5 same day) |

### Kiranas by hub: deliveries, power cuts, sales, FIFO ageing, orders, caution (U, R, G)

| Variable | Equation | Units | Note |
|---|---|---|---|
| `Reference kirana demand[Hub,Product]` | `Initial kirana households * Hub share[Hub] * Per household units[Product]` | units/Day |  |
| `Kiranas` | `480` | dmnl | kirana actors (4,800 shops at 1:10) |
| `Fridge volume per unit[Product]` | `0.8, 0.964` | pouch/unit | [engine] fridge_volume; other unit-weighted (1, 0.6, 0.25) |
| `Fridge cover` | `1.3` | Day | [engine] fridge volume = 1.3 days of expected volume |
| `Battery fridge share` | `0` | dmnl | WHAT-IF (B5): share of shops with a brand battery fridge, fixed for the run |
| `Battery capacity gain` | `0.25` | dmnl | [engine] a battery fridge is 1.25 x larger (R8) |
| `Fridge capacity[Hub]` | `Fridge cover * SUM(Reference kirana demand[Hub,Product!] * Fridge volume per unit[Product!]) * (1 + Battery capacity gain * Battery fridge share)` | pouch | fridge space in the hub's shops |
| `Second drop share` | `0.45` | dmnl | [plan] U5 |
| `Normal late share` | `0.06` | dmnl | [engine] U4 |
| `Heat late share` | `0.1` | dmnl | [engine] U4 |
| `Lateness multiplier[Hub]` | `1, 1, 1, 1, 1` | dmnl | [assumed] per hub, 1 until route data exist |
| `Late deliveries[Hub]` | `(Normal late share + (Heat late share - Normal late share) * Heat wave) * Lateness multiplier[Hub]` | dmnl | share of routes missing 6 am (U4) |
| `Normal cut chance` | `0.04` | dmnl | [engine] G1 |
| `Heat cut chance` | `0.35` | dmnl | [engine] G1 |
| `Ward weakness[Hub]` | `1.119, 1.143, 0.581, 1.255, 0.973` | dmnl | [assumed stand-in] mean feeder weakness of the hub's 3 wards (MSEDCL data to replace it) |
| `Power cut share[Hub]` | `1 - (1 - (Normal cut chance + (Heat cut chance - Normal cut chance) * Heat wave)) ^ Ward weakness[Hub]` | dmnl | G1: share of the hub's feeders cut today, bounded below 1 |
| `Normal cut hours` | `2` | hour | [engine] uniform 1-3 |
| `Heat cut hours` | `5` | hour | [engine] uniform 2-8 |
| `Heat hours beyond battery` | `0.333` | hour | [derived] mean of max(0, h - 6) for h uniform 2-8 (battery covers 6 h) |
| `Unprotected kirana hours[Hub]` | `Power cut share[Hub] * ((Normal cut hours + (Heat cut hours - Normal cut hours) * Heat wave) * (1 - Battery fridge share) + Battery fridge share * Heat wave * Heat hours beyond battery)` | hour | expected hours a shop's stock sits in a dead fridge (R10) |
| `Spoil per 4 hours[Product]` | `0.3, 0.629` | dmnl | [derived] engine outage ageing per 4 h over shelf life (curd 1.5/5; other unit-weighted 2/3, 1.2/7, 0.1/60) |
| `Four hours` | `4` | hour |  |
| `Morning share[Product]` | `0.35, 0.6` | dmnl | [engine] morning_share; other unit-weighted |
| `Kirana demand[Hub,Product]` | `Loyal households[Hub] * Per household units[Product] * Demand multiplier[Product]` | units/Day | H0 |
| `Kirana shelf stock[Hub,Product]` | `Kirana stock age 1[Hub,Product] + Kirana stock age 2[Hub,Product] + Kirana stock age 3[Hub,Product] + Kirana stock age 4[Hub,Product]` | units | stock in kirana fridges at the start of the day, sum of the ageing chain |
| `Dawn load[Hub,Product]` | `Kirana shipments[Hub,Product] * (1 - Second drop share * Second drop on[Hub])` | units/Day | U5 |
| `After cut load[Hub,Product]` | `Kirana shipments[Hub,Product] * Second drop share * Second drop on[Hub]` | units/Day | U5 |
| `Free fridge room[Hub]` | `MAX(0, Fridge capacity[Hub] - SUM(Kirana shelf stock[Hub,Product!] * Fridge volume per unit[Product!]))` | pouch |  |
| `Dawn fit[Hub]` | `MIN(1, Free fridge room[Hub] / MAX(1, SUM(Dawn load[Hub,Product!] * Fridge volume per unit[Product!]) * One day))` | dmnl | R1: share of the dawn load that fits |
| `Dawn accepted[Hub,Product]` | `Dawn load[Hub,Product] * Dawn fit[Hub]` | units/Day | R1 |
| `Kiranas in hub[Hub]` | `Kiranas * Hub share[Hub]` | dmnl | kirana actors in the hub (about 96) |
| `Demand spread` | `1` | dmnl | [assumed] spread of one shop's daily demand around its mean, in Poisson standard deviations; calibrated so the file's fill matches the engine's mean |
| `Morning stock on shelf[Hub,Product]` | `Kirana shelf stock[Hub,Product] + Dawn accepted[Hub,Product] * (1 - Late deliveries[Hub]) * One day` | units | R3: expected stock for morning customers; a late van's load is not yet on the shelf |
| `Morning demand sd[Hub,Product]` | `Demand spread * SQRT(Morning share[Product] * Kirana demand[Hub,Product] * One day / Kiranas in hub[Hub] * One unit)` | units | one shop's morning demand, Poisson standard deviation |
| `Morning z on time[Hub,Product]` | `(Kirana shelf stock[Hub,Product] + Dawn accepted[Hub,Product] * One day - Morning share[Product] * Kirana demand[Hub,Product] * One day) / Kiranas in hub[Hub] / MAX(0.01, Morning demand sd[Hub,Product])` | dmnl | a shop's morning stock over its mean demand, in standard deviations, when its van is on time |
| `Morning z late[Hub,Product]` | `(Kirana shelf stock[Hub,Product] - Morning share[Product] * Kirana demand[Hub,Product] * One day) / Kiranas in hub[Hub] / MAX(0.01, Morning demand sd[Hub,Product])` | dmnl | the same when its van is late |
| `Morning shortfall[Hub,Product]` | `Kiranas in hub[Hub] * Morning demand sd[Hub,Product] * ((1 - Late deliveries[Hub]) * (EXP(-Morning z on time[Hub,Product] ^ 2 / 2) / 2.5066 - Morning z on time[Hub,Product] / (1 + EXP(1.702 * Morning z on time[Hub,Product]))) + Late deliveries[Hub] * (EXP(-Morning z late[Hub,Product] ^ 2 / 2) / 2.5066 - Morning z late[Hub,Product] / (1 + EXP(1.702 * Morning z late[Hub,Product])))) / One day` | units/Day | expected unmet morning demand over the hub's shops, on-time and late shops apart: normal loss function, so the file stands for 96 separate shops rather than one big one |
| `Morning kirana sales[Hub,Product]` | `MAX(0, MIN(Morning stock on shelf[Hub,Product] / One day, Morning share[Product] * Kirana demand[Hub,Product] - Morning shortfall[Hub,Product]))` | units/Day | R3, R4: morning customers |
| `Stock after morning[Hub,Product]` | `Kirana shelf stock[Hub,Product] + (Dawn accepted[Hub,Product] - Morning kirana sales[Hub,Product]) * One day` | units |  |
| `Dead fridge souring[Hub,Product]` | `Stock after morning[Hub,Product] * MIN(1, Spoil per 4 hours[Product] * Unprotected kirana hours[Hub] / Four hours) / One day` | units/Day | R10: stock lost in dead fridges at the midday cut |
| `After cut room[Hub]` | `MAX(0, Fridge capacity[Hub] - SUM((Stock after morning[Hub,Product!] - Dead fridge souring[Hub,Product!] * One day) * Fridge volume per unit[Product!]))` | pouch | morning sales free space for the second drop (R7) |
| `After cut fit[Hub]` | `MIN(1, After cut room[Hub] / MAX(1, SUM(After cut load[Hub,Product!] * Fridge volume per unit[Product!]) * One day))` | dmnl |  |
| `Kirana deliveries[Hub,Product]` | `Dawn accepted[Hub,Product] + After cut load[Hub,Product] * After cut fit[Hub]` | units/Day | units taken into the shops (R1) |
| `Refused deliveries[Hub,Product]` | `Kirana shipments[Hub,Product] - Kirana deliveries[Hub,Product]` | units/Day | R1, U6, P5: refused units go back into plant stock the same day, so they never leave it here |
| `Afternoon stock on shelf[Hub,Product]` | `MAX(0, Stock after morning[Hub,Product] + (Kirana deliveries[Hub,Product] - Dawn accepted[Hub,Product] - Dead fridge souring[Hub,Product]) * One day)` | units | after the cut and the second drop |
| `Afternoon demand sd[Hub,Product]` | `Demand spread * SQRT((1 - Morning share[Product]) * Kirana demand[Hub,Product] * One day / Kiranas in hub[Hub] * One unit)` | units |  |
| `Afternoon z[Hub,Product]` | `(Afternoon stock on shelf[Hub,Product] - (1 - Morning share[Product]) * Kirana demand[Hub,Product] * One day) / Kiranas in hub[Hub] / MAX(0.01, Afternoon demand sd[Hub,Product])` | dmnl |  |
| `Afternoon shortfall[Hub,Product]` | `Kiranas in hub[Hub] * Afternoon demand sd[Hub,Product] * (EXP(-Afternoon z[Hub,Product] ^ 2 / 2) / 2.5066 - Afternoon z[Hub,Product] / (1 + EXP(1.702 * Afternoon z[Hub,Product]))) / One day` | units/Day |  |
| `Afternoon kirana sales[Hub,Product]` | `MAX(0, MIN(Afternoon stock on shelf[Hub,Product] / One day, (1 - Morning share[Product]) * Kirana demand[Hub,Product] - Afternoon shortfall[Hub,Product]))` | units/Day |  |
| `Kirana sales[Hub,Product]` | `Morning kirana sales[Hub,Product] + Afternoon kirana sales[Hub,Product]` | units/Day | R3 |
| `Kirana lost sales[Hub,Product]` | `Kirana demand[Hub,Product] - Kirana sales[Hub,Product]` | units/Day | R4: counted once, here |
| `Continues past age 2[Product]` | `1, 0` | dmnl | [engine] shelf life 5 for curd, 3 for pouch milk (other is milk-led) |
| `Shelf life[Product]` | `5, 3` | Day | [engine] days from production |
| `Kirana sales age 4[Hub,Product]` | `MIN(Kirana sales[Hub,Product], Kirana stock age 4[Hub,Product] / One day)` | units/Day | oldest first |
| `Kirana sales age 3[Hub,Product]` | `MIN(Kirana sales[Hub,Product] - Kirana sales age 4[Hub,Product], Kirana stock age 3[Hub,Product] / One day)` | units/Day |  |
| `Kirana sales age 2[Hub,Product]` | `MIN(Kirana sales[Hub,Product] - Kirana sales age 4[Hub,Product] - Kirana sales age 3[Hub,Product], Kirana stock age 2[Hub,Product] / One day)` | units/Day |  |
| `Sales from age 1[Hub,Product]` | `MIN(Kirana sales[Hub,Product] - Kirana sales age 4[Hub,Product] - Kirana sales age 3[Hub,Product] - Kirana sales age 2[Hub,Product], Kirana stock age 1[Hub,Product] / One day)` | units/Day |  |
| `Kirana sales age 1[Hub,Product]` | `Kirana sales[Hub,Product] - Kirana sales age 4[Hub,Product] - Kirana sales age 3[Hub,Product] - Kirana sales age 2[Hub,Product]` | units/Day | sales from yesterday's stock and today's delivery |
| `Left new[Hub,Product]` | `(Kirana deliveries[Hub,Product] - Kirana sales age 1[Hub,Product] + Sales from age 1[Hub,Product]) * One day` | units | today's delivery left at close |
| `Left age 1[Hub,Product]` | `Kirana stock age 1[Hub,Product] - Sales from age 1[Hub,Product] * One day` | units |  |
| `Left age 2[Hub,Product]` | `Kirana stock age 2[Hub,Product] - Kirana sales age 2[Hub,Product] * One day` | units |  |
| `Left age 3[Hub,Product]` | `Kirana stock age 3[Hub,Product] - Kirana sales age 3[Hub,Product] * One day` | units |  |
| `Left age 4[Hub,Product]` | `Kirana stock age 4[Hub,Product] - Kirana sales age 4[Hub,Product] * One day` | units |  |
| `Souring share[Hub,Product]` | `MIN(1, Dead fridge souring[Hub,Product] * One day / MAX(1, Left new[Hub,Product] + Left age 1[Hub,Product] + Left age 2[Hub,Product] + Left age 3[Hub,Product] + Left age 4[Hub,Product]))` | dmnl | souring spread over every age in proportion |
| `Kirana waste age 1[Hub,Product]` | `(Left new[Hub,Product] + Left age 1[Hub,Product]) * Souring share[Hub,Product] / One day` | units/Day |  |
| `Kirana waste age 2[Hub,Product]` | `Left age 2[Hub,Product] * (Souring share[Hub,Product] + (1 - Souring share[Hub,Product]) * (1 - Continues past age 2[Product])) / One day` | units/Day | soured, plus pouch milk expiring at close (R5) |
| `Kirana waste age 3[Hub,Product]` | `Left age 3[Hub,Product] * Souring share[Hub,Product] / One day` | units/Day |  |
| `Kirana waste age 4[Hub,Product]` | `Left age 4[Hub,Product] / One day` | units/Day | soured or expired at close (curd) |
| `Ageing 1 to 2[Hub,Product]` | `Left age 1[Hub,Product] * (1 - Souring share[Hub,Product]) / One day` | units/Day |  |
| `Ageing 2 to 3[Hub,Product]` | `Left age 2[Hub,Product] * (1 - Souring share[Hub,Product]) * Continues past age 2[Product] / One day` | units/Day |  |
| `Ageing 3 to 4[Hub,Product]` | `Left age 3[Hub,Product] * (1 - Souring share[Hub,Product]) / One day` | units/Day |  |
| `Initial age 1 stock[Product]` | `1800, 12000` | units | [assumed] near the steady state, split by hub share |
| `Kirana stock age 1[Hub,Product]` | `INTEG(Kirana deliveries[Hub,Product] - Kirana sales age 1[Hub,Product] - Kirana waste age 1[Hub,Product] - Ageing 1 to 2[Hub,Product], Initial age 1 stock[Product] * Hub share[Hub])` | units | units delivered yesterday (ageing chain stage 1) |
| `Kirana stock age 2[Hub,Product]` | `INTEG(Ageing 1 to 2[Hub,Product] - Kirana sales age 2[Hub,Product] - Kirana waste age 2[Hub,Product] - Ageing 2 to 3[Hub,Product], 0)` | units | stage 2 (last selling day for pouch milk) |
| `Kirana stock age 3[Hub,Product]` | `INTEG(Ageing 2 to 3[Hub,Product] - Kirana sales age 3[Hub,Product] - Kirana waste age 3[Hub,Product] - Ageing 3 to 4[Hub,Product], 0)` | units | stage 3 (curd only) |
| `Kirana stock age 4[Hub,Product]` | `INTEG(Ageing 3 to 4[Hub,Product] - Kirana sales age 4[Hub,Product] - Kirana waste age 4[Hub,Product], 0)` | units | stage 4, last selling day for curd |
| `Kirana waste[Hub,Product]` | `Kirana waste age 1[Hub,Product] + Kirana waste age 2[Hub,Product] + Kirana waste age 3[Hub,Product] + Kirana waste age 4[Hub,Product]` | units/Day | soured plus expired |
| `Kirana expired[Hub,Product]` | `Left age 2[Hub,Product] * (1 - Souring share[Hub,Product]) * (1 - Continues past age 2[Product]) / One day + Left age 4[Hub,Product] * (1 - Souring share[Hub,Product]) / One day` | units/Day | expired at close; returned to the brand when the returns policy is on (R9) |
| `Kirana stock at close[Hub,Product]` | `(Left new[Hub,Product] + Left age 1[Hub,Product] + Left age 2[Hub,Product] * Continues past age 2[Product] + Left age 3[Hub,Product]) * (1 - Souring share[Hub,Product])` | units | stock on hand when orders are set (R7); a delivery lands before the next order, so this is the inventory position |
| `Lost weight` | `0.5` | dmnl | [engine] seen = sales + 0.5 x lost |
| `Memory time` | `5` | Day | [engine] memory weight 0.8 a day |
| `Cover days[Product]` | `1, 1.063` | Day | [engine] cover_days; other unit-weighted (1, 1.3, 3) |
| `Buffer sd` | `1` | dmnl | [engine] safety term sqrt(f x cover) per shop |
| `One unit` | `1` | units | makes the square-root buffer dimensionally consistent |
| `Kirana seen demand[Hub,Product]` | `Kirana sales[Hub,Product] + Lost weight * Kirana lost sales[Hub,Product]` | units/Day | R7 |
| `Kirana sales memory[Hub,Product]` | `SMOOTHI(Kirana seen demand[Hub,Product], Memory time, Reference kirana demand[Hub,Product])` | units/Day | R7 |
| `Kirana forecast[Hub,Product]` | `0.5 * Kirana seen demand[Hub,Product] + 0.5 * Kirana sales memory[Hub,Product]` | units/Day | R7: f = 0.5 seen + 0.5 memory |
| `Kirana target stock[Hub,Product]` | `Caution[Hub] * Kirana forecast[Hub,Product] * Cover days[Product] + Buffer sd * SQRT(Kiranas * Hub share[Hub] * Kirana forecast[Hub,Product] * Cover days[Product] * One unit)` | units | R7 summed over the hub's shops |
| `Kirana order wanted[Hub,Product]` | `MAX(0, Kirana target stock[Hub,Product] - Kirana stock at close[Hub,Product]) / One day` | units/Day |  |
| `Free room for orders[Hub]` | `MAX(0, Fridge capacity[Hub] - SUM(Kirana stock at close[Hub,Product!] * Fridge volume per unit[Product!])) + Second drop on[Hub] * SUM(Morning kirana sales[Hub,Product!] * Fridge volume per unit[Product!]) * One day` | pouch | R7: morning sales count as freed space when a second drop is due |
| `Order volume wanted[Hub]` | `SUM(Kirana order wanted[Hub,Product!] * Fridge volume per unit[Product!]) * One day` | pouch |  |
| `Fridge cap sharpness` | `8` | dmnl | [assumed] smooth minimum for the spread of shop fridge sizes (lognormal 0.25) |
| `Fridge order cap[Hub]` | `1 / (1 + (Order volume wanted[Hub] / MAX(1, Free room for orders[Hub])) ^ Fridge cap sharpness) ^ (1 / Fridge cap sharpness)` | dmnl | orders capped by free fridge volume |
| `Kirana orders[Hub,Product]` | `Kirana order wanted[Hub,Product] * Fridge order cap[Hub]` | units/Day | R7 |
| `Hub orders to plant[Hub,Product]` | `Kirana orders[Hub,Product]` | units/Day | U1: the hub sums its shops' orders |
| `Base caution` | `1.2` | dmnl | [plan] c0 = 1.2 (engine 1.05-1.35 per shop) |
| `Returns policy` | `0` | dmnl | WHAT-IF (B5): 1 = brand takes back expired kirana stock |
| `Returns caution bonus` | `0.15` | dmnl | [engine] |
| `Late raise` | `0.09` | dmnl | [engine] R2: +0.15 @0.6 |
| `Rationing raise` | `0.045` | dmnl | [assumed] R11: +0.15 @0.3 |
| `Waste cut` | `0.025` | dmnl | [engine] R6: -0.05 @0.5 |
| `Heavy waste share` | `0.1` | dmnl | [engine] R6 |
| `Caution decay` | `0.1` | 1/Day | [engine] R5: k = base + 0.9 (k - base) |
| `Hub waste share[Hub]` | `SUM(Kirana waste[Hub,Product!]) / MAX(1, SUM(Kirana shelf stock[Hub,Product!] / One day + Kirana deliveries[Hub,Product!]))` | dmnl | waste over units held |
| `Caution raise[Hub]` | `(Late deliveries[Hub] * Late raise + Rationing raise * IF THEN ELSE(Hub fill share[Hub] < 0.999, 1, 0) * (1 - Hub failed[Hub])) / One day` | 1/Day | R2 late vans and R11 padding after rationing (expected values) |
| `Caution cut[Hub]` | `Waste cut * MIN(1, Hub waste share[Hub] / Heavy waste share) / One day` | 1/Day | R6 |
| `Caution drift[Hub]` | `(Caution[Hub] - Base caution - Returns caution bonus * Returns policy) * Caution decay` | 1/Day | R5 |
| `Caution[Hub]` | `INTEG(Caution raise[Hub] - Caution cut[Hub] - Caution drift[Hub], Base caution)` | dmnl | shopkeeper over-order factor k |
| `Hub kirana fill[Hub]` | `SUM(Kirana sales[Hub,Product!]) / MAX(1, SUM(Kirana demand[Hub,Product!]))` | dmnl | H4 |

### Dark stores (Q1-Q5)

| Variable | Equation | Units | Note |
|---|---|---|---|
| `Reference app demand[Hub,Product]` | `Native app households[Hub] * Per household units[Product]` | units/Day |  |
| `Spill share` | `0.3` | dmnl | [plan] R4: a kirana customer who finds nothing tries the app @0.3 |
| `Dark store room` | `0.9` | Day | [engine] store room 0.9 day |
| `Dark store cover` | `1.3` | Day | [engine] Q4 |
| `Dark store smoothing time` | `2` | Day | [engine] weight 0.5 |
| `Heat hours beyond backup` | `1.333` | hour | [derived] mean of max(0, h - 4) for h uniform 2-8 (4 h backup, Q5) |
| `App demand[Hub,Product]` | `App households[Hub] * Per household units[Product] * Demand multiplier[Product]` | units/Day | H0 |
| `Dark store demand[Hub,Product]` | `App demand[Hub,Product] + Spill share * Kirana lost sales[Hub,Product]` | units/Day | Q2: app customers plus kirana spill in the same hub |
| `Dark store drop room[Hub,Product]` | `(MAX(0, Dark store room * Reference app demand[Hub,Product] - Dark store stock[Hub,Product]) + MIN(Dark store room * Reference app demand[Hub,Product], Morning share[Product] * Dark store demand[Hub,Product] * One day)) / One day` | units/Day | P4: dawn and after-cut drops sized to free space |
| `Dark store deliveries[Hub,Product]` | `MIN(Dark store request[Hub,Product] * Dark store fill rate[Product], Dark store drop room[Hub,Product])` | units/Day | Q1: what does not fit never leaves the plant |
| `Dark store sales[Hub,Product]` | `MIN(Dark store demand[Hub,Product], (Dark store stock[Hub,Product] + Dark store deliveries[Hub,Product] * One day) / One day)` | units/Day | Q2 |
| `Dark store lost sales[Hub,Product]` | `Dark store demand[Hub,Product] - Dark store sales[Hub,Product]` | units/Day |  |
| `Dark store left[Hub,Product]` | `Dark store stock[Hub,Product] + (Dark store deliveries[Hub,Product] - Dark store sales[Hub,Product]) * One day` | units |  |
| `Expiry exponent` | `3` | dmnl | [assumed] fitted form of expiry for aggregate stocks without an ageing chain |
| `Dark store waste[Hub,Product]` | `Dark store left[Hub,Product] * MIN(1, Spoil per 4 hours[Product] * Power cut share[Hub] * Heat wave * Heat hours beyond backup / Four hours + MIN(1, (Dark store left[Hub,Product] / (Shelf life[Product] * Reference app demand[Hub,Product] * One day)) ^ Expiry exponent) / Shelf life[Product] * One day) / One day` | units/Day | Q3 expiry plus Q5 cuts beyond the 4 h backup |
| `Dark store stock[Hub,Product]` | `INTEG(Dark store deliveries[Hub,Product] - Dark store sales[Hub,Product] - Dark store waste[Hub,Product], 0.5 * Reference app demand[Hub,Product] * One day)` | units | 6 dark-store actors per hub |
| `Dark store smoothed demand[Hub,Product]` | `SMOOTHI(Dark store demand[Hub,Product], Dark store smoothing time, Reference app demand[Hub,Product])` | units/Day | Q4 sees true demand |
| `Dark store orders[Hub,Product]` | `MAX(0, Dark store cover * Dark store smoothed demand[Hub,Product] - (Dark store left[Hub,Product] - Dark store waste[Hub,Product] * One day)) / One day` | units/Day | Q4 |

### Warehouse and supermarkets (M1-M5)

| Variable | Equation | Units | Note |
|---|---|---|---|
| `Reference modern trade demand[Product]` | `Supermarket households * Per household units[Product]` | units/Day |  |
| `Modern trade demand[Product]` | `Reference modern trade demand[Product] * Demand multiplier[Product]` | units/Day | H0 |
| `Modern trade deliveries[Product]` | `Modern trade request[Product] * Modern trade fill rate[Product]` | units/Day | M1 |
| `Shelf release` | `0.85` | dmnl | [engine] M2: share of warehouse stock moved to shelves each day |
| `Modern trade sales[Product]` | `MIN(Modern trade demand[Product], (Modern trade stock[Product] + Modern trade deliveries[Product] * One day) * Shelf release / One day)` | units/Day | M3 |
| `Modern trade lost sales[Product]` | `Modern trade demand[Product] - Modern trade sales[Product]` | units/Day |  |
| `Modern trade left[Product]` | `Modern trade stock[Product] + (Modern trade deliveries[Product] - Modern trade sales[Product]) * One day` | units |  |
| `Modern trade waste[Product]` | `Modern trade left[Product] * MIN(1, (Modern trade left[Product] / (Shelf life[Product] * Reference modern trade demand[Product] * One day)) ^ Expiry exponent) / Shelf life[Product]` | units/Day | M4: returned to the brand and credited |
| `Modern trade stock[Product]` | `INTEG(Modern trade deliveries[Product] - Modern trade sales[Product] - Modern trade waste[Product], Reference modern trade demand[Product] * One day)` | units | warehouse plus 4 supermarket actors |
| `Modern trade smoothing time` | `3.33` | Day | [engine] weight 0.3 |
| `Modern trade cover` | `1.3` | Day | [engine] M5 |
| `Modern trade smoothed sales[Product]` | `SMOOTHI(Modern trade sales[Product] + 0.8 * Modern trade lost sales[Product], Modern trade smoothing time, Reference modern trade demand[Product])` | units/Day | M5 sees sales and 80% of lost |
| `Modern trade orders[Product]` | `MAX(0, Modern trade cover * Modern trade smoothed sales[Product] - (Modern trade left[Product] - Modern trade waste[Product] * One day)) / One day` | units/Day | M5 |

### Households (H1-H5)

| Variable | Equation | Units | Note |
|---|---|---|---|
| `Units per visit` | `1.1` | units/household | [plan] H1: a disappointed visit is 1.1 units |
| `To app chance` | `0.004` | dmnl | [engine] H2 |
| `To rival chance` | `0.003` | dmnl | [plan] H2 |
| `App return chance` | `0.002` | dmnl | [assumed] H3: leaving is faster than coming back |
| `Winback rate` | `0.004` | 1/Day | [engine] H4 |
| `Winback fill` | `0.97` | dmnl | [engine] H4 midpoint |
| `Winback width` | `0.01` | dmnl | [assumed] H4 smooth step |
| `Rival return rate` | `0.001` | 1/Day | [assumed] H5 |
| `Kirana disappointed visits[Hub]` | `SUM(Kirana lost sales[Hub,Product!]) / Units per visit` | household/Day | H1 |
| `App disappointed visits[Hub]` | `SUM(Dark store lost sales[Hub,Product!] * App demand[Hub,Product!] / MAX(1, Dark store demand[Hub,Product!])) / Units per visit` | household/Day | H1: only app households' own lost visits (spill is already lost at the kirana) |
| `Shift to apps[Hub]` | `Kirana disappointed visits[Hub] * To app chance` | household/Day | H2 |
| `Switching to rival[Hub]` | `Kirana disappointed visits[Hub] * To rival chance * (1 + Rival promotion)` | household/Day | H2 |
| `Winback strength[Hub]` | `1 / (1 + EXP(-(Hub kirana fill[Hub] - Winback fill) / Winback width))` | dmnl | H4: half-strength at 97% fill |
| `Drift back to kiranas[Hub]` | `App disappointed visits[Hub] * App return chance + MAX(0, App households[Hub] - Native app households[Hub]) * Winback rate * Winback strength[Hub]` | household/Day | H3 and H4 |
| `Rival return[Hub]` | `Rival households[Hub] * Rival return rate` | household/Day | H5 |
| `Loyal households[Hub]` | `INTEG(Drift back to kiranas[Hub] + Rival return[Hub] - Shift to apps[Hub] - Switching to rival[Hub], Initial kirana households * Hub share[Hub])` | household | kirana households by hub |
| `App households[Hub]` | `INTEG(Shift to apps[Hub] - Drift back to kiranas[Hub], Native app households[Hub])` | household | app households by hub |
| `Rival households[Hub]` | `INTEG(Switching to rival[Hub] - Rival return[Hub], 0)` | household | households lost to the rival by hub |

### Reefers, highway and Mumbai (T, W, X)

| Variable | Equation | Units | Note |
|---|---|---|---|
| `Reefer fleet` | `28` | truck | [team figure] T1 |
| `Reefer load` | `2500` | units/truck/Day | [plan] one trip a day, 2,500 model units a load |
| `Ordinary truck capacity` | `8000` | units/Day | [assumed] T4 |
| `Repair time` | `5` | Day | [assumed] T3 |
| `Reefer failures` | `Working reefers * Reefer failure rate` | truck/Day | T2 |
| `Reefer repairs` | `Broken reefers / Repair time` | truck/Day | T3 |
| `Working reefers` | `INTEG(Reefer repairs - Reefer failures, Reefer fleet)` | truck |  |
| `Broken reefers` | `INTEG(Reefer failures - Reefer repairs, 0)` | truck |  |
| `Mumbai allocated[Product]` | `Mumbai request[Product] * Mumbai fill rate[Product]` | units/Day | P3 |
| `Truck capacity` | `Working reefers * Reefer load + Ordinary truck capacity` | units/Day | T1, T4: beyond this, loads wait at the plant |
| `Truck share` | `MIN(1, Truck capacity / MAX(1, SUM(Mumbai allocated[Product!])))` | dmnl |  |
| `Mumbai dispatch[Product]` | `Mumbai allocated[Product] * Truck share` | units/Day | <Mumbai load> leaving the plant |
| `Refrigerated share` | `MIN(1, Working reefers * Reefer load / MAX(1, SUM(Mumbai dispatch[Product!])))` | dmnl | T4: the rest rides in ordinary trucks |
| `Old highway cut days` | `2` | Day | [assumed] W3 |
| `Old highway share` | `0.6` | dmnl | [assumed] W1: share of loads the old highway can take |
| `Route capacity share` | `IF THEN ELSE(Flood = 0, 1, IF THEN ELSE(Time < Flood start + Old highway cut days, 0, Old highway share))` | dmnl | W1, W3: expressway, else old highway at 60%, else nothing moves |
| `Held load spoilage rate` | `0.08` | 1/Day | [assumed] W1 |
| `Mumbai arrivals[Product]` | `In transit to Mumbai[Product] * Route capacity share / One day` | units/Day | W2: shelved the next morning |
| `Held load spoilage[Product]` | `In transit to Mumbai[Product] * (1 - Route capacity share) * Held load spoilage rate` | units/Day | W1: loads waiting for the road |
| `Reference Mumbai demand[Product]` | `Initial Mumbai households * Per household units[Product]` | units/Day |  |
| `In transit to Mumbai[Product]` | `INTEG(Mumbai dispatch[Product] - Mumbai arrivals[Product] - Held load spoilage[Product], Reference Mumbai demand[Product] * One day)` | units | loaded trucks on the road or held at the plant |
| `Drive time` | `IF THEN ELSE(Flood = 0, 0.15, 0.25)` | Day | [plan] expressway 3-4 h, old highway 5-6 h |
| `Days held[Product]` | `MIN(7, MAX(0, In transit to Mumbai[Product] / MAX(1, Mumbai arrivals[Product] * One day) - 1)) * One day` | Day | average wait of a load held by a flood |
| `Age at dispatch` | `1` | Day | [plan] W2: made the day before |
| `Unrefrigerated life loss` | `1` | Day | [assumed] T4 |
| `Age on arrival[Product]` | `Age at dispatch + Drive time + Days held[Product] + Unrefrigerated life loss * (1 - Refrigerated share)` | Day | W2 |
| `Mumbai shelf life left[Product]` | `MAX(0.5, Shelf life[Product] - Age on arrival[Product])` | Day |  |
| `Initial Mumbai households` | `76100` | household | [team figure] 761,000 real from 3.5 lakh L a day |
| `Mumbai heat damping` | `0.5` | dmnl | [assumed] X2: half of Pune's heat and festival swing |
| `Mumbai demand[Product]` | `Mumbai loyal households * Per household units[Product] * (1 + Mumbai heat damping * (Demand multiplier[Product] - 1))` | units/Day | X2 |
| `Mumbai sales[Product]` | `MIN(Mumbai demand[Product], (Mumbai shelf[Product] + Mumbai arrivals[Product] * One day) / One day)` | units/Day | X2 |
| `Mumbai lost sales[Product]` | `Mumbai demand[Product] - Mumbai sales[Product]` | units/Day | X2 |
| `Mumbai left[Product]` | `Mumbai shelf[Product] + (Mumbai arrivals[Product] - Mumbai sales[Product]) * One day` | units |  |
| `Mumbai waste[Product]` | `Mumbai left[Product] * MIN(1, (Mumbai left[Product] / (Mumbai shelf life left[Product] * Reference Mumbai demand[Product] * One day)) ^ Expiry exponent) / Mumbai shelf life left[Product]` | units/Day | X3: older arrivals expire sooner |
| `Mumbai shelf[Product]` | `INTEG(Mumbai arrivals[Product] - Mumbai sales[Product] - Mumbai waste[Product], 0.3 * Reference Mumbai demand[Product] * One day)` | units | Mumbai retail stock, one aggregate |
| `Mumbai cover` | `1.3` | Day | [plan] X4 |
| `Mumbai road days` | `1` | Day | a load ordered tonight is on the road a day before it is shelved |
| `Mumbai counts road stock` | `1` | dmnl | 1 = Mumbai's order counts loads already on the road (final rule); 0 = the shelf-only rule, kept to show its oscillation |
| `Mumbai smoothed demand[Product]` | `SMOOTHI(Mumbai demand[Product], 2, Reference Mumbai demand[Product])` | units/Day | X4 |
| `Mumbai orders[Product]` | `MAX(0, (Mumbai cover + Mumbai road days * Mumbai counts road stock) * Mumbai smoothed demand[Product] - (Mumbai left[Product] - Mumbai waste[Product] * One day) - Mumbai counts road stock * (In transit to Mumbai[Product] + (Mumbai dispatch[Product] - Mumbai arrivals[Product] - Held load spoilage[Product]) * One day)) / One day` | units/Day | X4: cover 1.3 days on the shelf plus the day on the road, net of shelf and road stock |
| `To rival chance Mumbai` | `0.0045` | dmnl | [assumed] X3, faster than Pune |
| `To loose milk chance` | `0.001` | dmnl | [assumed] X3 |
| `Loose milk return rate` | `0.001` | 1/Day | [assumed] X3 |
| `Mumbai disappointed visits` | `SUM(Mumbai lost sales[Product!]) / Units per visit` | household/Day | X3 |
| `Mumbai switching to rival` | `Mumbai disappointed visits * To rival chance Mumbai * (1 + Rival promotion)` | household/Day | X3 |
| `Mumbai switching to loose milk` | `Mumbai disappointed visits * To loose milk chance` | household/Day | X3 |
| `Mumbai rival return` | `Mumbai rival households * Rival return rate` | household/Day | X3 |
| `Loose milk return` | `Mumbai loose milk households * Loose milk return rate` | household/Day | X3 |
| `Mumbai loyal households` | `INTEG(Mumbai rival return + Loose milk return - Mumbai switching to rival - Mumbai switching to loose milk, Initial Mumbai households)` | household |  |
| `Mumbai rival households` | `INTEG(Mumbai switching to rival - Mumbai rival return, 0)` | household |  |
| `Mumbai loose milk households` | `INTEG(Mumbai switching to loose milk - Loose milk return, 0)` | household | our households lost to loose milk |

### Money and reward (P6, P7)

| Variable | Equation | Units | Note |
|---|---|---|---|
| `Wholesale price[Product]` | `297.5, 283.1` | rupees/units | [engine] 85% of MRP x 10 packs (curd 35; other unit-weighted 30, 90, 58) |
| `Processing cost[Product]` | `50, 34.66` | rupees/units | [engine] x 10 packs |
| `Milk cost` | `400` | rupees/litre | [engine] 40 a real litre; one model litre is 10 real litres |
| `Kirana routes per hub` | `22` | dmnl | [assumed] 110 routes, 5,000 packs a van |
| `Route trip cost` | `1800` | rupees/Day | [engine] a route a drop |
| `Dark store trip cost` | `72000` | rupees/Day | [engine] 30 van runs x 2 drops x 1,200 |
| `Modern trade trip cost` | `3000` | rupees/Day | [engine] |
| `Reefer trip cost` | `15000` | rupees/truck | [assumed] a trip |
| `Ordinary trip cost` | `10000` | rupees/truck | [assumed] a trip |
| `Battery fridge cost` | `23` | rupees/Day | [engine] a shop a day |
| `Real shops` | `4800` | dmnl |  |
| `Holding cost` | `0.5` | rupees/units/Day | [engine] 0.05 a pack x 10 |
| `Opening cash` | `50000000` | rupees | [assumed] |
| `Kirana expired total[Product]` | `SUM(Kirana expired[Hub!,Product])` | units/Day |  |
| `Pune deliveries total[Product]` | `SUM(Kirana deliveries[Hub!,Product]) + SUM(Dark store deliveries[Hub!,Product]) + Modern trade deliveries[Product]` | units/Day |  |
| `Returns credit` | `SUM(Wholesale price[Product!] * (Returns policy * Kirana expired total[Product!] + Modern trade waste[Product!]))` | rupees/Day | P6 |
| `Revenue` | `SUM(Wholesale price[Product!] * (Pune deliveries total[Product!] + Mumbai arrivals[Product!])) - Returns credit` | rupees/Day | P7: wholesale sales booked on delivery |
| `Reefer trips` | `MIN(SUM(Mumbai dispatch[Product!]), Working reefers * Reefer load) / Reefer load` | truck/Day |  |
| `Ordinary trips` | `MAX(0, SUM(Mumbai dispatch[Product!]) - Working reefers * Reefer load) / Reefer load` | truck/Day |  |
| `Operating cost` | `SUM(Production[Product!] * (Milk per unit[Product!] * Milk cost + Processing cost[Product!])) + Kirana routes per hub * Route trip cost * SUM((1 + Second drop on[Hub!]) * (1 - Hub failed[Hub!])) + Dark store trip cost + Modern trade trip cost + Reefer trips * Reefer trip cost + Ordinary trips * Ordinary trip cost + Battery fridge share * Real shops * Battery fridge cost + Holding cost * SUM(Plant stock[Product!])` | rupees/Day | P7 |
| `Cash` | `INTEG(Revenue - Operating cost, Opening cash)` | rupees | money on hand (real rupees) |
| `Gross margin[Product]` | `Wholesale price[Product] - Milk per unit[Product] * Milk cost - Processing cost[Product]` | rupees/units | lambda_p in the reward |
| `All lost sales[Product]` | `(1 - Spill share) * SUM(Kirana lost sales[Hub!,Product]) + SUM(Dark store lost sales[Hub!,Product]) + Modern trade lost sales[Product] + Mumbai lost sales[Product]` | units/Day |  |
| `Reward rate` | `Revenue - Operating cost - SUM(Gross margin[Product!] * All lost sales[Product!])` | rupees/Day | the learner's reward per day: profit minus lambda_p x lost units |

## Part 2 - Actor rules (final actor model PDF) as implemented

Notation: shop *i*, product *p* (milk, curd, paneer, butter), age *a* (days since production),
hub *h*, ward *w*. Stocks are arrays `S[i,p,a]`; "oldest first" = `take_oldest()`.
All counted quantities are 1:10 model units (a representative stochastic network: one model shop stands for
10 real shops with shared fridge and caution behaviour, and demand is Poisson in model units, so real-equivalent
variance is 10x that of independent visits). Powder is in model kg (model litres ÷ 10 L/kg).
Code: `dtwin/engine.py`, method `Engine.day()`, tick numbers below.
Random numbers: one generator per process per day, seeded from (seed, process, day).

### Regimes and exogenous processes
| Rule | Equation / behaviour | Tick |
|---|---|---|
| C1 heat | weekly Markov: P(onset)=0.28 in weeks 13-25 else 0.015; P(stay)=0.70 in summer else 0.25 | 0 |
| C2 stress | P(onset)=0.04, P(stay)=0.70 | 0 |
| C3 festival | only weeks 42-44, 47-49, 2-3; onset 0.55, stay 0.65 | 0 |
| C5 flood | shortfall s: s += flood·max(0, 1 − 0.19 − s) − (1 − flood)·s/7; milk × (1 − s) | 2 |
| V2 rival | each Monday a 2-week promotion starts with p = 0.05 | 0 |
| G1 grid | ward cut with P = 1 − (1 − p)^w, p = 0.04 (0.35 heat), w ~ LogNormal(−σ²/2, σ=0.35), mean 1 | 8 |
| G2 grid | hours ~ U(1,3), U(2,8) in heat, sent to every kirana and dark store in the ward | 8 |
| T1-T3 reefers | capacity = working × 2,500; each working truck fails w.p. 0.01/day (0.10 in S3); broken returns w.p. 1/5 a day | 3 |
| T4 ordinary trucks | excess ≤ 8,000 units/day, ages +1 day (`ordinary_life_loss_days`); beyond that the load waits at the plant | 3 |
| W1/W3 highway | expressway open → all loads go; flood: old highway cut first 2 days, then ≤ 60 % of loads; held loads spoil 8 %/day | 3 |
| W2 | arrivals reach Mumbai at tick 13; next morning (tick 2) units with age ≥ shelf life are discarded as transit waste, the rest are shelved at their age | 13, 2 |

### Brand manager
| Rule | Equation | Tick |
|---|---|---|
| B1 | observe regimes, season, 7-day orders, plant stock, households, cash, 7-day kirana fill, highway | 1 (Mon) |
| B2 | plan_p = orders7_p × (m_p(now)/m_p(last week) if weather-adjusted) × (1 + margin) | 1 (Mon) |
| B3 | Thursday (from week 1): if mean fill(last 3 days) < 0.92 or heat started this week → all hubs second drop + kiranas first until Monday | 1 (Thu) |
| B4 | Q(s,a) ← Q + α[r + γ max Q(s′,·) − Q], α = max(1/N, 0.02), γ = 0.99, optimistic Q₀ + count bonus; the update waits for next Monday so s′ is the state after that Monday's regime draw | next Mon |
| reward | r = profit_week − Σ_p λ_p · lost_p, λ_p = gross margin per model unit; lost = kirana lost − spilled + dark-store lost + supermarket lost + Mumbai lost (each customer counted once) | week end |
| state | heat × festival × stress × season(3) × fill band(<92, 92-97, ≥97) × highway = 144 | 1 |
| actions | forecast(2) × margin(0, 5, 8, 16 %) × short rule(2) × second-drop hubs(0, 2, 5) × Mumbai(2) = 96 | 1 |

### Plant (P1-P8)
| Rule | Equation | Tick |
|---|---|---|
| P1 | milk = 82,400 × season(1.15 flush / 0.86 lean) × 0.88^heat × 0.90^stress × LogNormal(σ 0.05) × (1 − s) | 2 |
| P2 | want_p = max(0, min(plan_p − stock_p, 2 × mean demand_p)); staples first (milk → curd → paneer → butter) or scale by milk ÷ need | 3 |
| P8 | dried = min(5,000, max(0, milk − need)/10) kg; used = min(5,000, powder, max(0, need − milk)/10); powder batches expire after 364 days | 3 |
| P3 | requests: Σ shop orders (0 for a failed hub), dark stores, supermarket order, Mumbai order × (0.9 if divert); short → pro rata or kiranas → dark stores → supermarkets → Mumbai | 3 |
| P4 | Mumbai youngest first; dark stores only ages ≤ 0.7·SL_p; kiranas and supermarkets oldest first | 3 |
| P5 | refused and unsent units return to plant stock with their ages, same day | 5-12 |
| P6/P7 | expire at close (age ≥ SL − 1); cash += revenue − milk − processing − trips − fridges − holding; Pune revenue on delivery, Mumbai revenue on arrival | 14, 18 |

### Hubs (U1-U9)
| Rule | Equation | Tick |
|---|---|---|
| U1 | hub order = Σ_i order_i | 16 |
| U2 | short: q_i = ⌊order_i × fill_p⌋, fill_p = shipped_p ÷ requested_p; leftover units back to the plant | 4 |
| U4 | route late w.p. 0.06 × multiplier (0.10 in heat); 22 routes a hub | 4 |
| U5 | second drop: 55 % at dawn, 45 % after the cut | 4, 9 |
| U7/R12 | shop stock reports (stock, sales, lost, waste) → hub report → brand | 14 |
| U8 | hub notice: fill share = shipped ÷ ordered (units a full fridge refused are not rationing); tomorrow's drops | 15 |
| U9 | failed hub (S5): no vans leave; nothing delivered; no rationing notice | 3-4, 15 |

### Kirana owner ×480 (R1-R12)
| Rule | Equation | Tick |
|---|---|---|
| state | demand share ~ LogNormal(0, 0.40) normalised in hub; fridge = 1.3 × expected volume × LogNormal(0, 0.25) × 1.25^battery; k_base ~ U(1.05, 1.35) (+0.15 returns) | build |
| H0 demand | customers ~ Poisson(loyal_h × share_i × percap_p × m_p × morning share) then afternoon | 6, 10 |
| R1 | accepted = load × min(1, free volume ÷ load volume); rest refused | 5, 7, 9 |
| R2 | late van → k += 0.15 w.p. 0.6 | 7 |
| R3/R4 | sold = min(demand, stock) oldest first; lost = demand − sold; spill ~ Binomial(lost, 0.3) to the hub's dark stores | 6, 10 |
| R10 | dead hours = cut hours (beyond 6 h if battery); ages += Bernoulli-rounded 2, 1.5, 1.2, 0.1 days per 4 h; age ≥ SL → soured waste; butter's 15+ tail stays in its bin | 8 |
| R5 | expire age ≥ SL − 1; k ← base + 0.9 (k − base); clip [0.9, 2.2] | 14 |
| R6 | waste ÷ units on hand > 10 % → k −= 0.05 w.p. 0.5 | 14 |
| R11 | hub fill share < 1 (and hub not failed) → k += 0.15 w.p. 0.3 | 15 |
| R7 | memory ← 0.8 memory + 0.2 seen, seen = sales + 0.5 lost; f = 0.5 seen + 0.5 memory; order = max(0, ⌈k f c + √(f c)⌉ − stock), c = 1, 1, 1.3, 3; volume ≤ free fridge (+ morning sales if a second drop is due tomorrow; on Wednesday the Thursday check is anticipated from the 3-day fill incl. today) | 16 |
| R9 | returns on → expired units credited at wholesale price | 18 |

### Dark stores ×30, warehouse + supermarkets, Mumbai
| Rule | Equation | Tick |
|---|---|---|
| Q1 | dawn drop ≤ room − stock (before the outage); after-cut drop ≤ room freed by morning sales (after it); room = 0.9 day | 7b, 12 |
| Q2 | serve app customers (Poisson) + kirana spill, oldest first: morning before the outage, afternoon after | 7b, 12 |
| Q4 | smoothed ← 0.5 demand + 0.5 smoothed; order = max(0, ⌈1.3 smoothed − stock⌉) | 16 |
| Q5 | cut hours beyond 4 h backup age stock as R10 | 8 |
| M1-M3 | warehouse → shelf 0.85 a day within 1.8 days of shelf room; sell oldest first | 11 |
| M5 | seen = sales + 0.8 lost; smoothed ← 0.3 seen + 0.7 smoothed; order = max(0, ⌈1.3 smoothed − (warehouse + shelf)⌉) | 16 |
| X2 | Mumbai demand ~ Poisson(loyal × percap × (1 + 0.5 (m_p − 1))), oldest first | 11 |
| X3 | each disappointed visit → rival w.p. 0.0045 (1 + promo), → loose milk 0.001; both return 0.001 a day | 14 |
| X4 | order = max(0, (1.3 + 1) smoothed − shelf − road stock) (final SFD rule; counts loads on the road). Erratum: the actor-model PDF still shows the shelf-only rule | 16 |

### Households (H1-H5)
| Rule | Equation | Tick |
|---|---|---|
| H1 | disappointed visits = lost ÷ 1.1 (kirana per hub; app households' own lost at dark stores) | 17 |
| H2 | kirana visit → app w.p. 0.004; → rival w.p. 0.003 (1 + promo) | 17 |
| H3 | app visit → kirana w.p. 0.002 | 17 |
| H4 | migrants return w.p. 0.004 · s, s = 1 / (1 + e^{−(fill − 0.97)/0.01}) | 17 |
| H5 | rival households return 0.001 a day | 17 |

### Digital twin (dtwin/twin.py)
| Step | Equation |
|---|---|
| observe | `observe_reports()`: measured (plant, powder, cash, reefers, road loads, orders, own plan, events) exact; reported (kirana stock by age per hub, sales per hub, partner stocks) × LogNormal(σ 0.02) |
| propagate | the twin's own SFD is stepped day by day with the observed drivers and the action actually applied |
| sync | every Monday, measured + reported stocks overwrite the twin's; households, caution, memory, partners' smoothing, 3-day fill and shortfall stay the twin's own estimates |
| calibrate | ratio = Σ reported kirana sales (7 d) ÷ Σ the twin's predicted sales over the same days; scale ← scale × (1 + 0.3 (ratio − 1)) |
| predict | copy the twin, hold regimes at the Monday value, run 7 days; fidelity = MAPE vs reality on matched trajectories |
| oracle | the earlier full-state copy (reads caution, memory, household pools); a labelled benchmark only |
| decide (Twin-MPC) | coordinate search over the 5 knobs from the Heat-aware action; score = Σ₁₄ days SFD reward; keep Heat-aware unless gain > 0.3 % |
| SFD ↔ engine | SFD Demand spread fitted so the SFD kirana fill equals the engine mean on the calendar run (calibrate.py) |

### Goals
G1 every product in every channel: rolling 4-week demand-weighted fill (Σ sales ÷ Σ demand) ≥ 92 % kirana,
95 % supermarket, 92 % app · G2 waste ≤ 6, 8, 10, 3 % · G3 cash > 0 · G4 fill ≥ 95 % within 2 weeks after a heat
wave · G5 no channel < 85 % for > 2 weeks · G6 no ward > 20 % of kirana waste · G7 Mumbai ≥ 90 % in stress weeks
(heat, flood, reefer crunch, hub failure: the same weeks for every policy) · G8 rival gain 1 Mar → 30 Jun ≤ 5 % of
loyal, every evaluation year · Bullwhip = Var(plant orders) ÷ Var(external demand), spilled customers counted once.
