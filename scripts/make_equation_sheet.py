"""Write docs/EQUATIONS.md: the stock-and-flow equations straight from the .mdl (so the sheet can
never drift from the file) followed by the actor rules as implemented in dtwin/engine.py."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MDL = ROOT / "models" / "dairy_sfd_final.mdl"
OUT = ROOT / "docs" / "EQUATIONS.md"

SECTORS = {
    "Hub": "Subscripts and calendar", "Heat wave start": "Regimes and scenario windows",
    "Per household units": "Demand", "Heat aware rule": "Brand manager: Monday levers and Thursday check (B1-B3)",
    "Base milk collection": "Milk shed, powder and production (P1, P2, P8, C5)",
    "Total orders to plant": "Plan, requests and allocation (P3)",
    "Reference kirana demand": "Kiranas by hub: deliveries, power cuts, sales, FIFO ageing, orders, caution (U, R, G)",
    "Reference app demand": "Dark stores (Q1-Q5)", "Reference modern trade demand": "Warehouse and supermarkets (M1-M5)",
    "Units per visit": "Households (H1-H5)", "Reefer fleet": "Reefers, highway and Mumbai (T, W, X)",
    "Wholesale price": "Money and reward (P6, P7)",
}

ACTOR_RULES = r"""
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
"""


def parse_mdl(text: str):
    body = text.split("\\\\\\---///")[0]
    body = re.split(r"\*{20,}\r?\n\t\.Control", body)[0]
    blocks = body.split("|")
    out = []
    for b in blocks:
        b = b.strip().removeprefix("{UTF-8}").strip()
        if not b or "~" not in b:
            continue
        parts = b.split("~")
        eq = " ".join(parts[0].split())
        units = " ".join(parts[1].split()) if len(parts) > 1 else ""
        note = " ".join(parts[2].split()) if len(parts) > 2 else ""
        if "=" in eq:
            name, rhs = eq.split("=", 1)
        elif ":" in eq:
            name, rhs = eq.split(":", 1)
            rhs = "subscript range: " + rhs
        else:
            continue
        out.append((name.strip(), rhs.strip(), units, note))
    return out


def esc(s):
    return s.replace("|", "\\|")


def main():
    rows = parse_mdl(MDL.read_text(encoding="utf-8"))
    lines = ["# Equation sheet - Dairy Retail Digital Twin", "",
             "Part 1 is generated from `models/dairy_sfd_final.mdl` by `scripts/make_equation_sheet.py`; it is the "
             "exact Vensim text, and `dtwin/sfd.py` implements it line by line (verified equal to PySD to 1e-12).",
             "Built-ins: `INTEG(f, x0)` stock, Euler dt = 1 day; `SMOOTHI(x, T, x0)` first-order smooth; "
             "`DELAY FIXED(x, 7, x0)` pipeline; `SAMPLE IF TRUE(c, x, x0)` hold.", "",
             f"## Part 1 - Stock-and-flow file ({len(rows)} equations)", ""]
    stocks = [r for r in rows if r[1].startswith("INTEG")]
    lines += [f"Stocks ({len(stocks)}): " + ", ".join(f"`{s[0]}`" for s in stocks), ""]
    open_table = False
    for name, rhs, units, note in rows:
        base = name.split("[")[0].strip()
        if base in SECTORS:
            lines += ["", f"### {SECTORS[base]}", "", "| Variable | Equation | Units | Note |", "|---|---|---|---|"]
            open_table = True
        if not open_table:
            lines += ["| Variable | Equation | Units | Note |", "|---|---|---|---|"]
            open_table = True
        lines.append(f"| `{esc(name)}` | `{esc(rhs)}` | {esc(units)} | {esc(note)} |")
    lines.append(ACTOR_RULES)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT} ({len(rows)} SFD equations)")


if __name__ == "__main__":
    main()
