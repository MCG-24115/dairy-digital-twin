# Option B, distilled

Agent `run0`. The PPO agent's weekly strategy on 4 seeds (208 Mondays, hidden-truth reality, real weather), approximated by depth-3 decision trees (state -> option index). Fidelity = share of the agent's choices the tree reproduces.

## appetite

Options: 0 = -0.01 (87% of weeks), 1 = 0.0 (7% of weeks), 2 = 0.02 (6% of weeks)

Tree fidelity: 98%

```
|--- gap G7 <= 0.17
|   |--- season sin <= 0.36
|   |   |--- gap G1-ds-paneer <= -0.17
|   |   |   |--- class: 2
|   |   |--- gap G1-ds-paneer >  -0.17
|   |   |   |--- class: 0
|   |--- season sin >  0.36
|   |   |--- class: 1
|--- gap G7 >  0.17
|   |--- season sin <= 0.93
|   |   |--- gap G1-ds-milk <= 0.58
|   |   |   |--- class: 0
|   |   |--- gap G1-ds-milk >  0.58
|   |   |   |--- class: 0
|   |--- season sin >  0.93
|   |   |--- gap G1-mt-paneer <= -0.73
|   |   |   |--- class: 1
|   |   |--- gap G1-mt-paneer >  -0.73
|   |   |   |--- class: 0
```

## weight_scale

Options: 0 = 0.4 (49% of weeks), 1 = 1.0 (51% of weeks), 2 = 3.0 (0% of weeks)

Tree fidelity: 94%

```
|--- season sin <= 0.41
|   |--- gap G1-mt-butter <= -0.29
|   |   |--- gap G1-ds-curd <= 0.16
|   |   |   |--- class: 1
|   |   |--- gap G1-ds-curd >  0.16
|   |   |   |--- class: 0
|   |--- gap G1-mt-butter >  -0.29
|   |   |--- gap G7 <= -0.11
|   |   |   |--- class: 0
|   |   |--- gap G7 >  -0.11
|   |   |   |--- class: 0
|--- season sin >  0.41
|   |--- gap G1-mt-curd <= 0.00
|   |   |--- gap G6 <= 0.62
|   |   |   |--- class: 1
|   |   |--- gap G6 >  0.62
|   |   |   |--- class: 1
|   |--- gap G1-mt-curd >  0.00
|   |   |--- gap G1-mt-paneer <= -0.34
|   |   |   |--- class: 1
|   |   |--- gap G1-mt-paneer >  -0.34
|   |   |   |--- class: 0
```

## supply_bias

Options: 0 = 0.95 (57% of weeks), 1 = 1.0 (10% of weeks), 2 = 1.08 (33% of weeks)

Tree fidelity: 89%

```
|--- gap G1-mt-butter <= -0.28
|   |--- season cos <= 0.82
|   |   |--- gap G1-mt-curd <= -0.31
|   |   |   |--- class: 0
|   |   |--- gap G1-mt-curd >  -0.31
|   |   |   |--- class: 2
|   |--- season cos >  0.82
|   |   |--- gap G8 <= 0.16
|   |   |   |--- class: 1
|   |   |--- gap G8 >  0.16
|   |   |   |--- class: 1
|--- gap G1-mt-butter >  -0.28
|   |--- plant/plan paneer <= 0.12
|   |   |--- gap G1-ds-curd <= 0.12
|   |   |   |--- class: 0
|   |   |--- gap G1-ds-curd >  0.12
|   |   |   |--- class: 0
|   |--- plant/plan paneer >  0.12
|   |   |--- season sin <= -0.41
|   |   |   |--- class: 2
|   |   |--- season sin >  -0.41
|   |   |   |--- class: 0
```

## allow_room_topup

Options: 0 = 0 (89% of weeks), 1 = 1 (11% of weeks)

Tree fidelity: 100%

```
|--- gap G7 <= 0.17
|   |--- gap G1-mt-butter <= -0.23
|   |   |--- class: 1
|   |--- gap G1-mt-butter >  -0.23
|   |   |--- class: 0
|--- gap G7 >  0.17
|   |--- festival now <= 0.50
|   |   |--- class: 0
|   |--- festival now >  0.50
|   |   |--- gap G1-mt-curd <= -0.11
|   |   |   |--- class: 1
|   |   |--- gap G1-mt-curd >  -0.11
|   |   |   |--- class: 0
```

## second_drop_mode

Options: 0 = value rule (17% of weeks), 1 = none (19% of weeks), 2 = riskiest 2 (0% of weeks), 3 = all 5 (63% of weeks)

Tree fidelity: 88%

```
|--- plant/plan paneer <= 0.15
|   |--- gap G1-kir-milk <= 0.35
|   |   |--- season cos <= 0.46
|   |   |   |--- class: 3
|   |   |--- season cos >  0.46
|   |   |   |--- class: 0
|   |--- gap G1-kir-milk >  0.35
|   |   |--- season sin <= 0.97
|   |   |   |--- class: 3
|   |   |--- season sin >  0.97
|   |   |   |--- class: 1
|--- plant/plan paneer >  0.15
|   |--- gap G1-kir-curd <= 0.34
|   |   |--- gap G1-kir-paneer <= 0.61
|   |   |   |--- class: 0
|   |   |--- gap G1-kir-paneer >  0.61
|   |   |   |--- class: 1
|   |--- gap G1-kir-curd >  0.34
|   |   |--- class: 1
```

## thursday_rule

Options: 0 = 0 (100% of weeks), 1 = 1 (0% of weeks)

Tree fidelity: 100%

```
always option 0
```
