"""M5 Allocator: the redistribution plan as a small stochastic linear programme (HiGHS, milliseconds).

Decision per day of the coming week, for 48 cells (5 hubs x kirana, 5 hubs x dark store, modern trade,
Mumbai; x 4 products):
    x  units supplied to the cell             y  production per product
    s  expected units sold = E[min(x, D)]      e  extra dark-store cold room (rented from the app partner)
with D ~ Normal(mu, sd) from the demand sensor. E[min(x, D)] is concave, so it is bounded by its
tangents (a piecewise-linear newsvendor). Goals enter as soft constraints whose slack costs lambda_g:

    G1  sum_h s[c,h,p] >= (target + appetite) * sum_h mu[c,h,p]    per channel x product
        s[c,h,p]      >= (target - 0.03)     * mu[c,h,p]           per hub (no hub is starved)
    G7  sum_p s[mum,p] >= 0.90 * sum_p mu[mum,p]
    G2  theta_p * sum_c (x - s) <= cap_p * y_p                       (leftover that expires)

Hard limits: milk (intake + powder) for production, plant stock, kirana orders (+ van top-up), dark-store
orders and cold room, modern-trade and Mumbai orders. The duals say WHICH limit blocks a goal, which is
how the twin answers "is a better state possible?" and proposes a downgrade when it is not.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.special import ndtr

from ..config import HUBS, NHUB, NPROD, PRODUCTS, Params

ZK = np.array([-3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0])
THETA = None


def _cells():
    out = []
    for c in ("kir", "ds"):
        for h in range(NHUB):
            for p in range(NPROD):
                out.append((c, h, p))
    for c in ("mt", "mum"):
        for p in range(NPROD):
            out.append((c, -1, p))
    return out


CELLS = _cells()
K = len(CELLS)


def _get(d, c, h, p):
    v = d[c]
    return float(v[h, p]) if h >= 0 else float(v[p])


def solve(inp: dict, goals, q: Params, appetite: float = 0.0, weight_scale: float = 1.0,
          push_max: float = 0.15, room_max: float = 1.6, divert_max: float = 0.20) -> dict:
    """inp: mu, sd, req (dicts by channel), room_base [5,4], milk (L/day), powder_l (L/day), plant [4].
    Returns the plan (x, s, y, e), expected fills per goal cell, slacks, and the binding limits."""
    mpu, gm = q.arr("milk_per_unit"), q.gross_margin
    unit_cost = (mpu * q.milk_cost + q.arr("processing")) * q.scale
    theta = 1.0 / q.arr("shelf_life")
    mu = np.array([_get(inp["mu"], *k) for k in CELLS])
    sd = np.maximum(1e-6, np.array([_get(inp["sd"], *k) for k in CELLS]))
    req = np.array([_get(inp["req"], *k) for k in CELLS])
    U = np.where([k[0] == "kir" for k in CELLS], req * (1 + push_max), req)
    U = np.where([k[0] == "mum" for k in CELLS], req, U)
    U = np.maximum(U, 0.0)
    ds_idx = [i for i, k in enumerate(CELLS) if k[0] == "ds"]
    g1 = {(g.channel, g.product): g for g in goals if g.group == "G1"}
    g2 = {g.product: g for g in goals if g.group == "G2"}
    g7 = [g for g in goals if g.group == "G7"]
    # ---------------- variable layout
    nx, ns, ny, ne = K, K, NPROD, len(ds_idx)
    o_x, o_s, o_y, o_e = 0, K, 2 * K, 2 * K + NPROD
    slack_names = [f"G1:{c}:{p}" for (c, p) in g1] + [f"hub:{i}" for i, k in enumerate(CELLS) if k[0] in ("kir", "ds")] \
        + (["G7"] if g7 else []) + [f"G2:{p}" for p in g2]
    o_sl = o_e + ne
    n = o_sl + len(slack_names)
    sl = {nm: o_sl + i for i, nm in enumerate(slack_names)}
    A, b, rname = [], [], []

    def row(entries, rhs, name):
        r = np.zeros(n)
        for j, v in entries:
            r[j] += v
        A.append(r)
        b.append(rhs)
        rname.append(name)

    # tangents of E[min(x, D)] and s <= x (vectorised: closed-form normal pdf / cdf)
    XK = np.maximum(0.0, mu[:, None] + ZK[None, :] * sd[:, None])
    ZZ = (XK - mu[:, None]) / sd[:, None]
    PDF = np.exp(-0.5 * ZZ ** 2) / np.sqrt(2 * np.pi)
    SF = 1 - ndtr(ZZ)
    EK = mu[:, None] - sd[:, None] * (PDF - ZZ * SF)
    for i in range(K):
        if mu[i] <= 1e-9:
            continue
        for j in range(len(ZK)):
            row([(o_s + i, 1.0), (o_x + i, -SF[i, j])], EK[i, j] - SF[i, j] * XK[i, j], f"tangent:{i}")
        row([(o_s + i, 1.0), (o_x + i, -1.0)], 0.0, f"s<=x:{i}")
    # supply per product, milk, dark-store room
    for p in range(NPROD):
        row([(o_x + i, 1.0) for i, k in enumerate(CELLS) if k[2] == p] + [(o_y + p, -1.0)],
            float(inp["plant"][p]) / 7.0, f"supply:{PRODUCTS[p]}")
    row([(o_y + p, float(mpu[p])) for p in range(NPROD)], float(inp["milk"] + inp["powder_l"]), "milk")
    for j, i in enumerate(ds_idx):
        _, h, p = CELLS[i]
        row([(o_x + i, 1.0), (o_e + j, -1.0)], float(inp["room_base"][h, p]), f"room:{HUBS[h]}:{PRODUCTS[p]}")
    # goals (soft)
    for (c, pn), g in g1.items():
        p = PRODUCTS.index(pn.capitalize())
        idx = [i for i, k in enumerate(CELLS) if k[0] == c and k[2] == p]
        tgt = min(0.995, g.target + appetite)
        row([(o_s + i, -1.0) for i in idx] + [(sl[f"G1:{c}:{pn}"], -1.0)], -tgt * mu[idx].sum(), f"goal:{g.id}")
        for i in idx:
            if CELLS[i][0] in ("kir", "ds"):
                row([(o_s + i, -1.0), (sl[f"hub:{i}"], -1.0)], -(g.target - 0.03) * mu[i], f"hubgoal:{i}")
    if g7:
        idx = [i for i, k in enumerate(CELLS) if k[0] == "mum"]
        row([(o_s + i, -1.0) for i in idx] + [(sl["G7"], -1.0)], -g7[0].target * mu[idx].sum(), "goal:G7")
    for pn, g in g2.items():
        p = PRODUCTS.index(pn.capitalize())
        idx = [i for i, k in enumerate(CELLS) if k[2] == p]
        row([(o_x + i, theta[p]) for i in idx] + [(o_s + i, -theta[p]) for i in idx] + [(o_y + p, -g.target),
                                                                                         (sl[f"G2:{pn}"], -1.0)],
            0.0, f"goal:{g.id}")
    # ---------------- objective (minimise): -margin on sales + value of expiring leftover + room + goal slack
    cvec = np.zeros(n)
    for i, (c, h, p) in enumerate(CELLS):
        cvec[o_s + i] = -gm[p] - theta[p] * unit_cost[p]
        cvec[o_x + i] = theta[p] * unit_cost[p] + 1e-3
    cvec[o_e:o_e + ne] = q.ds_room_cost
    base_l = float(np.mean(q.wholesale))
    for nm, j in sl.items():
        if nm.startswith("G1:"):
            c, pn = nm.split(":")[1:]
            cvec[j] = weight_scale * g1[(c, pn)].weight * base_l
        elif nm.startswith("hub:"):
            cvec[j] = weight_scale * 0.5 * base_l
        elif nm == "G7":
            cvec[j] = weight_scale * g7[0].weight * base_l
        else:
            cvec[j] = weight_scale * g2[nm.split(":")[1]].weight * base_l
    cap = 2 * (q.households_kirana + q.households_app_native + q.households_supermarket + q.mumbai_households) * \
        q.arr("per_capita")
    bounds = [(0, float(U[i])) for i in range(K)] + [(0, None)] * K + [(0, float(cap[p])) for p in range(NPROD)] + \
        [(0, float(inp["room_base"][CELLS[i][1], CELLS[i][2]] * (room_max - 1))) for i in ds_idx] + \
        [(0, None)] * len(slack_names)
    # Mumbai: keep at least (1 - divert_max) of its orders when diverting is allowed
    for i, k in enumerate(CELLS):
        if k[0] == "mum":
            bounds[o_x + i] = (float(req[i] * (1 - divert_max)), float(req[i]))
    res = linprog(cvec, A_ub=np.array(A), b_ub=np.array(b), bounds=bounds, method="highs")
    if res.status != 0:
        return dict(ok=False, message=res.message)
    v = res.x
    x, s, y, e = v[o_x:o_x + K], v[o_s:o_s + K], v[o_y:o_y + NPROD], v[o_e:o_e + ne]
    duals = -res.ineqlin.marginals                       # >= 0: rupees per unit of extra right-hand side
    upper = -res.upper.marginals
    binding = []
    for j, nm in enumerate(rname):
        if nm.startswith(("supply:", "milk", "room:")) and duals[j] > 1.0:
            binding.append(dict(limit=nm, shadow_price=float(duals[j])))
    order_bound = [dict(limit=f"orders:{CELLS[i][0]}:{HUBS[CELLS[i][1]] if CELLS[i][1] >= 0 else '-'}:"
                              f"{PRODUCTS[CELLS[i][2]]}", shadow_price=float(upper[i]))
                   for i in range(K) if upper[i] > 1.0]
    binding += sorted(order_bound, key=lambda r: -r["shadow_price"])[:6]
    fills = {}
    for (c, pn), g in g1.items():
        p = PRODUCTS.index(pn.capitalize())
        idx = [i for i, k in enumerate(CELLS) if k[0] == c and k[2] == p]
        fills[g.id] = float(s[idx].sum() / max(1e-9, mu[idx].sum()))
    if g7:
        idx = [i for i, k in enumerate(CELLS) if k[0] == "mum"]
        fills["G7"] = float(s[idx].sum() / max(1e-9, mu[idx].sum()))
    return dict(ok=True, x=x, s=s, y=y, e=e, mu=mu, req=req, fills=fills, objective=float(-res.fun),
                slack={nm: float(v[j]) for nm, j in sl.items() if v[j] > 1e-6}, binding=binding,
                appetite=appetite, weight_scale=weight_scale)


def to_action(sol: dict, inp: dict, q: Params, base: dict | None = None, push_max: float = 0.15,
              room_max: float = 1.6) -> dict:
    """Turn the LP's quantities into the engine's levers (the actuator's language)."""
    a = dict(base or dict(forecast=1, margin=0.08, kfirst=0, second=0, divert=0))
    x, req = sol["x"], sol["req"]
    ki = [i for i, k in enumerate(CELLS) if k[0] == "kir"]
    di = [i for i, k in enumerate(CELLS) if k[0] == "ds"]
    mt = [i for i, k in enumerate(CELLS) if k[0] == "mt"]
    mm = [i for i, k in enumerate(CELLS) if k[0] == "mum"]
    xk, rk = x[ki].reshape(NHUB, NPROD), np.maximum(1e-9, req[ki].reshape(NHUB, NPROD))
    xd, rd = x[di].reshape(NHUB, NPROD), np.maximum(1e-9, req[di].reshape(NHUB, NPROD))
    # production: the engine's plan is a daily order-up-to target for plant stock (want = plan - stock),
    # so the request scales with the planned daily supply to all channels, against the Monday rule's plan
    plan_base = np.maximum(1.0, inp["plan_base"])
    supply = np.array([x[[i for i, k in enumerate(CELLS) if k[2] == p]].sum() for p in range(NPROD)])
    short_p = np.array([any(b["limit"] in (f"supply:{PRODUCTS[p]}", "milk") for b in sol.get("binding", []))
                        for p in range(NPROD)])
    # the request only RAISES the Monday rule's plan: below it the LP is trimming expiry risk, which is
    # pointless while waste is far under its caps and starves the channels served last (MT, Mumbai)
    a["plan_mult"] = np.clip(supply * 1.08 / plan_base, 1.0, 1.5)
    # channel and hub priority only for products whose supply actually binds (otherwise None = pro rata):
    # when supply is ample a low x / request is newsvendor trimming, not a priority
    share = np.stack([xk.sum(0) / rk.sum(0), xd.sum(0) / rd.sum(0), x[mt] / np.maximum(1e-9, req[mt]),
                      x[mm] / np.maximum(1e-9, req[mm])])
    cw = np.clip(share / np.maximum(1e-9, share.max(0)), 0.05, 1.0)
    hub_share = xk / rk
    hw = np.clip(hub_share / np.maximum(1e-9, hub_share.max(0)), 0.05, 1.0)
    a["chan_w"] = np.where(short_p[None, :], cw, 1.0) if short_p.any() else None
    a["hub_w"] = np.where(short_p[None, :], hw, 1.0) if short_p.any() else None
    # van top-up where the plan supplies more than the shops ordered
    top = (xk.sum(1) / rk.sum(1)) - 1
    a["push"] = np.clip(top, 0.0, push_max)
    # rented dark-store room
    # rented dark-store room per hub x product (only where the LP rents it); room_base already includes the
    # morning turnover (x (1 + morning share)), the engine's room is the shelf: same ratio applies
    rb = np.maximum(1e-9, inp["room_base"])
    a["ds_room_mult"] = np.clip(1 + sol["e"].reshape(NHUB, NPROD) / rb, 1.0, room_max)
    # Mumbai diversion: the share of its orders the plan holds back
    div = 1 - x[mm].sum() / max(1e-9, req[mm].sum())
    short = any(b["limit"].startswith(("supply:", "milk")) for b in sol.get("binding", []))
    # divert only when Pune is actually short of supply; otherwise a lower Mumbai x is the newsvendor trimming
    # expiry risk, not a reason to hold stock back from Mumbai (protects G7)
    a["divert_share"] = float(np.clip(div, 0.0, 0.2)) if (short and div > 0.01) else 0.0
    a["divert"] = int(a["divert_share"] > 0)
    a["kfirst"] = 0
    return a
