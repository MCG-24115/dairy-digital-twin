"""Dairy Retail Digital Twin - Streamlit + Plotly dashboard.

Every table is read through dtwin.schema.read(), the same contract the simulator writes with,
so the inputs here are exactly the simulator's outputs.

    streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dtwin import schema  # noqa: E402

st.set_page_config(page_title="Dairy Retail Digital Twin", layout="wide", page_icon="🥛")

POLICY_ORDER = ["Habit", "Heat-aware", "Learned", "Twin-MPC"]
SCEN_ORDER = ["Baseline", "S1 Flood", "S2 Hotter summer", "S3 Reefer crunch", "S4 Perfect storm", "S5 Hub failure"]
COLORS = {"Habit": "#8c8c8c", "Heat-aware": "#e4572e", "Learned": "#4c78a8", "Twin-MPC": "#2a9d8f"}
HUB_COLORS = dict(zip(["H1", "H2", "H3", "H4", "H5"], px.colors.qualitative.Set2))
PRODUCTS = ["milk", "curd", "paneer", "butter"]


@st.cache_data(show_spinner=False)
def _load(name, stamp):
    return schema.read(name)


def load(name):
    """Cached read, keyed on the output files' modification times (a rerun is never shown stale)."""
    return _load(name, schema.stamp())


@st.cache_data(show_spinner=False)
def geojson():
    f = schema.OUT / "pune_wards.geojson"
    return json.loads(f.read_text()) if f.exists() else None


def pct(x, d=1):
    return f"{100 * x:.{d}f}%" if pd.notna(x) else "–"


def rupees(x):
    return f"₹{x / 1e5:,.1f} lakh" if pd.notna(x) else "–"


def shade_regimes(fig, city, y0=0, y1=1, row=None):
    """Grey bands for heat waves, gold for festivals, blue for floods."""
    for col, color in (("heat", "rgba(228,87,46,0.12)"), ("festival", "rgba(255,193,7,0.15)"),
                       ("flood", "rgba(33,150,243,0.25)")):
        s = city.set_index("date")[col]
        on = s[s > 0]
        if on.empty:
            continue
        starts = on.index[(on.index.to_series().diff() != pd.Timedelta("1D"))]
        for st_ in starts:
            seg = on[on.index >= st_]
            end = seg.index[0]
            for d in seg.index:
                if (d - end).days > 1:
                    break
                end = d
            fig.add_vrect(x0=st_, x1=end + pd.Timedelta("1D"), fillcolor=color, line_width=0, layer="below")
    return fig


def ward_rings(gj):
    """office -> list of exterior rings (lon, lat) for offline polygon drawing."""
    out = {}
    for f in gj["features"]:
        g = f["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        out.setdefault(f["properties"]["office"], []).extend([np.asarray(p[0])[:, :2] for p in polys])
    return out


def ward_map(gj, values: dict, title, scale, vmin, vmax, fmt=".1%", frames=None, height=620):
    """Offline choropleth (no tiles, no topojson): one filled polygon per ward, optional animation frames
    given as {frame_label: {office: value}}."""
    from plotly.colors import sample_colorscale
    rings = ward_rings(gj)
    col = lambda v: sample_colorscale(scale, [float(np.clip((v - vmin) / max(1e-12, vmax - vmin), 0, 1))])[0] \
        if pd.notna(v) else "rgba(200,200,200,0.5)"

    def traces(vals):
        tr = []
        for office, rs in rings.items():
            v = vals.get(office, np.nan)
            for r in rs:
                tr.append(go.Scatter(x=r[:, 0], y=r[:, 1], fill="toself", mode="lines", fillcolor=col(v),
                                     line=dict(color="white", width=1), name=office, showlegend=False,
                                     hoveron="fills", text=f"{office}: {v:{fmt}}" if pd.notna(v) else office,
                                     hoverinfo="text"))
        return tr

    fig = go.Figure(traces(values))
    labels = {o: np.vstack(rs).mean(0) for o, rs in rings.items()}
    fig.add_scatter(x=[v[0] for v in labels.values()], y=[v[1] for v in labels.values()], mode="text",
                    text=list(labels), textfont=dict(size=9, color="#222"), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=[None], y=[None], mode="markers", showlegend=False, hoverinfo="skip",
                    marker=dict(colorscale=scale, cmin=vmin, cmax=vmax, color=[vmin], showscale=True,
                                colorbar=dict(title=title, tickformat=fmt.replace("1", "0") if "%" in fmt else None)))
    if frames:
        keys = list(frames)
        fig.frames = [go.Frame(data=traces(frames[k]), name=str(k), traces=list(range(sum(len(r) for r in rings.values()))))
                      for k in keys]
        fig.update_layout(updatemenus=[dict(type="buttons", x=0, y=-0.02, xanchor="left", yanchor="top",
                                            buttons=[dict(label="▶", method="animate",
                                                          args=[None, dict(frame=dict(duration=350, redraw=True),
                                                                           fromcurrent=True)]),
                                                     dict(label="■", method="animate",
                                                          args=[[None], dict(mode="immediate")])])],
                          sliders=[dict(x=0.06, len=0.94, y=-0.02, currentvalue=dict(prefix="week "),
                                        steps=[dict(label=str(k), method="animate",
                                                    args=[[str(k)], dict(mode="immediate", frame=dict(duration=0,
                                                                                                    redraw=True))])
                                               for k in keys])])
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1.054)
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=10, b=60), plot_bgcolor="white")
    return fig


manifest = schema.read_manifest()
try:
    schema.check_version()
except schema.SchemaError as ex:
    st.error(str(ex))
    st.stop()
runs = load("runs")
if runs.empty:
    st.error("No simulation outputs found. Run `python run_all.py` first.")
    st.stop()

# ------------------------------------------------------------------ sidebar
st.sidebar.title("🥛 Dairy Retail Digital Twin")
st.sidebar.caption("Western Maharashtra milk shed → Pune (actors) + Mumbai (stock-and-flow), 1:10 scale")
scen_opts = [s for s in SCEN_ORDER if s in set(runs.scenario)]
pol_opts = [p for p in POLICY_ORDER if p in set(runs.policy)]
scenario = st.sidebar.selectbox("Scenario", scen_opts)
policy = st.sidebar.selectbox("Policy", pol_opts, index=min(1, len(pol_opts) - 1))
st.sidebar.markdown("---")
if manifest:
    st.sidebar.markdown(f"**Runs:** {len(runs)} &nbsp; · &nbsp; **Seeds:** {manifest.get('seeds')}  \n"
                        f"**V&V:** {manifest.get('checks_passed')}/{manifest.get('checks_total')} falsifiable checks "
                        f"pass (+{manifest.get('rows_not_counted', 0)} provenance / calibration rows)  \n"
                        f"**Schema:** v{manifest.get('schema_version')}")
st.sidebar.caption("Showcase series (maps, animations) are seed 0; tables and intervals use every seed "
                   "with common random numbers.")

city_all, hub_all = load("city_daily"), load("hub_daily")
city = city_all[(city_all.scenario == scenario) & (city_all.policy == policy)].sort_values("day")
hub = hub_all[(hub_all.scenario == scenario) & (hub_all.policy == policy)].sort_values(["day", "hub"])
sel = runs[(runs.scenario == scenario) & (runs.policy == policy)]

tabs = st.tabs(["Overview", "Live city", "City map", "Supply chain", "Hubs & shops", "Scenarios & policies",
                "Digital twin", "Learning", "V&V", "Real data", "Data contract", "Twin v2 results"])

# ================================================================== overview
with tabs[0]:
    st.header(f"{scenario} · {policy}")
    c = st.columns(6)
    c[0].metric("Kirana fill", pct(sel.kir_fill.mean()), help="units sold / units wanted at kiranas, all seeds")
    c[1].metric("Mumbai fill", pct(sel.mum_fill.mean()))
    c[2].metric("Profit / day", rupees(sel.profit_per_day.mean()))
    c[3].metric("Waste", pct(sel.waste_total_share.mean(), 2), help="all channels and the plant, share of production")
    c[4].metric("Goals met (of 8)", f"{sel.n_goals_met.mean():.1f}")
    c[5].metric("Bullwhip", f"{sel.bullwhip.mean():.2f}", help="Var(plant orders) / Var(consumer demand)")
    if len(city):
        fig = go.Figure()
        for col, name in (("kir_fill", "Kirana"), ("ds_fill", "Dark stores"), ("mt_fill", "Supermarkets"),
                          ("mum_fill", "Mumbai")):
            fig.add_scatter(x=city.date, y=city[col].rolling(7, min_periods=1).mean(), name=name, mode="lines")
        fig.add_hline(y=0.92, line_dash="dot", annotation_text="G1 92 %")
        shade_regimes(fig, city)
        fig.update_layout(height=380, yaxis_tickformat=".0%", yaxis_title="7-day fill", margin=dict(t=30),
                          legend=dict(orientation="h"), title="Availability by channel (bands: heat · festival · flood)")
        st.plotly_chart(fig, width="stretch")
    goals = [f"G{i}" for i in range(1, 9)]
    names = ["Availability (every product)", "Low waste", "Cash > 0", "Recovery", "No collapse", "Fair waste",
             "Mumbai protected (stress weeks)", "Loyalty"]
    g = sel[goals].astype(float).mean()
    gfig = go.Figure(go.Bar(x=[f"{k} {n}" for k, n in zip(goals, names)], y=g.values,
                            marker_color=["#2a9d8f" if v >= 0.9 else ("#e9c46a" if v >= 0.5 else "#e76f51")
                                          for v in g.values]))
    gfig.update_layout(height=300, yaxis_tickformat=".0%", yaxis_range=[0, 1.05],
                       title="Share of seeds meeting each goal", margin=dict(t=40))
    st.plotly_chart(gfig, width="stretch")
    with st.expander("What this twin is"):
        st.markdown("""
* **Physical side (synthetic reality):** the actor engine: 480 kirana owners (each = 10 real shops) in
  15 PMC wards grouped into 5 hubs, 30 dark stores, a warehouse and 4 supermarkets, the plant with milk
  powder, 28 reefers on two highways, Mumbai as a stock-and-flow city, households who switch to apps and a
  rival. Ward populations come from **Census 2011**, ward boundaries from **DataMeet**, outage rates are
  checked against **MSEDCL**, prices against the **Dept. of Consumer Affairs**, and heat waves against
  **Pune temperature records**.
* **Digital side:** the team's stock-and-flow file (`dairy_sfd_final.mdl`), ported line by line to Python
  (identical to PySD to 1e-12). The twin keeps **its own state**: every Monday it is advanced with the
  observed drivers, **re-synced on measured and reported stocks only** (shop/partner reports with 2 % noise),
  **calibrated on observed sales**, and used to **predict** the week and **choose** the Monday plan
  (Twin-MPC). Households, caution and true demand are never read from the engine: they are estimated.
* **Availability (G1)** is judged per product and channel (4-week demand-weighted fill). Pooled over
  products, the channels look fine; product by product, dark-store and supermarket paneer and curd do not.
""")

# ================================================================== live city (deck.gl viewer)
@st.cache_resource(show_spinner=False)
def _live_vendor():
    from dashboard.live.render import vendor_bundle
    return vendor_bundle()


@st.cache_data(show_spinner=False, max_entries=6)
def _live_payload(run_a, run_b, stamp, live_stamps):
    from dashboard.live.payload import build_payload
    return build_payload(run_a, run_b)


with tabs[1]:
    from dashboard.live.render import render_live
    from dtwin.live import build_run, read_live
    c1, c2, c3 = st.columns([1, 1.3, 2])
    compare = c1.toggle("Compare with…", value=False, help="Two synced maps under the same scenario")
    others = [p for p in pol_opts if p != policy]
    other = c2.selectbox("Comparison policy (map A)", others, disabled=not compare,
                         index=others.index("Habit") if "Habit" in others else 0)
    height = c3.slider("Viewer height (px)", 720, 1100, 920, step=20)
    pols = [other, policy] if compare else [policy]          # A = comparison, B = sidebar policy
    missing = [p for p in pols if not schema.live_dir(scenario, p).exists() or read_live(scenario, p) is None]
    if missing:
        st.info("Live data not built yet: run python scripts/build_live.py (about 2–5 min)")
        if st.button(f"Build live data for {', '.join(f'{scenario} · {p}' for p in missing)} now"):
            with st.spinner("Rerunning the engine with per-actor logging (5–25 s per run)…"):
                res = [build_run(scenario, p) for p in missing]
            bad = [r for r in res if r["diffs"] or r["conservation"]]
            if bad:
                st.error(f"Build stopped: {bad}")
            else:
                st.rerun()
    else:
        runs_ = [f"{scenario}|{p}" for p in pols]
        payload = _live_payload(runs_[0], runs_[1] if compare else None, schema.stamp(),
                                tuple(schema.live_stamp(scenario, p) for p in pols))
        render_live(payload, height=height, vendor=_live_vendor())
        st.caption("Every number is an engine value for that day (seed 0, evaluation year). Timing inside a tick, the "
                   "curved van routes and all positions except the ward outlines are schematic. Click the map, then "
                   "Space plays · ← → steps a day · 1–5 fly to a hub · F shows frame stats.")

# ================================================================== city map (animated)
with tabs[2]:
    gj = geojson()
    ward_all = load("ward_daily")
    wards = load("wards")
    wd = ward_all[(ward_all.scenario == scenario) & (ward_all.policy == policy)].copy()
    hb = hub.copy()
    if gj is not None and len(wd):
        st.subheader("Kirana fill, waste and outages by ward, week by week (press ▶)")
        wd["wk"] = (wd.day - wd.day.min()) // 7
        wk = wd.groupby(["wk", "ward_idx"]).agg(kir_sold=("kir_sold", "sum"), kir_dem=("kir_dem", "sum"),
                                                waste=("kir_waste", "sum"), cut=("cut_hours", "sum")).reset_index()
        wk["fill"] = wk.kir_sold / wk.kir_dem.clip(lower=1)
        m = wards[["ward_idx", "office"]].merge(wk, on="ward_idx")
        metric = st.radio("Colour by", ["fill", "waste", "cut"], horizontal=True,
                          format_func={"fill": "kirana fill (ward)", "waste": "kirana waste units (ward)",
                                       "cut": "outage hours in the week (ward)"}.get)
        rng = {"fill": (0.85, 1.0), "waste": (0, float(m.waste.quantile(0.98) or 1)), "cut": (0, float(m.cut.max() or 1))}
        cs = {"fill": "RdYlGn", "waste": "OrRd", "cut": "Purples"}[metric]
        fmt = {"fill": ".1%", "waste": ",.0f", "cut": ".1f"}[metric]
        frames = {int(k): dict(zip(g.office, g[metric])) for k, g in m.groupby("wk")}
        first = frames[min(frames)]
        fig = ward_map(gj, first, metric, cs, rng[metric][0], rng[metric][1], fmt=fmt, frames=frames)
        st.plotly_chart(fig, width="stretch")
        st.caption("Each ward's own values (its shops' sales, demand and waste; its own feeder outages). Ward "
                   "outlines: DataMeet PMC administrative wards. Kondhwa-Wanawadi was carved out after 2011, so its "
                   "Census population is small; the hubs group 3 contiguous ward offices each.")
    shops, shop_daily = load("shops"), load("shop_daily")
    if len(shops) and len(shop_daily):
        st.subheader("480 kirana actors on one day (showcase run: Baseline · Heat-aware · seed 0)")
        st.caption("Shop positions are synthetic: drawn uniformly inside each shop's ward polygon, not real addresses.")
        days = sorted(shop_daily.day.unique())
        d = st.slider("Day", int(days[0]), int(days[-1]), int(days[0]) + 130)
        s = shops.merge(shop_daily[shop_daily.day == d], on="shop_id")
        s["fill"] = np.where(s.demand > 0, s.sold / s.demand.clip(lower=1), 1.0)
        fig = ward_map(gj, {}, "", "Greys", 0, 1, height=560)
        fig.data[-1].marker.showscale = False
        fig.add_scatter(x=s.lon, y=s.lat, mode="markers", showlegend=False,
                        marker=dict(size=4 + 10 * np.sqrt(s.mean_units_day / s.mean_units_day.max()), color=s.fill,
                                    colorscale="RdYlGn", cmin=0.7, cmax=1.0, showscale=True,
                                    colorbar=dict(title="shop fill", tickformat=".0%"),
                                    line=dict(width=0.5, color="#333")),
                        text=s.office + " · " + s.hub + " · caution " + s.caution.round(2).astype(str) + " · stock " +
                        s.stock.round(0).astype(str), hoverinfo="text")
        st.plotly_chart(fig, width="stretch")

# ================================================================== supply chain
with tabs[3]:
    if len(city):
        st.subheader("Milk shed → plant → channels")
        fig = go.Figure()
        fig.add_scatter(x=city.date, y=city.milk, name="milk collected (model L)")
        fig.add_scatter(x=city.date, y=city.milk_avail, name="milk available incl. powder")
        fig.add_scatter(x=city.date, y=city.powder, name="powder stock (model kg = 10 real kg)", yaxis="y2",
                        line=dict(dash="dot"))
        shade_regimes(fig, city)
        fig.update_layout(height=360, yaxis2=dict(overlaying="y", side="right", title="model kg"), margin=dict(t=20),
                          legend=dict(orientation="h"))
        st.plotly_chart(fig, width="stretch")
        a, b = st.columns(2)
        prod = city.melt("date", [f"production_{p}" for p in PRODUCTS], var_name="product", value_name="units")
        prod["product"] = prod["product"].str.replace("production_", "")
        a.plotly_chart(px.area(prod, x="date", y="units", color="product", title="Production by product",
                               height=330), width="stretch")
        fig = go.Figure()
        fig.add_scatter(x=city.date, y=city.reefers, name="working reefers")
        fig.add_scatter(x=city.date, y=city.route * 28, name="highway capacity (x28)", line=dict(dash="dot"))
        fig.add_scatter(x=city.date, y=city.mum_held / 2500, name="loads held at plant", line=dict(dash="dash"))
        fig.update_layout(title="Pune → Mumbai: reefers and highway", height=330, margin=dict(t=40))
        b.plotly_chart(fig, width="stretch")
        st.subheader("Where the units went (pick a week)")
        wsel = st.slider("Week of the evaluation year", 0, int(city.week.max()), 18)
        w = city[city.week == wsel]
        tot = lambda stem: float(sum(w[f"{stem}_{p}"].sum() for p in PRODUCTS))
        produced = tot("production")
        deliv = {"Kiranas": tot("kir_deliv"), "Dark stores": tot("ds_deliv"), "Supermarkets": tot("mt_deliv"),
                 "Mumbai": tot("mum_arr")}
        sold = {"Kiranas": float(w.kir_sold.sum()), "Dark stores": float(w.ds_sold.sum()),
                "Supermarkets": float(w.mt_sold.sum()), "Mumbai": float(w.mum_sold.sum())}
        mum_shelf = tot("mum_shelf_waste") if "mum_shelf_waste_milk" in w else tot("mum_waste")
        waste = {"Kiranas": tot("kir_waste"), "Dark stores": tot("ds_waste"), "Supermarkets": tot("mt_waste"),
                 "Mumbai": mum_shelf}
        road_loss = max(0.0, tot("mum_waste") - mum_shelf)          # transit expiry + held-load spoilage
        plant_waste = tot("plant_waste")
        # what left the plant this week minus what was produced: a draw on (or build-up of) plant and road stock
        net_plant = produced - sum(deliv.values()) - plant_waste - road_loss
        labels = ["Production", "From plant & road stock", "From shelf stock", "Kiranas", "Dark stores", "Supermarkets",
                  "Mumbai", "Sold", "Wasted on shelves", "Plant waste", "Road & held loss", "To plant & road stock",
                  "To shelf stock"]
        ix = {k: i for i, k in enumerate(labels)}
        src, dst, val = [], [], []
        flow = {k: [0.0, 0.0] for k in labels}                      # node -> [in, out]

        def link(a_, b_, v):
            if v > 1e-6:
                src.append(ix[a_]), dst.append(ix[b_]), val.append(v)
                flow[a_][1] += v
                flow[b_][0] += v
        for ch, v in deliv.items():
            share = v / max(1e-9, sum(deliv.values()))
            link("Production", ch, v if net_plant >= 0 else v + net_plant * share)
            if net_plant < 0:
                link("From plant & road stock", ch, -net_plant * share)
            link(ch, "Sold", sold[ch])
            link(ch, "Wasted on shelves", waste[ch])
            r = v - sold[ch] - waste[ch]                            # shelf stock change of this channel
            link(ch, "To shelf stock", r) if r >= 0 else link("From shelf stock", ch, -r)
        link("Production", "Plant waste", plant_waste)
        link("Production", "Road & held loss", road_loss)
        link("Production", "To plant & road stock", net_plant)
        sk = go.Figure(go.Sankey(node=dict(label=labels, pad=20), link=dict(source=src, target=dst, value=val)))
        sk.update_layout(height=380, margin=dict(t=10))
        st.plotly_chart(sk, width="stretch")
        bal = max(abs(flow[n][0] - flow[n][1]) for n in ("Kiranas", "Dark stores", "Supermarkets", "Mumbai"))
        bal = max(bal, abs(flow["Production"][1] + flow["From plant & road stock"][1] - produced))
        st.caption(f"Actual flows from the engine logs. Each channel node balances (deliveries + shelf drawdown = sold "
                   f"+ wasted + shelf build-up): largest node imbalance this week {bal:.2g} units. Deliveries are what "
                   f"shops accepted; Mumbai is what arrived; road and held-load losses are shown separately from Mumbai "
                   f"shelf waste.")
        st.subheader("Brand decisions: Thursday check and kiranas-first")
        fig = go.Figure()
        fig.add_scatter(x=city.date, y=city.thursday, name="Thursday check", mode="lines", line_shape="hv")
        fig.add_scatter(x=city.date, y=city.kfirst + 0.02, name="kiranas first", mode="lines", line_shape="hv")
        fig.update_layout(height=220, margin=dict(t=10), yaxis_range=[-0.1, 1.2])
        st.plotly_chart(fig, width="stretch")
        rv = load("reviews")
        rv = rv[(rv.scenario == scenario) & (rv.policy == policy)]
        if len(rv):
            st.subheader("Operational log: Monday plans and Thursday reviews (seed 0)")
            v = rv.assign(date=lambda d: d.t - d.t.min()).copy()
            v["week"] = v.date // 7
            v["decision"] = np.where(v.kind == "Thursday",
                                     np.where(v.triggered == 1, "RESCUE: 2nd drop at all hubs + kiranas first",
                                              "plan unchanged"),
                                     "plan " + (v.a_margin * 100).round(0).astype(int).astype(str) + " % margin, "
                                     + v.a_second.astype(int).astype(str) + " hubs 2nd drop, kiranas first "
                                     + v.a_kfirst.astype(int).astype(str))
            st.dataframe(v[["week", "kind", "fill_recent", "heat", "fest", "stress", "plan_units", "decision",
                            "applied_second_hubs", "applied_kfirst"]].rename(columns={"fill_recent": "fill (7d Mon / 3d Thu)"})
                         .style.format({"fill (7d Mon / 3d Thu)": "{:.1%}", "plan_units": "{:,.0f}"}),
                         width="stretch", height=320)

# ================================================================== hubs and shops (animation)
with tabs[4]:
    if len(hub):
        st.subheader("Hub race: daily kirana fill per hub (press ▶)")
        hb = hub.copy()
        hb["day_n"] = hb.day - hb.day.min()
        frames = hb[hb.day_n % 2 == 0]
        fig = px.bar(frames, x="hub", y="kir_fill", color="hub", animation_frame="day_n", range_y=[0.6, 1.0],
                     color_discrete_map=HUB_COLORS, hover_data=dict(caution=":.2f", second=True, failed=True,
                                                                    cut_hours=":.1f"), height=420)
        fig.add_hline(y=0.92, line_dash="dot")
        fig.update_layout(showlegend=False, yaxis_tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
        a, b = st.columns(2)
        a.plotly_chart(px.line(hb, x="date", y="caution", color="hub", title="Shopkeeper caution k (hub mean)",
                               color_discrete_map=HUB_COLORS, height=330), width="stretch")
        hh = hb.groupby("date")[["loyal", "migrant", "rival"]].sum().reset_index().melt("date")
        b.plotly_chart(px.area(hh, x="date", y="value", color="variable", title="Pune kirana households: loyal / to "
                               "apps / to rival", height=330), width="stretch")
        a, b = st.columns(2)
        a.plotly_chart(px.line(hb, x="date", y="cut_hours", color="hub", title="Outage hours (ward mean)",
                               color_discrete_map=HUB_COLORS, height=300), width="stretch")
        b.plotly_chart(px.line(hb, x="date", y="fill_share", color="hub", title="Hub notice: shipped ÷ ordered (U8)",
                               color_discrete_map=HUB_COLORS, height=300), width="stretch")

# ================================================================== scenarios and policies
with tabs[5]:
    summ, paired = load("summary"), load("paired")
    metric = st.selectbox("Metric", ["reward_per_day", "profit_per_day", "kir_fill", "mum_fill", "ds_fill",
                                     "waste_total_share", "bullwhip", "n_goals_met", "rival_households_end"])
    s = summ[summ.metric == metric].copy()
    s["scenario"] = pd.Categorical(s.scenario, SCEN_ORDER)
    fig = go.Figure()
    for pol in pol_opts:
        d = s[s.policy == pol].sort_values("scenario")
        fig.add_bar(x=d.scenario.astype(str), y=d["mean"], name=pol, marker_color=COLORS.get(pol),
                    error_y=dict(type="data", symmetric=False, array=d.hi - d["mean"], arrayminus=d["mean"] - d.lo))
    fig.update_layout(barmode="group", height=420, title=f"{metric}: mean over seeds, 95 % bootstrap interval")
    if metric.endswith("fill") or metric.startswith("waste"):
        fig.update_yaxes(tickformat=".1%")
    st.plotly_chart(fig, width="stretch")
    p = paired[paired.metric == metric].copy()
    if len(p):
        p["scenario"] = pd.Categorical(p.scenario, SCEN_ORDER)
        fig = px.scatter(p.sort_values("scenario"), x="scenario", y="diff", color="policy", color_discrete_map=COLORS,
                         error_y=p["hi"] - p["diff"], error_y_minus=p["diff"] - p["lo"], height=380,
                         title=f"Paired difference vs Habit on the same seeds ({metric})")
        fig.add_hline(y=0, line_color="black")
        st.plotly_chart(fig, width="stretch")
    st.subheader(f"G1 drill-down: worst 4-week fill by product and channel ({scenario} · {policy})")
    cols = [c for c in sel.columns if c.startswith("G1_min_") and c.split("_")[2] in ("kir", "ds", "mt")
            and len(c.split("_")) == 4]
    if cols:
        dd = sel[cols].mean().rename("fill").reset_index()
        dd["channel"] = dd["index"].str.split("_").str[2].map({"kir": "Kiranas (92 %)", "ds": "Dark stores (92 %)",
                                                              "mt": "Supermarkets (95 %)"})
        dd["product"] = dd["index"].str.split("_").str[3]
        piv = dd.pivot(index="channel", columns="product", values="fill")[PRODUCTS]
        st.plotly_chart(px.imshow(piv, text_auto=".1%", color_continuous_scale="RdYlGn", zmin=0.6, zmax=1.0,
                                  aspect="auto", height=260), width="stretch")
        st.caption("Mean over seeds of each product's lowest 4-week demand-weighted fill. G1 needs every cell above "
                   "its channel target; the pooled channel fill hides the products that miss it.")
    gm = runs.groupby(["scenario", "policy"])[[f"G{i}" for i in range(1, 9)]].mean().reset_index()
    gm["row"] = gm.scenario + " · " + gm.policy
    fig = px.imshow(gm.set_index("row")[[f"G{i}" for i in range(1, 9)]], color_continuous_scale="RdYlGn",
                    zmin=0, zmax=1, aspect="auto", height=650, title="Share of seeds meeting each goal")
    st.plotly_chart(fig, width="stretch")

# ================================================================== digital twin
with tabs[6]:
    fid, cal, dec = load("twin_fidelity"), load("twin_calibration"), load("twin_decisions")
    obs_t, outc, tpd = load("twin_observability"), load("twin_outcomes"), load("twin_paired")
    st.markdown("**Setup:** reality = actor engine with *hidden* parameters (demand per household × 1.05, "
                "shopkeepers 0.05 more cautious, ward weakness σ 0.45, MSEDCL outage rate) and **real Pune "
                "heat-wave weeks** (a different pair of years per seed). The twin starts from the nominal values and "
                "reads reality only through the observation interface below.")
    if len(obs_t):
        with st.expander("Observation interface: what the twin may read", expanded=False):
            st.dataframe(obs_t, width="stretch", hide_index=True)
    if len(fid):
        f = fid[fid.t >= 364].copy()
        f["ape"] = (f.kir_sales / f.obs_kir_sales - 1).abs()
        n = f.seed.nunique()
        st.subheader(f"Estimators on one matched trajectory per seed ({n} seeds)")
        st.caption("Every variant forecasts the same reality (Heat-aware in control), from the same report sample, "
                   "at the same Mondays, for the same action, with regimes held at the Monday value. Differences are "
                   "due to the estimators alone. Ground truth here is the engine's actual sales, not the reports.")
        lead = f.groupby(["variant", "lead"]).ape.mean().reset_index()
        a, b = st.columns(2)
        a.plotly_chart(px.line(lead, x="lead", y="ape", color="variant", markers=True, height=340,
                               title="Kirana-sales error by forecast lead (days)").update_yaxes(tickformat=".1%"),
                       width="stretch")
        f["week"] = (f.week_start - f.week_start.min()) // 7
        drift = f.groupby(["variant", "week"]).ape.mean().reset_index()
        b.plotly_chart(px.line(drift, x="week", y="ape", color="variant", height=340,
                               title="Error by week of the evaluation year (leads 1-7)").update_yaxes(
            tickformat=".1%"), width="stretch")
        v = f[(f.variant == "synced + calibrated") & (f.seed == f.seed.min())]
        fig = go.Figure()
        fig.add_scatter(x=v.t, y=v.obs_kir_sales, name="reality (actual sales)", mode="markers", marker=dict(size=4))
        fig.add_scatter(x=v.t, y=v.kir_sales, name="twin prediction (week ahead)", mode="lines")
        fig.update_layout(height=320, title="Kirana sales: reality vs twin (first seed)", xaxis_title="day")
        st.plotly_chart(fig, width="stretch")
    if len(cal):
        c = cal[cal.variant == "synced + calibrated"]
        fig = px.line(c, x="t", y="demand_scale", color=c.seed.astype(str), height=300,
                      title="In-loop calibration on observed sales: estimated demand level per seed")
        fig.add_hline(y=1.05, line_dash="dot", annotation_text="hidden truth")
        fig.update_layout(legend_title="seed")
        st.plotly_chart(fig, width="stretch")
        st.caption("Sales only identify demand × the twin's own household estimate, so the level need not converge "
                   "exactly to the hidden value.")
    if len(outc):
        st.subheader(f"Closed loop: the twin's decisions in the hidden-truth reality ({outc.seed.nunique()} seeds)")
        sm = outc.groupby("variant")[["kir_fill", "mum_fill", "profit_per_day", "reward_per_day",
                                      "waste_total_share"]].mean()
        st.dataframe(sm.style.format({"kir_fill": "{:.2%}", "mum_fill": "{:.2%}", "profit_per_day": "₹{:,.0f}",
                                      "reward_per_day": "₹{:,.0f}", "waste_total_share": "{:.2%}"}), width="stretch")
        if len(tpd):
            t = tpd[tpd.metric == "reward_per_day"][["variant", "diff", "lo", "hi", "better_share", "n"]]
            st.markdown("**Paired reward difference vs Heat-aware (same seeds, same weather)**")
            st.dataframe(t.style.format({"diff": "₹{:,.0f}", "lo": "₹{:,.0f}", "hi": "₹{:,.0f}",
                                         "better_share": "{:.0%}"}), width="stretch", hide_index=True)
    if len(dec):
        d = dec[(dec.variant == "Twin-MPC (observable, calibrated)") & (dec.seed == dec.seed.min())]
        dm = d.melt("t", ["second", "kfirst", "margin", "forecast", "divert"])
        st.plotly_chart(px.line(dm, x="t", y="value", facet_row="variable", height=520, line_shape="hv",
                                title="Twin-MPC Monday decisions (first seed, sent back to reality)").update_yaxes(
            matches=None), width="stretch")
    st.caption("Twin-MPC maximises the deterministic 14-day reward of a 2-product model. It does not enforce the "
               "goals G1-G8 as constraints and does not model forecast uncertainty; the 0.3 % switching threshold is "
               "a margin for model error, not a robustness guarantee.")

# ================================================================== learning
with tabs[7]:
    lc = load("learning_curve")
    if len(lc):
        a, b = st.columns(2)
        a.plotly_chart(px.line(lc, x="episode", y="mean_weekly_reward", height=330,
                               title="Q-learning: mean weekly reward per training year (seeds 10,000+)"),
                       width="stretch")
        b.plotly_chart(px.line(lc, x="episode", y="visited_states", height=330, title="States visited (of 144)"),
                       width="stretch")
        pc = lc.policy_change.dropna() if "policy_change" in lc else pd.Series(dtype=float)
        if len(pc):
            last = float(pc.iloc[-1])
            msg = (f"Stopping rule (greedy action changes in < 1 % of visited states between checks): last check "
                   f"{last:.1%} after {int(lc.episode.max()) + 1} episodes.")
            (st.success if last < 0.01 else st.warning)(msg + ("" if last < 0.01 else
                                                               " **Not converged**: Learned is a heuristic search "
                                                               "with this budget, not an optimal policy."))
    wk = load("weekly")
    w = wk[(wk.scenario == scenario)]
    if len(w):
        cnt = w.groupby(["policy", "a_second", "a_kfirst"]).size().reset_index(name="weeks")
        cnt["action"] = "2nd drop " + cnt.a_second.astype(str) + " · kiranas first " + cnt.a_kfirst.astype(str)
        st.plotly_chart(px.bar(cnt, x="policy", y="weeks", color="action", height=380,
                               title=f"What each policy chose on Mondays ({scenario}, seed 0)"),
                        width="stretch")

# ================================================================== V&V
with tabs[8]:
    vv = load("vv_checks")
    if len(vv):
        cnt = vv[vv.counted]
        k = cnt.groupby("category").passed.agg(["sum", "count"])
        cols = st.columns(len(k) + 1)
        cols[0].metric("Falsifiable checks", f"{int(cnt.passed.sum())}/{len(cnt)}")
        for c_, (cat, r) in zip(cols[1:], k.iterrows()):
            c_.metric(cat.capitalize(), f"{int(r['sum'])}/{int(r['count'])}")
        res = np.where(~vv.counted, "ℹ️ not counted", np.where(vv.passed, "✅ pass", "❌ fail"))
        st.dataframe(vv.assign(result=res)[["result", "check", "category", "metric", "value", "threshold", "detail"]],
                     width="stretch", height=560)
        st.caption("Not counted: input provenance (a real number used as an input), calibration (fitted to pass), "
                   "unit tests and information rows. The remaining failures are discrepancies between the actor-model "
                   "PDF and real data (D5, D6) or between the SFD and the engine (C1 dark stores); the sensitivity tab "
                   "shows what changes with the data values. Bugs found in review are fixed and kept as checks V9-V12.")
    sens = load("sensitivity")
    if len(sens):
        m = st.selectbox("Sensitivity metric", ["kir_fill", "mum_fill", "profit_per_day", "waste_total_share"])
        s = sens[(sens.metric == m) & (sens.param != "nominal")].copy()
        s["label"] = s.param + " (" + s.level + ", " + s.scenario + ")"
        s = s.reindex(s.delta_vs_nominal.abs().sort_values().index)
        fig = px.bar(s, x="delta_vs_nominal", y="label", orientation="h", color="level", height=640,
                     title=f"Tornado: change in {m} vs the nominal run of the same scenario (Heat-aware)")
        st.plotly_chart(fig, width="stretch")
    calf = schema.OUT / "sfd_calibration.json"
    if calf.exists():
        c = json.loads(calf.read_text())
        st.subheader("Stock-and-flow file vs actor engine (deterministic calendar run)")
        t = pd.DataFrame({"engine mean": c["engine_mean"], "SFD (file values)": c["sfd_before"],
                          "SFD (calibrated)": c["sfd_after"]}).T
        st.dataframe(t.style.format("{:.2%}"), width="stretch")
        st.caption(f"Demand spread fitted: {c['demand_spread']:.2f} (file value 1.0).")
    sfd = load("sfd_daily")
    if len(sfd):
        st.subheader("Reference runs of dairy_sfd_final.mdl (Python port, identical to PySD)")
        st.plotly_chart(px.line(sfd, x="time", y="Pune kirana fill", color="scenario", line_dash="policy", height=360),
                        width="stretch")

# ================================================================== real data
with tabs[9]:
    wd, hw, wards, ms = load("weather_daily"), load("real_heat_weeks"), load("wards"), load("msedcl")
    if len(wd):
        pune = wd[wd.city == "Pune"]
        fig = px.line(pune, x="date", y="tmax", height=320, title="Pune daily maximum temperature 2017-2022 (real)")
        fig.add_hline(y=40, line_dash="dot", annotation_text="IMD heat-wave threshold 40 °C")
        st.plotly_chart(fig, width="stretch")
        a, b = st.columns(2)
        if len(hw):
            hwk = hw.groupby("week").heat.mean().reset_index()
            a.plotly_chart(px.bar(hwk, x="week", y="heat", height=300,
                                  title="Share of years each week was a heat-wave week (Pune)"),
                           width="stretch")
        mum = wd[wd.city == "Mumbai"].copy()
        mum["year"] = mum.date.dt.year
        b.plotly_chart(px.bar(mum.groupby("year").prcp.apply(lambda s: (s >= 204.5).sum()).reset_index(),
                              x="year", y="prcp", height=300,
                              title="Mumbai (Santacruz) extreme-rain days ≥ 204.5 mm per year"),
                       width="stretch")
    if len(wards):
        st.plotly_chart(px.bar(wards.sort_values("population"), x="population", y="office", color="hub",
                               orientation="h", color_discrete_map=HUB_COLORS, height=460,
                               title="Census 2011 population of the 15 PMC ward offices → 5 hubs"),
                        width="stretch")
    if len(ms):
        st.dataframe(ms, width="stretch")
        st.caption("MSEDCL reliability indices (excluding agricultural feeders), transcribed from the monthly "
                   "reports. Model: 4 % cut chance a ward-day (35 % in heat); durations 1-3 h (2-8 h in heat) vs "
                   "CAIDI ~44 min. The simulated comparison is in the V&V tab (D4, D5).")

# ================================================================== data contract
with tabs[10]:
    st.markdown("All tables below are written by the simulator with `dtwin.schema.write()` and read here with "
                "`dtwin.schema.read()`; both validate columns, keys, duplicates and value ranges against "
                "`schema.TABLES`, and outputs from another schema version are refused.")
    rows = []
    for name, spec in schema.TABLES.items():
        if name in schema.LIVE_TABLES:          # one file per showcase run under outputs/live/
            fs = sorted(schema.LIVE.glob(f"*/{name}.parquet"))
            rows.append(dict(table=name, key=", ".join(spec["key"]), columns=len(spec["cols"]),
                             rows=sum(len(pd.read_parquet(f, columns=spec["key"][:1])) for f in fs),
                             file=f"live/*/{name}.parquet ({len(fs)} runs)"))
            continue
        f = schema.OUT / f"{name}.parquet"
        rows.append(dict(table=name, key=", ".join(spec["key"]), columns=len(spec["cols"]),
                         rows=len(pd.read_parquet(f)) if f.exists() else 0, file=f.name))
    st.dataframe(pd.DataFrame(rows), width="stretch")
    t = st.selectbox("Preview table", list(schema.TABLES))
    if t in schema.LIVE_TABLES:
        st.caption(f"Live table of the selected run: {scenario} · {policy} (seed 0)")
        df = schema.read(t, out=schema.live_dir(scenario, policy))
    else:
        df = load(t)
    st.dataframe(df.head(200), width="stretch")
    st.download_button(f"Download {t}.csv", df.to_csv(index=False).encode(), f"{t}.csv")


# ================================================================== v2 results (the live twin, closed loop)
with tabs[11]:
    st.header("Live twin v2: closed loop on the hidden-truth reality")
    st.caption("The live cockpit is the 'Live twin' page in the sidebar. Here: every policy on the same seeds and the same "
               "pair of complete real Pune weather years per seed; year 2 scored on the TRUE goals; paired vs Heat-aware.")
    o2, p2, al = load("twin_v2_outcomes"), load("twin_v2_paired"), load("agent_learning")
    if len(o2):
        g = o2.groupby("policy")[["kir_fill", "ds_fill", "mt_fill", "mum_fill", "profit_per_day", "n_goals_met",
                                   "G1_worst_gap", "waste_total_share"]].mean()
        st.dataframe(g.style.format({c: "{:.2%}" for c in ("kir_fill", "ds_fill", "mt_fill", "mum_fill", "G1_worst_gap",
                                                           "waste_total_share")} | {"profit_per_day": "{:,.0f}",
                                                                                     "n_goals_met": "{:.2f}"}))
    if len(p2):
        m = st.selectbox("Metric (paired difference vs Heat-aware)", sorted(p2.metric.unique()),
                         index=sorted(p2.metric.unique()).index("ds_fill") if "ds_fill" in set(p2.metric) else 0)
        q = p2[p2.metric == m]
        fig = go.Figure(go.Bar(x=q.policy, y=q["diff"], error_y=dict(type="data", symmetric=False,
                                                                     array=q.hi - q["diff"], arrayminus=q["diff"] - q.lo)))
        fig.add_hline(y=0, line_color="black")
        fig.update_layout(height=320, title=f"{m}: policy - Heat-aware (95 % bootstrap CI)", margin=dict(t=40))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(q[["policy", "diff", "lo", "hi", "n", "better_share"]], hide_index=True)
    if len(al):
        st.subheader("Option B (PPO): learning and goal-satisfaction curves")
        f2 = go.Figure()
        f2.add_scatter(x=al.steps, y=al.profit_week / 1e7, name="profit per week (Rs cr)")
        for gname in ("G1", "G2", "G5", "G7", "G8"):
            f2.add_scatter(x=al.steps, y=al[f"viol_{gname}"], name=f"{gname} violated share", yaxis="y2")
        f2.update_layout(height=340, yaxis2=dict(overlaying="y", side="right", range=[0, 1]), margin=dict(t=20))
        st.plotly_chart(f2, width="stretch")
    tree = ROOT / "docs" / "AGENT_TREE.md"
    if tree.exists():
        with st.expander("Option B distilled into decision trees"):
            st.markdown(tree.read_text(encoding="utf-8"))
