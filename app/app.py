"""Streamlit app. Run from the project folder: streamlit run app/app.py"""
import json

import h3
import lightgbm as lgb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

from howitworks import render as render_how
from scorecard import render as render_scorecard
from analyst_tab import render as render_analyst
from crimecast.config import PROCESSED, REPORTS, load

st.set_page_config(page_title="SF Crime Forecast", layout="wide")
cfg = load()
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


@st.cache_data
def incidents(name):
    return pd.read_parquet(PROCESSED / f"{name}.parquet", columns=["time", "group", "district", "cell"])


@st.cache_data
def report(name):
    return json.loads((REPORTS / f"{name}.json").read_text())


@st.cache_data
def next_week():
    return pd.read_parquet(PROCESSED / "next_week.parquet")


@st.cache_resource
def classifier():
    return (lgb.Booster(model_file=str(PROCESSED / "classifier.txt")),
            json.loads((PROCESSED / "classifier_meta.json").read_text()),
            pd.read_parquet(PROCESSED / "cell_profile.parquet"))


def hex_map(df, value, tooltip, outline=()):
    top = df[value].quantile(0.99) or 1
    scale = (df[value] / top).clip(0, 1)
    df = df.assign(r=(255 - 30 * scale).astype(int), g=(235 - 200 * scale).astype(int),
                   b=(190 - 170 * scale).astype(int), a=(40 + 170 * scale).astype(int),
                   line=[[20, 20, 20, 255] if c in outline else [255, 255, 255, 60] for c in df.cell],
                   width=[35 if c in outline else 5 for c in df.cell])
    layer = pdk.Layer("H3HexagonLayer", df, get_hexagon="cell", get_fill_color="[r, g, b, a]",
                      get_line_color="line", get_line_width="width", stroked=True, extruded=False, pickable=True)
    view = pdk.ViewState(latitude=cfg["center"][0] - 0.01, longitude=cfg["center"][1], zoom=11.3)
    st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view, map_style="light",
                             tooltip={"text": tooltip}), height=560)


st.title("San Francisco crime forecast")
needed = [REPORTS / f"{n}.json" for n in ("forecast", "classify", "daily_arima", "models")]
needed += [PROCESSED / "next_week.parquet", PROCESSED / "classifier.txt"]
missing = [f.name for f in needed if not f.exists()]
if missing:
    st.info("Results are not ready yet. Run `./run_all.sh` (or wait for it to finish), then reload this page. "
            f"Still missing: {', '.join(missing)}")
    with st.tabs(["How it works"])[0]:
        render_how()
    st.stop()
fc = report("forecast")
st.caption("Reported incidents from DataSF. Forecasts describe where reports are likely, not who offends. "
           "Police records reflect what gets reported and enforced, not all crime.")
tab_next, tab_score, tab_explore, tab_trend, tab_card, tab_what, tab_ask, tab_how = st.tabs(
    ["Next week", "Scorecard", "Explore", "Long-term trends", "Full tables", "Where and when", "Ask the analyst", "How it works"])
with tab_ask:
    render_analyst()
with tab_how:
    render_how()
with tab_score:
    render_scorecard()

with tab_next:
    week = pd.Period(fc["forecast_week"].split("/")[1], freq=cfg["week_anchor"])
    nw = next_week()
    pick = st.multiselect("Crime groups", fc["groups"], default=fc["groups"], key="nw_groups")
    cells = nw[nw.group.isin(pick)].groupby("cell")[["expected", "usual"]].sum().reset_index()
    if cells.empty:
        st.info("Choose at least one crime group.")
    else:
        k = max(1, round(fc["top_share"] * len(cells)))
        hot = cells.nlargest(k, "expected")
        cells["expected_txt"] = cells.expected.round(1)
        cells["usual_txt"] = cells.usual.round(1)
        a, b, c = st.columns(3)
        a.metric(f"Expected, week of {week.start_time:%d %b %Y}", f"{cells.expected.sum():,.0f}")
        b.metric("Weekly average, past year", f"{cells.usual.sum():,.0f}")
        c.metric(f"Share expected in top {k} cells", f"{hot.expected.sum() / cells.expected.sum():.0%}")
        hex_map(cells, "expected", "Expected: {expected_txt}\nUsual week: {usual_txt}", set(hot.cell))
        st.caption(f"Outlined: the {k} busiest cells ({fc['top_share']:.0%} of the area). "
                   f"Model: {fc['served_model']}.")
        rise = cells.assign(change=cells.expected - cells.usual).nlargest(8, "change")
        rise["location"] = [f"{h3.cell_to_latlng(c)[0]:.4f}, {h3.cell_to_latlng(c)[1]:.4f}" for c in rise.cell]
        st.subheader("Furthest above their usual level")
        st.dataframe(rise[["location", "expected", "usual", "change"]].round(1), hide_index=True)

with tab_explore:
    df = incidents("current")
    first, last = df.time.min().date(), df.time.max().date()
    c1, c2, c3, c4 = st.columns([2, 2, 2, 2])
    dates = c1.date_input("Dates", (last - pd.Timedelta(days=365), last), min_value=first, max_value=last)
    groups = c2.multiselect("Crime groups", sorted(df.group.unique()), key="ex_groups")
    districts = c3.multiselect("Police districts", sorted(df.district.dropna().unique()))
    days = c4.multiselect("Days of week", DAYS)
    if len(dates) == 2:
        sel = df[(df.time >= pd.Timestamp(dates[0])) & (df.time < pd.Timestamp(dates[1]) + pd.Timedelta(days=1))]
        for chosen, col in [(groups, sel.group), (districts, sel.district), (days, sel.time.dt.day_name())]:
            if chosen:
                keep = col.reindex(sel.index).isin(chosen)
                sel = sel[keep]
        st.metric("Matching incidents", f"{len(sel):,}")
        if len(sel):
            hex_map(sel.dropna(subset=["cell"]).groupby("cell").size().rename("n").reset_index(), "n",
                    "Incidents: {n}")
            heat = pd.crosstab(sel.time.dt.day_name(), sel.time.dt.hour).reindex(
                index=DAYS, columns=range(24), fill_value=0)
            st.plotly_chart(px.imshow(heat, aspect="auto", color_continuous_scale="Oranges",
                                      labels=dict(x="Hour of day", y="", color="Incidents")))

with tab_trend:
    old, new = incidents("historical"), incidents("current")
    old = old[old.time < new.time.min()]
    both = pd.concat([old, new], ignore_index=True)
    both = both[both.time < both.time.max().to_period("M").start_time]
    available = sorted(both.group.unique())
    chosen = st.multiselect("Crime groups", available,
                            default=[g for g in ("Theft", "Vehicle", "Burglary") if g in available])
    monthly = both[both.group.isin(chosen)].groupby([both.time.dt.to_period("M"), "group"]).size()
    monthly = monthly.rename("incidents").reset_index()
    monthly["month"] = monthly.time.dt.to_timestamp()
    fig = px.line(monthly, x="month", y="incidents", color="group")
    fig.add_vline(x=pd.Timestamp("2018-01-01").value / 1e6, line_dash="dot", annotation_text="new record system")
    st.plotly_chart(fig)
    st.caption("Categories and recording practice changed in 2018, so compare across the dotted line with care.")

with tab_card:
    st.write(f"Each week from {fc['test_from']} to {fc['test_to']} was forecast using only earlier weeks, "
             f"for {fc['cells']} map cells and {len(fc['groups'])} crime groups.")
    table = pd.DataFrame(fc["scores"]).T
    show = table[["mae", "poisson_deviance", "city_mae", "hit_rate", "pai"]].astype(float)
    show.columns = ["Error per cell (MAE)", "Poisson deviance", "Citywide weekly error",
                    f"Incidents in top {fc['top_share']:.0%} cells", "PAI"]
    st.dataframe(show.style.format("{:.3f}").highlight_min(subset=show.columns[:3], color="#ffe8cc")
                 .highlight_max(subset=show.columns[3:], color="#ffe8cc"))
    st.caption(f"Lower is better for the first three, higher for the last two. PAI: how many times more "
               f"incidents fall in flagged cells than in an average area of the same size. "
               f"Strongest simple method: {fc['best_baseline']}.")
    weekly = pd.read_csv(REPORTS / "backtest_weekly.csv", parse_dates=["week_end"])
    fig = go.Figure()
    for name in ["Actual", fc["served_model"], fc["best_baseline"]]:
        fig.add_scatter(x=weekly.week_end, y=weekly[name], name=name)
    fig.update_layout(title="Citywide incidents per week")
    st.plotly_chart(fig)
    st.subheader("Forecasting: further measures")
    extra = [c for c in ["rmse", "wape", "mase", "bias", "crps", "coverage80", "hit_rate_2pct", "hit_rate_10pct"]
             if c in table]
    st.dataframe(table[extra].astype(float).style.format("{:.3f}", na_rep="-"))
    st.caption("MASE below 1 beats repeating last week. CRPS scores the whole forecast range. "
               "coverage80 is how often the truth fell inside the 80% range.")
    st.subheader("Citywide daily ARIMA")
    st.dataframe(pd.DataFrame(report("daily_arima")["scores"]).T.style.format("{:.3f}"))

    st.subheader("Category from place and time: the 2023 models, old and tuned settings")
    mr = report("models")
    mt = pd.DataFrame(mr["models"]).set_index(["model", "settings"])
    cols = ["accuracy", "balanced_accuracy", "top2_accuracy", "top3_accuracy", "macro_f1", "weighted_f1",
            "mcc", "roc_auc", "pr_auc", "log_loss", "brier", "ece", "train_seconds"]
    st.dataframe(mt[cols].style.format("{:.3f}", na_rep="-"))
    st.caption(f"Test period {mr['test_from']} to {mr['test_to']}, {mr['test_rows']:,} incidents. "
               "No incident code among the inputs: with it, the 2023 study reported up to 98.8%. "
               "Lower is better for log loss, Brier and calibration error (ECE).")
    which = st.selectbox("Model detail", list(mr["detail"]))
    d = mr["detail"][which]
    cm = np.array(d["confusion"], dtype=float)
    cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    st.plotly_chart(px.imshow(cm, x=mr["classes"], y=mr["classes"], text_auto=".2f", zmin=0, zmax=1,
                              color_continuous_scale="Oranges", aspect="auto",
                              labels=dict(x="Predicted", y="Actual", color="Share of actual")))
    st.dataframe(pd.DataFrame(d["per_class"]).T.style.format("{:.3f}").format("{:,.0f}", subset=["support"]))

with tab_what:
    st.write("If an incident is reported here at this time, which kind is it likely to be?")
    model, meta, profile = classifier()
    c1, c2, c3, c4 = st.columns(4)
    district = c1.selectbox("Police district", [d for d in meta["districts"] if d != "Out Of Sf"])
    in_d = profile[profile.district_code == meta["districts"].index(district)].sort_values("volume", ascending=False)
    rank = c2.selectbox("Area in district", range(min(10, len(in_d))),
                        format_func=lambda i: f"#{i + 1} busiest ({in_d.iloc[i].lat:.4f}, {in_d.iloc[i].lon:.4f})")
    date = c3.date_input("Date", pd.Timestamp(fc["forecast_week"].split("/")[0]))
    hour = c4.slider("Hour", 0, 23, 18)
    row = in_d.iloc[[rank]].assign(hour=hour, dow=date.weekday(), month=date.month, day=date.day)[meta["columns"]]
    prob = model.predict(row)[0]
    contrib = model.predict(row, pred_contrib=True)[0].reshape(len(meta["classes"]), -1)
    res = pd.DataFrame({"group": meta["classes"], "probability": prob}).sort_values("probability")
    st.plotly_chart(px.bar(res, x="probability", y="group", orientation="h"))
    best = int(np.argmax(prob))
    why = pd.Series(contrib[best][:-1], index=meta["columns"]).sort_values(key=abs, ascending=False).head(4)
    names = {c: f"past-year share of {c[4:]} here" for c in meta["columns"] if c.startswith("mix_")}
    names |= {"hour": "hour", "lat": "latitude", "lon": "longitude", "volume": "how busy the area is",
              "dow": "day of week", "day": "day of month", "month": "month", "district_code": "district"}
    st.write(f"Main influences on **{meta['classes'][best]}**: " + ", ".join(
        f"{names[k]} ({'raises' if v > 0 else 'lowers'})" for k, v in why.items()))
