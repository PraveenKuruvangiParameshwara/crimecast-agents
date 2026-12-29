"""The Scorecard tab: pick a metric with a button, see every model and the pass/fail checks."""
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from crimecast.config import REPORTS

# label: (column, higher is better, plain-English meaning)
CLASS_METRICS = {
    "Accuracy": ("accuracy", True, "Share of incidents whose type was guessed correctly."),
    "Balanced accuracy": ("balanced_accuracy", True, "Accuracy with rare types weighted the same as common ones."),
    "Top-3": ("top3_accuracy", True, "The right type was among the three most likely."),
    "Macro F1": ("macro_f1", True, "Precision and recall, averaged equally over types."),
    "MCC": ("mcc", True, "Agreement beyond chance: 0 is guessing, 1 is perfect."),
    "ROC AUC": ("roc_auc", True, "How well types are ranked: 0.5 is guessing."),
    "PR AUC": ("pr_auc", True, "Precision across recall levels, useful for rare types."),
    "Log loss": ("log_loss", False, "Penalty for confident wrong probabilities."),
    "Brier": ("brier", False, "Squared error of the probabilities."),
    "Calibration error": ("ece", False, "Gap between stated confidence and how often it is right."),
}
FORECAST_METRICS = {
    "MAE": ("mae", False, "Average miss, in incidents per area, type and week."),
    "RMSE": ("rmse", False, "Like MAE but punishes large misses more."),
    "MASE": ("mase", False, "Below 1 beats repeating last week."),
    "Poisson deviance": ("poisson_deviance", False, "Fit quality suited to counts."),
    "CRPS": ("crps", False, "Scores the whole forecast range, where a model gives one."),
    "Hotspot hit rate": ("hit_rate", True, "Share of incidents that fell in the flagged 5% of areas."),
    "PAI": ("pai", True, "How many times denser flagged areas are than average."),
}


def _read(name):
    f = REPORTS / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def _chart(df, column, higher):
    df = df.dropna(subset=[column]).sort_values(column, ascending=higher)
    best = df[column].max() if higher else df[column].min()
    df = df.assign(rank=["Best" if v == best else "Other" for v in df[column]])
    fig = px.bar(df, x=column, y="name", orientation="h", color="rank", text_auto=".3f",
                 color_discrete_map={"Best": "#d9480f", "Other": "#adb5bd"},
                 category_orders={"name": df.name.tolist()[::-1]})
    fig.update_layout(showlegend=False, yaxis_title="", xaxis_title="", height=80 + 34 * len(df))
    st.plotly_chart(fig)


def render():
    stress = _read("stress")
    if stress:
        checks = pd.DataFrame(stress["checks"])
        a, b, c = st.columns(3)
        a.metric("Checks passed", f"{checks.passed.sum()} of {len(checks)}")
        b.metric("Checks failed", int((~checks.passed).sum()))
        fc = _read("forecast")
        c.metric("Forecast model in use", fc["served_model"])
    view = st.segmented_control("View", ["Classifiers", "Forecasting", "Pass / fail", "Stress tests"],
                                default="Classifiers", key="sc_view") or "Classifiers"

    if view in ("Classifiers", "Forecasting"):
        catalogue = CLASS_METRICS if view == "Classifiers" else FORECAST_METRICS
        label = st.pills("Metric", list(catalogue), default=list(catalogue)[0], key=f"sc_{view}") \
            or list(catalogue)[0]
        column, higher, meaning = catalogue[label]
        st.caption(f"{meaning} {'Higher' if higher else 'Lower'} is better.")
        if view == "Classifiers":
            df = pd.DataFrame(_read("models")["models"])
            df["name"] = df.model + df.settings.map({"-": ""}).fillna(" (" + df.settings + ")")
        else:
            df = pd.DataFrame(_read("forecast")["scores"]).T.rename_axis("name").reset_index()
        if column in df:
            df[column] = df[column].astype(float)
            _chart(df, column, higher)
        else:
            st.info("This measure was not recorded in this run.")
    elif not stress:
        st.info("Run `python -m crimecast.stress` to fill this in.")
    elif view == "Pass / fail":
        only = st.toggle("Show failures only", key="sc_fail")
        show = checks[~checks.passed] if only else checks
        show = show.assign(result=show.passed.map({True: "✅ Pass", False: "❌ Fail"}))
        st.dataframe(show[["result", "area", "check", "value", "target"]], hide_index=True,
                     column_config={"value": st.column_config.NumberColumn(format="%.3f")})
    else:
        st.subheader("Inputs deliberately disturbed")
        st.dataframe(pd.DataFrame(stress["robustness"]), hide_index=True)
        by = st.radio("Stability of accuracy by", ["month", "district"], horizontal=True, key="sc_by")
        df = pd.DataFrame(stress["stability"][by]).sort_index()
        st.plotly_chart(px.line(df, markers=True, labels=dict(index=by, value="accuracy", variable="model")))
