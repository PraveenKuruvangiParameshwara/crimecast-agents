"""The How it works tab: a beginner's guide to the app. Needs no trained results."""
import json
from pathlib import Path

import streamlit as st

from crimecast import config

VIDEO = Path(__file__).with_name("how_it_works.mp4")
SECTIONS = ["Watch", "Start here", "Architecture", "Flowcharts", "Models", "Methods", "Metrics", "Glossary"]

# Shared look for the diagrams. Box text and fill are fixed, so they read in light and dark themes.
STYLE = """
  bgcolor="transparent"; nodesep=0.25; ranksep=0.35;
  node [shape=box, style="rounded,filled", fillcolor="#fff4e6", color="#d9480f", fontcolor="#212529",
        fontname="Helvetica", fontsize=11, margin="0.15,0.08"];
  edge [color="#868e96", fontcolor="#868e96", fontname="Helvetica", fontsize=10];
"""

ARCHITECTURE = """
  api [label="DataSF open data\\npublic police incident reports", fillcolor="#e7f5ff", color="#1971c2"];
  get [label="1. Download\\ndownload.py"];
  clean [label="2. Clean and group\\nprepare.py"];
  fc [label="3a. Weekly forecast\\nforecast.py, arima_stage.py,\\nchronos_stage.py"];
  cl [label="3b. Crime type\\nclassify.py, zoo.py"];
  ev [label="4. Score and stress test\\nevaluate.py, stress.py"];
  out [label="Saved results\\nreports/ and data/processed/", fillcolor="#f1f3f5", color="#495057"];
  app [label="5. This web app\\napp.py (Streamlit)", fillcolor="#ebfbee", color="#2f9e44"];
  you [label="You", shape=ellipse, fillcolor="#ebfbee", color="#2f9e44"];
  api -> get -> clean;
  clean -> fc; clean -> cl;
  fc -> ev; cl -> ev;
  fc -> out; cl -> out; ev -> out;
  out -> app -> you;
"""

FORECAST_FLOW = """
  a [label="Incident reports"];
  b [label="Put each one in a map hexagon (about 0.7 km²)\\nand a crime group"];
  c [label="Count per hexagon, group and week"];
  d [label="Build clues from EARLIER weeks only\\nlast weeks, averages, neighbours, season"];
  e [label="Several models each predict the next week"];
  f [label="Backtest: replay the latest 52 weeks\\nand compare with what happened"];
  g [label="Report whether each beats a simple average"];
  h [label="Show the best advanced model in the Next week tab"];
  a -> b -> c -> d -> e -> f -> g -> h;
"""

TYPE_FLOW = """
  a [label="You choose district, area, date and hour"];
  b [label="Add the area's crime mix\\nfrom the previous 12 months"];
  c [label="LightGBM: many small decision trees add up their scores"];
  d [label="A probability for each of the 8 crime types"];
  e [label="Chart, plus what pushed the answer up or down"];
  a -> b -> c -> d -> e;
"""

FORECASTERS = [
    ("Same as last week", "Baseline", "Next week repeats this week.", "The lowest bar to clear."),
    ("4-week / 52-week average", "Baseline", "Average of recent weeks.", "Smooths out lucky and unlucky weeks."),
    ("Weighted recent average", "Baseline", "An average where newer weeks count more.",
     "Very hard to beat, so it is the yardstick."),
    ("ARIMA", "Classic statistics", "Predicts from the series' own past values and past mistakes.",
     "Used in the original study."),
    ("LightGBM", "Machine learning", "Adds many small decision trees, each fixing earlier errors.",
     "Learns from all areas at once."),
    ("Chronos-2", "Pretrained AI", "A large model already trained on many time series.",
     "Forecasts without being trained on this data."),
    ("Ensemble", "Combination", "Average of tuned LightGBM and Chronos-2.", "Two views often beat one."),
]
CLASSIFIERS = [
    ("Random Forest", "Many decision trees, each on a random sample, then vote.",
     "Asking a crowd instead of one person."),
    ("K-Nearest Neighbours", "Looks at the most similar past incidents and counts their types.",
     "\"What usually happened in cases like this?\""),
    ("ANN (neural network)", "Layers of simple units whose weights are learned.",
     "Learning by correcting mistakes many times."),
    ("TabNet", "A neural network for tables that picks which columns to look at, step by step.",
     "Reading the important boxes of a form first."),
    ("LightGBM", "Trees built one after another, each fixing the last one's errors.",
     "Revising an answer again and again. Used by this app."),
]


def _diagram(body, across=False):
    st.graphviz_chart("digraph {" + ("rankdir=LR;" if across else "") + STYLE + body + "}")


def _table(columns, rows):
    st.table([dict(zip(columns, r)) for r in rows])


def _read(name):
    f = config.REPORTS / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def _watch():
    st.subheader("Video guide")
    if not VIDEO.exists():
        st.info("The video has not been built yet. See tools/make_video.py.")
        return
    info = json.loads(VIDEO.with_suffix(".json").read_text())
    starts = {c["title"]: c["start"] for c in info["chapters"]}
    st.markdown("1. Press **play** on the video, and turn your sound on. Captions are shown on screen.\n"
                "2. To jump to a part, press its button below the video.\n"
                "3. Use the full-screen control on the video to read the diagrams more easily.\n"
                "4. Then try each step yourself in the tabs at the top of this page.\n"
                "5. For the diagrams as still pictures, choose **Architecture** or **Flowcharts** above.")
    slot = st.container()
    chapter = st.pills("Jump to", list(starts), key="how_chapter",
                       format_func=lambda c: f"{c} ({starts[c] // 60}:{starts[c] % 60:02d})")
    slot.video(str(VIDEO), start_time=starts.get(chapter, 0), autoplay=chapter is not None)
    st.caption(f"{info['seconds'] // 60} min {info['seconds'] % 60} s. The voice is computer-generated, and the "
               "screenshots and numbers are from when the video was built.")


def _start():
    st.subheader("What does this app do?")
    st.markdown("It answers two questions about crime **reports** in San Francisco:\n"
                "1. **How many** incidents are likely in each part of the city next week?\n"
                "2. **Which type** is an incident likely to be, given only where and when?")
    st.info("**Think of a weather forecast.** It cannot say which drop will fall on you, but it can say where "
            "rain is likely. This app works the same way: it is about places and times, never about people.")
    st.subheader("Try it in five steps")
    st.markdown("1. **Next week**: find the darkest hexagons. Those areas are expected to be busiest.\n"
                "2. **Explore**: pick a district and a crime group, and see which hours are busiest.\n"
                "3. **Long-term trends**: see how each type changed since 2003.\n"
                "4. **Where and when**: choose a place and hour, then change the hour and watch the answer move.\n"
                "5. **Scorecard**: press a metric button to see how trustworthy each model is.")
    st.caption("Full tables has every number behind the Scorecard.")
    st.subheader("What the results say")
    fc, cl = _read("forecast"), _read("classify")
    if fc:
        best, base = fc["scores"][fc["served_model"]], fc["scores"][fc["best_baseline"]]
        st.markdown(f"- **Forecasting:** the model in use ({fc['served_model']}) misses by {best['mae']:.3f} "
                    f"incidents per area, type and week. A simple method ({fc['best_baseline'].lower()}) misses "
                    f"by {base['mae']:.3f}. Fancy models help only a little.")
    if cl:
        guess, model = cl["scores"].values()
        st.markdown(f"- **Crime type:** right {model['accuracy']:.0%} of the time, against {guess['accuracy']:.0%} "
                    f"for always guessing the most common type. The right type is in the top three "
                    f"{model['top3_accuracy']:.0%} of the time.")
    if not (fc or cl):
        st.write("No results yet. They appear here after training.")
    st.warning("Data shows what was **reported**, which depends on what people report and where police look. "
               "Do not use it to judge a person or a neighbourhood.")


def _architecture():
    st.subheader("The parts and how they connect")
    st.write("Training is slow, so it runs once and saves its results. The app only reads them, so it is quick.")
    _diagram(ARCHITECTURE)
    st.subheader("Tools used")
    _table(["Tool", "Job"], [
        ("Python", "The language everything is written in"),
        ("pandas, NumPy", "Tables and arithmetic"),
        ("H3", "Splits the map into equal hexagons"),
        ("LightGBM, scikit-learn, PyTorch, statsmodels", "The models"),
        ("Optuna", "Searches for good model settings"),
        ("Streamlit, Plotly, pydeck", "This web page, its charts and maps"),
    ])


def _flowcharts():
    st.subheader("How the weekly forecast is made")
    _diagram(FORECAST_FLOW)
    st.subheader("How \"Where and when\" answers you")
    _diagram(TYPE_FLOW)


def _models():
    st.write("A **model** is a rule learned from past examples. A **baseline** is a very simple rule. "
             "A clever model is only worth using if it beats the baseline.")
    st.subheader("Forecasting: how many next week?")
    _table(["Model", "Kind", "How it works", "Why it is here"], FORECASTERS)
    st.subheader("Classifying: which type?")
    _table(["Model", "How it works", "Easy picture"], CLASSIFIERS)
    st.caption("Each is run twice: with the 2023 study's settings, and tuned.")


def _methods():
    st.subheader("From raw reports to clean data")
    st.markdown("- Drop records that are not crimes, such as lost property.\n"
                "- Merge many category names into 8 groups: Theft, Vehicle, Burglary, Violent, Property damage, "
                "Drugs, Fraud and Other.\n"
                "- Count an incident once per group, even if it has several offence codes.\n"
                "- Place each location in an H3 hexagon.")
    st.subheader("Features: the clues a model sees")
    _table(["Task", "Clues"], [
        ("Forecasting", "Counts 1 to 4 weeks and 1 year ago, recent averages, neighbouring hexagons, "
                        "citywide level, week of the year, location, crime group"),
        ("Crime type", "Hour, day, month, location, district, and the area's crime mix over the previous 12 months"),
    ])
    st.subheader("Testing honestly")
    st.write("Models learn from the past and are tested on a later period they never saw, like an exam with "
             "new questions.")
    _diagram("""a [label="Train\\nolder data: learn"]; b [label="Validate\\nnext period: choose settings"];
                c [label="Test\\nlatest year: final score", fillcolor="#ebfbee", color="#2f9e44"];
                a -> b -> c;""", across=True)
    st.subheader("Leakage: the most important lesson")
    st.error("**Leakage** is when a model is given the answer by accident. An incident code already says what "
             "the crime was. With it, the 2023 study reported up to 98.8% accuracy. A plain lookup table on that "
             "code scores over 99% with no learning at all. This app never uses the code, description, "
             "subcategory or resolution, so its scores are lower and real.")
    st.subheader("Other methods")
    _table(["Method", "Meaning"], [
        ("Backtesting", "Replay the past week by week, predicting each one before looking at it"),
        ("Tuning", "Try many settings and keep the best on the validation period"),
        ("Calibration", "Adjust probabilities so that \"70% sure\" is right about 70% of the time"),
        ("Stress testing", "Feed in a wrong hour or a fuzzy location and check the answer holds up"),
        ("Explanations", "Show which clues raised or lowered a prediction"),
    ])


def _metrics():
    from scorecard import CLASS_METRICS, FORECAST_METRICS
    st.write("A **metric** is a score. No single one tells the whole story.")
    st.subheader("Worked example")
    st.markdown("An area had **10, 4 and 7** incidents in three weeks. A model predicted **8, 5 and 7**.\n\n"
                "The misses are 2, 1 and 0, so **MAE** (mean absolute error) = (2 + 1 + 0) / 3 = **1.0**. "
                "On average it is off by one incident.")
    st.markdown("For crime type: if 100 incidents are guessed and 38 are right, **accuracy** is **38%**. "
                "Whether that is good depends on the baseline.")
    for title, catalogue in [("Crime type scores", CLASS_METRICS), ("Forecast scores", FORECAST_METRICS)]:
        st.subheader(title)
        _table(["Metric", "Meaning", "Better when"],
               [(name, meaning, "Higher" if higher else "Lower")
                for name, (_, higher, meaning) in catalogue.items()])


def _glossary():
    _table(["Word", "Plain meaning"], [
        ("Incident", "One event reported to police"),
        ("Hexagon / cell", "One small area of the map"),
        ("Hotspot", "An area expected to be among the busiest"),
        ("Feature", "A clue given to a model"),
        ("Training", "Learning from past examples"),
        ("Prediction", "The model's best estimate"),
        ("Baseline", "A simple method that others must beat"),
        ("Overfitting", "Memorising old data and failing on new data"),
        ("Probability", "How likely, from 0% to 100%"),
        ("Confusion matrix", "A table of what was guessed against what was true"),
    ])
    st.subheader("Run it yourself")
    st.code("source .venv/bin/activate\n"
            "streamlit run app/app.py --server.port 8502    # open the app\n"
            "./finish.sh                                    # resume unfinished training\n"
            "pytest -q                                      # run the tests", language="bash")
    st.caption("Run these in the project folder. First-time setup is in README.md.")


def render():
    view = st.segmented_control("Topic", SECTIONS, default=SECTIONS[0], key="how_view") or SECTIONS[0]
    dict(zip(SECTIONS, [_watch, _start, _architecture, _flowcharts, _models, _methods, _metrics, _glossary]))[view]()
