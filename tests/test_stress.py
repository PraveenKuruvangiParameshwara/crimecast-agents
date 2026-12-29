"""Stress tests: hostile input, scale, and an end-to-end run of pipeline and app on a made-up city."""
import os
import subprocess
import sys
import time
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import pytest

from crimecast.config import load
from crimecast.forecast import features, weekly_panel
from crimecast.prepare import clean

ROOT = Path(__file__).resolve().parents[1]


def raw_rows(**over):
    row = {"incident_datetime": "2024-01-01T10:00:00.000", "incident_number": "1", "incident_category": "Assault",
           "police_district": "Central", "latitude": "37.78", "longitude": "-122.41"}
    return pd.DataFrame([row | over])


@pytest.mark.parametrize("over", [
    {"latitude": "90", "longitude": "-120.5"}, {"latitude": None, "longitude": None},
    {"latitude": "abc"}, {"police_district": None}, {"incident_category": "Something New"}])
def test_bad_values_are_kept_safely(over):
    cfg = load()
    out = clean(raw_rows(**over), cfg["sources"][0]["columns"], cfg)
    assert len(out) == 1
    if "latitude" in over:
        assert out.cell.isna().all()


def test_unreadable_time_and_empty_input_do_not_crash():
    cfg = load()
    cols = cfg["sources"][0]["columns"]
    assert len(clean(raw_rows(incident_datetime="not a date"), cols, cfg)) == 0
    assert len(clean(raw_rows().iloc[:0], cols, cfg)) == 0


def test_a_million_incidents_become_features_quickly():
    rng = np.random.default_rng(0)
    cells = list(h3.grid_disk(h3.latlng_to_cell(37.77, -122.42, 8), 7))
    df = pd.DataFrame({
        "time": pd.Timestamp("2018-01-01") + pd.to_timedelta(rng.integers(0, 3200 * 1440, 1_000_000), unit="min"),
        "group": rng.choice(list("ABCDEFGH"), 1_000_000), "cell": rng.choice(cells, 1_000_000)})
    start = time.time()
    features(weekly_panel(df, "W-SUN"))
    assert time.time() - start < 120


@pytest.fixture(scope="module")
def city(tmp_path_factory):
    """Run the real pipeline on a small invented city, in a scratch folder."""
    root = tmp_path_factory.mktemp("city")
    out = root / "data/processed"
    out.mkdir(parents=True)
    rng = np.random.default_rng(0)
    cells = list(h3.grid_disk(h3.latlng_to_cell(37.77, -122.42, 8), 1))
    groups = ["Theft", "Violent", "Vehicle", "Drugs", "Other"]
    for name, start, days, n in [("current", "2021-01-01", 1500, 40_000), ("historical", "2015-01-01", 2200, 5_000)]:
        cell = rng.choice(cells, n)
        where = np.array([h3.cell_to_latlng(c) for c in cell])
        frame = pd.DataFrame({
            "time": pd.Timestamp(start) + pd.to_timedelta(rng.integers(0, days * 1440, n), unit="min"),
            "group": rng.choice(groups, n, p=[.4, .2, .15, .1, .15]), "incident_id": np.arange(n).astype(str),
            "district": rng.choice(["Central", "Mission"], n), "lat": where[:, 0], "lon": where[:, 1], "cell": cell,
        })
        # An area with no earlier incidents has no crime-mix history (missing values).
        new = h3.latlng_to_cell(37.80, -122.40, 8)
        lat, lon = h3.cell_to_latlng(new)
        frame.loc[0, ["time", "lat", "lon", "cell"]] = [pd.Timestamp(start) + pd.Timedelta(days=500), lat, lon, new]
        frame.to_parquet(out / f"{name}.parquet", index=False)
    env = os.environ | {"CRIMECAST_ROOT": str(root), "OMP_NUM_THREADS": "2"}
    for step in (["forecast", "--no-chronos", "--trials", "1"], ["arima_stage"], ["classify"],
                 ["zoo", "knn", "--trials", "1"], ["zoo", "ann", "--trials", "1"],
                 ["zoo", "lightgbm", "--trials", "1"], ["evaluate"], ["stress"]):
        done = subprocess.run([sys.executable, "-m", f"crimecast.{step[0]}", *step[1:]], env=env,
                              capture_output=True, text=True, timeout=900)
        assert done.returncode == 0, f"{step}: {done.stderr[-2000:]}"
    return root


def app_for(root, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import crimecast.config as config
    monkeypatch.syspath_prepend(str(ROOT / "app"))
    monkeypatch.setattr(config, "PROCESSED", root / "data/processed")
    monkeypatch.setattr(config, "REPORTS", root / "reports")
    sys.modules.pop("scorecard", None)
    return AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=120)


def every_guide_topic(at):
    import howitworks
    for topic in howitworks.SECTIONS:
        at.session_state["how_view"] = topic
        at.run()
        assert not at.exception, topic


def test_app_says_so_when_results_are_missing(tmp_path, monkeypatch):
    at = app_for(tmp_path, monkeypatch).run()
    assert not at.exception and "not ready" in at.info[0].value
    every_guide_topic(at)


def test_every_screen_and_button_works(city, monkeypatch):
    at = app_for(city, monkeypatch).run()
    assert not at.exception
    every_guide_topic(at)
    for view in ["Classifiers", "Forecasting", "Pass / fail", "Stress tests"]:
        at.session_state["sc_view"] = view
        at.run()
        assert not at.exception, view
        if view in ("Classifiers", "Forecasting"):
            import scorecard
            catalogue = scorecard.CLASS_METRICS if view == "Classifiers" else scorecard.FORECAST_METRICS
            for metric in catalogue:
                at.session_state[f"sc_{view}"] = metric
                at.run()
                assert not at.exception, metric


def test_app_survives_empty_and_extreme_choices(city, monkeypatch):
    at = app_for(city, monkeypatch).run()
    at.multiselect(key="nw_groups").set_value([]).run()
    assert not at.exception
    at.multiselect(key="ex_groups").set_value(["Drugs"]).run()
    for hour in (0, 23):
        at.slider[0].set_value(hour).run()
        assert not at.exception
