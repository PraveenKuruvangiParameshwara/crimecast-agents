import numpy as np
import pandas as pd
import h3

from crimecast.classify import add_features
from crimecast.config import load
from crimecast.forecast import FEATURES, features, scores, weekly_panel
from crimecast.prepare import clean, group_of


def incidents(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    center = h3.latlng_to_cell(37.77, -122.42, 8)
    cells = list(h3.grid_disk(center, 1))
    return pd.DataFrame({
        "time": pd.Timestamp("2022-01-01") + pd.to_timedelta(rng.integers(0, 900 * 24 * 60, n), unit="min"),
        "group": rng.choice(["Theft", "Violent"], n), "cell": rng.choice(cells, n)})


def test_forecast_features_never_see_the_future():
    wide = weekly_panel(incidents(), "W-SUN")
    t = len(wide) - 20
    changed = wide.copy()
    changed.iloc[t:] = 999.0
    a, b = features(wide), features(changed)
    pd.testing.assert_frame_equal(a[a.week_idx <= t][FEATURES], b[b.week_idx <= t][FEATURES])


def test_classifier_history_ignores_current_and_later_months():
    df = incidents()
    cut = pd.Timestamp("2023-06-01")
    changed = df.copy()
    changed.loc[changed.time >= cut, "group"] = "Violent"
    classes = ["Theft", "Violent"]
    cols = ["mix_Theft", "mix_Violent", "volume"]
    a, b = add_features(df, classes), add_features(changed, classes)
    keep = df.time < cut + pd.offsets.MonthBegin(1)
    pd.testing.assert_frame_equal(a.loc[keep, cols], b.loc[keep, cols])


def test_only_complete_weeks_are_counted():
    wide = weekly_panel(incidents(), "W-SUN")
    last = incidents().time.max()
    assert wide.index[-1].end_time < last.normalize() + pd.Timedelta(days=1)
    assert wide.index[0].start_time >= incidents().time.min().normalize()


def test_grouping_drops_non_crime_and_merges_spellings():
    out = group_of(pd.Series(["Larceny Theft", "Non-Criminal", "Drug Violation", "Warrant", None]), load())
    assert out.tolist()[0] == "Theft" and out.tolist()[2:4] == ["Drugs", "Other"]
    assert out.isna().tolist() == [False, True, False, False, True]


def test_one_incident_counts_once_per_group():
    raw = pd.DataFrame({"incident_datetime": ["2024-01-01T10:00:00.000"] * 3, "incident_number": ["1"] * 3,
                        "incident_category": ["Assault", "Robbery", "Burglary"], "police_district": ["Central"] * 3,
                        "latitude": ["37.78"] * 3, "longitude": ["-122.41"] * 3})
    cfg = load()
    out = clean(raw, cfg["sources"][0]["columns"], cfg)
    assert sorted(out.group) == ["Burglary", "Violent"]


def test_perfect_forecast_scores_zero_error():
    y = np.random.default_rng(0).poisson(3, (5, 40, 2)).astype(float)
    s = scores(y, y, 40)
    assert s["mae"] == 0 and s["pai"] > 1
