"""Forecast next week's incidents per map cell and crime group, and backtest it honestly.

Every number for week t is computed from weeks before t. Models are refitted every 13 weeks
on past data only, and settings were fixed in advance rather than tuned on the test year.
"""
import argparse
import json
import subprocess
import sys

import h3
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import poisson

from .config import PROCESSED, REPORTS, load

LEVELS = np.arange(1, 20) / 20

TEST_WEEKS, REFIT_EVERY = 52, 13
TOP_SHARE = 0.05  # "patrol budget": share of cells flagged as hotspots
FEATURES = ["lag1", "lag2", "lag3", "lag4", "lag52", "mean4", "mean13", "mean52", "ewm",
            "ring_mean4", "city_lag1", "city_mean4", "woy", "lat", "lon", "group_code"]
PARAMS = dict(objective="poisson", learning_rate=0.03, num_leaves=31, min_data_in_leaf=200,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              verbosity=-1, seed=0)
ROUNDS = 600


def weekly_panel(incidents: pd.DataFrame, anchor: str) -> pd.DataFrame:
    """Counts with shape (week, (cell, group)). Only complete weeks are kept."""
    week = incidents.time.dt.to_period(anchor)
    full = (week.dt.start_time >= incidents.time.min().normalize()) & \
           (week.dt.end_time.dt.normalize() < incidents.time.max().normalize())
    d = incidents[full & incidents.cell.notna()].assign(week=week[full])
    wide = d.groupby(["week", "cell", "group"]).size().unstack(["cell", "group"])
    weeks = pd.period_range(d.week.min(), d.week.max(), freq=anchor)
    cols = pd.MultiIndex.from_product(
        [sorted(d.cell.unique()), sorted(d.group.unique())], names=["cell", "group"])
    return wide.reindex(index=weeks, columns=cols).fillna(0.0)


def features(wide: pd.DataFrame) -> pd.DataFrame:
    """One row per (week, series). The last row of `wide` may be an unknown future week (NaN)."""
    past = wide.shift(1)
    f = {f"lag{k}": wide.shift(k) for k in (1, 2, 3, 4, 52)}
    for n in (4, 13, 52):
        f[f"mean{n}"] = past.rolling(n, min_periods=n).mean()
    f["ewm"] = past.ewm(halflife=8, adjust=True).mean()

    cells = wide.columns.get_level_values("cell").unique()
    groups = wide.columns.get_level_values("group").unique()
    pos = {c: i for i, c in enumerate(cells)}
    adj = np.zeros((len(cells), len(cells)))
    for c in cells:
        near = [pos[n] for n in h3.grid_ring(c, 1) if n in pos]
        adj[pos[c], near] = 1 / max(len(near), 1)
    m4 = f["mean4"].to_numpy().reshape(len(wide), len(cells), len(groups))
    ring = np.einsum("ij,wjg->wig", adj, m4).reshape(len(wide), -1)
    f["ring_mean4"] = pd.DataFrame(ring, wide.index, wide.columns)

    city = wide.T.groupby(level="group").sum(min_count=1).T
    for name, table in [("city_lag1", city.shift(1)), ("city_mean4", city.shift(1).rolling(4).mean())]:
        f[name] = pd.DataFrame(table[wide.columns.get_level_values("group")].to_numpy(),
                               wide.index, wide.columns)

    long = pd.DataFrame({k: v.to_numpy().ravel() for k, v in f.items()})
    n_weeks, n_series = wide.shape
    long["week_idx"] = np.repeat(np.arange(n_weeks), n_series)
    long["series"] = np.tile(np.arange(n_series), n_weeks)
    long["woy"] = np.repeat(wide.index.end_time.isocalendar().week.to_numpy(int), n_series)
    ll = np.array([h3.cell_to_latlng(c) for c in wide.columns.get_level_values("cell")])
    long["lat"], long["lon"] = np.tile(ll[:, 0], n_weeks), np.tile(ll[:, 1], n_weeks)
    codes = pd.Categorical(wide.columns.get_level_values("group")).codes
    long["group_code"] = np.tile(codes, n_weeks)
    long["y"] = wide.to_numpy().ravel()
    return long


def fit(long: pd.DataFrame, upto: int, params: dict = PARAMS, rounds: int = ROUNDS) -> lgb.Booster:
    train = long[(long.week_idx >= 52) & (long.week_idx < upto)]
    data = lgb.Dataset(train[FEATURES], train.y, categorical_feature=["group_code"])
    return lgb.train(params, data, rounds)


def tune(long: pd.DataFrame, first_test: int, trials: int) -> tuple[dict, int]:
    """Search on the year before the test year; the test year is never looked at."""
    import optuna
    start = first_test - TEST_WEEKS
    train = long[(long.week_idx >= 52) & (long.week_idx < start)]
    valid = long[(long.week_idx >= start) & (long.week_idx < first_test)]
    data = lgb.Dataset(train[FEATURES], train.y, categorical_feature=["group_code"], free_raw_data=False)

    def objective(t):
        params = dict(PARAMS, objective=t.suggest_categorical("objective", ["poisson", "tweedie"]),
                      learning_rate=t.suggest_float("learning_rate", 0.01, 0.08, log=True),
                      num_leaves=t.suggest_int("num_leaves", 15, 127, log=True),
                      min_data_in_leaf=t.suggest_int("min_data_in_leaf", 50, 1000, log=True),
                      feature_fraction=t.suggest_float("feature_fraction", 0.6, 1.0),
                      lambda_l2=t.suggest_float("lambda_l2", 0.1, 20, log=True))
        model = lgb.train(params, data, 1500, valid_sets=[data.create_valid(valid[FEATURES], valid.y)],
                          callbacks=[lgb.early_stopping(50, verbose=False)])
        p = np.clip(model.predict(valid[FEATURES]), 1e-2, None)
        y = valid.y.to_numpy()
        t.set_user_attr("best", (params, model.best_iteration))
        return 2 * np.mean(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / p), 0) - (y - p))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(objective, n_trials=trials)
    return study.best_trial.user_attrs["best"]


def chronos(wide: pd.DataFrame, first: int) -> np.ndarray:
    """Chronos-2 forecasts for weeks first..end, plus the unknown next week (last row)."""
    counts, out = PROCESSED / "counts.npy", PROCESSED / "chronos.npy"
    np.save(counts, wide.to_numpy(dtype=np.float32))
    subprocess.run([sys.executable, "-m", "crimecast.chronos_stage", str(counts), str(out), str(first)],
                   check=True)
    return np.load(out)


def arima(wide: pd.DataFrame, first: int) -> np.ndarray:
    counts, out = PROCESSED / "counts.npy", PROCESSED / "arima.npy"
    np.save(counts, wide.to_numpy(dtype=np.float32))
    subprocess.run([sys.executable, "-m", "crimecast.arima_stage", str(counts), str(out), str(first)], check=True)
    return np.load(out)


def probabilistic(y: np.ndarray, q: np.ndarray) -> dict:
    """CRPS (from 19 quantiles) and coverage of the 80% range. y: (n,), q: (n, levels)."""
    diff = y[:, None] - q
    pinball = np.maximum(LEVELS * diff, (LEVELS - 1) * diff)
    return {"crps": float(2 * pinball.mean()), "coverage80": float(((y >= q[:, 1]) & (y <= q[:, 17])).mean()),
            "width80": float((q[:, 17] - q[:, 1]).mean())}


def scores(y: np.ndarray, p: np.ndarray, n_cells: int, scale: float = np.nan) -> dict:
    """y and p have shape (weeks, cells, groups). scale: in-training error of "same as last week"."""
    q = np.clip(p, 1e-2, None)
    dev = 2 * np.mean(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / q), 0) - (y - q))
    k = max(1, round(TOP_SHARE * n_cells))
    total_y, total_p = y.sum(axis=2), p.sum(axis=2)
    top = np.argsort(-total_p, axis=1, kind="stable")[:, :k]
    hit = np.take_along_axis(total_y, top, 1).sum() / total_y.sum()
    extra = {f"hit_rate_{int(s * 100)}pct": float(np.take_along_axis(
        total_y, np.argsort(-total_p, axis=1, kind="stable")[:, :max(1, round(s * n_cells))], 1).sum() / total_y.sum())
        for s in (0.02, 0.10)}
    mae = np.abs(y - p).mean()
    return {**extra, "rmse": float(np.sqrt(((y - p) ** 2).mean())), "wape": float(np.abs(y - p).sum() / y.sum()),
            "mase": float(mae / scale), "bias": float((p - y).mean()),
            "mae": float(mae), "poisson_deviance": float(dev),
            "city_mae": float(np.abs(total_y.sum(1) - total_p.sum(1)).mean()),
            "hit_rate": float(hit), "pai": float(hit / (k / n_cells))}


def paired_ci(y, a, b, seed=0, reps=4000, block=4):
    """95% interval for MAE(a) - MAE(b), resampling 4-week blocks."""
    diff = np.abs(y - a).mean(axis=(1, 2)) - np.abs(y - b).mean(axis=(1, 2))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(diff) - block + 1, size=(reps, len(diff) // block))
    means = diff[starts[..., None] + np.arange(block)].mean(axis=(1, 2))
    return [float(diff.mean()), float(np.quantile(means, .025)), float(np.quantile(means, .975))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-chronos", action="store_true", help="skip the pretrained model")
    ap.add_argument("--trials", type=int, default=25, help="tuning trials; 0 skips tuning")
    args = ap.parse_args()
    cfg = load()
    wide = weekly_panel(pd.read_parquet(PROCESSED / "current.parquet"), cfg["week_anchor"])
    n_weeks, n_series = wide.shape
    first_test = n_weeks - TEST_WEEKS
    # A cell counts as part of the study area only if it had incidents before the test year.
    seen = wide.iloc[:first_test].T.groupby(level="cell").sum().sum(axis=1)
    wide = wide[seen[seen > 0].index.tolist()]
    n_weeks, n_series = wide.shape
    cells = wide.columns.get_level_values("cell").unique()
    groups = wide.columns.get_level_values("group").unique()
    print(f"{n_weeks} weeks, {len(cells)} cells, {len(groups)} groups; test starts {wide.index[first_test]}")

    # Append one empty week so that the same code forecasts the real future.
    ahead = pd.DataFrame(np.nan, index=pd.PeriodIndex([wide.index[-1] + 1]), columns=wide.columns)
    wide_f = pd.concat([wide, ahead])
    long = features(wide_f)

    past = wide_f.shift(1)
    preds = {
        "Same as last week": past,
        "4-week average": past.rolling(4).mean(),
        "52-week average": past.rolling(52).mean(),
        "Weighted recent average": past.ewm(halflife=8).mean(),
    }
    preds = {k: v.to_numpy()[first_test:n_weeks] for k, v in preds.items()}

    gbm = np.zeros((TEST_WEEKS, n_series))
    for start in range(first_test, n_weeks, REFIT_EVERY):
        model = fit(long, start)
        block = long[(long.week_idx >= start) & (long.week_idx < min(start + REFIT_EVERY, n_weeks))]
        out = model.predict(block[FEATURES])
        gbm[start - first_test:start - first_test + len(out) // n_series] = out.reshape(-1, n_series)
        print(f"  LightGBM refit at {wide.index[start]}")
    preds["LightGBM"] = gbm

    tuned = None
    if args.trials:
        tuned = tune(long, first_test, args.trials)
        print(f"  tuned settings: {tuned}", flush=True)
        out = np.zeros_like(gbm)
        for start in range(first_test, n_weeks, REFIT_EVERY):
            model = fit(long, start, *tuned)
            block = long[(long.week_idx >= start) & (long.week_idx < min(start + REFIT_EVERY, n_weeks))]
            part = model.predict(block[FEATURES]).reshape(-1, n_series)
            out[start - first_test:start - first_test + len(part)] = part
        preds["LightGBM tuned"] = out
    preds["ARIMA(1,1,1)"] = arima(wide, first_test)[:-1]

    chronos_next = None
    quantiles = {}
    if not args.no_chronos:
        out = chronos(wide, first_test)
        # Averaging evenly spaced quantiles approximates the mean, which suits count metrics.
        mean = out.mean(axis=2)
        preds["Chronos-2"], chronos_next = mean[:-1], mean[-1]
        quantiles["Chronos-2"] = out[:-1].reshape(-1, len(LEVELS))
        best_gbm = preds.get("LightGBM tuned", gbm)
        preds["Ensemble"] = (preds["Chronos-2"] + best_gbm) / 2

    shape = (TEST_WEEKS, len(cells), len(groups))
    y = wide.to_numpy()[first_test:].reshape(shape)
    preds = {k: v.reshape(shape) for k, v in preds.items()}
    train_counts = wide.to_numpy()[:first_test]
    scale = float(np.abs(np.diff(train_counts, axis=0)).mean())
    table = {k: scores(y, v, len(cells), scale) for k, v in preds.items()}
    for name in [k for k in preds if k.startswith("LightGBM")]:
        quantiles[name] = poisson.ppf(LEVELS, preds[name].reshape(-1, 1))
    for name, q in quantiles.items():
        table[name].update(probabilistic(y.ravel(), q))
    baselines = list(table)[:4]
    best_base = min(baselines, key=lambda k: table[k]["poisson_deviance"])
    for name in table:
        if name not in baselines:
            table[name]["mae_vs_best_baseline"] = paired_ci(y, preds[name], preds[best_base])
    by_group = {g: {k: float(np.abs(y[:, :, i] - v[:, :, i]).mean()) for k, v in preds.items()}
                for i, g in enumerate(groups)}
    # The model served by the app: lowest deviance. Its choice is reported, not hidden.
    served = min((k for k in table if k not in baselines), key=lambda k: table[k]["poisson_deviance"])

    nxt = {}
    last_rows = long[long.week_idx == n_weeks][FEATURES]
    nxt["LightGBM"] = fit(long, n_weeks).predict(last_rows)
    if tuned:
        nxt["LightGBM tuned"] = fit(long, n_weeks, *tuned).predict(last_rows)
    if served == "ARIMA(1,1,1)":
        nxt[served] = np.load(PROCESSED / "arima.npy")[-1]
    if chronos_next is not None:
        nxt["Chronos-2"] = chronos_next
        nxt["Ensemble"] = (nxt["Chronos-2"] + nxt.get("LightGBM tuned", nxt["LightGBM"])) / 2
    out = wide.columns.to_frame(index=False)
    out["expected"] = nxt[served]
    out["usual"] = wide.iloc[-52:].mean().to_numpy()

    REPORTS.mkdir(exist_ok=True)
    out.to_parquet(PROCESSED / "next_week.parquet", index=False)
    actual_city = y.sum(axis=(1, 2))
    pd.DataFrame({"week_end": [str(w.end_time.date()) for w in wide.index[first_test:]], "Actual": actual_city,
                  **{k: v.sum(axis=(1, 2)) for k, v in preds.items()}}
                 ).to_csv(REPORTS / "backtest_weekly.csv", index=False)
    meta = {"test_weeks": TEST_WEEKS, "test_from": str(wide.index[first_test].start_time.date()),
            "test_to": str(wide.index[-1].end_time.date()), "cells": len(cells), "groups": list(groups),
            "top_share": TOP_SHARE, "best_baseline": best_base, "served_model": served,
            "forecast_week": str(ahead.index[0]), "tuned": tuned, "scores": table, "mae_by_group": by_group}
    (REPORTS / "forecast.json").write_text(json.dumps(meta, indent=2))
    print(pd.DataFrame(table).T.to_string())


if __name__ == "__main__":
    main()
