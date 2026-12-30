"""Read-only tools over finished results. The MCP server, the analyst and the A2A agents all call these."""
import json

import h3
import numpy as np
import pandas as pd

from ..config import PROCESSED, REPORTS


def _json(name: str):
    path = REPORTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def _need(name: str) -> dict:
    data = _json(name)
    if data is None:
        raise FileNotFoundError(f"reports/{name}.json not found. Run ./run_all.sh or ./finish.sh first.")
    return data


def forecast_summary() -> dict:
    """Which week is forecast, which model serves it, and how it did against the best simple baseline."""
    fc = _need("forecast")
    served, base = fc["served_model"], fc["best_baseline"]
    s, b = fc["scores"][served], fc["scores"][base]
    return {"forecast_week": fc["forecast_week"], "served_model": served, "best_baseline": base,
            "test_from": fc["test_from"], "test_to": fc["test_to"], "cells": fc["cells"],
            "model_mae": s["mae"], "baseline_mae": b["mae"],
            "model_poisson_deviance": s["poisson_deviance"], "baseline_poisson_deviance": b["poisson_deviance"],
            "model_hit_rate": s["hit_rate"], "baseline_hit_rate": b["hit_rate"]}


def get_metrics(model: str | None = None) -> dict:
    """Forecast scores for one model, or the list of models when none is named."""
    scores = _need("forecast")["scores"]
    if model is None:
        return {"models": sorted(scores)}
    hit = {k.lower(): k for k in scores}.get(model.lower())
    if hit is None:
        raise ValueError(f"Unknown model {model!r}. Known: {sorted(scores)}")
    return {"model": hit, **{k: v for k, v in scores[hit].items() if not isinstance(v, (list, dict))}}


def classifier_metrics() -> dict:
    """Category-from-place-and-time results (the app model), without any leaked input."""
    return _need("classify")["scores"]


def stress_results() -> dict:
    """Pass/fail checks, or a clear 'not run' when python -m crimecast.stress has not been run."""
    data = _json("stress")
    if data is None:
        return {"status": "not run", "note": "Run `python -m crimecast.stress` after training finishes."}
    rows = data["checks"] if isinstance(data, dict) and "checks" in data else data
    failed = [r for r in rows if not r["passed"]]
    return {"status": "run", "total": len(rows), "failed": len(failed), "failures": failed}


def _next_week() -> pd.DataFrame:
    path = PROCESSED / "next_week.parquet"
    if not path.exists():
        raise FileNotFoundError("data/processed/next_week.parquet not found. Run the forecast first.")
    return pd.read_parquet(path)


def hotspots(top: int = 10, groups: list[str] | None = None) -> list[dict]:
    """The busiest map cells next week, with expected and usual counts."""
    nw = _next_week()
    if groups:
        known = set(nw.group.unique())
        bad = [g for g in groups if g not in known]
        if bad:
            raise ValueError(f"Unknown crime group {bad}. Known: {sorted(known)}")
        nw = nw[nw.group.isin(groups)]
    top = int(min(max(top, 1), 100))
    cells = nw.groupby("cell")[["expected", "usual"]].sum().nlargest(top, "expected").reset_index()
    out = []
    for r in cells.itertuples():
        lat, lon = h3.cell_to_latlng(r.cell)
        out.append({"cell": r.cell, "lat": round(lat, 5), "lon": round(lon, 5),
                    "expected": round(float(r.expected), 2), "usual": round(float(r.usual), 2),
                    "change": round(float(r.expected - r.usual), 2)})
    return out


def explain_cell(lat: float, lon: float) -> dict:
    """Why a place is forecast as it is: expected vs usual per crime group, and its history mix."""
    nw = _next_week()
    cell = h3.latlng_to_cell(lat, lon, 8)
    rows = nw[nw.cell == cell]
    if rows.empty:
        return {"cell": cell, "covered": False, "note": "No forecast for this cell (outside the study area or too few incidents)."}
    by_group = {r.group: {"expected": round(float(r.expected), 2), "usual": round(float(r.usual), 2)}
                for r in rows.itertuples()}
    total_e, total_u = float(rows.expected.sum()), float(rows.usual.sum())
    out = {"cell": cell, "covered": True, "expected": round(total_e, 2), "usual": round(total_u, 2),
           "change_pct": round(100 * (total_e - total_u) / total_u, 1) if total_u else None,
           "by_group": by_group}
    prof = PROCESSED / "cell_profile.parquet"
    if prof.exists():
        p = pd.read_parquet(prof)
        p = p[p.cell == cell]
        if len(p) and "district_code" in p:
            out["district_code"] = int(p.district_code.iloc[0])
    return out


def citywide_interval(level: float = 0.8) -> dict:
    """Split-conformal range for the citywide weekly total.

    Calibrated on the first half of the backtest year, checked on the second half, so the quoted
    coverage is measured and not assumed. The range is for the served model's weekly total.
    """
    if not 0.5 <= level < 1:
        raise ValueError("level must be between 0.5 and 1")
    path = REPORTS / "backtest_weekly.csv"
    if not path.exists():
        raise FileNotFoundError("reports/backtest_weekly.csv not found. Run the forecast first.")
    bt = pd.read_csv(path)
    model = _need("forecast")["served_model"]
    err = (bt["Actual"] - bt[model]).to_numpy()
    half = len(err) // 2
    cal, chk = np.abs(err[:half]), err[half:]
    k = int(np.ceil((len(cal) + 1) * level))
    q = float(np.sort(cal)[min(k, len(cal)) - 1])
    covered = float(np.mean(np.abs(chk) <= q))
    last = float(_next_week().expected.sum())
    return {"model": model, "level": level, "half_width": round(q, 1), "next_week_forecast": round(last, 1),
            "range": [round(last - q, 1), round(last + q, 1)],
            "measured_coverage_on_second_half": round(covered, 3), "weeks_calibration": half,
            "weeks_check": len(chk)}


def _registry():
    from . import briefing, guardrail, knowledge
    return {
        "forecast_summary": (forecast_summary, "Forecast week, serving model and its score against the best simple baseline.", {}),
        "get_metrics": (get_metrics, "Forecast scores for a named model; omit the name to list models.",
                        {"model": {"type": "string"}}),
        "classifier_metrics": (classifier_metrics, "Crime-category-from-place-and-time scores (no leaked inputs).", {}),
        "stress_results": (stress_results, "Pass/fail stress checks, or 'not run'.", {}),
        "hotspots": (hotspots, "Busiest map cells next week. Args: top (1-100), groups (list of crime groups).",
                     {"top": {"type": "integer"}, "groups": {"type": "array", "items": {"type": "string"}}}),
        "explain_cell": (explain_cell, "Expected vs usual incidents for the cell containing a latitude/longitude.",
                         {"lat": {"type": "number"}, "lon": {"type": "number"}}),
        "citywide_interval": (citywide_interval, "Conformal range for next week's citywide total, with measured coverage.",
                              {"level": {"type": "number"}}),
        "weekly_briefing": (lambda: briefing.build() | {"check": briefing.verify(*(lambda b: (b["text"], b["facts"]))(briefing.build()))},
                            "Plain-English weekly briefing; every number is checked against the data.", {}),
        "search_docs": (knowledge.search, "Search the README, CLAUDE.md, skill and audit notes. Args: query, k.",
                        {"query": {"type": "string"}, "k": {"type": "integer"}}),
        "guardrail_audit": (guardrail.audit, "Check feature lists and pass marks against the project's rules.", {}),
    }


REGISTRY = None


def registry() -> dict:
    """name -> (function, description, JSON-schema properties). Built on first use."""
    global REGISTRY
    if REGISTRY is None:
        REGISTRY = _registry()
    return REGISTRY


def call(name: str, **args):
    """Run a tool by name. Unknown names and bad arguments raise ValueError with a readable message."""
    reg = registry()
    if name not in reg:
        raise ValueError(f"Unknown tool {name!r}. Known: {sorted(reg)}")
    try:
        return reg[name][0](**args)
    except TypeError as e:
        raise ValueError(f"Bad arguments for {name}: {e}") from e
