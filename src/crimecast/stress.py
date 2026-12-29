"""Stress the trained models and check them against pass marks fixed before any results existed.

Run after run_all.sh:  python -m crimecast.stress
"""
import json
import time

import numpy as np
import pandas as pd

from .config import PROCESSED, REPORTS

# Pass marks. Change them only with a reason you would be happy to print in a paper.
MAX_ECE = 0.03              # calibration error of a tuned classifier
COVERAGE80 = (0.75, 0.95)   # truth inside the 80% forecast range (counts are discrete, so a wide band)
MAX_ACCURACY_DROP = 0.03    # classifier accuracy lost when inputs are slightly wrong
MAX_P95_MS = 200            # one what-if prediction in the app


def check(area, name, value, target, passed):
    return {"area": area, "check": name, "value": value, "target": target, "passed": bool(passed)}


def classifier_checks(models: dict) -> list:
    rows = models["models"]
    base = rows[0]
    out = []
    for r in rows[1:]:
        if r["settings"] != "tuned":
            continue
        m = r["model"]
        out += [check("Classifiers", f"{m}: log loss beats baseline", r["log_loss"],
                      f"< {base['log_loss']:.3f}", r["log_loss"] < base["log_loss"]),
                check("Classifiers", f"{m}: accuracy interval above baseline", r["accuracy_ci"][0],
                      f"> {base['accuracy']:.3f}", r["accuracy_ci"][0] > base["accuracy"]),
                check("Classifiers", f"{m}: calibration error", r["ece"], f"<= {MAX_ECE}", r["ece"] <= MAX_ECE)]
    return out


def forecast_checks(fc: dict) -> list:
    name = fc["served_model"]
    s, base = fc["scores"][name], fc["scores"][fc["best_baseline"]]
    _, low, high = s["mae_vs_best_baseline"]
    out = [check("Forecast", f"{name}: deviance beats {fc['best_baseline']}", s["poisson_deviance"],
                 f"< {base['poisson_deviance']:.3f}", s["poisson_deviance"] < base["poisson_deviance"]),
           check("Forecast", f"{name}: error gain is beyond chance (upper 95% limit)", high, "< 0", high < 0),
           check("Forecast", f"{name}: better than repeating last week (MASE)", s["mase"], "< 1", s["mase"] < 1),
           check("Forecast", f"{name}: hotspots no worse than {fc['best_baseline']}", s["hit_rate"],
                 f">= {base['hit_rate']:.3f}", s["hit_rate"] >= base["hit_rate"])]
    if "coverage80" in s:
        lo, hi = COVERAGE80
        out.append(check("Forecast", f"{name}: 80% range coverage", s["coverage80"], f"{lo} to {hi}",
                         lo <= s["coverage80"] <= hi))
    for group, errors in fc["mae_by_group"].items():
        limit = errors[fc["best_baseline"]] * 1.02
        out.append(check("Forecast by crime group", f"{group}: within 2% of the baseline or better",
                         errors[name], f"<= {limit:.3f}", errors[name] <= limit))
    return out


def stability(models: dict, test: pd.DataFrame) -> dict:
    """Accuracy of each tuned classifier by month and district, from its saved predictions."""
    files = {"Random Forest": "rf", "K-Nearest Neighbours": "knn", "Neural network (ANN)": "ann",
             "TabNet": "tabnet", "LightGBM": "lightgbm"}
    month = test.time.dt.to_period("M").astype(str).to_numpy()
    district = test.district.fillna("Unknown").to_numpy()
    out = {"month": {}, "district": {}}
    for label, key in files.items():
        f = PROCESSED / f"pred_{key}_tuned.npz"
        if not f.exists():
            continue
        z = np.load(f)
        hit = pd.Series(z["test"].argmax(1) == z["y_test"])
        out["month"][label] = hit.groupby(month).mean().round(4).to_dict()
        counts = pd.Series(district).value_counts()
        by = hit.groupby(district).mean()
        out["district"][label] = by[by.index.isin(counts[counts >= 200].index)].round(4).to_dict()
    return out


def robustness(test: pd.DataFrame, cols: list) -> tuple[list, list]:
    """Disturb the app's classifier: wrong hour, fuzzy location, missing values; and time it."""
    import lightgbm as lgb
    model = lgb.Booster(model_file=str(PROCESSED / "classifier.txt"))
    rng = np.random.default_rng(0)
    sample = test.sample(min(20_000, len(test)), random_state=0)
    X, y = sample[cols], sample.y.to_numpy()

    def acc(Z):
        return float((model.predict(Z).argmax(1) == y).mean())

    cases = {
        "Unchanged": X,
        "Hour off by one": X.assign(hour=(X.hour + rng.choice([-1, 1], len(X))) % 24),
        "Location off by about 100 m": X.assign(lat=X.lat + rng.normal(0, 0.0009, len(X)),
                                                lon=X.lon + rng.normal(0, 0.0011, len(X))),
        "District missing": X.assign(district_code=-1),
        "Area history missing": X.assign(**{c: np.nan for c in cols if c.startswith("mix_") or c == "volume"}),
    }
    results = [{"case": k, "accuracy": acc(v)} for k, v in cases.items()]
    clean = results[0]["accuracy"]
    checks = [check("Robustness", f"{r['case']}: accuracy lost", clean - r["accuracy"],
                    f"<= {MAX_ACCURACY_DROP}", clean - r["accuracy"] <= MAX_ACCURACY_DROP) for r in results[1:3]]
    times = []
    for i in range(200):
        start = time.perf_counter()
        model.predict(X.iloc[[i]])
        times.append((time.perf_counter() - start) * 1000)
    p95 = float(np.percentile(times, 95))
    checks.append(check("Speed", "One prediction, 95th percentile (ms)", p95, f"<= {MAX_P95_MS}", p95 <= MAX_P95_MS))
    return results, checks


def main() -> None:
    from .classify import prepare_splits
    models = json.loads((REPORTS / "models.json").read_text())
    fc = json.loads((REPORTS / "forecast.json").read_text())
    _, _, _, cols, _, _, test, _, _ = prepare_splits()
    cases, robust_checks = robustness(test, cols)
    checks = classifier_checks(models) + forecast_checks(fc) + robust_checks
    (REPORTS / "stress.json").write_text(json.dumps(
        {"checks": checks, "robustness": cases, "stability": stability(models, test)}, indent=2))
    table = pd.DataFrame(checks)
    print(table.to_string(index=False))
    print(f"\n{table.passed.sum()} of {len(table)} checks passed")


if __name__ == "__main__":
    main()
