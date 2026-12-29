"""The study's ARIMA, brought back two ways, both forecasting one step ahead.

1. Per map cell and group, weekly - comparable with the other forecasters.
2. Citywide daily with the study's order (1,1,7), against an order chosen by AIC.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.tsa.arima.model import ARIMA

from .config import PROCESSED, REPORTS


def rolling(series, order, first, refit_every):
    """One-step forecasts for first..len(series); parameters re-estimated every refit_every steps."""
    warnings.filterwarnings("ignore")
    out = np.zeros(len(series) - first + 1)
    for start in range(first, len(series) + 1, refit_every):
        stop = min(start + refit_every, len(series) + 1)
        try:
            fitted = ARIMA(series[:start], order=order).fit()
            # Filter the longer history with fixed parameters; each prediction uses only the past.
            res = fitted.apply(series[:stop - 1]) if stop - 1 > start else fitted
            pred = np.asarray(res.predict(start=start, end=stop - 1))
        except Exception:
            pred = np.full(stop - start, series[max(0, start - 8):start].mean())
        out[start - first:stop - first] = pred
    return out.clip(min=0)


def cells(counts_file, out_file, first):
    counts = np.load(counts_file).astype(float)
    cols = Parallel(n_jobs=-1)(delayed(rolling)(c, (1, 1, 1), int(first), 13) for c in counts.T)
    np.save(out_file, np.array(cols).T)


def daily():
    d = pd.read_parquet(PROCESSED / "current.parquet", columns=["time"])
    y = d.time.dt.floor("D").value_counts().sort_index().asfreq("D", fill_value=0).iloc[:-1]
    y = y.iloc[-365 * 4:]
    v, first = y.to_numpy(float), len(y) - 365
    orders = [(p, 1, q) for p in (1, 2, 7) for q in (1, 2, 7)]
    warnings.filterwarnings("ignore")
    aic = Parallel(n_jobs=-1)(delayed(lambda o: ARIMA(v[:first], order=o).fit().aic)(o) for o in orders)
    best = orders[int(np.argmin(aic))]
    preds = {"Same day last week": v[first - 7:-7], "ARIMA(1,1,7), as in 2023": rolling(v, (1, 1, 7), first, 28)[:-1],
             f"ARIMA{best}, chosen by AIC": rolling(v, best, first, 28)[:-1]}
    actual, scale = v[first:], np.abs(v[7:first] - v[:first - 7]).mean()
    res = {k: {"mae": float(np.abs(actual - p).mean()), "rmse": float(np.sqrt(((actual - p) ** 2).mean())),
               "wape": float(np.abs(actual - p).sum() / actual.sum()),
               "mase": float(np.abs(actual - p).mean() / scale)} for k, p in preds.items()}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "daily_arima.json").write_text(json.dumps(
        {"test_from": str(y.index[first].date()), "test_to": str(y.index[-1].date()), "scores": res}, indent=2))
    print(pd.DataFrame(res).T.round(3).to_string())


if __name__ == "__main__":
    cells(*sys.argv[1:]) if len(sys.argv) > 1 else daily()
