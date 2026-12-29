---
name: crimecast-pipeline
description: Run, resume, test or extend the SF crime forecasting pipeline and app. Use for retraining, refreshing data, adding a model, metric or city, or debugging a run.
---

# SF crime pipeline

Always `source .venv/bin/activate` first, from the project folder.

| Task | Command |
|---|---|
| Fresh data and full retrain (hours) | `./run_all.sh --download` |
| Resume after an interruption | `./finish.sh` |
| Tests (about 6 min) | `pytest -q` |
| Pass/fail checks on trained models | `python -m crimecast.stress` |
| App | `streamlit run app/app.py --server.port 8502` |

Order of `run_all.sh`: prepare, forecast (calls `arima_stage` and `chronos_stage` as subprocesses),
daily ARIMA, classify, zoo (one process per model), evaluate. `stress` is separate.

Before starting a run, check none is going: `pgrep -fl "run_all|crimecast"`. Two runs overwrite each
other's files. Do not edit `run_all.sh` while it is running.

## Extending

- **City:** copy `config/sf.yaml`. Modules call `load()` with no argument, so a `--city` option
  still has to be added.
- **Classifier:** in `zoo.py` add a function, its `space()` entry and CLI choice; add it to `NAMES`
  in `evaluate.py` and `files` in `stress.py`.
- **Metric:** compute it in `evaluate.py` or `forecast.scores`, then add it to `app/scorecard.py`.

## Gotchas

- LightGBM "[Fatal] ... feature_pre_filter" lines during tuning are recovered from; not a failure.
- `finish.sh` reuses any existing `data/processed/pred_*.npz`. After new data, use `run_all.sh`.
- `CRIMECAST_ROOT` redirects data and reports to another folder; the tests use it.
- When adding a feature, extend the leakage tests in `tests/test_pipeline.py`.
