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
| Agent tests (seconds) | `pytest tests/test_agents.py -q` |
| MCP server | `python -m crimecast.agents.mcp_server` |
| A2A agents | `python -m crimecast.agents.a2a all` (ports 9101-9103) |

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

- **Agent tool:** write the function in `agents/tools.py`, add it to `_registry()`, add an
  `@server.tool()` in `mcp_server.py` and a rule in `analyst.route`, then a test in `tests/test_agents.py`.
  Tools stay read-only. Do not import LightGBM or PyTorch under `agents/`.
- **Model input:** run `python -c "from crimecast.agents import guardrail; print(guardrail.audit())"`; it must stay ok.
- **Pass mark:** only with a printable reason. Update `FROZEN_PASS_MARKS` in `guardrail.py` and log it in `CHANGELOG.md`.

## Keeping track

Finish every task by updating `CHANGELOG.md` (newest first), the README (commands, results, roadmap) and the
"State" section in `CLAUDE.md`. Say in the final reply what was verified and what was not.

## Gotchas

- MCP SDK is 2.x: `from mcp.server.mcpserver import MCPServer` (`FastMCP` is gone). Pin is `mcp>=2,<3`.
- Agent tests read the real `reports/` and `data/processed/`; results-dependent ones skip if absent.

- LightGBM "[Fatal] ... feature_pre_filter" lines during tuning are recovered from; not a failure.
- `finish.sh` reuses any existing `data/processed/pred_*.npz`. After new data, use `run_all.sh`.
- `CRIMECAST_ROOT` redirects data and reports to another folder; the tests use it.
- When adding a feature, extend the leakage tests in `tests/test_pipeline.py`.
