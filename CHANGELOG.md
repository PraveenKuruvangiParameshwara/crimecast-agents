# Changelog

Newest first. Add an entry for every change that affects results, rules, setup or the app.
Claude Code: keep this file, `README.md`, `CLAUDE.md` and the skill in step (see the skill's "Keeping track").

## 2026-12-29 - Agent layer (MCP, A2A, analyst, guardrail)

Added `src/crimecast/agents/`, `app/analyst_tab.py`, `tests/test_agents.py`; new app tab "Ask the analyst";
new optional install `.[agents]` (`mcp>=2,<3`, `httpx`, `uvicorn`). 24 new tests. No existing model, metric or
result changed.

- `tools.py`: read-only tools (forecast summary, metrics, hotspots, explain a cell, stress results,
  conformal citywide range). One registry feeds MCP, the analyst and A2A.
- `guardrail.py`: the CLAUDE.md rules as code (no answer-revealing inputs, tune before the test year, frozen pass marks).
- `briefing.py`: weekly text built from data, with a check that every number is real.
- `knowledge.py`: TF-IDF search over README, CLAUDE.md, the skill and the audit notes.
- `analyst.py`: rule-based router (default); optional Claude tool loop when `anthropic` and `ANTHROPIC_API_KEY`
  exist. The Claude mode is tested only with a fake client, never against the live API.
- `mcp_server.py`: 11 tools over stdio or HTTP (MCP SDK 2.x uses `MCPServer`, not `FastMCP`).
- `a2a.py`: analyst, guardrail and reporter agents (JSON-RPC `message/send`, agent cards). The reporter
  withholds the report if the guardrail fails.

Measured, not assumed: the 80% citywide range, calibrated on the first 26 backtest weeks, covered 92.3% of the
last 26 weeks. It is wider than needed; the 26-week calibration is short.

Not built yet: spatio-temporal deep model, SHAP, fairness analysis, monitoring, OCR (see README roadmap).

## 2026-12-29 - Repository

Pushed to https://github.com/PraveenKuruvangiParameshwara/crimecast-agents. README setup path made relative.

## Earlier (to 2026-12-19)

Data to 17 Dec 2026, forecasting backtest, daily ARIMA, app classifier, Streamlit app, 16 tests.
