# Crimecast Agents

A revisit of *Intelligent Automation of SFO Crime Prediction using Multiple Artificial Intelligence
Methods*. It forecasts next week's reported incidents per map area, and re-tests the study's models
with leaked information removed.

## Start the web app

```bash
cd crimecast-agents
source .venv/bin/activate
streamlit run app/app.py --server.port 8502
```

Open **http://localhost:8502**. Press `Ctrl+C` in that Terminal to stop it. Port 8502 avoids another
Streamlit project that uses 8501. The first start can take a minute.

If the page says "Results are not ready yet", training has not finished. Run:

```bash
./finish.sh        # resumes an interrupted run; skips finished classifiers
```

Run only one training script at a time.

| Tab | What it shows |
|---|---|
| Next week | Expected incidents and hotspots for the week after the data ends |
| Scorecard | A button per metric, pass/fail checks, stress results |
| Explore | Filter by date, crime group, district and day |
| Long-term trends | 2003 to now |
| Full tables | Every score, confusion matrix and per-class result |
| Where and when | Likely crime type for a place and time |
| Ask the analyst | Weekly briefing (numbers checked against the data) and a question box |
| How it works | Narrated video, then a beginner's guide: architecture, flowcharts, models, methods, metrics, glossary |

## Results so far

Forecasting, 15 December 2025 to 13 December 2026 (lower error is better):

| Model | MAE | Poisson deviance |
|---|---|---|
| Ensemble (LightGBM + Chronos-2) | 0.556 | 0.794 |
| LightGBM tuned | 0.558 | 0.790 |
| Chronos-2 | 0.558 | 0.818 |
| Weighted recent average (simple baseline) | 0.559 | 0.811 |
| ARIMA(1,1,1) | 0.573 | 0.803 |
| Same as last week | 0.663 | 2.043 |

Advanced models barely beat the simple average. Only the ensemble's error gain (about 0.6%) is
clearly beyond chance.

Citywide daily ARIMA (MAE, incidents per day): order (7,1,7) chosen by AIC 16.8, the study's
(1,1,7) 18.9, same day last week 21.9.

Category from place and time (app model): 38.3% accuracy against 25.5% for always guessing the
most common type; top-3 74.2% against 68.0%.

The comparison of all five classifiers is not finished yet.

## Agents, MCP and A2A

A read-only layer over the finished results, in `src/crimecast/agents/`. It never trains, and it imports
neither LightGBM nor PyTorch.

```bash
pip install -e ".[agents]"                     # mcp, httpx, uvicorn
python -m crimecast.agents.mcp_server          # MCP over stdio
python -m crimecast.agents.mcp_server --http   # MCP over HTTP, 127.0.0.1:8765
python -m crimecast.agents.a2a all             # A2A agents: analyst 9101, guardrail 9102, reporter 9103
```

**Use the MCP server from Claude Code:**
`claude mcp add crimecast -- /full/path/to/crimecast-agents/.venv/bin/python -m crimecast.agents.mcp_server`

**Use it from Claude Desktop:** add this to `claude_desktop_config.json`, with your own full path:

```json
{"mcpServers": {"crimecast": {"command": "/full/path/to/crimecast-agents/.venv/bin/python",
                              "args": ["-m", "crimecast.agents.mcp_server"]}}}
```

| Tool | What it returns |
|---|---|
| `forecast_summary`, `get_metrics` | Serving model and scores against the best simple baseline |
| `hotspots`, `explain_cell` | Busiest cells next week; expected vs usual for a point |
| `citywide_interval` | Conformal range for next week's total, with coverage measured on held-back weeks |
| `classifier_metrics`, `stress_results` | Category model scores; pass/fail checks (or "not run") |
| `weekly_briefing` | Plain-English text, every number checked against the data |
| `search_docs` | Search of README, CLAUDE.md, skill and audit notes |
| `guardrail_audit` | Feature lists, tuning window and pass marks against the project rules |
| `ask_analyst` | A question in words; the analyst picks tools and quotes them |

**Guardrail.** `guardrail.py` turns the CLAUDE.md rules into checks: no incident code, description,
subcategory or resolution as an input; tune before the test year; the pass marks in `stress.py` must equal the
values frozen in `guardrail.py`. Changing a pass mark therefore needs a visible edit in two places.

**A2A.** Three agents, each a web app with an agent card at `/.well-known/agent-card.json` and JSON-RPC
`message/send` at `/`. The reporter asks the guardrail agent first and withholds the report if it fails, then asks
the analyst for the briefing. MCP gives an agent its tools; A2A lets agents ask each other.

**LLM mode (optional).** `pip install anthropic`, set `ANTHROPIC_API_KEY`, then
`analyst.ask(question, use_llm=True)`. Claude gets the same read-only tools. This path is tested with a fake
client only, not against the live API. The default rule-based mode needs neither.

## Roadmap

| Item | Status |
|---|---|
| MCP server, analyst and guardrail agents, A2A services, weekly briefing, conformal range, app tab | Done (2026-12-29) |
| Finish the tuned classifier comparison (`./finish.sh`), then add its results here | Not done |
| Spatio-temporal deep model (graph network over H3 cells) and Temporal Fusion Transformer | Not done: hours of training; must run in a process without LightGBM |
| SHAP explanations on the tree models | Not done |
| Retrieval answers with a language model (embeddings instead of TF-IDF) | Not done |
| Fairness and bias analysis with census data | Not done |
| Drift monitoring, retraining triggers, CI running the stress tests | Not done |
| OCR / document AI | Not done; only worth it with a real document source (scanned bulletins, PDF reports) |

Every change is logged in [`CHANGELOG.md`](CHANGELOG.md).

## Set up from scratch

Needs Python 3.11. On macOS, LightGBM also needs `brew install libomp`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install "numpy<2" -e ".[foundation,agents,dev]"
./run_all.sh --download         # fetch data, train and evaluate; takes hours
pytest -q
```

## Stress tests and checks

```bash
pytest -q                     # agents (fast, `pytest tests/test_agents.py`), bad input, a million rows, whole pipeline and every app screen (~6 min)
python -m crimecast.stress      # after run_all.sh: pass/fail checks on the trained models
```

Pass marks are set at the top of `src/crimecast/stress.py` and were written before any results existed.
The app's **Scorecard** tab shows them, with a button for each metric.

## What is here

| Path | Purpose |
|---|---|
| `config/sf.yaml` | Data sources, map resolution, crime groups |
| `src/crimecast/download.py`, `prepare.py` | Get the data from DataSF and clean it |
| `src/crimecast/forecast.py` | Weekly forecasts and backtest (baselines, LightGBM, ensemble) |
| `src/crimecast/chronos_stage.py`, `arima_stage.py` | Chronos-2 and ARIMA |
| `src/crimecast/zoo.py` | Random Forest, KNN, ANN, TabNet, LightGBM: 2023 and tuned settings |
| `src/crimecast/evaluate.py` | One set of metrics for all classifiers |
| `src/crimecast/classify.py` | Category model used by the app |
| `src/crimecast/audit.py` | Reproduces the leakage in the 2023 results |
| `app/app.py` | Streamlit app |
| `tools/make_video.py` | Rebuilds the guide video (`app/how_it_works.mp4`); steps are at the top of the file |
| `reports/` | Results |

## Why the numbers differ from the paper

The 2023 models took the incident code as an input. The code identifies the category, so a plain
lookup table with no machine learning scores 99.73% (2003-2018 file) and 99.98% (2018-2023 file):

```bash
python -m crimecast.audit <folder with the two original CSV files>
```

The original 2003-2018 CSV also had exactly 1,048,575 rows, Excel's limit, and held almost nothing
after 2013.

## Rules the evaluation follows

- Train on the past, test on the most recent year.
- Tune on an earlier period, never on the test year.
- Use nothing that is recorded about a crime after the fact (code, description, resolution).
- Always compare with a simple baseline.

## Limits

- The data is *reported* incidents. It reflects what people report and where police look.
- Forecasts are about places and weeks, never about people.
- The most recent days are incomplete because reports arrive late.
- Categories changed in 2018, so long-term trends need care.
- Chronos-2 may have been trained on data overlapping the test year; its makers' training data
  should be checked before claiming a result in a paper.

## Not done yet

Census data, a bias analysis and a second city (Boston).
