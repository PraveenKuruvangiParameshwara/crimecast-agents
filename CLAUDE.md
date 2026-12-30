# Crimecast Agents

Revisit of the user's IEEE paper on San Francisco crime prediction: corrected, modernised, with a
Streamlit app. Setup, run commands and current results are in `README.md`. Pipeline work (run,
resume, add a model or city, test) is in `.claude/skills/crimecast-pipeline/SKILL.md`.

## Originals (read only, never edit)

- Code and CSVs: `~/Documents/San Jose/AI_Course/Project/Main`
- Paper and slides: `~/Documents/San Jose/AI_Course/IEEE`

## What the user asked for

- Keep the original models (Random Forest, KNN, ANN, TabNet, ARIMA); improvements are additions.
- Fine-tuning, modern evaluation metrics, stress tests, and metrics shown in the app with buttons.
- Still unstated: whether the aim is a new paper, a portfolio or a working tool.

## Rules that must not be broken

- Never use the incident code, description, subcategory or resolution as a model input: they give
  the category away. That is why the 2023 results (up to 98.8%) are invalid.
- Train on the past, test on the latest year, tune on an earlier window. Never tune on the test year.
- The pass marks in `src/crimecast/stress.py` were fixed before results. Report failures; do not loosen.
- LightGBM and PyTorch must not be imported in the same process (it hangs on this Intel Mac).
- Versions: `numpy<2`, `torch==2.2.2`, `pyarrow<19`.
- Do not stop the Streamlit app of the user's `Apple_watch` project on port 8501.

## State on 29 December 2026

- Done: data to 17 Dec 2026, forecasting backtest, daily ARIMA, app classifier, app. Agent layer added 29 Dec
  (`src/crimecast/agents/`: tools, guardrail, analyst, MCP server, A2A, briefing; app tab; 24 tests). Pushed to
  https://github.com/PraveenKuruvangiParameshwara/crimecast-agents (main).
- Unfinished: tuned classifier comparison (`./finish.sh`), then check `reports/models.json` and
  `reports/stress.json`, view the app in a real browser, add the classifier and check results to
  `README.md`.
- Later ideas: census data and bias analysis, Boston (its dataset is not in the originals),
  follow-up paper or IEEE correction (co-author should be told about the leakage), check whether
  Chronos-2's training data overlaps the test year.
- Git: repository on `main`, remote `origin` above. Push only when the user asks.
- Agents are read-only. They must never train, never import LightGBM or PyTorch, and never edit pass marks.
- Not built from the plan: deep spatio-temporal model, SHAP, fairness analysis, monitoring, OCR (README Roadmap).

## Keeping track of updates

After any change that affects results, rules, setup or the app, update in the same turn: `CHANGELOG.md` (new
entry on top, with the date), the README (commands, tables, roadmap status) and the "State" section above. The
skill `.claude/skills/crimecast-pipeline/SKILL.md` holds how-to steps; update it when a command or step changes.
