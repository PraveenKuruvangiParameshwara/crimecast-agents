"""Analyst agent: answers questions by calling tools and quoting what they return.

Default is a rule-based router, which needs no key and cannot invent numbers. When the optional
`anthropic` package and ANTHROPIC_API_KEY are present, `ask(..., use_llm=True)` runs a Claude tool loop
instead; it can only reach the same read-only tools.
"""
import json
import os
import re

from . import tools

MODEL = "claude-sonnet-5-5"
SYSTEM = ("You are the analyst for the Crimecast SF crime forecasting project. Use the tools for every number. "
          "Forecasts are of reported incidents, not all crime and never of individuals. Report weak or failed "
          "results plainly. If a tool says a result is not run, say so.")


def _lat_lon(q: str):
    m = re.findall(r"-?\d{1,3}\.\d+", q)
    return (float(m[0]), float(m[1])) if len(m) >= 2 else None


def route(question: str) -> list[tuple[str, dict]]:
    """Pick tool calls from the wording. Order matters: the first matching rule wins."""
    q = question.lower()
    ll = _lat_lon(q)
    if ll:
        return [("explain_cell", {"lat": ll[0], "lon": ll[1]})]
    if any(w in q for w in ("brief", "summary", "summarise", "summarize", "overview")):
        return [("weekly_briefing", {})]
    if any(w in q for w in ("hotspot", "busiest", "where", "patrol")):
        return [("hotspots", {"top": 5}), ("citywide_interval", {})]
    if any(w in q for w in ("range", "interval", "uncertain", "confidence")):
        return [("citywide_interval", {})]
    if any(w in q for w in ("stress", "pass", "fail", "robust")):
        return [("stress_results", {})]
    if any(w in q for w in ("rule", "leak", "guardrail", "valid", "allowed")):
        return [("guardrail_audit", {}), ("search_docs", {"query": question, "k": 2})]
    if any(w in q for w in ("classif", "category", "accuracy")):
        return [("classifier_metrics", {})]
    if any(w in q for w in ("metric", "score", "mae", "error", "model", "accurate")):
        return [("forecast_summary", {})]
    return [("search_docs", {"query": question, "k": 3})]


def ask(question: str, use_llm: bool = False, client=None) -> dict:
    if not question or not question.strip():
        raise ValueError("Ask a question.")
    if use_llm:
        return _ask_llm(question, client)
    used, results = [], {}
    for name, args in route(question):
        used.append(name)
        try:
            results[name] = tools.call(name, **args)
        except (FileNotFoundError, ValueError) as e:
            results[name] = {"error": str(e)}
    return {"mode": "rules", "tools_used": used, "results": results, "answer": _render(results)}


def _render(results: dict) -> str:
    parts = []
    for name, r in results.items():
        if isinstance(r, dict) and "error" in r:
            parts.append(f"{name}: unavailable ({r['error']})")
        elif name == "weekly_briefing":
            parts.append(r["text"] + ("" if r["check"]["ok"] else f"\n(unverified numbers: {r['check']['unsupported_numbers']})"))
        else:
            parts.append(f"{name}: {json.dumps(r, default=str)[:900]}")
    return "\n\n".join(parts)


def _ask_llm(question: str, client=None, max_turns: int = 6) -> dict:
    if client is None:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("Set ANTHROPIC_API_KEY (and `pip install anthropic`) to use the LLM mode.")
        import anthropic
        client = anthropic.Anthropic()
    specs = [{"name": n, "description": d, "input_schema": {"type": "object", "properties": p}}
             for n, (_, d, p) in tools.registry().items()]
    messages, used = [{"role": "user", "content": question}], []
    for _ in range(max_turns):
        resp = client.messages.create(model=MODEL, max_tokens=1500, system=SYSTEM, tools=specs, messages=messages)
        calls = [b for b in resp.content if b.type == "tool_use"]
        if not calls:
            text = "".join(b.text for b in resp.content if b.type == "text")
            return {"mode": "llm", "tools_used": used, "answer": text}
        messages.append({"role": "assistant", "content": resp.content})
        out = []
        for c in calls:
            used.append(c.name)
            try:
                res = json.dumps(tools.call(c.name, **c.input), default=str)
            except (FileNotFoundError, ValueError) as e:
                res = json.dumps({"error": str(e)})
            out.append({"type": "tool_result", "tool_use_id": c.id, "content": res})
        messages.append({"role": "user", "content": out})
    return {"mode": "llm", "tools_used": used, "answer": "Stopped: too many tool turns."}
