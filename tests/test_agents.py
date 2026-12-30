"""Agent layer: tools, guardrail, briefing check, analyst, MCP server and A2A flow."""
import asyncio

import httpx
import pytest

from crimecast import stress
from crimecast.agents import a2a, analyst, briefing, guardrail, tools
from crimecast.config import PROCESSED, REPORTS

have_results = (REPORTS / "forecast.json").exists() and (PROCESSED / "next_week.parquet").exists()
needs_results = pytest.mark.skipif(not have_results, reason="forecast results not built")


# --- guardrail: needs no data -------------------------------------------------
@pytest.mark.parametrize("cols", [["Incident Code"], ["incident_description"], ["hour", "resolution"],
                                  ["Incident-Subcategory"]])
def test_guardrail_rejects_answer_revealing_inputs(cols):
    assert not guardrail.check_features(cols)["ok"]


def test_guardrail_accepts_the_real_features():
    assert guardrail.check_features(["hour", "dow", "lat", "lon", "district_code", "mix_Theft"])["ok"]


def test_guardrail_split_must_tune_before_test_year():
    assert guardrail.check_split("2024-12-01", "2025-12-01", "2025-12-15")["ok"]
    assert not guardrail.check_split("2024-12-01", "2026-03-01", "2025-12-15")["ok"]


def test_guardrail_catches_loosened_pass_marks(monkeypatch):
    assert guardrail.check_pass_marks()["ok"]
    monkeypatch.setattr(stress, "MAX_ECE", 0.2)
    assert not guardrail.check_pass_marks()["ok"]


def test_guardrail_source_scan_finds_a_leaky_feature_list(tmp_path):
    (tmp_path / "bad.py").write_text('FEATURES = ["hour", "incident_code"]\n')
    assert not guardrail.scan_source(tmp_path)["ok"]


def test_project_source_passes_the_audit():
    assert guardrail.audit()["ok"]


# --- briefing and tools -------------------------------------------------------
def test_briefing_check_flags_an_invented_number():
    facts = {"total": 1102.3}
    assert briefing.verify("About 1,102 incidents.", facts)["ok"]
    assert briefing.verify("About 1,500 incidents.", facts)["unsupported_numbers"] == ["1,500"]


@needs_results
def test_every_number_in_the_real_briefing_is_supported():
    b = briefing.build()
    assert briefing.verify(b["text"], b["facts"])["ok"]


@needs_results
def test_tools_reject_bad_input():
    with pytest.raises(ValueError):
        tools.get_metrics("not a model")
    with pytest.raises(ValueError):
        tools.hotspots(groups=["Nope"])
    with pytest.raises(ValueError):
        tools.call("no_such_tool")
    with pytest.raises(ValueError):
        tools.citywide_interval(1.5)
    assert not tools.explain_cell(0.0, 0.0)["covered"]


@needs_results
def test_hotspots_are_sorted_and_bounded():
    h = tools.hotspots(top=5)
    assert len(h) == 5 and [x["expected"] for x in h] == sorted((x["expected"] for x in h), reverse=True)
    assert len(tools.hotspots(top=10_000)) <= 100


@needs_results
def test_interval_brackets_the_forecast_and_reports_measured_coverage():
    r = tools.citywide_interval(0.8)
    assert r["range"][0] < r["next_week_forecast"] < r["range"][1]
    assert 0 <= r["measured_coverage_on_second_half"] <= 1


def test_stress_results_say_not_run_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "REPORTS", tmp_path)
    assert tools.stress_results()["status"] == "not run"


# --- analyst ------------------------------------------------------------------
def test_analyst_routes_by_wording():
    assert analyst.route("where are the hotspots")[0][0] == "hotspots"
    assert analyst.route("is it a leak?")[0][0] == "guardrail_audit"
    assert analyst.route("what is at 37.78 -122.41")[0][0] == "explain_cell"
    assert analyst.route("tell me something odd")[0][0] == "search_docs"


def test_analyst_rejects_an_empty_question():
    with pytest.raises(ValueError):
        analyst.ask("   ")


def test_analyst_survives_missing_results(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "REPORTS", tmp_path)
    assert "unavailable" in analyst.ask("what are the metrics?")["answer"]


def test_llm_mode_runs_the_tool_loop_with_a_fake_client():
    class Block:
        def __init__(self, **kw): self.__dict__.update(kw)

    class Fake:
        calls = 0
        class messages:
            @staticmethod
            def create(**kw):
                Fake.calls += 1
                if Fake.calls == 1:
                    return Block(content=[Block(type="tool_use", name="guardrail_audit", input={}, id="t1")])
                return Block(content=[Block(type="text", text="All rules hold.")])
    out = analyst.ask("are the rules kept?", use_llm=True, client=Fake)
    assert out["answer"] == "All rules hold." and out["tools_used"] == ["guardrail_audit"]


def test_llm_mode_without_a_key_explains_itself(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        analyst.ask("hi", use_llm=True)


# --- MCP ----------------------------------------------------------------------
def test_mcp_server_lists_the_tools():
    from crimecast.agents import mcp_server
    names = {t.name for t in asyncio.run(mcp_server.build().list_tools())}
    assert {"forecast_summary", "hotspots", "guardrail_audit", "ask_analyst"} <= names


# --- A2A ----------------------------------------------------------------------
def client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


def test_a2a_agent_card_and_bad_requests():
    async def go():
        c = client(a2a.guardrail_app())
        assert (await c.get("/.well-known/agent-card.json")).json()["skills"]
        assert (await c.post("/", content=b"{not json")).json()["error"]["code"] == -32700
        assert (await c.post("/", json={"jsonrpc": "2.0", "id": 1, "method": "tasks/get"})).json()["error"]["code"] == -32601
        empty = {"jsonrpc": "2.0", "id": 2, "method": "message/send", "params": {"message": {"parts": []}}}
        assert (await c.post("/", json=empty)).json()["error"]["code"] == -32602
    asyncio.run(go())


@needs_results
def test_reporter_asks_the_guardrail_then_the_analyst():
    async def go():
        r = client(a2a.reporter_app(client(a2a.guardrail_app()), client(a2a.analyst_app()), "http://t/", "http://t/"))
        task = await a2a.send(r, "http://t/", "weekly report")
        assert task["status"]["state"] == "completed"
        assert task["artifacts"][0]["parts"][1]["data"]["guardrail"] == "ok"
    asyncio.run(go())


@needs_results
def test_reporter_withholds_the_report_when_the_rules_are_broken(monkeypatch):
    monkeypatch.setattr(stress, "MAX_ECE", 0.5)

    async def go():
        r = client(a2a.reporter_app(client(a2a.guardrail_app()), client(a2a.analyst_app()), "http://t/", "http://t/"))
        task = await a2a.send(r, "http://t/", "weekly report")
        assert task["status"]["state"] == "failed" and "withheld" in task["artifacts"][0]["parts"][0]["text"]
    asyncio.run(go())
