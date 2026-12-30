"""Agent-to-agent (A2A) services: JSON-RPC over HTTP with an agent card, following the A2A message/send flow.

Three small agents, each its own web app so they can run apart:
  analyst    answers questions from the results           (port 9101)
  guardrail  audits the project's rules                   (port 9102)
  reporter   asks the guardrail first, then the analyst   (port 9103)  <- the orchestrator

Run one:  python -m crimecast.agents.a2a analyst     (or guardrail / reporter / all)
Only the reporter calls other agents. It publishes nothing if the guardrail says the rules are broken.
"""
import json
import sys
import uuid

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from . import analyst, tools

PORTS = {"analyst": 9101, "guardrail": 9102, "reporter": 9103}
PROTOCOL = "0.3.0"


def card(name: str, description: str, skills: list[dict], url: str) -> dict:
    return {"protocolVersion": PROTOCOL, "name": name, "description": description, "url": url, "version": "1.0.0",
            "capabilities": {"streaming": False, "pushNotifications": False},
            "defaultInputModes": ["text/plain"], "defaultOutputModes": ["application/json", "text/plain"],
            "skills": skills}


def _text(message: dict) -> str:
    return " ".join(p.get("text", "") for p in message.get("parts", []) if p.get("kind", "text") == "text").strip()


def _task(name: str, text: str, data: dict, state: str = "completed") -> dict:
    tid = str(uuid.uuid4())
    return {"kind": "task", "id": tid, "contextId": str(uuid.uuid4()), "status": {"state": state},
            "artifacts": [{"artifactId": str(uuid.uuid4()), "name": name,
                           "parts": [{"kind": "text", "text": text}, {"kind": "data", "data": data}]}]}


def make_app(name: str, description: str, skills: list[dict], handler, base_url: str = "http://127.0.0.1") -> Starlette:
    """handler(text) -> (text, data, state). Raises ValueError for a bad request."""
    the_card = card(name, description, skills, base_url)

    async def get_card(_):
        return JSONResponse(the_card)

    async def rpc(request: Request):
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
        rid = body.get("id") if isinstance(body, dict) else None
        if not isinstance(body, dict) or body.get("jsonrpc") != "2.0":
            return JSONResponse({"jsonrpc": "2.0", "id": rid, "error": {"code": -32600, "message": "Invalid request"}})
        if body.get("method") != "message/send":
            return JSONResponse({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "Method not found"}})
        try:
            text = _text(body["params"]["message"])
            if not text:
                raise ValueError("The message has no text part.")
            out_text, data, state = await handler(text)
        except (KeyError, TypeError, ValueError) as e:
            return JSONResponse({"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": f"Invalid params: {e}"}})
        return JSONResponse({"jsonrpc": "2.0", "id": rid, "result": _task(name, out_text, data, state)})

    return Starlette(routes=[Route("/.well-known/agent-card.json", get_card), Route("/.well-known/agent.json", get_card),
                             Route("/", rpc, methods=["POST"])])


def _skill(id_, name, desc, examples):
    return {"id": id_, "name": name, "description": desc, "tags": ["crimecast"], "examples": examples}


def analyst_app() -> Starlette:
    async def handle(text):
        r = analyst.ask(text)
        return r["answer"], {"tools_used": r["tools_used"], "results": json.loads(json.dumps(r["results"], default=str))}, "completed"
    return make_app("Crimecast analyst", "Answers questions about the forecasts using read-only tools.",
                    [_skill("ask", "Ask about forecasts", "Hotspots, metrics, intervals, methodology.",
                            ["Where are the hotspots next week?"])], handle, f"http://127.0.0.1:{PORTS['analyst']}")


def guardrail_app() -> Starlette:
    async def handle(_text):
        a = tools.call("guardrail_audit")
        lines = [f"{k}: {'ok' if v['ok'] else 'VIOLATION ' + str(v['violations'])}" for k, v in a["checks"].items()]
        return "\n".join(lines), a, "completed" if a["ok"] else "failed"
    return make_app("Crimecast guardrail", "Audits feature lists, tuning window and pass marks against the project rules.",
                    [_skill("audit", "Audit the rules", "Any message runs the full audit.", ["audit"])], handle,
                    f"http://127.0.0.1:{PORTS['guardrail']}")


async def send(client: httpx.AsyncClient, url: str, text: str) -> dict:
    """Send one A2A message/send request and return the Task. Raises RuntimeError on a JSON-RPC error."""
    payload = {"jsonrpc": "2.0", "id": str(uuid.uuid4()), "method": "message/send",
               "params": {"message": {"kind": "message", "role": "user", "messageId": str(uuid.uuid4()),
                                      "parts": [{"kind": "text", "text": text}]}}}
    body = (await client.post(url, json=payload)).json()
    if "error" in body:
        raise RuntimeError(f"A2A error from {url}: {body['error']['message']}")
    return body["result"]


def reporter_app(guardrail_client: httpx.AsyncClient | None = None, analyst_client: httpx.AsyncClient | None = None,
                 guardrail_url: str | None = None, analyst_url: str | None = None) -> Starlette:
    """Orchestrator. Clients and URLs are injectable so tests can wire the agents together in memory."""
    g_url = guardrail_url or f"http://127.0.0.1:{PORTS['guardrail']}/"
    a_url = analyst_url or f"http://127.0.0.1:{PORTS['analyst']}/"

    async def handle(_text):
        async with _ctx(guardrail_client) as gc, _ctx(analyst_client) as ac:
            g = await send(gc, g_url, "audit")
            if g["status"]["state"] != "completed":
                return "Report withheld: the guardrail found rule violations.", {"guardrail": g["artifacts"][0]["parts"][1]["data"]}, "failed"
            a = await send(ac, a_url, "give me the weekly briefing")
            return a["artifacts"][0]["parts"][0]["text"], {"guardrail": "ok", "analyst": a["artifacts"][0]["parts"][1]["data"]["tools_used"]}, "completed"
    return make_app("Crimecast reporter", "Produces the weekly report after the guardrail agent approves the rules.",
                    [_skill("weekly_report", "Weekly report", "Audit first, then brief.", ["weekly report"])], handle,
                    f"http://127.0.0.1:{PORTS['reporter']}")


class _ctx:
    """Use a given client without closing it, or open a temporary one."""
    def __init__(self, client):
        self.client, self.own = client, client is None

    async def __aenter__(self):
        self.client = self.client or httpx.AsyncClient(timeout=30)
        return self.client

    async def __aexit__(self, *exc):
        if self.own:
            await self.client.aclose()


APPS = {"analyst": analyst_app, "guardrail": guardrail_app, "reporter": reporter_app}

if __name__ == "__main__":
    import multiprocessing

    import uvicorn
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which != "all" and which not in APPS:
        sys.exit(f"Usage: python -m crimecast.agents.a2a [{'|'.join(APPS)}|all]")

    def serve(n):
        uvicorn.run(APPS[n](), host="127.0.0.1", port=PORTS[n], log_level="warning")

    if which == "all":
        procs = [multiprocessing.Process(target=serve, args=(n,)) for n in APPS]
        [p.start() for p in procs]
        [p.join() for p in procs]
    else:
        serve(which)
