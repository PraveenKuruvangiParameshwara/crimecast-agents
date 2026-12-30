"""MCP server exposing the project's read-only tools.

Run:  python -m crimecast.agents.mcp_server            (stdio, for Claude Desktop / Claude Code)
      python -m crimecast.agents.mcp_server --http     (streamable HTTP on 127.0.0.1:8765)
"""
import sys

from mcp.server.mcpserver import MCPServer

from . import analyst, tools

INSTRUCTIONS = ("Forecasts of reported incidents per San Francisco map cell. Reported incidents are not all crime "
                "and say nothing about individuals. Results marked 'not run' have not been produced yet.")


def build() -> MCPServer:
    server = MCPServer("crimecast", instructions=INSTRUCTIONS)

    @server.tool()
    def forecast_summary() -> dict:
        """Forecast week, serving model and its score against the best simple baseline."""
        return tools.forecast_summary()

    @server.tool()
    def get_metrics(model: str | None = None) -> dict:
        """Forecast scores for one model; omit the name to list the models."""
        return tools.get_metrics(model)

    @server.tool()
    def classifier_metrics() -> dict:
        """Category-from-place-and-time scores (no leaked inputs)."""
        return tools.classifier_metrics()

    @server.tool()
    def stress_results() -> dict:
        """Pass/fail stress checks, or 'not run'."""
        return tools.stress_results()

    @server.tool()
    def hotspots(top: int = 10, groups: list[str] | None = None) -> list[dict]:
        """Busiest map cells next week, optionally for some crime groups."""
        return tools.hotspots(top, groups)

    @server.tool()
    def explain_cell(lat: float, lon: float) -> dict:
        """Expected vs usual incidents for the cell containing a point."""
        return tools.explain_cell(lat, lon)

    @server.tool()
    def citywide_interval(level: float = 0.8) -> dict:
        """Conformal range for next week's citywide total, with measured coverage."""
        return tools.citywide_interval(level)

    @server.tool()
    def weekly_briefing() -> dict:
        """Plain-English briefing; every number is checked against the data."""
        return tools.call("weekly_briefing")

    @server.tool()
    def search_docs(query: str, k: int = 3) -> list[dict]:
        """Search the README, CLAUDE.md, skill and audit notes."""
        return tools.call("search_docs", query=query, k=k)

    @server.tool()
    def guardrail_audit() -> dict:
        """Check feature lists and pass marks against the project's rules."""
        return tools.call("guardrail_audit")

    @server.tool()
    def ask_analyst(question: str) -> dict:
        """Ask a question in words; the analyst picks tools and quotes their results."""
        return analyst.ask(question)

    return server


if __name__ == "__main__":
    server = build()
    if "--http" in sys.argv:
        server.settings.host, server.settings.port = "127.0.0.1", 8765
        server.run("streamable-http")
    else:
        server.run()
