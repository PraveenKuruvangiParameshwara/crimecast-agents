"""Agent layer: tools (plain functions), guardrail, analyst, MCP server and A2A services.

Everything here only reads finished results (reports/*.json, data/processed/*). It never trains,
and it imports neither LightGBM nor PyTorch, so it never clashes with either.
"""
