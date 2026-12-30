"""Streamlit tab: weekly briefing and a question box backed by the analyst agent (read-only tools)."""
import streamlit as st

from crimecast.agents import analyst, briefing


def render():
    st.caption("Answers come from the finished results through read-only tools. Every number in the briefing "
               "is checked against the data. No key or network needed.")
    if st.button("Write this week's briefing", key="ag_brief"):
        try:
            b = briefing.build()
            check = briefing.verify(b["text"], b["facts"])
            st.text(b["text"])
            st.success("All numbers match the data.") if check["ok"] else st.error(
                f"Unsupported numbers: {check['unsupported_numbers']}")
        except (FileNotFoundError, ValueError) as e:
            st.warning(str(e))
    q = st.text_input("Ask about the forecasts, metrics, rules or method", key="ag_q",
                      placeholder="Where are the hotspots next week?")
    if q.strip():
        r = analyst.ask(q)
        st.text(r["answer"])
        st.caption("Tools used: " + ", ".join(r["tools_used"]))
    with st.expander("Use these tools from other programs"):
        st.code("python -m crimecast.agents.mcp_server        # MCP, for Claude Desktop or Claude Code\n"
                "python -m crimecast.agents.a2a all           # three A2A agents on ports 9101-9103", language="bash")
