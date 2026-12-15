"""Streamlit entry point (also the Hugging Face Spaces app).

Run locally with:  uv run streamlit run app.py
"""

import streamlit as st

from content_engine.ui.common import init_session_state, render_sidebar

init_session_state()

page = st.navigation(
    [
        st.Page(
            "app_pages/blog.py",
            title="Blog generator",
            icon=":material/edit_note:",
            help="Turn a topic or transcript into a blog post with a multi-agent LangGraph "
            "workflow: title, content and an optional, reviewed translation.",
        ),
        st.Page(
            "app_pages/chat.py",
            title="Chat with memory",
            icon=":material/forum:",
            help="A writing assistant that remembers the conversation. Memory is a "
            "LangGraph checkpointer keyed by thread ID.",
        ),
        st.Page(
            "app_pages/research_agent.py",
            title="Research agent",
            icon=":material/travel_explore:",
            help="An agent that reasons and calls tools (Wikipedia, calculator, clock, "
            "text statistics) and shows each tool call.",
        ),
        st.Page(
            "app_pages/coding_agent.py",
            title="Coding agent",
            icon=":material/terminal:",
            help="Describe a task; the agent writes Python, runs it, and fixes its own "
            "errors until the script succeeds.",
        ),
    ],
    position="top",
)

render_sidebar()
st.title(page.title, icon=page.icon)
page.run()
