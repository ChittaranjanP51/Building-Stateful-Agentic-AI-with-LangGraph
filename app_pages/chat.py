import uuid

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from content_engine.config import get_settings
from content_engine.graphs import build_chatbot_graph
from content_engine.ui.common import require_llm, show_llm_errors, stream_reply


def new_conversation() -> None:
    st.session_state.chat_thread_id = uuid.uuid4().hex


graph = build_chatbot_graph(
    require_llm(),
    checkpointer=st.session_state.checkpointer,
    history_window=get_settings().chat_history_window,
)
config: RunnableConfig = {
    "configurable": {"thread_id": st.session_state.chat_thread_id},
    "run_name": "streamlit_chat",
}

# The conversation lives in the LangGraph checkpoint, not in a UI-side list.
history = graph.get_state(config).values.get("messages", [])

with st.container(horizontal=True, vertical_alignment="center"):
    st.caption(
        f"Thread `{st.session_state.chat_thread_id[:8]}` · "
        f"{len(history)} message{'s' if len(history) != 1 else ''} stored in the "
        "LangGraph checkpoint"
    )
    st.button(
        "New conversation",
        icon=":material/add_comment:",
        type="tertiary",
        on_click=new_conversation,
    )

for i, message in enumerate(history):
    if isinstance(message, HumanMessage | AIMessage) and message.text:
        with st.chat_message("user" if isinstance(message, HumanMessage) else "assistant"):
            st.markdown(message.text)
    # A user message followed by another user message (or nothing) never got a reply.
    unanswered = i + 1 == len(history) or isinstance(history[i + 1], HumanMessage)
    if isinstance(message, HumanMessage) and unanswered:
        with st.chat_message("assistant"):
            st.caption("No reply: the model call for this message failed.")

if prompt := st.chat_input(
    "Message the writing assistant", key="chat_prompt", submit_mode="disable"
):
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"), show_llm_errors() as outcome:
        st.write_stream(stream_reply(graph, prompt, config, node="chatbot"))
    if outcome.ok:
        st.rerun()  # Redraw from the checkpoint so the message count is current.
