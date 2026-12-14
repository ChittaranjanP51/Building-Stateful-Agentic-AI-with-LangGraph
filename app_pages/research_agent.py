import json
import time
import uuid

import streamlit as st
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

from content_engine.graphs import build_tool_agent_graph
from content_engine.ui.common import require_llm, show_llm_errors

SUGGESTIONS = {
    ":blue[:material/history_edu:] History of LangChain": "When was LangChain first released, "
    "and how many years ago was that from today?",
    ":green[:material/calculate:] Blog math": "A 1,800-word post read at 238 words per minute: "
    "how many minutes is that, rounded to one decimal?",
    ":orange[:material/public:] Fact check": "Who created the Python programming language, "
    "and in which year was it first released?",
}
TOOL_LABELS = {
    "wikipedia_search": "Searched Wikipedia",
    "calculator": "Calculated",
    "get_current_datetime": "Checked the date and time",
    "text_statistics": "Measured the text",
}


def step_label(name: str, args: dict) -> str:
    detail = next(iter(args.values()), "") if args else ""
    detail = str(detail)
    detail = detail if len(detail) <= 60 else detail[:57] + "..."
    return f"{TOOL_LABELS.get(name, name)}: {detail}" if detail else TOOL_LABELS.get(name, name)


def group_turns(messages: list[BaseMessage]) -> list[dict]:
    """Group the checkpointed messages into turns: question, tool steps, answer."""
    turns: list[dict] = []
    for message in messages:
        if isinstance(message, HumanMessage):
            turns.append({"question": message.text, "steps": {}, "answer": ""})
        elif not turns:
            continue
        elif isinstance(message, AIMessage) and message.tool_calls:
            for call in message.tool_calls:
                turns[-1]["steps"][call["id"]] = {
                    "label": step_label(call["name"], call["args"]),
                    "args": call["args"],
                    "result": "",
                    "error": False,
                }
        elif isinstance(message, ToolMessage) and message.tool_call_id in turns[-1]["steps"]:
            step = turns[-1]["steps"][message.tool_call_id]
            step["result"] = message.text
            step["error"] = message.status == "error"
        elif isinstance(message, AIMessage):
            turns[-1]["answer"] = message.text
    return turns


def clip(text: str, limit: int = 1500) -> str:
    return text if len(text) <= limit else text[:limit] + " ..."


def render_step_body(container, args: dict, result: str) -> None:
    container.code(json.dumps(args, ensure_ascii=False), language="json")
    if result:
        container.markdown(clip(result))


def new_conversation() -> None:
    st.session_state.agent_thread_id = uuid.uuid4().hex


graph = build_tool_agent_graph(
    require_llm(temperature=0), checkpointer=st.session_state.checkpointer
)
config: RunnableConfig = {
    "configurable": {"thread_id": st.session_state.agent_thread_id},
    "run_name": "streamlit_research_agent",
}
turns = group_turns(graph.get_state(config).values.get("messages", []))

with st.container(horizontal=True, vertical_alignment="center"):
    st.caption(
        "Reason → call tools → read results → answer. Tools: Wikipedia, calculator, "
        "clock and text statistics."
    )
    st.button(
        "New conversation",
        icon=":material/add_comment:",
        type="tertiary",
        on_click=new_conversation,
    )

for turn in turns:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        if steps := turn["steps"]:
            label = f"Used {len(steps)} tool{'s' if len(steps) != 1 else ''}"
            with st.status(label, type="compact", state="complete"):
                for step in steps.values():
                    state = "error" if step["error"] else "complete"
                    with st.status(step["label"], type="step", state=state) as box:
                        render_step_body(box, step["args"], step["result"])
        if turn["answer"]:
            st.markdown(turn["answer"])
        else:
            st.caption("No answer: the model call for this question failed.")

prompt = st.chat_input(
    "Ask a question the agent can research", key="agent_prompt", submit_mode="disable"
)

if not turns:
    suggestions = st.empty()
    picked = suggestions.pills(
        "Try asking", list(SUGGESTIONS), label_visibility="collapsed", key="agent_suggestion"
    )
    if picked:
        prompt = SUGGESTIONS[picked]
    if prompt:
        suggestions.empty()

if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        started = time.monotonic()
        thinking = None
        boxes: dict = {}
        answer = ""
        with show_llm_errors() as outcome:
            for update in graph.stream(
                {"messages": [HumanMessage(prompt)]}, config, stream_mode="updates"
            ):
                for values in update.values():
                    for message in (values or {}).get("messages", []):
                        if isinstance(message, AIMessage) and message.tool_calls:
                            if thinking is None:
                                thinking = st.status(":shimmer[Researching]", type="compact")
                            for call in message.tool_calls:
                                box = thinking.status(
                                    step_label(call["name"], call["args"]), type="step"
                                )
                                render_step_body(box, call["args"], "")
                                boxes[call["id"]] = box
                        elif isinstance(message, ToolMessage) and message.tool_call_id in boxes:
                            box = boxes[message.tool_call_id]
                            box.markdown(clip(message.text))
                            box.update(state="error" if message.status == "error" else "complete")
                        elif isinstance(message, AIMessage):
                            answer = message.text
            if thinking is not None:
                seconds = round(time.monotonic() - started)
                thinking.update(
                    label=f"Used {len(boxes)} tool{'s' if len(boxes) != 1 else ''} in {seconds}s",
                    state="complete",
                )
            st.markdown(answer)
    if outcome.ok:
        st.rerun()  # Redraw the turn from the checkpoint.
