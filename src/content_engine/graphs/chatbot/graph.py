"""Stateful chatbot: a one-node graph whose memory lives in a LangGraph checkpointer.

Every call with the same ``thread_id`` resumes the stored conversation, so the
caller only sends the newest message.
"""

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage, trim_messages
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph

CHATBOT_SYSTEM_PROMPT = (
    "You are a helpful writing assistant for a content team. You brainstorm ideas, "
    "outline posts and give concise, practical feedback. Remember what the user told "
    "you earlier in the conversation and refer back to it when useful."
)


def build_chatbot_graph(
    llm: BaseChatModel,
    checkpointer: BaseCheckpointSaver | None = None,
    history_window: int = 20,
    system_prompt: str = CHATBOT_SYSTEM_PROMPT,
) -> CompiledStateGraph:
    def chatbot(state: MessagesState) -> dict:
        # The full history stays in the checkpoint; only the last N messages
        # are sent to the model, to stay inside its context window.
        recent = trim_messages(
            state["messages"],
            max_tokens=history_window,
            token_counter=len,
            strategy="last",
            start_on="human",
        )
        response = llm.invoke([SystemMessage(system_prompt), *recent])
        return {"messages": [response]}

    graph = StateGraph(MessagesState)
    graph.add_node("chatbot", chatbot)
    graph.add_edge(START, "chatbot")
    graph.add_edge("chatbot", END)

    return graph.compile(checkpointer=checkpointer or InMemorySaver(), name="chatbot")
