"""ReAct-style agent: the model reasons, calls tools, reads the results, and repeats.

START -> agent --(tool calls?)--> tools -> agent ... --(no tool calls)--> END
"""

from collections.abc import Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from content_engine.graphs.tool_agent.tools import DEFAULT_TOOLS

TOOL_AGENT_SYSTEM_PROMPT = (
    "You are a research assistant for content writers. Think step by step. "
    "Use your tools whenever they give a more accurate answer than memory: "
    "wikipedia_search for facts, calculator for any arithmetic, get_current_datetime "
    "for dates and text_statistics for word counts. Cite the Wikipedia article titles "
    "you relied on. If a tool returns an error, adjust your input and try again."
)


def build_tool_agent_graph(
    llm: BaseChatModel,
    tools: Sequence[BaseTool] | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    system_prompt: str = TOOL_AGENT_SYSTEM_PROMPT,
) -> CompiledStateGraph:
    tools = list(tools or DEFAULT_TOOLS)
    llm_with_tools = llm.bind_tools(tools)

    def agent(state: MessagesState) -> dict:
        response = llm_with_tools.invoke([SystemMessage(system_prompt), *state["messages"]])
        return {"messages": [response]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)  # -> "tools" or END
    graph.add_edge("tools", "agent")

    return graph.compile(checkpointer=checkpointer or InMemorySaver(), name="tool_agent")
