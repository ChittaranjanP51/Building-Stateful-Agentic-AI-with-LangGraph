"""HTTP endpoints. Each one is a thin adapter around a compiled LangGraph graph."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from content_engine import __version__
from content_engine.api.dependencies import (
    get_blog_graph,
    get_chatbot_graph,
    get_coding_graph,
    get_tool_agent_graph,
)
from content_engine.api.schemas import (
    AgentResponse,
    BlogRequest,
    BlogResponse,
    ChatRequest,
    ChatResponse,
    CodeRequest,
    CodeResponse,
    HealthResponse,
    ToolCall,
)
from content_engine.config import get_settings
from content_engine.llm import default_model, review_choice

router = APIRouter()

BlogGraph = Annotated[CompiledStateGraph, Depends(get_blog_graph)]
ChatbotGraph = Annotated[CompiledStateGraph, Depends(get_chatbot_graph)]
ToolAgentGraph = Annotated[CompiledStateGraph, Depends(get_tool_agent_graph)]
CodingGraph = Annotated[CompiledStateGraph, Depends(get_coding_graph)]


def _thread_config(thread_id: str, run_name: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}, "run_name": run_name}


@router.get("/health", response_model=HealthResponse, tags=["meta"])
async def health() -> HealthResponse:
    settings = get_settings()
    review_provider, review_model, _ = review_choice()
    return HealthResponse(
        status="ok",
        version=__version__,
        provider=settings.provider,
        model=default_model(settings.provider),
        review_provider=review_provider,
        review_model=review_model,
        langsmith_tracing=settings.langsmith_tracing,
    )


@router.post("/generate_blog", response_model=BlogResponse, tags=["content"])
async def generate_blog(request: BlogRequest, graph: BlogGraph) -> BlogResponse:
    """Run the multi-agent DAG: title -> content -> (translate -> back-translate -> review?)
    -> final content."""
    state = await graph.ainvoke(
        {
            "topic": request.topic or "",
            "transcript": request.transcript or "",
            "language": request.language,
        },
        config={"run_name": "generate_blog", "tags": ["api", "blog"]},
    )
    return BlogResponse(
        title=state["title"],
        content=state["content"],
        language=request.language,
        translated=state.get("translated", False),
        final_content=state["final_content"],
        original_title=state.get("original_title"),
        original_content=state.get("original_content"),
        back_translation=state.get("back_translation"),
        review_passed=state.get("review_passed"),
        review_notes=state.get("review_notes", []),
    )


@router.post("/chat", response_model=ChatResponse, tags=["agents"])
async def chat(request: ChatRequest, graph: ChatbotGraph) -> ChatResponse:
    """Stateful chat: send the same thread_id to continue a conversation."""
    thread_id = request.thread_id or str(uuid.uuid4())
    state = await graph.ainvoke(
        {"messages": [HumanMessage(request.message)]},
        config=_thread_config(thread_id, "chat"),
    )
    return ChatResponse(reply=state["messages"][-1].text, thread_id=thread_id)


@router.post("/agent", response_model=AgentResponse, tags=["agents"])
async def agent(request: ChatRequest, graph: ToolAgentGraph) -> AgentResponse:
    """Reasoning agent that can call tools (Wikipedia, calculator, clock, text stats)."""
    thread_id = request.thread_id or str(uuid.uuid4())
    state = await graph.ainvoke(
        {"messages": [HumanMessage(request.message)]},
        config=_thread_config(thread_id, "tool_agent"),
    )
    messages = state["messages"]
    # The checkpoint holds the whole thread; report only this turn's tool calls.
    turn_start = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    tool_calls = [
        ToolCall(name=call["name"], args=call["args"])
        for message in messages[turn_start:]
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    ]
    return AgentResponse(reply=messages[-1].text, thread_id=thread_id, tool_calls=tool_calls)


@router.post("/generate_code", response_model=CodeResponse, tags=["agents"])
async def generate_code(request: CodeRequest, graph: CodingGraph) -> CodeResponse:
    """Generate Python for a task, run it, and self-correct on errors."""
    state = await graph.ainvoke(
        {"task": request.task}, config={"run_name": "generate_code", "tags": ["api", "code"]}
    )
    history = state.get("history", [])
    return CodeResponse(
        code=state["code"],
        executed=bool(history),
        success=state.get("success", False),
        stdout=state.get("stdout", ""),
        stderr=state.get("stderr", ""),
        attempts=state["attempts"],
        history=history,
    )
