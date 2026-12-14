"""Self-correcting coding agent.

    START -> generate_code -> execute_code --(success or out of attempts)--> END
                  ^                 |
                  \\---(error: fix)--/

With execution disabled the graph is just START -> generate_code -> END.
"""

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from content_engine.graphs.coding.executor import extract_code, run_python
from content_engine.graphs.coding.prompts import FIX_PROMPT, GENERATE_PROMPT
from content_engine.graphs.coding.state import CodingState


def build_coding_graph(
    llm: BaseChatModel,
    max_attempts: int = 3,
    timeout_seconds: float = 15,
    execution_enabled: bool = True,
) -> CompiledStateGraph:
    parser = StrOutputParser()
    generate_chain = (GENERATE_PROMPT | llm | parser).with_config(run_name="generate_chain")
    fix_chain = (FIX_PROMPT | llm | parser).with_config(run_name="fix_chain")

    def generate_code(state: CodingState) -> CodingState:
        attempts = state.get("attempts", 0)
        if attempts and not state.get("success"):
            reply = fix_chain.invoke(
                {
                    "task": state["task"],
                    "code": state["code"],
                    "exit_code": state.get("exit_code"),
                    "stderr": state.get("stderr") or "(empty)",
                }
            )
        else:
            reply = generate_chain.invoke({"task": state["task"]})
        return {"code": extract_code(reply), "attempts": attempts + 1}

    def execute_code(state: CodingState) -> CodingState:
        result = run_python(state["code"], timeout=timeout_seconds)
        return {
            "stdout": result.stdout,
            "stderr": result.stderr,
            "exit_code": result.exit_code,
            "success": result.success,
            "history": [
                {
                    "attempt": state["attempts"],
                    "code": state["code"],
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                    "exit_code": result.exit_code,
                    "success": result.success,
                }
            ],
        }

    def should_retry(state: CodingState) -> str:
        if state["success"] or state["attempts"] >= max_attempts:
            return END
        return "generate_code"

    graph = StateGraph(CodingState)
    graph.add_node("generate_code", generate_code)
    graph.add_edge(START, "generate_code")

    if execution_enabled:
        graph.add_node("execute_code", execute_code)
        graph.add_edge("generate_code", "execute_code")
        graph.add_conditional_edges("execute_code", should_retry)
    else:
        graph.add_edge("generate_code", END)

    return graph.compile(name="coding_agent")
