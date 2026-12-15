"""Blog generation DAG.

START -> title_agent -> content_agent -> router --(non-English)--> translation_agent
                                           |                              |
                                           |                    translation_reviewer
                                           |                              |
                                           +--(English)--> finalize <-----+
                                                              |
                                                             END
"""

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from content_engine.graphs.blog.nodes import BlogNodes, route_after_content
from content_engine.graphs.blog.state import BlogState


def build_blog_graph(
    llm: BaseChatModel, checkpointer: BaseCheckpointSaver | None = None
) -> CompiledStateGraph:
    nodes = BlogNodes(llm)

    graph = StateGraph(BlogState)
    graph.add_node("title_agent", nodes.title_agent)
    graph.add_node("content_agent", nodes.content_agent)
    graph.add_node("translation_agent", nodes.translation_agent)
    graph.add_node("translation_reviewer", nodes.translation_reviewer)
    graph.add_node("finalize", nodes.finalize)

    graph.add_edge(START, "title_agent")
    graph.add_edge("title_agent", "content_agent")
    graph.add_conditional_edges(
        "content_agent",
        route_after_content,
        {"translation_agent": "translation_agent", "finalize": "finalize"},
    )
    graph.add_edge("translation_agent", "translation_reviewer")
    graph.add_edge("translation_reviewer", "finalize")
    graph.add_edge("finalize", END)

    return graph.compile(checkpointer=checkpointer, name="blog_generator")
