from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from content_engine.graphs import build_chatbot_graph, build_tool_agent_graph
from tests.fakes import FunctionChatModel


def test_chatbot_remembers_within_a_thread():
    def responder(messages):
        humans = [m.text for m in messages if isinstance(m, HumanMessage)]
        return f"I have seen: {' | '.join(humans)}"

    graph = build_chatbot_graph(FunctionChatModel(responder=responder, calls=[]))
    thread_a = {"configurable": {"thread_id": "a"}}
    thread_b = {"configurable": {"thread_id": "b"}}

    graph.invoke({"messages": [HumanMessage("My name is Asha.")]}, thread_a)
    reply = graph.invoke({"messages": [HumanMessage("What is my name?")]}, thread_a)
    other = graph.invoke({"messages": [HumanMessage("Hello")]}, thread_b)

    assert reply["messages"][-1].text == "I have seen: My name is Asha. | What is my name?"
    assert len(reply["messages"]) == 4
    assert other["messages"][-1].text == "I have seen: Hello"


def test_chatbot_trims_history_sent_to_the_model():
    llm = FunctionChatModel(responder=lambda messages: "ok", calls=[])
    graph = build_chatbot_graph(llm, history_window=4)
    config = {"configurable": {"thread_id": "t"}}
    for i in range(5):
        graph.invoke({"messages": [HumanMessage(f"message {i}")]}, config)

    sent = llm.calls[-1]
    assert len(sent) <= 5  # system prompt + at most 4 history messages
    assert sent[-1].text == "message 4"
    assert len(graph.get_state(config).values["messages"]) == 10  # full history is kept


def test_tool_agent_calls_tool_then_answers():
    def responder(messages):
        if isinstance(messages[-1], ToolMessage):
            return f"The answer is {messages[-1].text}."
        return AIMessage(
            content="",
            tool_calls=[{"name": "calculator", "args": {"expression": "2 + 3 * 4"}, "id": "c1"}],
        )

    graph = build_tool_agent_graph(FunctionChatModel(responder=responder, calls=[]))
    state = graph.invoke(
        {"messages": [HumanMessage("What is 2 + 3 * 4?")]},
        {"configurable": {"thread_id": "t"}},
    )

    tool_messages = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert tool_messages[0].text == "14"
    assert state["messages"][-1].text == "The answer is 14."
