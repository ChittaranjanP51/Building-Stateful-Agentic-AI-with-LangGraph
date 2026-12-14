import os

from content_engine.graphs import build_coding_graph
from content_engine.graphs.coding import extract_code, run_python
from tests.fakes import FunctionChatModel, last_text


def test_extract_code_prefers_fenced_block():
    reply = "Here you go:\n```python\nprint('hi')\n```\nDone."
    assert extract_code(reply) == "print('hi')"
    assert extract_code("print('plain')") == "print('plain')"


def test_run_python_success_and_failure():
    ok = run_python("print(sum(range(5)))")
    assert ok.success and ok.stdout.strip() == "10"

    bad = run_python("raise ValueError('boom')")
    assert not bad.success
    assert "ValueError: boom" in bad.stderr


def test_run_python_times_out():
    result = run_python("while True: pass", timeout=1)
    assert result.timed_out and not result.success


def test_run_python_does_not_leak_secrets(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "secret-value")
    result = run_python("import os; print(os.environ.get('GROQ_API_KEY'))")
    assert result.stdout.strip() == "None"
    assert os.environ["GROQ_API_KEY"] == "secret-value"


def test_agent_fixes_its_own_error():
    def responder(messages):
        prompt = last_text(messages)
        if "previous script" in prompt:
            assert "ZeroDivisionError" in prompt  # the error is fed back to the model
            return "```python\nprint(10 // 2)\n```"
        return "```python\nprint(10 // 0)\n```"

    state = build_coding_graph(FunctionChatModel(responder=responder, calls=[])).invoke(
        {"task": "divide ten by two"}
    )

    assert state["success"] is True
    assert state["attempts"] == 2
    assert state["stdout"].strip() == "5"
    assert [a["success"] for a in state["history"]] == [False, True]


def test_agent_stops_after_max_attempts():
    llm = FunctionChatModel(responder=lambda m: "```python\nraise SystemExit(3)\n```", calls=[])
    state = build_coding_graph(llm, max_attempts=2).invoke({"task": "fail"})

    assert state["success"] is False
    assert state["attempts"] == 2
    assert state["exit_code"] == 3


def test_execution_can_be_disabled():
    llm = FunctionChatModel(responder=lambda m: "```python\nprint(1)\n```", calls=[])
    state = build_coding_graph(llm, execution_enabled=False).invoke({"task": "x"})

    assert state["code"] == "print(1)"
    assert "history" not in state or state["history"] == []
