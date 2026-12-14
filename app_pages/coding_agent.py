import streamlit as st

from content_engine.config import get_settings
from content_engine.graphs import build_coding_graph
from content_engine.ui.common import require_llm, show_llm_errors

settings = get_settings()

st.caption(
    "Generate code → run it → if it fails, read the error and fix it "
    f"(up to {settings.code_max_attempts} attempts)."
)
if settings.code_execution_enabled:
    st.caption(
        f":material/warning: Generated code runs in a separate Python process on this server "
        f"with a {settings.code_exec_timeout_seconds}s time limit and no API keys in its "
        "environment. That is not a security sandbox."
    )
else:
    st.info(
        "Code execution is off (`CODE_EXECUTION_ENABLED=false`), so the agent only writes code.",
        icon=":material/block:",
    )

with st.form("code_form"):
    task = st.text_area(
        "Task",
        key="code_task",
        height=110,
        placeholder="Find the 10 most common words in a short paragraph about LangGraph "
        "and print them with their counts",
    )
    submitted = st.form_submit_button(
        "Write and run code", type="primary", icon=":material/play_arrow:"
    )

if submitted:
    if not task.strip():
        st.warning("Describe a task first.", icon=":material/info:")
        st.stop()

    graph = build_coding_graph(
        require_llm(temperature=0),
        max_attempts=settings.code_max_attempts,
        timeout_seconds=settings.code_exec_timeout_seconds,
        execution_enabled=settings.code_execution_enabled,
    )
    state: dict = {"history": []}
    with show_llm_errors():
        with st.status(":shimmer[Working on it]", expanded=True) as status:
            for update in graph.stream(
                {"task": task}, stream_mode="updates", config={"run_name": "streamlit_code"}
            ):
                for node, values in update.items():
                    values = dict(values or {})
                    state["history"] += values.pop("history", [])
                    state.update(values)
                    if node == "generate_code":
                        with st.status(
                            f"Attempt {values['attempts']}: wrote the script",
                            type="step",
                            state="complete",
                        ):
                            st.code(values["code"], language="python")
                    else:
                        ok = values["success"]
                        label = (
                            "Ran successfully"
                            if ok
                            else f"Failed (exit code {values['exit_code']})"
                        )
                        with st.status(label, type="step", state="complete" if ok else "error"):
                            st.code(
                                (values["stdout"] if ok else values["stderr"]) or "(no output)",
                                language="text",
                            )
            status.update(label="Done", state="complete", expanded=False)
        st.session_state.code_result = state

if result := st.session_state.get("code_result"):
    attempts = result.get("attempts", 0)
    if not result["history"]:
        st.info("The script was written but not run.", icon=":material/code:")
    elif result.get("success"):
        st.success(
            f"The script ran successfully after {attempts} attempt{'s' if attempts != 1 else ''}.",
            icon=":material/check_circle:",
        )
    else:
        st.error(
            f"The script still fails after {attempts} attempts. The last error is below.",
            icon=":material/error:",
        )

    st.subheader("Script")
    st.code(result["code"], language="python")
    if result["history"]:
        st.subheader("Output")
        st.code(
            (result.get("stdout") if result.get("success") else result.get("stderr"))
            or "(no output)",
            language="text",
        )
