import re

import streamlit as st

from content_engine.graphs import build_blog_graph
from content_engine.ui.common import require_llm, require_review_llm, show_llm_errors

LANGUAGES = ["English", "Hindi", "Spanish", "French", "German", "Japanese", "Portuguese"]
STEP_LABELS = {
    "title_agent": "Title brainstorming agent",
    "content_agent": "Content generation agent",
    "translation_agent": "Translation agent",
    "back_translator": "Back-translation into English",
    "translation_reviewer": "Translation reviewer",
    "finalize": "Final content",
}


def step_detail(node: str, values: dict, language: str) -> str:
    if node == "title_agent":
        return f"Title: **{values['title']}**"
    if node == "content_agent":
        return f"Drafted {len(values['content'].split())} words"
    if node == "translation_agent":
        return f"Translated title and body into {language}"
    if node == "back_translator":
        return f"Translated the {language} post back into English, without the draft"
    if node == "translation_reviewer":
        problems = len(values["review_notes"])
        return f"Problems to check: {problems}" if problems else "No problems found"
    return "Assembled the Markdown document"


def smaller_headings(markdown: str) -> str:
    """Move each heading two levels down, so a post fits a half-width column. Code is kept."""
    lines, in_code = [], False
    for line in markdown.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            in_code = not in_code
        elif not in_code and re.match(r"#{1,4} ", line):
            line = "##" + line
        lines.append(line)
    return "\n".join(lines)


def show_translation(result: dict) -> None:
    """The review notes, the translated post, and the English texts side by side."""
    if notes := result["review_notes"]:
        # Streamlit reads $...$ as LaTeX, so escape prices quoted in a note.
        st.warning(
            "\n".join(f"- {note}" for note in notes).replace("$", r"\$"),
            title="Check the translation before you publish",
            icon=":material/rule:",
        )
    else:
        st.info(
            f"The reviewer found no problems. Someone who reads {result['language']} should "
            "still check it before you publish. If nobody can, compare the two English texts "
            "in **Compare in English**.",
            title="Translation reviewed",
            icon=":material/fact_check:",
        )

    post_tab, compare_tab = st.tabs(
        [f":material/translate: {result['language']} post", ":material/compare: Compare in English"]
    )
    with post_tab, st.container(border=True):
        st.markdown(result["final_content"])
    with compare_tab:
        st.caption(
            "A separate model call translated the post back into English without seeing the "
            "draft. A changed number or a dropped “not” shows up as a difference between the "
            "two texts. Clumsy wording in the translation doesn't."
        )
        draft_col, back_col = st.columns(2, border=True)
        draft = f"# {result['original_title']}\n\n{result['original_content']}"
        with draft_col:
            st.markdown("**English draft**")
            st.markdown(smaller_headings(draft))
        with back_col:
            st.markdown(f"**Back-translation from {result['language']}**")
            st.markdown(smaller_headings(result["back_translation"]))


st.caption(
    "Title agent → content agent → router → translation, back-translation and review (only "
    "for non-English) → final content. Each step is a node in a LangGraph DAG."
)

with st.form("blog_form"):
    topic = st.text_input(
        "Topic", key="blog_topic", placeholder="How LangGraph manages state in AI agents"
    )
    transcript = st.text_area(
        "Transcript (optional)",
        key="blog_transcript",
        height=140,
        placeholder="Paste a video or podcast transcript to turn it into a post",
    )
    language = st.selectbox(
        "Output language",
        LANGUAGES,
        key="blog_language",
        accept_new_options=True,
        help="Pick or type any language. Anything other than English goes through the "
        "translation agent.",
    )
    submitted = st.form_submit_button(
        "Generate post", type="primary", icon=":material/auto_awesome:"
    )

if submitted:
    if not topic.strip() and not transcript.strip():
        st.warning("Enter a topic or paste a transcript.", icon=":material/info:")
        st.stop()

    graph = build_blog_graph(require_llm(), review_llm=require_review_llm())
    inputs = {"topic": topic, "transcript": transcript, "language": language or "English"}
    state: dict = {}
    with show_llm_errors():
        with st.status(":shimmer[Running the agents]", expanded=True) as status:
            for update in graph.stream(
                inputs, stream_mode="updates", config={"run_name": "streamlit_blog"}
            ):
                for node, values in update.items():
                    state.update(values or {})
                    with st.status(STEP_LABELS.get(node, node), type="step", state="complete"):
                        st.markdown(step_detail(node, values or {}, inputs["language"]))
            label = "Post ready" if state.get("review_passed", True) else "Needs review"
            status.update(label=label, state="complete", expanded=False)
        st.session_state.blog_result = state | {"language": inputs["language"]}

if result := st.session_state.get("blog_result"):
    words = len(result["content"].split())
    slug = re.sub(r"[^a-z0-9]+", "-", result["title"].lower()).strip("-")[:60] or "blog-post"

    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(
            f"{words} words · {result['language']}"
            + (" · translated" if result.get("translated") else "")
        )
        st.download_button(
            "Download Markdown",
            data=result["final_content"],
            file_name=f"{slug}.md",
            mime="text/markdown",
            icon=":material/download:",
            on_click="ignore",
        )
    if result.get("translated"):
        show_translation(result)
    else:
        with st.container(border=True):
            st.markdown(result["final_content"])
