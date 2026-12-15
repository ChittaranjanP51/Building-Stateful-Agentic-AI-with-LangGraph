"""Nodes (agents) and the router of the blog workflow."""

from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser

from content_engine.graphs.blog.prompts import (
    BACK_TRANSLATE_PROMPT,
    CONTENT_PROMPT,
    REVIEW_PROMPT,
    TITLE_PROMPT,
    TRANSLATE_PROMPT,
)
from content_engine.graphs.blog.review import (
    find_mismatches,
    find_negation_changes,
    parse_verdict,
)
from content_engine.graphs.blog.state import BlogState

ENGLISH_ALIASES = {"", "en", "eng", "english", "en-us", "en-gb"}


def build_source(state: BlogState) -> str:
    """Describe the input material, whether it is a topic, a transcript or both."""
    parts = []
    if topic := (state.get("topic") or "").strip():
        parts.append(f"Topic: {topic}")
    if transcript := (state.get("transcript") or "").strip():
        parts.append(f"Transcript:\n{transcript}")
    return "\n\n".join(parts)


def clean_title(raw: str) -> str:
    """Keep the first non-empty line and strip markdown, quotes and a 'Title:' prefix."""
    decoration = "\"'*` "
    line = next((ln.strip() for ln in raw.splitlines() if ln.strip()), "")
    line = line.lstrip("#").strip(decoration)
    if line.lower().startswith("title:"):
        line = line[len("title:") :]
    return line.strip(decoration)


def strip_leading_h1(content: str) -> str:
    """Drop a leading '# heading' line if the model repeated the title."""
    text = content.lstrip()
    if text.startswith("# "):
        _, _, rest = text.partition("\n")
        return rest.lstrip()
    return text


def to_markdown(title: str, content: str) -> str:
    """One Markdown document: the title as a heading, then the body."""
    return f"# {title}\n\n{content.strip()}\n"


def needs_translation(language: str | None) -> bool:
    return (language or "").strip().lower() not in ENGLISH_ALIASES


class BlogNodes:
    """Each method is one LangGraph node. The LLMs are injected so tests can fake them.

    ``review_llm`` back-translates and reviews the translation. It can be a different model
    from ``llm``, so the model that translates isn't the only one checking its work.
    """

    def __init__(self, llm: BaseChatModel, review_llm: BaseChatModel | None = None) -> None:
        review_llm = review_llm or llm
        parser = StrOutputParser()
        self.title_chain = (TITLE_PROMPT | llm | parser).with_config(run_name="title_chain")
        self.content_chain = (CONTENT_PROMPT | llm | parser).with_config(run_name="content_chain")
        self.translate_chain = (TRANSLATE_PROMPT | llm | parser).with_config(
            run_name="translate_chain"
        )
        self.back_translate_chain = (BACK_TRANSLATE_PROMPT | review_llm | parser).with_config(
            run_name="back_translate_chain"
        )
        self.review_chain = (REVIEW_PROMPT | review_llm | parser).with_config(
            run_name="review_chain"
        )

    def title_agent(self, state: BlogState) -> BlogState:
        raw = self.title_chain.invoke({"source": build_source(state)})
        return {"title": clean_title(raw)}

    def content_agent(self, state: BlogState) -> BlogState:
        content = self.content_chain.invoke(
            {"title": state["title"], "source": build_source(state)}
        )
        return {"content": strip_leading_h1(content), "translated": False}

    def translation_agent(self, state: BlogState) -> BlogState:
        language = state["language"].strip()
        title, content = self.translate_chain.batch(
            [
                {"language": language, "text": state["title"]},
                {"language": language, "text": state["content"]},
            ]
        )
        return {
            "original_title": state["title"],
            "original_content": state["content"],
            "title": clean_title(title),
            "content": strip_leading_h1(content),
            "translated": True,
        }

    def back_translator(self, state: BlogState) -> BlogState:
        """Translate the translation back into English, in a call that never sees the draft.

        Someone who doesn't read the language can then compare two English texts.
        """
        text = self.back_translate_chain.invoke(
            {
                "language": state["language"].strip(),
                "text": to_markdown(state["title"], state["content"]),
            }
        )
        return {"back_translation": text.strip()}

    def translation_reviewer(self, state: BlogState) -> BlogState:
        """Compare the translation with the original draft. Reports, never rewrites."""
        original = to_markdown(state["original_title"], state["original_content"])
        translation = to_markdown(state["title"], state["content"])
        answer = self.review_chain.invoke(
            {
                "language": state["language"].strip(),
                "original": original,
                "translation": translation,
            }
        )
        notes = (
            find_mismatches(original, translation)
            + find_negation_changes(original, state["back_translation"])
            + parse_verdict(answer)
        )
        return {"review_passed": not notes, "review_notes": notes}

    @staticmethod
    def finalize(state: BlogState) -> BlogState:
        return {"final_content": to_markdown(state["title"], state["content"])}


def route_after_content(state: BlogState) -> Literal["translation_agent", "finalize"]:
    """Router (conditional edge): translate only when a non-English language is requested."""
    return "translation_agent" if needs_translation(state.get("language")) else "finalize"
