"""State shared by every node of the blog workflow."""

from typing import TypedDict


class BlogState(TypedDict, total=False):
    # Inputs: a topic, a transcript, or both.
    topic: str
    transcript: str
    language: str

    # Filled in by the agents as the graph runs.
    title: str
    content: str
    translated: bool
    final_content: str

    # Only for translated posts: the draft before translation, the translation back into
    # English (Markdown, title included), and the review.
    original_title: str
    original_content: str
    back_translation: str
    review_passed: bool
    review_notes: list[str]
