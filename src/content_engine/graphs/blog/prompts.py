"""Prompt templates for the blog agents."""

from langchain_core.prompts import ChatPromptTemplate

TITLE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an expert content strategist and headline writer. "
            "You write blog titles that are specific, engaging and SEO-friendly.",
        ),
        (
            "human",
            "Brainstorm the single best blog title for the source material below.\n"
            "Return ONLY the title text: no quotes, no markdown, no explanation.\n\n"
            "{source}",
        ),
    ]
)

CONTENT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a senior writer who turns ideas and transcripts into clear, "
            "well-structured blog posts for a technical but busy audience.",
        ),
        (
            "human",
            'Write a blog post in Markdown for the title "{title}".\n\n'
            "Requirements:\n"
            "- An engaging introduction that states why the topic matters.\n"
            "- 3 to 5 sections, each with a `##` heading.\n"
            "- Concrete examples; code snippets only where they help.\n"
            "- A conclusion with key takeaways as a bullet list.\n"
            "- About 600 to 900 words.\n"
            "- Do not repeat the title as a `#` heading.\n\n"
            "Base the post on this source material:\n\n{source}",
        ),
    ]
)

TRANSLATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a professional translator. You translate faithfully and keep the "
            "original tone, Markdown structure, code blocks and technical terms.",
        ),
        (
            "human",
            "Translate the text below into {language}. Return ONLY the translated text.\n\n{text}",
        ),
    ]
)
