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

BACK_TRANSLATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a professional translator. You translate literally and faithfully, and "
            "you never fix, improve or complete the text you are given.",
        ),
        (
            "human",
            "Back-translate the {language} text below into English, as literally as you can. "
            "Keep every negation, number, list item and link exactly as the text has it, even "
            "where it looks wrong, and keep the Markdown structure. "
            "Return ONLY the English text.\n\n{text}",
        ),
    ]
)

REVIEW_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a bilingual editor who checks translations against the original. "
            "You report problems and never rewrite the text.",
        ),
        (
            "human",
            "Compare the {language} translation below with the original.\n\n"
            "Report every place where the meaning changed, and every sentence, list item or "
            "section that was left out or added. Ignore differences in style or word choice "
            "that keep the meaning.\n\n"
            "Write only PASS or FAIL on the first line. After FAIL, add one line per problem, "
            "starting with '- '. Write it in English and quote the words it is about.\n\n"
            "<original>\n{original}\n</original>\n\n"
            "<translation>\n{translation}\n</translation>",
        ),
    ]
)
