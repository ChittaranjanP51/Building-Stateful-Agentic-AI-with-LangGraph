"""Command-line blog generator: ``uv run content-engine "topic" --language French``."""

import argparse
import io
import sys
from pathlib import Path

from content_engine.graphs import build_blog_graph
from content_engine.llm import MissingAPIKeyError, get_llm, get_review_llm

STEP_LABELS = {
    "title_agent": "Title brainstorming agent",
    "content_agent": "Content generation agent",
    "translation_agent": "Translation agent",
    "back_translator": "Back-translation into English",
    "translation_reviewer": "Translation reviewer",
    "finalize": "Final content",
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate a blog post with LangGraph agents.")
    parser.add_argument("topic", nargs="?", default="", help="Blog topic.")
    parser.add_argument("--transcript", type=Path, help="Path to a transcript text file.")
    parser.add_argument("--language", default="English", help="Output language.")
    parser.add_argument(
        "--provider",
        choices=["groq", "openai", "demo"],
        help="LLM provider (defaults to LLM_PROVIDER, or whichever API key is set).",
    )
    parser.add_argument("--model", help="Model ID (defaults to GROQ_MODEL / OPENAI_MODEL).")
    parser.add_argument("-o", "--output", type=Path, help="Write the Markdown to this file.")
    parser.add_argument(
        "--back-translation",
        type=Path,
        metavar="FILE",
        help="For a translated post, write its translation back into English to this file, "
        "to compare with the English draft.",
    )
    args = parser.parse_args(argv)

    transcript = args.transcript.read_text(encoding="utf-8") if args.transcript else ""
    if not args.topic.strip() and not transcript.strip():
        parser.error("give a topic or --transcript")

    try:
        graph = build_blog_graph(
            get_llm(provider=args.provider, model=args.model),
            review_llm=get_review_llm(provider=args.provider, model=args.model),
        )
    except MissingAPIKeyError as exc:
        sys.exit(f"error: {exc}")

    final: dict = {}
    inputs = {"topic": args.topic, "transcript": transcript, "language": args.language}
    for update in graph.stream(inputs, stream_mode="updates", config={"run_name": "cli_blog"}):
        for node, values in update.items():
            print(f"[done] {STEP_LABELS.get(node, node)}", file=sys.stderr)
            final.update(values or {})

    if notes := final.get("review_notes"):
        print("Check the translation before you publish:", file=sys.stderr)
        for note in notes:
            print(f"  - {note}", file=sys.stderr)
    if args.back_translation and final.get("back_translation"):
        args.back_translation.write_text(final["back_translation"] + "\n", encoding="utf-8")
        print(f"Back-translation saved to {args.back_translation}", file=sys.stderr)

    markdown = final["final_content"]
    if args.output:
        args.output.write_text(markdown, encoding="utf-8")
        print(f"Saved to {args.output}", file=sys.stderr)
    else:
        if isinstance(sys.stdout, io.TextIOWrapper):
            sys.stdout.reconfigure(encoding="utf-8")
        print(markdown)


if __name__ == "__main__":
    main()
