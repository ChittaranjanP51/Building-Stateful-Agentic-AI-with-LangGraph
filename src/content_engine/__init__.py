"""Production-grade content generation engine built with LangGraph, FastAPI and uv."""

__version__ = "0.1.0"


def main() -> None:
    """Entry point for the ``content-engine`` console script."""
    from content_engine.cli import main as cli_main

    cli_main()
