"""Prompt templates for the coding agent."""

from langchain_core.prompts import ChatPromptTemplate

_SYSTEM = (
    "You are an expert Python engineer. You write correct, self-contained Python 3 "
    "scripts that use only the standard library and print their results to stdout. "
    "Scripts must not read from stdin, use the network, or write files outside the "
    "current directory, and must finish within a few seconds."
)

GENERATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", _SYSTEM),
        (
            "human",
            "Task:\n{task}\n\n"
            "Write a complete Python script that solves the task and prints the result. "
            "Respond with a single ```python code block and nothing else.",
        ),
    ]
)

FIX_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", _SYSTEM),
        (
            "human",
            "Task:\n{task}\n\n"
            "Your previous script:\n```python\n{code}\n```\n\n"
            "It failed (exit code {exit_code}). stderr:\n```\n{stderr}\n```\n\n"
            "Find the bug and fix it. Respond with a single corrected ```python code block "
            "and nothing else.",
        ),
    ]
)
