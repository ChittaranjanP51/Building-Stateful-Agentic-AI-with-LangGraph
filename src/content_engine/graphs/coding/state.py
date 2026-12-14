"""State of the code-generation-and-execution workflow."""

import operator
from typing import Annotated, TypedDict


class Attempt(TypedDict):
    attempt: int
    code: str
    stdout: str
    stderr: str
    exit_code: int | None
    success: bool


class CodingState(TypedDict, total=False):
    task: str

    code: str
    stdout: str
    stderr: str
    exit_code: int | None
    success: bool
    attempts: int

    # Reducer: each execution appends to the log instead of overwriting it.
    history: Annotated[list[Attempt], operator.add]
