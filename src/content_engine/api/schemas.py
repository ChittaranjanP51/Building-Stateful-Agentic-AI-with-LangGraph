"""Request and response models for the REST API."""

from typing import Any, Self

from pydantic import BaseModel, Field, model_validator


class BlogRequest(BaseModel):
    topic: str | None = Field(
        default=None, max_length=500, examples=["Building stateful AI agents with LangGraph"]
    )
    transcript: str | None = Field(
        default=None, max_length=50_000, description="Video/podcast transcript to turn into a post."
    )
    language: str = Field(
        default="English", max_length=40, description="Output language, e.g. 'French' or 'Hindi'."
    )

    @model_validator(mode="after")
    def require_topic_or_transcript(self) -> Self:
        if not (self.topic or "").strip() and not (self.transcript or "").strip():
            raise ValueError("Provide a topic, a transcript, or both.")
        return self


class BlogResponse(BaseModel):
    title: str
    content: str
    language: str
    translated: bool
    final_content: str = Field(description="Title and body as one Markdown document.")
    original_title: str | None = Field(
        default=None, description="Title before translation. Null for English posts."
    )
    original_content: str | None = Field(
        default=None, description="Body before translation. Null for English posts."
    )
    back_translation: str | None = Field(
        default=None,
        description="The translation translated back into English by a separate call, as "
        "Markdown, so someone who doesn't read the language can compare it with the "
        "original. Null for English posts.",
    )
    review_passed: bool | None = Field(
        default=None,
        description="Whether the translation matched the original. Null for English posts.",
    )
    review_notes: list[str] = Field(
        default=[], description="Problems a person should check before publishing."
    )


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10_000)
    thread_id: str | None = Field(
        default=None,
        max_length=100,
        description="Reuse the thread_id from a previous response to continue that conversation.",
    )


class ChatResponse(BaseModel):
    reply: str
    thread_id: str


class ToolCall(BaseModel):
    name: str
    args: dict[str, Any]


class AgentResponse(ChatResponse):
    tool_calls: list[ToolCall] = Field(description="Tools the agent called for this message.")


class CodeRequest(BaseModel):
    task: str = Field(
        min_length=1,
        max_length=5_000,
        examples=["Print the first 15 Fibonacci numbers and their sum."],
    )


class CodeAttempt(BaseModel):
    attempt: int
    code: str
    stdout: str
    stderr: str
    exit_code: int | None
    success: bool


class CodeResponse(BaseModel):
    code: str
    executed: bool
    success: bool
    stdout: str
    stderr: str
    attempts: int
    history: list[CodeAttempt]


class HealthResponse(BaseModel):
    status: str
    version: str
    provider: str
    model: str
    review_provider: str = Field(description="Provider of the translation reviewer.")
    review_model: str = Field(description="Model that back-translates and reviews translations.")
    langsmith_tracing: bool
