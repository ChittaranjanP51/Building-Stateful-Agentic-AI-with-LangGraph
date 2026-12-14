"""A scriptable fake chat model so graphs can be tested without calling Groq."""

from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class FunctionChatModel(BaseChatModel):
    """Answers with ``responder(messages)``; records every prompt it receives."""

    responder: Callable[[list[BaseMessage]], AIMessage | str]
    calls: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "function-fake"

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        self.calls.append(messages)
        reply = self.responder(messages)
        message = reply if isinstance(reply, AIMessage) else AIMessage(content=reply)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "FunctionChatModel":
        return self


def last_text(messages: list[BaseMessage]) -> str:
    return messages[-1].text
