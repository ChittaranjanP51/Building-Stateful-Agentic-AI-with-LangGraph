"""Offline demo model: scripted responses, no API key, no network for the model itself.

Select it with ``LLM_PROVIDER=demo`` (or "Demo" in the UI sidebar) to explore the app
without an LLM account. Everything around the model is real: the LangGraph graphs,
checkpointer memory, routing, tool calls (live Wikipedia, calculator, clock) and code
execution. Only the model's text is canned, and it adds latency like a hosted model.
"""

import json
import re
import time
from collections.abc import Iterator
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

_SMALL_WORDS = {"a", "an", "and", "as", "at", "by", "for", "in", "of", "on", "or", "the", "to"}
_SMALL_WORDS |= {"with"}


def _title_case(text: str) -> str:
    words = text.strip().rstrip(".?!").split()
    out = []
    for i, word in enumerate(words):
        if any(ch.isupper() for ch in word):  # keep "AI", "LangGraph", "FastAPI"
            out.append(word)
        elif i and word.lower() in _SMALL_WORDS:
            out.append(word.lower())
        else:
            out.append(word[:1].upper() + word[1:])
    return " ".join(out)


def _field(text: str, name: str) -> str:
    match = re.search(rf"^{name}:\s*(.+)$", text, re.MULTILINE)
    return match.group(1).strip() if match else ""


# ---------------------------------------------------------------------------
# Blog workflow
# ---------------------------------------------------------------------------
_BLOG_EN = """Every useful AI assistant has to remember things: what you asked a minute ago, \
which tools it already tried, and what it still has to do. That is what **{topic}** comes \
down to: treating state as a first-class part of the design instead of an afterthought.

## Why stateless agents hit a wall

A single prompt-and-response call forgets everything the moment it returns. Chain a few of \
them together and you end up passing ever-growing strings between functions, with no clear \
place to inspect, retry or resume the work.

## Model the agent as a graph

LangGraph describes an agent as a graph. **Nodes** do the work (call an LLM, run a tool), \
**edges** decide what runs next, and a typed **state** object flows through every node. A \
conditional edge acts as a router: for example, only send a post to the translation agent \
when the reader asked for another language.

## Memory is a checkpointer, not a prompt

Compile the graph with a checkpointer and every step is saved under a `thread_id`. Call the \
graph again with the same ID and it resumes the conversation with full context, while you \
send only the newest message.

## Ship it like any other service

Wrap each compiled graph in a FastAPI endpoint, trace every run in LangSmith, and pin the \
environment with uv. The agent becomes a normal, observable microservice.

**Key takeaways**

- Keep state explicit and typed.
- Use conditional edges for routing decisions.
- Let a checkpointer own memory.
- Trace everything before you scale anything."""

_BLOG_FR = """Tout assistant IA utile doit se souvenir : de ce que vous avez demandé il y a \
une minute, des outils déjà essayés et de ce qu'il reste à faire. C'est tout l'enjeu de \
**{topic}** : faire de l'état un élément central de la conception, et non un détail.

## Pourquoi les agents sans état atteignent leurs limites

Un simple appel requête-réponse oublie tout dès qu'il se termine. Enchaînez-en plusieurs et \
vous finissez par faire circuler des chaînes de texte toujours plus longues, sans endroit \
clair pour inspecter, relancer ou reprendre le travail.

## Modéliser l'agent comme un graphe

LangGraph décrit un agent comme un graphe. Les **nœuds** effectuent le travail (appeler un \
LLM, exécuter un outil), les **arêtes** décident de la suite, et un **état** typé circule \
dans chaque nœud. Une arête conditionnelle sert de routeur : par exemple, n'envoyer un \
article à l'agent de traduction que si le lecteur a demandé une autre langue.

## La mémoire est un checkpointer, pas un prompt

Compilez le graphe avec un checkpointer et chaque étape est enregistrée sous un \
`thread_id`. Rappelez le graphe avec le même identifiant et il reprend la conversation avec \
tout son contexte, en n'envoyant que le dernier message.

## Le déployer comme n'importe quel service

Exposez chaque graphe compilé via un endpoint FastAPI, tracez chaque exécution dans \
LangSmith et figez l'environnement avec uv. L'agent devient un microservice normal et \
observable.

**Points clés**

- Gardez un état explicite et typé.
- Utilisez des arêtes conditionnelles pour le routage.
- Confiez la mémoire à un checkpointer.
- Tracez tout avant de passer à l'échelle."""

# Only French is scripted in demo mode; any other language keeps the English text.
_FRENCH = {"french", "français", "francais", "fr"}

_KNOWN_TITLES_FR = {
    "Building Stateful AI Agents with LangGraph: From Prototype to Production": (
        "Créer des agents IA avec état grâce à LangGraph : du prototype à la production"
    ),
}
_KNOWN_TOPICS_FR = {
    "building stateful ai agents with langgraph": (
        "la création d'agents IA avec état grâce à LangGraph"
    ),
}
# For the translation back into English.
_KNOWN_TITLES_EN = {fr: en for en, fr in _KNOWN_TITLES_FR.items()}
_KNOWN_TOPICS_EN = {
    "la création d'agents IA avec état grâce à LangGraph": (
        "building stateful AI agents with LangGraph"
    ),
}


def _back_translate(language: str, text: str) -> str:
    """Translate a demo translation back into English."""
    if language.lower() not in _FRENCH:  # demo "translations" only tag the English text
        return text.replace(f"[{language}] ", "")
    title, _, body = text.partition("\n\n")
    title_fr = title.removeprefix("# ").strip()
    topic = re.search(r"\*\*(.+?)\*\*", body)
    topic_fr = topic.group(1) if topic else "LangGraph"
    topic_en = _KNOWN_TOPICS_EN.get(topic_fr, topic_fr)
    return f"# {_KNOWN_TITLES_EN.get(title_fr, title_fr)}\n\n{_BLOG_EN.format(topic=topic_en)}"


def _blog_reply(prompt: str) -> str | None:
    if prompt.startswith("Brainstorm the single best blog title"):
        topic = _field(prompt, "Topic") or "Stateful AI agents"
        return f"{_title_case(topic)}: From Prototype to Production"
    if prompt.startswith("Write a blog post"):
        topic = (_field(prompt, "Topic") or "stateful AI agents").rstrip(".")
        if topic[1:2].islower():  # "Building ..." -> "building ...", keep "AI ..."
            topic = topic[0].lower() + topic[1:]
        return _BLOG_EN.format(topic=topic)
    if prompt.startswith("Translate the text below into"):
        language = re.match(r"Translate the text below into (.+?)\.", prompt)
        language_name = language.group(1).strip() if language else ""
        text = prompt.split("\n\n", 1)[1] if "\n\n" in prompt else ""
        if language_name.lower() not in _FRENCH:
            return f"[{language_name}] {text}"
        if "\n" not in text.strip():  # the title
            return _KNOWN_TITLES_FR.get(text.strip(), text)
        topic = re.search(r"\*\*(.+?)\*\*", text)
        topic_en = topic.group(1) if topic else "LangGraph"
        return _BLOG_FR.format(topic=_KNOWN_TOPICS_FR.get(topic_en.lower(), topic_en))
    if back := re.match(r"Back-translate the (.+?) text below into English", prompt):
        text = prompt.split("\n\n", 1)[1] if "\n\n" in prompt else ""
        return _back_translate(back.group(1).strip(), text)
    if review := re.match(r"Compare the (.+?) translation below", prompt):
        if review.group(1).strip().lower() in _FRENCH:
            return "PASS"
        return "FAIL\n- Demo mode only translates into French, so this text is still English."
    return None


# ---------------------------------------------------------------------------
# Coding agent
# ---------------------------------------------------------------------------
_WORD_COUNT_SCRIPT = '''import re

text = """LangGraph lets you build stateful, multi-agent applications. LangGraph models
an agent as a graph: nodes do the work, edges decide what runs next, and the state
flows through every node. With LangGraph, memory, tools and human review become part
of the graph itself, so the state is always explicit."""

stop_words = {"a", "an", "and", "as", "the", "of", "to", "so", "is", "you", "with",
              "lets", "what", "every", "through", "part", "itself", "become", "always"}
words = re.findall(r"[a-z]+", text.lower())
counts = Counter(word for word in words if word not in stop_words)

for word, count in counts.most_common(10):
    print(f"{word:<12}{count}")
'''


def _coding_reply(prompt: str) -> str:
    task = _field(prompt, "Task")
    if "common words" in prompt.lower():
        script = _WORD_COUNT_SCRIPT
        if "previous script" in prompt:  # the fix round: add the missing import
            script = "from collections import Counter\n" + script
        return f"```python\n{script}```"
    return (
        "```python\n"
        f"print({('Demo mode only has a scripted answer for word counting. Task: ' + task)!r})\n"
        "```"
    )


# ---------------------------------------------------------------------------
# Research (tool-calling) agent
# ---------------------------------------------------------------------------
def _tool_call(name: str, args: dict, n: int) -> dict:
    return {"name": name, "args": args, "id": f"demo_call_{n}", "type": "tool_call"}


def _research_plan(question: str) -> list[dict]:
    q = question.lower()
    numbers = [n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", question)]
    if ("minute" in q or "read" in q) and len(numbers) >= 2:
        return [_tool_call("calculator", {"expression": f"{numbers[0]} / {numbers[1]}"}, 1)]
    if "python" in q:
        return [_tool_call("wikipedia_search", {"query": "Python programming language"}, 1)]
    if "langchain" in q:
        return [
            _tool_call("wikipedia_search", {"query": "LangChain"}, 1),
            _tool_call("get_current_datetime", {"timezone": "UTC"}, 2),
        ]
    return []


def _research_answer(messages: list[BaseMessage]) -> str:
    start = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    question = messages[start].text
    calls = {
        call["id"]: call
        for m in messages[start:]
        if isinstance(m, AIMessage)
        for call in m.tool_calls
    }
    results = {
        calls[m.tool_call_id]["name"]: (calls[m.tool_call_id]["args"], m.text)
        for m in messages[start:]
        if isinstance(m, ToolMessage) and m.tool_call_id in calls
    }
    if "calculator" in results:
        args, value = results["calculator"]
        try:
            minutes = float(value)
        except ValueError:
            return f"The calculator returned: {value}"
        return (
            f"It takes about **{minutes:.1f} minutes** to read (`{args['expression']}` = "
            f"{minutes:.4f}). Round up and label it a **{int(-(-minutes // 1))}-minute read**."
        )
    if "wikipedia_search" in results:
        _, text = results["wikipedia_search"]
        source = re.search(r"^## (.+)$", text, re.MULTILINE)
        cite = f"\n\nSource: Wikipedia, *{source.group(1)}*." if source else ""
        if "python" in question.lower():
            return (
                "Python was created by **Guido van Rossum** and first released in **1991**. "
                "He started it in the late 1980s at CWI in the Netherlands as a successor to "
                "the ABC language." + cite
            )
        if "get_current_datetime" in results:
            _, now = results["get_current_datetime"]
            year = re.search(r"\b(20\d\d)\b", now)
            years = int(year.group(1)) - 2022 if year else None
            ago = f" That was about **{years} years ago** (today is {now})." if years else ""
            return "LangChain was first released in **October 2022**." + ago + cite
        return "Here is what Wikipedia says:\n\n" + text[:600] + cite
    return "I couldn't find a tool result to answer that."


# ---------------------------------------------------------------------------
# Chat with memory
# ---------------------------------------------------------------------------
def _chat_reply(messages: list[BaseMessage]) -> str:
    humans = [m.text for m in messages if isinstance(m, HumanMessage)]
    last = humans[-1].lower() if humans else ""
    history = " ".join(humans[:-1])

    audience_match = re.search(
        r"(?:writing for|audience is|readers are)\s+([^.,!?\n]+)", " ".join(humans), re.I
    )
    audience = audience_match.group(1).strip() if audience_match else None
    name_match = re.search(r"my name is\s+([A-Z][\w-]*)", " ".join(humans))

    if "my name" in last and "?" in last:
        if name_match:
            return f"Your name is **{name_match.group(1)}**. You told me earlier."
        return "You haven't told me your name yet."
    if any(word in last for word in ("which", "best", "fits", "pick")) and history:
        who = f"**{audience}**" if audience else "your readers"
        return (
            f"For {who}, I'd pick **idea 2, \"Build your first AI agent in 50 lines of "
            'Python"**. It starts from code they can run today, introduces one new idea at '
            "a time (state, then tools, then memory) and ends with a working project they "
            "can show. Ideas 1 and 3 assume more background."
        )
    if "idea" in last or "suggest" in last or "topics" in last:
        for_whom = f" for {audience}" if audience else ""
        return (
            f"Here are three blog ideas{for_whom}:\n\n"
            "1. **What makes an AI agent different from a chatbot?** A plain-language tour "
            "of state, tools and planning.\n"
            '2. **"Build your first AI agent in 50 lines of Python"**: a hands-on tutorial '
            "with LangGraph.\n"
            "3. **Agents in production**: memory, tracing and cost control, with real "
            "failure stories."
        )
    if name_match and "my name is" in last:
        return f"Nice to meet you, {name_match.group(1)}! What are you writing about?"
    return (
        "Happy to help. Tell me who you're writing for and what you want readers to do "
        "after reading, and I'll suggest an angle and an outline."
    )


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------
class DemoChatModel(BaseChatModel):
    """Scripted chat model for offline demos. Not an LLM: replies are canned."""

    latency: float = 0.9  # seconds before a reply, like a hosted model
    token_delay: float = 0.025  # seconds between streamed tokens

    @property
    def _llm_type(self) -> str:
        return "demo"

    def _reply(self, messages: list[BaseMessage]) -> AIMessage:
        last = messages[-1]
        system = messages[0].text if isinstance(messages[0], SystemMessage) else ""
        if isinstance(last, ToolMessage):
            return AIMessage(content=_research_answer(messages))
        prompt = last.text
        if (blog := _blog_reply(prompt)) is not None:
            return AIMessage(content=blog)
        if prompt.startswith("Task:"):
            return AIMessage(content=_coding_reply(prompt))
        if "research assistant" in system:
            if plan := _research_plan(prompt):
                return AIMessage(content="", tool_calls=plan)
            return AIMessage(content="I can answer that best with a specific factual question.")
        return AIMessage(content=_chat_reply(messages))

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kw: Any
    ) -> ChatResult:
        reply = self._reply(messages)
        time.sleep(min(self.latency + len(reply.text) / 2500, 2.5) if self.latency else 0)
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def _stream(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kw: Any
    ) -> Iterator[ChatGenerationChunk]:
        reply = self._reply(messages)
        time.sleep(self.latency / 2)
        if reply.tool_calls:
            chunk = AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": i}
                    for i, c in enumerate(reply.tool_calls)
                ],
            )
            yield ChatGenerationChunk(message=chunk)
            return
        for token in re.findall(r"\S+\s*", reply.text):
            time.sleep(self.token_delay)
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=token))
            if run_manager:
                run_manager.on_llm_new_token(token, chunk=chunk)
            yield chunk

    def bind_tools(self, tools: Any, **kwargs: Any) -> "DemoChatModel":
        return self
