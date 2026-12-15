---
title: Content Generation Engine
emoji: ✍️
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Content Generation Engine

A production-style, multi-agent content generation engine built with **LangGraph**, served as
microservices with **FastAPI**, observable with **LangSmith**, managed with **uv**, and shipped
with a **Streamlit** UI that deploys to **Hugging Face Spaces**. Inference runs on **Groq**.

> The YAML block at the top of this file is Hugging Face Spaces configuration.
> GitHub shows it as a table; Spaces reads it to build the Docker app.

## How it works

```mermaid
flowchart LR
    subgraph S1["Stage 1 · uv"]
        UV["pyproject.toml + uv.lock<br/>reproducible env"]
    end
    subgraph S2["Stage 2 · LangGraph DAG"]
        IN([Topic / transcript]) --> T[Title agent]
        T --> C[Content agent]
        C --> R{Router:<br/>translate?}
        R -- non-English --> TR[Translation agent]
        TR --> BT[Back-translation<br/>into English]
        BT --> RV[Translation reviewer]
        R -- English --> F([Final content])
        RV --> F
    end
    subgraph S3["Stage 3 · FastAPI"]
        API["POST /generate_blog<br/>/chat · /agent · /generate_code"]
    end
    subgraph S4["Stage 4 · LangSmith"]
        LS["Traces, latency, token usage,<br/>debugging"]
    end
    S1 --> S2 --> S3 --> S4
    S3 --> OUT([Automated blog posts])
```

The project includes four LangGraph workflows. Each one covers a core idea:

| Graph | What it shows | Where |
|---|---|---|
| **Blog generator** | Multi-agent DAG, shared typed state, conditional routing (the router only sends non-English requests to the translation agent), a back-translation and a reviewer that [check each translation](#how-translations-are-checked) | [graphs/blog](src/content_engine/graphs/blog/) |
| **Chat with memory** | Stateful graphs: a checkpointer stores each conversation by `thread_id`; only the last N messages are sent to the model | [graphs/chatbot](src/content_engine/graphs/chatbot/) |
| **Research agent** | Tool use and reasoning (ReAct loop): the model calls Wikipedia, a safe calculator, a clock and a text-stats tool, then answers | [graphs/tool_agent](src/content_engine/graphs/tool_agent/) |
| **Coding agent** | Generates Python, **executes it**, reads the error and fixes its own code (up to N attempts) | [graphs/coding](src/content_engine/graphs/coding/) |

Every graph takes the LLM as a parameter, so the provider is a setting, not code. Only
[llm.py](src/content_engine/llm.py) knows about providers.

### How translations are checked

The workflow keeps the English draft, and checks the translation in three ways:

- **Plain code** ([review.py](src/content_engine/graphs/blog/review.py)) compares the
  translation with the draft: section headings, list items, code blocks, numbers, links and
  inline code. This part doesn't depend on a model. It reads other number formats and scripts:
  `1,000.5`, `1.000,5` and `१,०००.५` all count as the same number.
- **A back-translation** translates the post back into English, in a separate call that never
  sees the draft. Plain code then counts negations ("not", "never", "no" and similar) in each
  paragraph of both English texts, so a dropped or added "not" is reported with the paragraph
  it is in.
- **The LLM reviewer** compares the meaning of the translation and the draft, and answers pass
  or fail with notes. An answer that isn't a clear pass counts as a fail.

Nothing is rewritten: every check only reports. The UI shows the notes, and its **Compare in
English** tab puts the draft and the back-translation side by side, so someone who doesn't read
the language can check that the meaning survived. The API returns the notes and the
back-translation; the CLI prints the notes and saves the back-translation with
`--back-translation FILE`.

By default, the model that translates also back-translates and reviews, so it can repeat its own
mistake. Set a different one for those two steps with `REVIEW_PROVIDER` and `REVIEW_MODEL` (see
[LLM providers](#llm-providers)). The reviewer runs at temperature 0, so its verdict doesn't
change from run to run.

This is a check, not an approval. A back-translation won't show clumsy wording, and a number
that was converted (10 million to 1 करोड़) or written as a word is flagged even when it's right.
Have someone who reads the language check the post before you publish it.

### LLM providers

| Provider | Set in `.env` | Default model |
|---|---|---|
| **Groq** | `GROQ_API_KEY` | `openai/gpt-oss-120b` |
| **OpenAI** | `OPENAI_API_KEY` | `gpt-5.4-mini` (or `gpt-5.6-terra` for higher quality) |
| **Any OpenAI-compatible server** (Ollama, Azure OpenAI, OpenRouter, ...) | `LLM_PROVIDER=openai`, `OPENAI_BASE_URL`, `OPENAI_MODEL` | yours |
| **Demo** (no key) | `LLM_PROVIDER=demo` | scripted replies |

With `LLM_PROVIDER=auto` (the default), the app uses whichever key is set, Groq first. You can
also switch provider and model per session in the Streamlit sidebar.

To have a different model check translations, set `REVIEW_PROVIDER` (`groq`, `openai` or
`demo`), `REVIEW_MODEL`, or both. That model back-translates and reviews; the main model still
writes and translates. `REVIEW_PROVIDER` needs that provider's key in `.env`. `/health` shows
which model reviews.

**About "Llama 3":** Groq **retired its Llama 3.x chat models** (`llama-3.3-70b-versatile`,
`llama-3.1-8b-instant`) for free and developer tiers on **2026-08-16**, and its Llama 4 models
earlier, so the Groq default is its recommended replacement, `openai/gpt-oss-120b`. To run
Llama 3 itself, run it locally with [Ollama](https://ollama.com) (`ollama pull llama3.1`) and
point the OpenAI provider at it:

```bash
LLM_PROVIDER=openai
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_API_KEY=ollama
OPENAI_MODEL=llama3.1
```

**Demo mode** answers with scripted text and adds latency like a hosted model. Everything
else is real: the graphs, routing, checkpointer memory, tool calls (live Wikipedia, calculator,
clock) and code execution. It's for trying the UI without an account; the sidebar labels it.

## Quick start

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12 for you if needed.

```bash
uv sync                     # create .venv and install locked dependencies
cp .env.example .env        # then set GROQ_API_KEY or OPENAI_API_KEY
```

Run whichever interface you need:

```bash
uv run streamlit run app.py                         # Web UI      -> http://localhost:8501
uv run content-engine-api                           # REST API    -> http://127.0.0.1:8000/docs
uv run content-engine "Why AI agents need memory"   # CLI, prints Markdown
uv run content-engine "LangGraph basics" --language Hindi -o post.md --back-translation post.en.md
uv run content-engine "LangGraph basics" --provider openai
```

## REST API

Interactive docs are at `/docs` once the API is running.

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/health` | | status, model, review model, tracing on/off |
| POST | `/generate_blog` | `{"topic": "...", "transcript": "...", "language": "French"}`, with a topic, a transcript or both | `title`, `content`, `translated`, `final_content` (Markdown); for translations also `original_title`, `original_content`, `back_translation`, `review_passed`, `review_notes` |
| POST | `/chat` | `{"message": "...", "thread_id": "optional"}` | `reply`, `thread_id` (send it back to continue) |
| POST | `/agent` | `{"message": "...", "thread_id": "optional"}` | `reply`, `thread_id`, `tool_calls` |
| POST | `/generate_code` | `{"task": "..."}` | `code`, `stdout`, `stderr`, `success`, `attempts`, `history` |

```bash
curl -X POST http://127.0.0.1:8000/generate_blog \
  -H "Content-Type: application/json" \
  -d '{"topic": "State management in LangGraph", "language": "Spanish"}'
```

Errors are explicit: `503` when `GROQ_API_KEY` is missing, `502` when Groq rejects a call
(an invalid key or a retired model, for example), and `422` for invalid input.

## Observability with LangSmith

Set these in `.env` and restart:

```bash
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_PROJECT=content-generation-engine
```

Every run then appears in LangSmith as a trace: each graph node, each prompt and response,
tool calls, latency and token counts. Runs are named after where they came from
(`generate_blog`, `streamlit_chat`, `cli_blog`, ...), so you can filter API traffic from UI
traffic. No code changes are needed, because LangChain and LangGraph report to LangSmith
automatically when these variables are set.

## Deploy to Hugging Face Spaces

1. Create a Space and choose the **Docker** SDK.
2. Push this repository to the Space's git remote. The front matter at the top of this README
   and the [Dockerfile](Dockerfile) are all Spaces needs.
3. In the Space's **Settings → Variables and secrets**, add `GROQ_API_KEY` as a secret, plus
   the `LANGSMITH_*` variables if you want tracing. Visitors can also paste their own Groq key
   in the sidebar.
4. On a public Space, consider `CODE_EXECUTION_ENABLED=false` (see below).

The same image runs the API with a different command:

```bash
docker build -t content-engine .
docker run -p 8000:8000 --env-file .env content-engine \
  uvicorn content_engine.api.main:app --host 0.0.0.0 --port 8000
```

## Safety: running generated code

The coding agent runs model-written Python in a **separate process** with a timeout, an empty
temporary working directory, and an environment stripped of secrets (no `GROQ_API_KEY`). That
is process isolation, **not a sandbox**: the script runs with the same OS permissions as the
app. Run it in a container, and set `CODE_EXECUTION_ENABLED=false` anywhere untrusted users
can reach the UI or API. The agent then only writes code.

## Project layout

```
├── app.py                      # Streamlit entry point (navigation + sidebar)
├── app_pages/                  # One script per Streamlit page
├── src/content_engine/
│   ├── config.py               # Settings from env / .env (pydantic-settings)
│   ├── llm.py                  # Model factory: the only provider-specific code
│   ├── demo_llm.py             # Scripted offline model for demo mode
│   ├── cli.py                  # `content-engine` command
│   ├── graphs/
│   │   ├── blog/               # state.py · prompts.py · review.py · nodes.py · graph.py
│   │   ├── chatbot/            # memory via checkpointer + history trimming
│   │   ├── tool_agent/         # tools.py · graph.py (ReAct loop)
│   │   └── coding/             # executor.py · prompts.py · state.py · graph.py
│   ├── api/                    # FastAPI app, routes, schemas, dependency injection
│   └── ui/common.py            # Shared Streamlit helpers
├── tests/                      # pytest suite, runs offline with a fake LLM
├── scripts/record_demo.py      # Records the demo video (see below)
├── Dockerfile                  # Hugging Face Spaces / container image
└── .env.example                # Every setting, documented
```

## Development

```bash
uv run pytest               # 114 tests: graphs, providers, tools, executor, API, UI; no API key
uv run ruff check . && uv run ruff format .
uv add <package>            # add a dependency (updates pyproject.toml and uv.lock)
```

The tests replace Groq with a scripted fake model
([tests/fakes.py](tests/fakes.py)), so they run offline in a few seconds. The UI tests drive
the real Streamlit pages headlessly with `streamlit.testing.v1.AppTest`.

## Record a demo video

[scripts/record_demo.py](scripts/record_demo.py) records a narrated 1080p MP4 of the project
running on a laptop, ready for LinkedIn or a README. It runs the real `uv sync` and `pytest`,
starts the real Streamlit app and API, drives them in a headless Microsoft Edge, composites
the screenshots onto a laptop scene with captions, and adds a voice-over.

```bash
uv run python scripts/record_demo.py                    # uses the key in .env
uv run python scripts/record_demo.py --provider openai
uv run python scripts/record_demo.py --provider demo    # no key needed
uv run python scripts/record_demo.py --voice am_michael --speed 1.0
uv run python scripts/record_demo.py --no-narration
```

It writes `media/content-engine-demo.mp4` and `media/content-engine-demo.srt`. Upload the
`.srt` file as captions on LinkedIn, where most people watch with the sound off. A run takes
about 6 minutes and needs Microsoft Edge (preinstalled on Windows).

- **Voice-over:** generated offline with [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M),
  an open-source (Apache-2.0) text-to-speech model. Its files (~350 MB) download to
  `.cache/kokoro` on first use. The narration follows what actually happened: if the coding
  agent succeeds on its first try, the voice-over says so. Scenes are held longer where needed,
  so the speech never runs into the next scene.
- **Demo mode:** without a key the video is recorded in demo mode and carries a "Demo mode"
  badge, because the model text is scripted. Record with a real key before posting a video that
  presents the output as the model's.
