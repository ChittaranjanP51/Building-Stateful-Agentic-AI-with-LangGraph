# Image for Hugging Face Spaces (Docker SDK) and any container host.
# Default command serves the Streamlit UI on port 7860 (the Spaces default).
# Run the FastAPI service from the same image instead with:
#   docker run -p 8000:8000 --env-file .env content-engine \
#     uvicorn content_engine.api.main:app --host 0.0.0.0 --port 8000

FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.10 /uv /uvx /bin/

# Hugging Face Spaces runs containers as uid 1000.
RUN useradd --create-home --uid 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/app/.venv/bin:$PATH \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

# Dependencies first, so code changes don't reinstall them.
COPY --chown=user pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-default-groups --no-install-project

COPY --chown=user . .
RUN uv sync --frozen --no-default-groups

EXPOSE 7860
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
