# Image unique de MAINTiDOC : API, serveurs MCP, Streamlit et bot (la commande change).
# Versions figées : Python 3.11.14, uv 0.11.14, dépendances de uv.lock (--frozen).
FROM python:3.11.14-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.11.14 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Dépendances d'abord : cette couche reste en cache tant que uv.lock ne change pas.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY README.md ./
COPY src ./src
COPY clients ./clients
COPY scripts ./scripts
RUN uv sync --frozen --no-dev

# Sans privilèges ; data/ et le cache des modèles Hugging Face sont montés par Compose.
RUN useradd --create-home --uid 1000 maintidoc \
    && mkdir -p /app/data /home/maintidoc/.cache/huggingface \
    && chown -R maintidoc /app/data /home/maintidoc/.cache
USER maintidoc

EXPOSE 8010 8503
CMD ["maintidoc-api"]
