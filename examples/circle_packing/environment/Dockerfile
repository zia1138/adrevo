FROM node:24-trixie

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

RUN useradd --create-home --shell /bin/bash agent

WORKDIR /app
COPY main.py .
COPY evaluate.py .
COPY pyproject.toml .
RUN uv sync 

RUN chown -R agent:agent /app
