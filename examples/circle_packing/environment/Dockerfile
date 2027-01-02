FROM node:24-trixie

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/
RUN useradd --create-home --shell /bin/bash agent
WORKDIR /app
RUN chown agent:agent /app && install -d -o agent -g agent /benchmark

USER agent
RUN uv python install 3.13
RUN curl -fsSL https://pi.dev/install.sh | sh
ENV PATH="/home/agent/.pi/agent/bin:${PATH}"

# Bake separate project environments before copying frequently edited code.
# Both use the agent's Python installation and uv download cache.
COPY --chown=agent:agent benchmark/pyproject.toml /benchmark/
RUN uv sync --project /benchmark --link-mode copy
COPY --chown=agent:agent app/pyproject.toml /app/
RUN uv sync --project /app

USER root
# The evaluator runs with --no-sync. Keep its files independent of the agent's cache.
RUN chown -R root:root /benchmark
# Copy uv's cache and Python installation to root so the verifier (which runs as
# root) can reuse them without reinstalling or re-downloading dependencies.
RUN mkdir -p /root/.cache /root/.local/share \
    && cp -a /home/agent/.cache/uv /root/.cache/uv \
    && cp -a /home/agent/.local/share/uv /root/.local/share/uv \
    && chown -R root:root /root/.cache/uv /root/.local/share/uv

# Changes to the implementation reuse both environments and the verifier cache.
COPY benchmark/ /benchmark/
COPY --chown=agent:agent app/ /app/
