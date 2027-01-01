FROM node:24-trixie

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/
RUN useradd --create-home --shell /bin/bash agent
WORKDIR /app
RUN chown agent:agent /app

# Keep the root-owned local evaluator outside the application collected by Harbor.
COPY benchmark/ /benchmark/

# Keep the interpreter and virtual environment outside the evolved workspace.
USER agent
ENV UV_PROJECT_ENVIRONMENT=/home/agent/packing-venv
RUN uv python install 3.13
RUN curl -fsSL https://pi.dev/install.sh | sh
ENV PATH="/home/agent/.pi/agent/bin:${PATH}"

# The base task and every checkpoint use the same build instructions.
# Copy pyproject.toml and run uv sync before copying the rest of app/ so code or
# checkpoint edits do not invalidate this layer and force a full re-download.
# Keeping uv's default cache (no --no-cache or BuildKit cache mount) bakes both
# /home/agent/packing-venv and /home/agent/.cache/uv into the image, trading a
# larger image for pre-installed dependencies and a warm uv cache at runtime.
COPY --chown=agent:agent app/pyproject.toml /app/
RUN cd /app && uv sync
COPY --chown=agent:agent app/ /app/
USER root
# Copy uv's cache and Python installation to root so the verifier (which runs as
# root) can reuse them without reinstalling or re-downloading dependencies.
RUN mkdir -p /root/.cache /root/.local/share \
    && cp -a /home/agent/.cache/uv /root/.cache/uv \
    && cp -a /home/agent/.local/share/uv /root/.local/share/uv \
    && chown -R root:root /root/.cache/uv /root/.local/share/uv
