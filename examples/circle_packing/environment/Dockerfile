FROM node:24-trixie

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/
RUN useradd --create-home --shell /bin/bash agent
WORKDIR /app
RUN chown agent:agent /app

# Keep the interpreter and virtual environment outside the evolved workspace.
USER agent
ENV UV_PROJECT_ENVIRONMENT=/home/agent/packing-venv
RUN uv python install 3.13
RUN curl -fsSL https://pi.dev/install.sh | sh
ENV PATH="/home/agent/.pi/agent/bin:${PATH}"

# The base task and every checkpoint use the same build instructions.
COPY --chown=agent:agent app/ /app/
USER root
