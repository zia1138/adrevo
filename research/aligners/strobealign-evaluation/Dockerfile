FROM docker.io/astral/uv:0.13.13-python3.13-trixie-slim AS base

FROM base AS pixi-builder
ARG PIXI_VERSION=0.86.0

# Follow pixi-docker and fetch the standalone musl binary for the target CPU.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && curl -fsSL \
        "https://github.com/prefix-dev/pixi/releases/download/v${PIXI_VERSION}/pixi-$(uname -m)-unknown-linux-musl" \
        -o /pixi \
    && chmod +x /pixi \
    && /pixi --version

FROM base
COPY --from=pixi-builder --chown=root:root --chmod=0555 /pixi /usr/local/bin/pixi

# The MCS workflow invokes GNU time by its absolute path.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates time \
    && rm -rf /var/lib/apt/lists/* \
    && uv --version \
    && pixi --version \
    && /usr/bin/time -v true

# Mount the working checkout or Modal Volume here.
WORKDIR /workspace
ENTRYPOINT []
CMD ["/bin/bash"]
