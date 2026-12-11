FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV HOME=/root \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_TOOL_DIR=/opt/uv/tools \
    UV_TOOL_BIN_DIR=/usr/local/bin \
    PATH="/opt/venv/bin:/usr/local/bin:${PATH}" \
    PYTHONUNBUFFERED=1

RUN uv tool install google-colab-cli && command -v colab >/dev/null

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN uv sync --no-dev --no-editable \
    && rm -rf /root/.cache/uv \
    && clearml-colab-autoscaler --help >/dev/null \
    && clearml-colab-prefetch --help >/dev/null \
    && colab --help >/dev/null

LABEL org.opencontainers.image.source="https://github.com/rxho/clearml-colab-autoscaler" \
    org.opencontainers.image.description="ClearML CloudDriver plugin and Colab GPU pool autoscaler" \
    org.opencontainers.image.licenses="MIT"

ENTRYPOINT ["clearml-colab-autoscaler"]
CMD ["--config", "/config/config.yaml"]
