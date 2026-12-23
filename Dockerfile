FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV HOME=/root \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_TOOL_DIR=/opt/uv/tools \
    UV_TOOL_BIN_DIR=/usr/local/bin \
    PATH="/opt/venv/bin:/usr/local/bin:${PATH}" \
    PYTHONUNBUFFERED=1

# Pinned to the 0.8.x line: the session/usage output format and the
# `colab_cli.common.state` layout are covered by contract tests.
RUN uv tool install "google-colab-cli>=0.8.0,<0.9.0" && command -v colab >/dev/null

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

# Secure by default: the /healthz and /metrics server listens on loopback only,
# so the container HEALTHCHECK works with no extra config and nothing is
# reachable from outside the container. Set COLAB_SCALER_METRICS_BIND=0.0.0.0
# to let a sibling Prometheus scrape /metrics, or COLAB_SCALER_METRICS_PORT=0
# to turn the server (and the probe) off.
ENV COLAB_SCALER_METRICS_PORT=9108 \
    COLAB_SCALER_METRICS_BIND=127.0.0.1

# With metrics disabled the probe exits 0; otherwise /healthz must answer 200.
COPY scripts/healthcheck.py /usr/local/bin/colab-scaler-healthcheck
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python3", "/usr/local/bin/colab-scaler-healthcheck"]

ENTRYPOINT ["clearml-colab-autoscaler"]
CMD ["--config", "/config/config.yaml"]
