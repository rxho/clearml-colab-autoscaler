"""Container ``HEALTHCHECK`` for the autoscaler's ``/healthz`` endpoint.

Standard library only, so it runs on the image's bare ``python3``. The image
enables the endpoints on loopback by default (``COLAB_SCALER_METRICS_PORT=9108``,
``COLAB_SCALER_METRICS_BIND=127.0.0.1``), so this probe works with no extra
config. The probe always targets loopback; a bind address must include it.
Deployments that turn metrics off stay healthy: with no
``COLAB_SCALER_METRICS_PORT`` (or ``0``) the check exits ``0`` without probing.
"""

from __future__ import annotations

import os
import sys
import urllib.request

PORT_VARIABLE = "COLAB_SCALER_METRICS_PORT"


def main(argv: list[str] | None = None) -> int:
    port = os.environ.get(PORT_VARIABLE, "").strip()
    if not port or port == "0":
        return 0
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=4) as response:
            return 0 if response.status == 200 else 1
    except Exception:
        # Unreachable, refused, or timed out: the orchestrator retries.
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
