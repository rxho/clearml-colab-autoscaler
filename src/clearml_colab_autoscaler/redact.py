"""Central redaction for subprocess output, exceptions, and log lines.

Every secret-bearing string that leaves this process — CLI stdout/stderr,
raised exception messages, and log records — must pass through :func:`redact`.
"""

from __future__ import annotations

import logging
import re
import threading

_PROXY_TOKEN_RE = re.compile(r"(?i)proxy-token=[^\s&'\"]+")
_COLAB_RUNTIME_TOKEN_RE = re.compile(
    r"(?i)(?:x-colab-runtime-proxy-token\s*:\s*[^\s'\"]+|colab-runtime-proxy-token[^\s&'\"]*)"
)
_NAMED_SECRET_RE = re.compile(
    r"(?i)(secret_key|CLEARML_API_SECRET_KEY|git_pass)"
    r"(\s*[=:]\s*)"
    r"(?:(['\"])(?P<quoted>.*?)\3|(?P<bare>[^\s,}&]+))"
)

# Webhook URLs carry a bearer token in the path (Slack, Discord, Feishu, and
# most other chat bots). Keep the host so a log line stays useful, drop the rest.
_WEBHOOK_URL_RE = re.compile(
    r"(?i)(?P<origin>https?://[^\s/\"'<>]+)"
    r"(?:"
    r"/services/[^\s\"'<>]+"  # Slack
    r"|/api/webhooks/[^\s\"'<>]+"  # Discord
    r"|/open-apis/bot/[^\s\"'<>]+"  # Feishu
    r"|/[^\s\"'<>]*(?:hooks?|webhooks?)/[^\s\"'<>]+"  # generic "<...>/hook/<token>"
    r")"
)

_MIN_REGISTERED_LENGTH = 4
_registry: set[str] = set()
_lock = threading.Lock()


def register_secrets(*values: str | None) -> None:
    """Remember secret values so they are masked wherever they appear."""
    with _lock:
        for value in values:
            if value and len(value) >= _MIN_REGISTERED_LENGTH:
                _registry.add(value)


def clear_registered_secrets() -> None:
    """Drop registered values. Intended for tests."""
    with _lock:
        _registry.clear()


def registered_secrets() -> tuple[str, ...]:
    with _lock:
        return tuple(sorted(_registry, key=len, reverse=True))


def _replace_named(match: re.Match[str]) -> str:
    key = match.group(1)
    sep = match.group(2)
    if match.group("quoted") is not None:
        quote = match.group(3)
        return f"{key}{sep}{quote}REDACTED{quote}"
    return f"{key}{sep}REDACTED"


def redact(text: str | None) -> str:
    """Mask proxy tokens, named secrets, and any registered secret values."""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    if not text:
        return text
    redacted = _NAMED_SECRET_RE.sub(_replace_named, text)
    for secret in registered_secrets():
        if secret in redacted:
            redacted = redacted.replace(secret, "REDACTED")
    redacted = _PROXY_TOKEN_RE.sub("proxy-token=REDACTED", redacted)
    redacted = _COLAB_RUNTIME_TOKEN_RE.sub(_replace_runtime_token, redacted)
    redacted = _WEBHOOK_URL_RE.sub(r"\g<origin>/REDACTED", redacted)
    return redacted


def redact_webhook_url(url: str | None) -> str:
    """Mask a webhook URL down to its host, whatever its layout."""
    if not url:
        return ""
    stripped = url.strip()
    match = _WEBHOOK_URL_RE.match(stripped)
    if match is not None:
        return f"{match.group('origin')}/REDACTED"
    scheme, _, rest = stripped.partition("://")
    host = rest.split("/", 1)[0]
    return f"{scheme}://{host}/REDACTED" if host else "REDACTED"


def _replace_runtime_token(match: re.Match[str]) -> str:
    text = match.group(0)
    if ":" in text and "x-colab-runtime-proxy-token" in text.lower():
        return "X-Colab-Runtime-Proxy-Token: REDACTED"
    return "colab-runtime-proxy-token=REDACTED"


def redact_args(args: object) -> object:
    if isinstance(args, tuple):
        return tuple(redact(item) if isinstance(item, str) else item for item in args)
    if isinstance(args, dict):
        return {
            key: redact(value) if isinstance(value, str) else value for key, value in args.items()
        }
    if isinstance(args, str):
        return redact(args)
    return args


class RedactFilter(logging.Filter):
    """Redact interpolation values without destroying the format string.

    The rendered line is redacted again by :class:`RedactingFormatter`, which
    also covers ``proxy-token`` patterns that only appear after formatting.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if record.args:
            record.args = redact_args(record.args)  # type: ignore[assignment]
        elif isinstance(record.msg, str):
            record.msg = redact(record.msg)
        return True


class RedactingFormatter(logging.Formatter):
    """Formatter that redacts the fully rendered line, including tracebacks."""

    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))
