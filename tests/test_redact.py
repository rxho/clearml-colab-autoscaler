from __future__ import annotations

import logging

from clearml_colab_autoscaler.redact import (
    RedactFilter,
    RedactingFormatter,
    redact,
    register_secrets,
)


def test_proxy_token_and_runtime_token_are_masked() -> None:
    text = "wss://example?proxy-token=abc123&x=1 colab-runtime-proxy-token=sekrit"
    masked = redact(text)
    assert "abc123" not in masked
    assert "sekrit" not in masked
    assert "proxy-token=REDACTED" in masked
    assert "colab-runtime-proxy-token=REDACTED" in masked


def test_bare_runtime_token_marker_is_masked() -> None:
    assert redact("saw colab-runtime-proxy-token in the banner") == (
        "saw colab-runtime-proxy-token=REDACTED in the banner"
    )


def test_named_secrets_and_registered_values_are_masked() -> None:
    register_secrets("super-secret-value", "git-password-value")
    text = (
        "secret_key: super-secret-value "
        "CLEARML_API_SECRET_KEY=other-secret "
        'git_pass="git-password-value"'
    )
    masked = redact(text)
    assert "super-secret-value" not in masked
    assert "other-secret" not in masked
    assert "git-password-value" not in masked
    assert "secret_key: REDACTED" in masked
    assert "CLEARML_API_SECRET_KEY=REDACTED" in masked
    assert 'git_pass="REDACTED"' in masked


def test_http_header_and_mixed_case_tokens_are_masked() -> None:
    text = "X-Colab-Runtime-Proxy-Token: header-secret-value\nProxy-Token=AbC123"
    masked = redact(text)
    assert "header-secret-value" not in masked
    assert "AbC123" not in masked
    assert "X-Colab-Runtime-Proxy-Token: REDACTED" in masked
    assert "proxy-token=REDACTED" in masked


def test_unrelated_text_is_unchanged() -> None:
    assert redact("session cml-colab-l4-a1b2c3 is ready") == "session cml-colab-l4-a1b2c3 is ready"


def test_logging_filter_and_formatter_redact(caplog) -> None:  # type: ignore[no-untyped-def]
    register_secrets("logged-secret-value")
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="proxy-token=%s git_pass=%s",
        args=("abc123", "logged-secret-value"),
        exc_info=None,
    )
    assert RedactFilter().filter(record)
    rendered = RedactingFormatter("%(message)s").format(record)
    assert "abc123" not in rendered
    assert "logged-secret-value" not in rendered
    assert "proxy-token=REDACTED" in rendered
    assert "git_pass=REDACTED" in rendered
