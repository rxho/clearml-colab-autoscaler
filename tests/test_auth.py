from __future__ import annotations

import io
import json
import urllib.error
from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock
from urllib.parse import parse_qs, unquote

import pytest

from clearml_colab_autoscaler import auth
from clearml_colab_autoscaler.auth import (
    REDIRECT_URI,
    SCOPES,
    TERMS_NOTE,
    AuthError,
    adc_document,
    build_authorization_url,
    exchange_code,
    find_oauth_config,
    generate_pkce,
    load_oauth_config,
    login_command,
    normalize_client_config,
    pkce_challenge,
    write_adc_file,
)

CLIENT = {
    "client_id": "client-id-value.apps.googleusercontent.com",
    "client_secret": "client-secret-value",
    "auth_uri": "https://accounts.google.com/o/oauth2/auth",
    "token_uri": "https://oauth2.googleapis.com/token",
}
REFRESH_TOKEN = "refresh-token-value-1//secret"


class FakeResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def _oauth_file(tmp_path: Path, payload: object = CLIENT) -> Path:
    path = tmp_path / "oauth_config.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _args(tmp_path: Path, **overrides: object) -> Namespace:
    values: dict[str, object] = {
        "out": str(tmp_path / "adc" / "account.json"),
        "force": False,
        "colab_bin": "colab",
        "oauth_config": str(_oauth_file(tmp_path)),
        "code": "auth-code-123",
        "no_verify": True,
    }
    values.update(overrides)
    return Namespace(**values)  # type: ignore[arg-type]


def _exchange_ok(request: object, timeout: float = 0) -> FakeResponse:
    fields = {
        key: values[0]
        for key, values in parse_qs(request.data.decode("ascii")).items()  # type: ignore[attr-defined]
    }
    assert fields["code"] == "auth-code-123"
    assert fields["redirect_uri"] == REDIRECT_URI
    assert len(fields["code_verifier"]) >= 64
    assert fields["client_id"] == CLIENT["client_id"]
    assert fields["grant_type"] == "authorization_code"
    assert request.get_header("Content-type") == "application/x-www-form-urlencoded"  # type: ignore[attr-defined]
    assert request.full_url == CLIENT["token_uri"]  # type: ignore[attr-defined]
    return FakeResponse({"refresh_token": REFRESH_TOKEN, "access_token": "access-value"})


# -- PKCE and URL --------------------------------------------------------


def test_pkce_challenge_matches_rfc_7636_vector() -> None:
    # Appendix B test vector.
    assert pkce_challenge("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk") == (
        "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
    )
    verifier, challenge = generate_pkce()
    assert len(verifier) >= 64 and "=" not in verifier
    assert pkce_challenge(verifier) == challenge
    assert challenge != generate_pkce()[1]


def test_authorization_url_uses_pkce_and_offline_consent() -> None:
    _verifier, challenge = generate_pkce()
    url = build_authorization_url(CLIENT, challenge)
    assert url.startswith(CLIENT["auth_uri"] + "?")
    from urllib.parse import parse_qs, urlsplit

    query = parse_qs(urlsplit(url).query)
    assert query["code_challenge"] == [challenge]
    assert query["code_challenge_method"] == ["S256"]
    assert query["response_type"] == ["code"]
    assert query["access_type"] == ["offline"]
    assert query["prompt"] == ["consent"]
    assert query["redirect_uri"] == [REDIRECT_URI]
    assert query["scope"] == [" ".join(SCOPES)]
    assert "https://www.googleapis.com/auth/colaboratory" in query["scope"][0]


# -- OAuth client config -------------------------------------------------


def test_client_config_accepts_installed_and_flat_layouts() -> None:
    wrapped = normalize_client_config({"installed": CLIENT}, "wrapped")
    flat = normalize_client_config(CLIENT, "flat")
    assert wrapped == flat == CLIENT
    with pytest.raises(AuthError, match="missing client_secret"):
        normalize_client_config(
            {key: value for key, value in CLIENT.items() if key != "client_secret"}, "flat"
        )
    with pytest.raises(AuthError, match="not a JSON object"):
        normalize_client_config(["x"], "list")


def test_oauth_config_is_discovered_from_the_colab_install(tmp_path: Path) -> None:
    package = tmp_path / "tools" / "google-colab-cli" / "lib" / "python3.12" / "site-packages"
    package.mkdir(parents=True)
    config = package / "colab_cli" / auth.OAUTH_CONFIG_NAME
    config.parent.mkdir()
    config.write_text(json.dumps({"installed": CLIENT}), encoding="utf-8")
    binary = tmp_path / "tools" / "google-colab-cli" / "bin" / "colab"
    binary.parent.mkdir()
    binary.write_text("#!/usr/bin/env python3\n", encoding="utf-8")

    assert find_oauth_config(str(binary)) == config
    assert load_oauth_config(None, str(binary)) == CLIENT

    # Explicit path wins, and a missing one is a clear error.
    explicit = _oauth_file(tmp_path)
    assert find_oauth_config(str(binary), str(explicit)) == explicit
    with pytest.raises(AuthError, match="not found"):
        find_oauth_config(str(binary), str(tmp_path / "nope.json"))


def test_missing_colab_install_explains_how_to_fix_it(tmp_path: Path) -> None:
    missing = tmp_path / "nowhere" / "colab"
    with pytest.raises(AuthError, match="uv tool install google-colab-cli"):
        find_oauth_config(str(missing))
    with pytest.raises(AuthError, match="--oauth-config"):
        find_oauth_config(str(missing))


# -- token exchange ------------------------------------------------------


def test_exchange_code_posts_verifier_and_returns_refresh_token() -> None:
    long_verifier = "v" * 64
    token = exchange_code(CLIENT, "auth-code-123", long_verifier, urlopen=_exchange_ok)
    assert token == REFRESH_TOKEN


def test_exchange_code_errors_never_leak_tokens() -> None:
    def http_error(request: object, timeout: float = 0) -> FakeResponse:
        raise urllib.error.HTTPError(
            CLIENT["token_uri"],
            400,
            "Bad Request",
            {},
            io.BytesIO(
                json.dumps(
                    {"error": "invalid_grant", "error_description": "code was already redeemed"}
                ).encode()
            ),
        )

    with pytest.raises(AuthError, match="invalid_grant") as excinfo:
        exchange_code(CLIENT, "auth-code-123", "v" * 64, urlopen=http_error)
    assert "HTTP 400" in str(excinfo.value)
    for secret in (REFRESH_TOKEN, CLIENT["client_secret"], "v" * 64):
        assert secret not in str(excinfo.value)

    def no_refresh(request: object, timeout: float = 0) -> FakeResponse:
        return FakeResponse({"access_token": "access-value"})

    with pytest.raises(AuthError, match="no refresh_token"):
        exchange_code(CLIENT, "auth-code-123", "v" * 64, urlopen=no_refresh)

    def offline(request: object, timeout: float = 0) -> FakeResponse:
        raise urllib.error.URLError("name resolution failed")

    with pytest.raises(AuthError, match="name resolution failed"):
        exchange_code(CLIENT, "auth-code-123", "v" * 64, urlopen=offline)


# -- ADC file ------------------------------------------------------------


def test_adc_file_is_atomic_and_owner_only(tmp_path: Path) -> None:
    target = tmp_path / "new" / "nested" / "adc.json"
    document = adc_document(CLIENT, REFRESH_TOKEN)
    write_adc_file(target, document)
    assert target.stat().st_mode & 0o777 == 0o600
    assert target.parent.stat().st_mode & 0o777 == 0o700
    assert json.loads(target.read_text()) == {
        "type": "authorized_user",
        "client_id": CLIENT["client_id"],
        "client_secret": CLIENT["client_secret"],
        "refresh_token": REFRESH_TOKEN,
        "universe_domain": "googleapis.com",
    }
    # The temporary file is gone: only the final name is left behind.
    assert [entry.name for entry in target.parent.iterdir()] == ["adc.json"]
    with pytest.raises(AuthError, match="refusing to overwrite"):
        write_adc_file(target, document)


def test_adc_file_is_removed_when_writing_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(source: object, destination: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(auth.os, "replace", boom)
    target = tmp_path / "adc.json"
    with pytest.raises(OSError, match="disk full"):
        write_adc_file(target, adc_document(CLIENT, REFRESH_TOKEN))
    assert list(tmp_path.iterdir()) == []


# -- login command -------------------------------------------------------


def test_login_refuses_to_clobber_another_accounts_file(tmp_path: Path) -> None:
    existing = tmp_path / "adc.json"
    existing.write_text('{"type": "authorized_user", "refresh_token": "other-account"}')
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = login_command(_args(tmp_path, out=str(existing)), input_fn=pytest.fail)
    assert code == 1
    assert "already exists" in err.getvalue()
    assert "--force" in err.getvalue()
    assert "other-account" in existing.read_text()
    assert out.getvalue() == ""  # no URL printed, nothing to phishing-paste


def test_login_with_force_replaces_the_file(tmp_path: Path) -> None:
    existing = tmp_path / "adc.json"
    existing.write_text("stale", encoding="utf-8")
    code = login_command(_args(tmp_path, out=str(existing), force=True), urlopen=_exchange_ok)
    assert code == 0
    assert json.loads(existing.read_text())["refresh_token"] == REFRESH_TOKEN
    assert existing.stat().st_mode & 0o777 == 0o600


def test_login_flow_writes_adc_and_never_prints_secrets(tmp_path: Path) -> None:
    args = _args(tmp_path, no_verify=False, code=None)
    prompts: list[str] = []

    def reader(prompt: str) -> str:
        prompts.append(prompt)
        return "  auth-code-123 \n"

    verified: list[tuple[Path, Path]] = []

    def verify(ns: Namespace, path: Path) -> tuple[float, int]:
        verified.append((Path(ns.out), path))
        return 87.53, 2

    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = login_command(args, input_fn=reader, urlopen=_exchange_ok, verify=verify)
    text = out.getvalue() + err.getvalue()
    assert code == 0
    assert prompts == ["Authorization code: "]
    assert verified == [(Path(args.out), Path(args.out))]
    assert REDIRECT_URI in unquote(text) and "code_challenge_method=S256" in text
    assert "balance 87.53 CU, 2 active assignment(s)" in text
    for secret in (REFRESH_TOKEN, "access-value", CLIENT["client_secret"], "auth-code-123"):
        assert secret not in text
    assert Path(args.out).stat().st_mode & 0o777 == 0o600


def test_login_verification_failure_is_reported_without_losing_the_file(
    tmp_path: Path,
) -> None:
    def verify(ns: Namespace, path: Path) -> tuple[float, int]:
        raise AuthError("colab usage failed: credentials rejected")

    err = io.StringIO()
    with redirect_stdout(io.StringIO()), redirect_stderr(err):
        code = login_command(_args(tmp_path, no_verify=False), urlopen=_exchange_ok, verify=verify)
    assert code == 1
    assert "credentials rejected" in err.getvalue()
    assert Path(_args(tmp_path).out).exists()


def test_login_verification_uses_the_new_file_and_a_throwaway_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_cli = MagicMock()
    usage = MagicMock()
    usage.balance = 12.0
    usage.active_assignments = 1
    fake_cli.return_value.get_usage.return_value = usage
    monkeypatch.setattr(auth, "ColabCLI", fake_cli)
    args = _args(tmp_path, no_verify=False)
    out = io.StringIO()
    with redirect_stdout(out):
        assert login_command(args, urlopen=_exchange_ok) == 0
    kwargs = fake_cli.call_args.kwargs
    assert kwargs["auth_mode"] == "adc"
    assert kwargs["credentials_file"] == args.out
    assert kwargs["colab_bin"] == "colab"
    # The default session store is never touched by the verification call.
    assert not Path(kwargs["config_path"]).exists()
    assert not kwargs["config_path"].startswith(str(Path.home()))
    assert "12.00 CU, 1 active" in out.getvalue()


def test_login_cancelled_or_missing_code(tmp_path: Path) -> None:
    err = io.StringIO()
    with redirect_stdout(io.StringIO()), redirect_stderr(err):
        assert login_command(_args(tmp_path, code=None), input_fn=lambda _: "") == 1

        def eof(prompt: str) -> str:
            raise EOFError

        assert login_command(_args(tmp_path, code=None), input_fn=eof) == 130
    assert "no authorization code" in err.getvalue()
    assert "cancelled" in err.getvalue()
    assert not Path(_args(tmp_path).out).exists()


def test_login_requires_a_code_before_writing(tmp_path: Path) -> None:
    called: list[object] = []

    def exchange(request: object, timeout: float = 0) -> FakeResponse:
        called.append(request)
        return FakeResponse({"refresh_token": REFRESH_TOKEN})

    err = io.StringIO()
    with redirect_stdout(io.StringIO()), redirect_stderr(err):
        assert login_command(_args(tmp_path, code=""), input_fn=lambda _: "", urlopen=exchange) == 1
    assert called == []
    assert not Path(_args(tmp_path).out).exists()


def test_login_reminds_new_accounts_to_accept_the_terms_of_service(tmp_path: Path) -> None:
    args = _args(tmp_path, no_verify=True, code="auth-code-123")
    out = io.StringIO()
    with redirect_stdout(out):
        code = login_command(args, urlopen=_exchange_ok)
    text = out.getvalue()
    assert code == 0
    # One reminder line, printed after the success message.
    assert text.rstrip().splitlines()[-1] == TERMS_NOTE
    assert text.count("https://colab.research.google.com/") == 1
    for secret in (REFRESH_TOKEN, "access-value", CLIENT["client_secret"], "auth-code-123"):
        assert secret not in text

    # The verified path prints it too, after the verification line.
    verified_out = io.StringIO()
    args = _args(
        tmp_path, out=str(tmp_path / "adc" / "verified.json"), no_verify=False, code="auth-code-123"
    )
    with redirect_stdout(verified_out):
        code = login_command(args, urlopen=_exchange_ok, verify=lambda ns, path: (87.53, 2))
    lines = verified_out.getvalue().rstrip().splitlines()
    assert code == 0
    assert lines[-2:] == [
        "Verified: balance 87.53 CU, 2 active assignment(s).",
        TERMS_NOTE,
    ]

    # A failed login never prints the reminder.
    failing = io.StringIO()
    args = _args(tmp_path, out=str(tmp_path / "adc" / "failed.json"), no_verify=True, code="")
    with redirect_stdout(failing):
        code = login_command(args, urlopen=_exchange_ok)
    assert code == 1 and TERMS_NOTE not in failing.getvalue()
