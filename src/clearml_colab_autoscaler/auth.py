"""``clearml-colab-autoscaler auth login``: mint an ADC file for one Colab account.

The flow is the same PKCE loop ``gcloud`` uses, without ``gcloud``: open an
authorization URL, paste the code back, exchange it for a refresh token, and
store a standard ``authorized_user`` Application Default Credentials JSON.

Security invariants:

* No OAuth client id or client secret is shipped in this repository. They are
  read from the ``oauth_config.json`` that ships inside ``google-colab-cli``,
  or from an explicit ``--oauth-config`` file.
* Tokens are never logged or printed, and the ADC file is written atomically
  with owner-only permissions.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from .colab_cli import ColabCLI, ColabError, _resolve_colab_python
from .redact import redact

SCOPES = [
    "openid",
    "https://www.googleapis.com/auth/cloud-platform",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/colaboratory",
]
REDIRECT_URI = "https://sdk.cloud.google.com/applicationdefaultauthcode.html"
UNIVERSE_DOMAIN = "googleapis.com"
OAUTH_CONFIG_NAME = "oauth_config.json"
_EXCHANGE_TIMEOUT_SECONDS = 60.0


class AuthError(RuntimeError):
    """A login step failed. The message never contains a token."""


# -- PKCE ----------------------------------------------------------------


def generate_pkce() -> tuple[str, str]:
    """Return ``(code_verifier, code_challenge)`` per RFC 7636."""
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
    return verifier, challenge


def pkce_challenge(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def build_authorization_url(client: Mapping[str, str], code_challenge: str) -> str:
    query = urllib.parse.urlencode(
        {
            "client_id": client["client_id"],
            "redirect_uri": REDIRECT_URI,
            "response_type": "code",
            "access_type": "offline",
            "prompt": "consent",
            "scope": " ".join(SCOPES),
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        }
    )
    return f"{client['auth_uri']}?{query}"


# -- OAuth client config -------------------------------------------------


def normalize_client_config(raw: Any, source: str) -> dict[str, str]:
    """Accept ``{"installed": {...}}`` or a flat client JSON."""
    data = (
        raw.get("installed")
        if isinstance(raw, dict) and isinstance(raw.get("installed"), dict)
        else raw
    )
    if not isinstance(data, dict):
        raise AuthError(f"OAuth client config {source} is not a JSON object")
    client: dict[str, str] = {}
    for key in ("client_id", "client_secret", "auth_uri", "token_uri"):
        value = data.get(key)
        if not isinstance(value, str) or not value.strip():
            raise AuthError(f"OAuth client config {source} is missing {key}")
        client[key] = value.strip()
    return client


def _package_dir_from_interpreter(interpreter: str) -> str | None:
    """Ask ``colab_cli``'s own interpreter where the package is installed."""
    script = (
        "import importlib.util, sys\n"
        "spec = importlib.util.find_spec('colab_cli')\n"
        "print(spec.submodule_search_locations[0] if spec else '')\n"
    )
    try:
        result = subprocess.run(
            [interpreter, "-c", script],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    location = (result.stdout or "").strip().splitlines()
    return location[-1] if location and result.returncode == 0 else None


def _sibling_package_dirs(colab_bin: str) -> list[Path]:
    """Likely ``site-packages`` directories beside the ``colab`` executable."""
    path = shutil.which(colab_bin)
    if path is None and Path(colab_bin).exists():
        path = colab_bin
    if path is None:
        return []
    tool_root = Path(path).resolve().parent.parent
    return sorted(tool_root.glob("lib*/python*/site-packages/colab_cli"))


def find_oauth_config(colab_bin: str, explicit: str | None = None) -> Path:
    """Locate the OAuth client JSON shipped with ``google-colab-cli``."""
    if explicit:
        candidate = Path(explicit)
        if not candidate.is_file():
            raise AuthError(f"OAuth client config not found: {candidate}")
        return candidate
    for package_dir in _sibling_package_dirs(colab_bin):
        candidate = package_dir / OAUTH_CONFIG_NAME
        if candidate.is_file():
            return candidate
    try:
        interpreter = _resolve_colab_python(colab_bin)
        resolved: str | None = _package_dir_from_interpreter(interpreter)
    except ColabError:
        resolved = None
    if resolved:
        candidate = Path(resolved) / OAUTH_CONFIG_NAME
        if candidate.is_file():
            return candidate
    raise AuthError(
        f"cannot find {OAUTH_CONFIG_NAME} next to the '{colab_bin}' executable; "
        "install google-colab-cli (uv tool install google-colab-cli) or pass "
        "--oauth-config <path>"
    )


def load_oauth_config(path: str | None, colab_bin: str) -> dict[str, str]:
    resolved = find_oauth_config(colab_bin, path)
    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AuthError(f"cannot read OAuth client config {resolved}: {exc}") from exc
    return normalize_client_config(raw, str(resolved))


# -- token exchange and ADC file -----------------------------------------


def exchange_code(
    client: Mapping[str, str],
    code: str,
    code_verifier: str,
    *,
    urlopen: Callable[..., Any] | None = None,
) -> str:
    """Exchange the authorization code and return the refresh token."""
    opener = urlopen or urllib.request.urlopen
    body = urllib.parse.urlencode(
        {
            "grant_type": "authorization_code",
            "code": code,
            "client_id": client["client_id"],
            "client_secret": client["client_secret"],
            "redirect_uri": REDIRECT_URI,
            "code_verifier": code_verifier,
        }
    ).encode("ascii")
    request = urllib.request.Request(client["token_uri"], data=body, method="POST")
    request.add_header("Content-Type", "application/x-www-form-urlencoded")
    try:
        with opener(request, timeout=_EXCHANGE_TIMEOUT_SECONDS) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise AuthError(f"token exchange failed: HTTP {exc.code} {_error_summary(exc)}") from exc
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise AuthError(f"token exchange failed: {redact(str(exc))}") from exc
    refresh_token = payload.get("refresh_token") if isinstance(payload, dict) else None
    if not isinstance(refresh_token, str) or not refresh_token:
        raise AuthError(
            "token exchange returned no refresh_token "
            f"({_error_summary(payload) or 'empty response'})"
        )
    return refresh_token


def _error_summary(error: Any) -> str:
    """Google's ``error`` and ``error_description`` fields, nothing else."""
    try:
        payload = json.loads(error.read().decode("utf-8"))
    except (AttributeError, OSError, ValueError):
        payload = error if isinstance(error, dict) else {}
    if not isinstance(payload, dict):
        return ""
    parts = [str(payload.get(key)) for key in ("error", "error_description") if payload.get(key)]
    return redact(": ".join(parts)[:300])


def adc_document(client: Mapping[str, str], refresh_token: str) -> dict[str, str]:
    return {
        "type": "authorized_user",
        "client_id": client["client_id"],
        "client_secret": client["client_secret"],
        "refresh_token": refresh_token,
        "universe_domain": UNIVERSE_DOMAIN,
    }


def write_adc_file(
    path: str | Path, document: Mapping[str, str], *, overwrite: bool = False
) -> None:
    """Write the ADC JSON atomically, readable by its owner only."""
    target = Path(path)
    if target.exists() and not overwrite:
        raise AuthError(f"refusing to overwrite existing credentials file {target}")
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=".adc-", dir=str(target.parent))
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(document, handle, indent=2)
            handle.write("\n")
        os.chmod(temp, 0o600)
        os.replace(temp, target)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    os.chmod(target, 0o600)


# -- command --------------------------------------------------------------


def add_auth_parser(subparsers: Any) -> None:
    auth = subparsers.add_parser(
        "auth",
        help="Manage Google account credentials",
        description="Manage Application Default Credentials for Colab accounts.",
    )
    auth_sub = auth.add_subparsers(dest="auth_command", metavar="login", required=True)
    login = auth_sub.add_parser(
        "login",
        help="Mint an ADC JSON file for one Google account (PKCE, no gcloud)",
        description=(
            "Run an OAuth2 PKCE flow and write a standard authorized_user ADC "
            "JSON file for one Colab account. The OAuth client is taken from "
            "the google-colab-cli installation; no client secret is embedded here."
        ),
    )
    login.add_argument("--out", required=True, help="Destination ADC JSON path")
    login.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting an existing file (refused by default)",
    )
    login.add_argument(
        "--colab-bin", default="colab", help="colab executable used to locate the OAuth client"
    )
    login.add_argument("--oauth-config", default=None, help="Explicit OAuth client JSON path")
    login.add_argument("--code", default=None, help="Authorization code for non-interactive use")
    login.add_argument(
        "--no-verify", action="store_true", help="Skip the post-login `colab usage` check"
    )


TERMS_NOTE = (
    "Note: if this is a brand-new Colab account, open "
    "https://colab.research.google.com/ once in a browser to accept Colab Terms of "
    "Service before its first runtime allocation."
)


def login_command(
    args: argparse.Namespace,
    *,
    input_fn: Callable[[str], str] | None = None,
    urlopen: Callable[..., Any] | None = None,
    verify: Callable[[argparse.Namespace, Path], tuple[float, int]] | None = None,
) -> int:
    """Entry point for ``auth login``. Returns a process exit code."""
    reader = input_fn or input
    out_path = Path(args.out)
    try:
        if out_path.exists() and not args.force:
            raise AuthError(
                f"{out_path} already exists; pass --force to overwrite it "
                "(make sure it is not another account's credentials)"
            )
        client = load_oauth_config(args.oauth_config, args.colab_bin)
        verifier, challenge = generate_pkce()
        url = build_authorization_url(client, challenge)
        print("Sign in with the Google account that should own this Colab pool slot.")
        print("1. Open this URL in a browser (an incognito window keeps other accounts out):")
        print()
        print(url)
        print()
        print(
            "2. Approve access, copy the authorization code shown on the final page,"
            " and paste it here."
        )
        code = args.code if args.code is not None else reader("Authorization code: ").strip()
        if not code:
            raise AuthError("no authorization code given")
        refresh_token = exchange_code(client, code, verifier, urlopen=urlopen)
        write_adc_file(out_path, adc_document(client, refresh_token), overwrite=args.force)
    except AuthError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        print("\nerror: login cancelled", file=sys.stderr)
        return 130
    print(f"Wrote Application Default Credentials to {out_path} (mode 0600).")
    if args.no_verify:
        print(TERMS_NOTE)
        return 0
    try:
        if verify is not None:
            balance, assignments = verify(args, out_path)
        else:
            balance, assignments = _verify(args, out_path)
    except AuthError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Verified: balance {balance:.2f} CU, {assignments} active assignment(s).")
    # A fresh account that never opened Colab is refused at allocation (HTTP 502).
    print(TERMS_NOTE)
    return 0


def _verify(args: argparse.Namespace, out_path: Path) -> tuple[float, int]:
    """Confirm the new credentials work, without touching the default CLI store."""
    with tempfile.TemporaryDirectory(prefix="colab-auth-verify-") as scratch:
        cli = ColabCLI(
            colab_bin=args.colab_bin,
            auth_mode="adc",
            credentials_file=str(out_path),
            config_path=str(Path(scratch) / "sessions.json"),
        )
        try:
            usage = cli.get_usage(timeout=_EXCHANGE_TIMEOUT_SECONDS)
        except ColabError as exc:
            raise AuthError(
                f"credentials were written but `colab usage` failed: {redact(str(exc))}"
            ) from exc
    return usage.balance, usage.active_assignments
