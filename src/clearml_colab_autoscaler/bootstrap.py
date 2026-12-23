"""Rendering of the script that bootstraps a clearml-agent on a fresh Colab VM.

Pure string builders with no I/O; ``ColabDriver`` uploads the result with
``colab exec``. They are re-exported from :mod:`clearml_colab_autoscaler.driver`.
"""

from __future__ import annotations

import json
import shlex
from typing import Any


def render_clearml_conf(
    *,
    api_server: str,
    web_server: str,
    files_server: str,
    access_key: str,
    secret_key: str,
    git_user: str = "",
    git_pass: str = "",
    extra_clearml_conf: str = "",
) -> str:
    """HOCON conf written to ``/root/clearml.conf`` inside the Colab VM."""
    lines = [
        "api {",
        f"    api_server: {json.dumps(api_server)}",
        f"    web_server: {json.dumps(web_server)}",
        f"    files_server: {json.dumps(files_server)}",
        "    credentials {",
        f"        access_key: {json.dumps(access_key)}",
        f"        secret_key: {json.dumps(secret_key)}",
        "    }",
        "}",
        "agent {",
    ]
    if git_user:
        lines.append(f"    git_user: {json.dumps(git_user)}")
    if git_pass:
        lines.append(f"    git_pass: {json.dumps(git_pass)}")
    lines.extend(
        [
            "}",
            "agent.package_manager.system_site_packages: true",
        ]
    )
    if extra_clearml_conf.strip():
        lines.append(extra_clearml_conf.rstrip())
    return "\n".join(lines) + "\n"


def render_bootstrap_script(
    *,
    conf_text: str,
    extra_bash: str,
    launch_bash: str,
    metadata: dict[str, Any],
    prefetch: dict[str, Any] | None = None,
) -> str:
    """Python file executed by ``colab exec -f``. The kernel is not a shell."""
    payload: dict[str, Any] = {
        "conf": conf_text,
        "extra_bash": extra_bash,
        "launch": launch_bash,
        "meta": metadata,
    }
    if prefetch:
        payload["prefetch"] = prefetch
    header = (
        "import json\n"
        "import os\n"
        "import subprocess\n"
        "import sys\n"
        f"PAYLOAD = json.loads({json.dumps(payload)!r})\n"
        "os.makedirs('/root', exist_ok=True)\n"
        "os.makedirs('/content', exist_ok=True)\n"
        "with open('/root/clearml.conf', 'w', encoding='utf-8') as handle:\n"
        "    handle.write(PAYLOAD['conf'])\n"
        "os.chmod('/root/clearml.conf', 0o600)\n"
        "with open('/content/colab_scaler_meta.json', 'w', encoding='utf-8') as handle:\n"
        "    json.dump(PAYLOAD['meta'], handle)\n"
        "if subprocess.call([sys.executable, '-c', 'import clearml_agent']) != 0:\n"
        "    subprocess.check_call([\n"
        "        sys.executable, '-m', 'pip', 'install', '-q',\n"
        "        '--disable-pip-version-check', 'clearml-agent',\n"
        "    ])\n"
    )
    prefetch_setup = ""
    prefetch_launch = ""
    if prefetch:
        prefetch_setup = (
            "if subprocess.call([sys.executable, '-c', 'import clearml_colab_autoscaler']) != 0:\n"
            "    if subprocess.call([\n"
            "        sys.executable, '-m', 'pip', 'install', '-q',\n"
            "        '--disable-pip-version-check', PAYLOAD['prefetch']['package_spec'],\n"
            "    ]) != 0:\n"
            "        print('warning: prefetch package install failed; prefetch disabled',\n"
            "              flush=True)\n"
            "if PAYLOAD['prefetch'].get('install_aria2'):\n"
            "    subprocess.call(['bash', '-lc',\n"
            "        'command -v aria2c >/dev/null 2>&1 || '\n"
            "        '(apt-get update -qq && apt-get install -y -qq aria2)'])\n"
        )
        prefetch_launch = (
            "# Companion daemon: a failure here must never fail the bootstrap.\n"
            "subprocess.call(['bash', '-lc', PAYLOAD['prefetch']['launch']])\n"
        )
    footer = (
        "extra = PAYLOAD['extra_bash'].strip()\n"
        "if extra:\n"
        "    subprocess.check_call(['bash', '-lc', extra])\n"
        + prefetch_launch
        + "subprocess.check_call(['bash', '-lc', PAYLOAD['launch']])\n"
    )
    return header + prefetch_setup + footer


def _daemon_launch(
    worker_id: str,
    session_name: str,
    queues: list[str],
    data_env: dict[str, str] | None = None,
    *,
    cpu_only: bool = False,
    extra_env: dict[str, str] | None = None,
) -> str:
    """Launch the agent. ``--config-file`` is a top-level clearml-agent flag.

    Putting it after ``daemon`` makes clearml-agent  exit 2 with
    ``unrecognized arguments: --config-file``. A one-second ``kill -0`` check
    turns an immediate crash into a bootstrap failure so the VM is stopped.
    TPU runtimes launch ``--cpu-only`` (no CUDA device on the VM) with
    ``PJRT_DEVICE=TPU`` exported.
    """
    quoted_queues = " ".join(shlex.quote(queue) for queue in queues)
    quoted_worker = shlex.quote(worker_id)
    quoted_session = shlex.quote(session_name)
    env_bits = [
        f"CLEARML_WORKER_ID={quoted_worker}",
        f"COLAB_SESSION_NAME={quoted_session}",
    ]
    for key, value in sorted((data_env or {}).items()):
        env_bits.append(f"{key}={shlex.quote(value)}")
    for key, value in sorted((extra_env or {}).items()):
        env_bits.append(f"{key}={shlex.quote(value)}")
    cpu_only_flag = "--cpu-only " if cpu_only else ""
    return (
        "nohup env " + " ".join(env_bits) + " "
        "clearml-agent --config-file /root/clearml.conf daemon "
        f"--queue {quoted_queues} " + cpu_only_flag + "--foreground "
        "> /content/clearml_agent.log 2>&1 & "
        'pid=$!; echo "$pid" > /content/clearml_agent.pid; '
        "sleep 1; "
        'if ! kill -0 "$pid" 2>/dev/null; then '
        "echo 'clearml-agent exited immediately'; "
        "tail -n 80 /content/clearml_agent.log; "
        "exit 1; "
        "fi"
    )


def _prefetch_daemon_launch(
    queues: list[str],
    *,
    cache_root: str,
    mount_root: str,
    min_free_gb: float,
    min_free_pct: float,
    max_cache_gb: float,
    connections: int,
    poll_interval: float,
    lookahead: int,
    use_aria2: bool,
    data_env: dict[str, str],
    worker_id: str = "",
) -> str:
    """Non-fatal companion prefetch daemon launched beside the agent."""
    quoted_queues = " ".join(shlex.quote(queue) for queue in queues)
    env_values = {"CLEARML_WORKER_ID": worker_id, **data_env}
    env_prefix = " ".join(f"{key}={shlex.quote(str(value))}" for key, value in env_values.items())
    flags = [
        "--config-file /root/clearml.conf",
        f"--worker-id {shlex.quote(worker_id)}",
        f"--queues {quoted_queues}",
        f"--cache-root {shlex.quote(cache_root)}",
        f"--mount-root {shlex.quote(mount_root)}",
        f"--min-free-gb {min_free_gb}",
        f"--min-free-pct {min_free_pct}",
        f"--max-cache-gb {max_cache_gb}",
        f"--connections {connections}",
        f"--poll-interval {poll_interval}",
        f"--lookahead {lookahead}",
    ]
    if not use_aria2:
        flags.append("--no-aria2")
    return (
        f"nohup nice -n 15 env {env_prefix} clearml-colab-prefetch {' '.join(flags)} "
        "> /content/clearml_prefetch.log 2>&1 & "
        'pid=$!; echo "$pid" > /content/clearml_prefetch.pid; '
        'if ! kill -0 "$pid" 2>/dev/null; then '
        "echo 'clearml-colab-prefetch failed to start'; "
        "tail -n 40 /content/clearml_prefetch.log; "
        "fi"
    )
