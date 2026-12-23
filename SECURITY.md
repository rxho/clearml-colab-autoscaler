# Security policy

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub: open the repository's
**Security** tab and choose **Report a vulnerability**. If private reporting is
unavailable, contact the maintainers directly rather than opening a public
issue.

Include the affected version or commit, the steps to reproduce, and the impact
you observed. You can expect an initial response within a few days. Please
give us reasonable time to ship a fix before publishing details.

## What this tool handles

The autoscaler runs with credentials for two systems, and its whole job is to
start and stop machines that cost money:

- **Google ADC files** (`authorized_user` JSON with a refresh token) for every
  configured Colab account.
- **ClearML API keys** (`access_key` / `secret_key`) and optional Git
  credentials used to bootstrap workers.

### Handling credentials

- Keep credentials outside the repository and outside the image. Mount each
  file read-only, for example at `/etc/colab/<account>/adc.json`.
- ADC files must be readable by their owner only. `auth login` writes them
  with mode `0600`; a file with wider permissions should be treated as leaked.
- Give every Colab account its own ADC file and its own `google-colab-cli`
  session store. The config loader rejects two enabled accounts that share
  either one.
- Scope the ClearML credentials to a user that can manage queues and workers.
  The scaler does not need project-admin rights.

### Redaction guarantees

- Log records, subprocess output, and error messages pass through a central
  redaction step that masks `secret_key`, `CLEARML_API_SECRET_KEY`,
  `git_pass`, `proxy-token`, `colab-runtime-proxy-token`, and every registered
  secret value.
- Logs forwarded to the `DevOps / Colab Pool Monitor` task are redacted before
  they leave the process.
- `auth login` and `doctor` never print refresh, access, or client secrets.
- OAuth client ids and secrets are not part of this repository; they are read
  from the `google-colab-cli` installation.

### Operational safety

- The scaler only stops sessions whose name starts with `session_prefix`.
- `colab new` is never killed by a short timeout, so a slow allocation cannot
  leave an invisible billing orphan; failed creates are cleaned up instead.
- A failed `colab sessions` call never looks like an empty fleet: the tick is
  skipped rather than scaling everything down.

If you believe credentials were exposed, revoke them (revoke the refresh token
in the Google account, rotate the ClearML key pair) before reporting; rotated
credentials cannot be un-leaked by a fix here.
