# Contributing

Thanks for helping improve `clearml-colab-autoscaler`. This page covers the
short list of things you need to send a change.

## Development setup

- Python 3.10-3.13 and [`uv`](https://docs.astral.sh/uv/)
- No GPU, Colab account, or ClearML server is needed to work on the code.

```bash
git clone https://github.com/rxho/clearml-colab-autoscaler
cd clearml-colab-autoscaler
CUDA_VISIBLE_DEVICES='' uv sync

CUDA_VISIBLE_DEVICES='' uv run ruff check src tests examples
uv run ruff format --check src tests examples
uv run mypy src
CUDA_VISIBLE_DEVICES='' uv run pytest --cov=clearml_colab_autoscaler --cov-fail-under=85
```

`CUDA_VISIBLE_DEVICES=''` keeps ClearML from probing for a local GPU on import.

## Ground rules

**Never touch a live Colab session from a test.** The unit tests mock the
`colab` binary and the ClearML API. A test that allocates, stops, or execs
into a real runtime is not acceptable, even if it is skipped by default.

**Keep tests deterministic.** Synchronize on `threading.Event`, `Barrier`, or
`join()` rather than `sleep()`. Advance time through the injected clock.

**No secrets and no private details.** Never commit credentials, ADC files,
tokens, private addresses, or internal host names. Use `example.com`-style
names in fixtures. Everything that leaves the process passes through
`redact()`.

**Stay backward compatible.** A config written for the previous minor release
must keep loading and behaving the same. New settings get safe defaults.

**Match the surrounding code.** Follow the existing naming, module layout, and
comment density, and keep everything in English.

**Conventional Commits.** Use a type and an optional scope:
`feat(scaler): ...`, `fix(colab): ...`, `docs: ...`, `test: ...`, `build: ...`,
`chore: ...`. The subject is imperative, short, and written in English; the
body explains why.

## Before you open a pull request

- [ ] `CUDA_VISIBLE_DEVICES='' uv run ruff check src tests examples` is clean
- [ ] `uv run ruff format --check src tests examples` reports no diff and `uv run mypy src` is clean
- [ ] `CUDA_VISIBLE_DEVICES='' uv run pytest --cov=clearml_colab_autoscaler --cov-fail-under=85` passes
- [ ] New behavior has a unit test; bug fixes have a regression test
- [ ] `config.example.yaml` and the README describe any new setting
- [ ] A new or changed docs page has its Simplified Chinese `.zh.md` sibling updated too (`tests/test_docs.py` enforces parity)
- [ ] After adding a config field: `uv run python scripts/gen_config_docs.py`, then `uv run --group docs mkdocs build --strict`
- [ ] `CHANGELOG.md` has an entry under `Unreleased`
- [ ] `CUDA_VISIBLE_DEVICES='' uv run clearml-colab-autoscaler --help` still
      works when the CLI changes

## Reporting a security issue

Please do not open a public issue for a vulnerability. See
[SECURITY.md](SECURITY.md).
