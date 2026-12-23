## What this changes

<!-- A short description of the change and why it is needed. -->

## How it was tested

- [ ] `CUDA_VISIBLE_DEVICES='' uv run ruff check src tests` is clean
- [ ] `CUDA_VISIBLE_DEVICES='' uv run pytest -v` passes
- [ ] New behavior or the bug fix has a unit test
- [ ] No test touches a live Colab session or a real ClearML server

## Compatibility

- [ ] Configs written for the previous release load and behave the same
- [ ] New settings have safe defaults and are documented in `config.example.yaml` and the README
- [ ] `CHANGELOG.md` has an entry under `Unreleased`

## Safety

- [ ] No credentials, tokens, private addresses, or internal host names are included
- [ ] Anything printed or logged that could carry a secret goes through `redact()`
