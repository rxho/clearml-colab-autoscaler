"""Docs, examples, and visual assets cannot drift from the source."""

from __future__ import annotations

import ast
import importlib.util
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import yaml

from clearml_colab_autoscaler import config as config_module

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DOC = ROOT / "docs" / "reference" / "configuration.md"
EXAMPLES = ROOT / "examples"
EXPECTED_EXAMPLES = {
    "quickstart_gpu",
    "tpu_v5e_torch",
    "cloud_driver_plugin",
    "docker-compose-stack",
}
SECTIONS = ["clearml", "colab", "scaler", "data_cache", "keepalive", "bootstrap"]


def _load_generator() -> Any:
    spec = importlib.util.spec_from_file_location(
        "gen_config_docs", ROOT / "scripts" / "gen_config_docs.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _documented_keys() -> dict[str, set[str]]:
    """YAML key -> set of keys, from the tables in configuration.md."""
    documented: dict[str, set[str]] = {}
    section = ""
    for line in CONFIG_DOC.read_text(encoding="utf-8").splitlines():
        if line.startswith("### "):
            # The account-entry table that follows documents list items, not YAML keys.
            section = ""
            continue
        heading = re.match(r"^## `([a-z_]+)`$", line)
        if heading:
            section = heading.group(1)
            documented.setdefault(section, set())
            continue
        row = re.match(r"^\| `([a-z_0-9]+)` \|", line)
        if row and section in SECTIONS:
            documented[section].add(row.group(1))
    return documented


def test_configuration_reference_covers_exactly_the_yaml_keys() -> None:
    documented = _documented_keys()
    assert set(documented) == set(SECTIONS)
    for section in SECTIONS:
        assert documented[section] == set(config_module._SECTIONS[section]), section


def test_configuration_reference_names_every_scaler_config_field() -> None:
    text = CONFIG_DOC.read_text(encoding="utf-8")
    for name, field in config_module._SECTIONS.items():
        for key, field_name in field.items():
            assert f"`COLAB_SCALER_{field_name.upper()}`" in text, f"{name}.{key}"


def test_configuration_reference_matches_the_generator_output() -> None:
    """The page is generated; a hand edit or a new field makes this fail."""
    assert CONFIG_DOC.read_text(encoding="utf-8") == _load_generator().render()


def test_account_entries_are_all_documented() -> None:
    text = CONFIG_DOC.read_text(encoding="utf-8")
    for field in config_module.ColabAccountConfig.__dataclass_fields__:
        assert f"| `{field}` |" in text, field


def test_documented_defaults_are_the_real_defaults() -> None:
    live = config_module.ScalerConfig()
    text = CONFIG_DOC.read_text(encoding="utf-8")
    for line in text.splitlines():
        row = re.match(
            r"^\| `([a-z_0-9]+)` \| [^|]+ \| `([^`]*)` \| `COLAB_SCALER_([A-Z_0-9]+)`", line
        )
        if not row:
            continue
        _, default, suffix = row.groups()
        field_name = suffix.lower()
        value = getattr(live, field_name, None)
        if isinstance(value, (str, int, float, bool)):
            assert default == repr(value), f"{field_name}: doc {default} vs code {value!r}"


def test_every_example_script_parses() -> None:
    scripts = sorted(EXAMPLES.rglob("*.py"))
    assert scripts, "no example scripts found"
    for script in scripts:
        ast.parse(script.read_text(encoding="utf-8"), filename=str(script))


def test_expected_examples_exist_with_a_readme() -> None:
    assert {path.name for path in EXAMPLES.iterdir() if path.is_dir()} == EXPECTED_EXAMPLES
    for name in EXPECTED_EXAMPLES:
        assert (EXAMPLES / name / "README.md").is_file(), name
    for name in ("quickstart_gpu", "tpu_v5e_torch", "cloud_driver_plugin"):
        assert list((EXAMPLES / name).glob("*.py")), name


def test_example_yaml_files_parse_and_the_stack_config_loads(monkeypatch: Any) -> None:
    stack = EXAMPLES / "docker-compose-stack"
    for name in ("compose.yaml", "prometheus.yml", "cloudflared-config.example.yml"):
        assert yaml.safe_load((stack / name).read_text(encoding="utf-8")) is not None, name
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    # That stack ships a sibling Prometheus, so it must opt in to the network bind.
    sidecar = yaml.safe_load((stack / "compose.yaml").read_text(encoding="utf-8"))["services"][
        "colab-autoscaler"
    ]["environment"]
    assert sidecar["COLAB_SCALER_METRICS_BIND"] == "0.0.0.0"
    assert str(sidecar["COLAB_SCALER_METRICS_PORT"]) == "9108"
    config = config_module.load_config(stack / "colab-autoscaler.multi-account.yaml")
    config.validate()
    assert [account.name for account in config.resolved_accounts()] == ["primary", "secondary"]
    assert config.metrics_port == 9108


def test_svg_assets_are_valid_small_and_self_contained() -> None:
    assets = sorted((ROOT / "docs" / "assets").glob("*.svg"))
    assert {path.name for path in assets} == {"cli-quickstart.svg", "monitor-dashboard.svg"}
    for path in assets:
        raw = path.read_bytes()
        assert len(raw) < 30 * 1024, path.name
        root = ET.fromstring(raw)
        assert root.tag.endswith("svg"), path.name
        assert any(child.tag.endswith("title") for child in root), path.name
        text = raw.decode("utf-8")
        for forbidden in (
            "<image",
            'href="http',
            "@import",
            "@font-face",
            "<script",
            "<foreignObject",
        ):
            assert forbidden not in text, f"{path.name}: {forbidden}"


def test_svg_assets_use_scrubbed_hosts_only() -> None:
    for path in (ROOT / "docs" / "assets").glob("*.svg"):
        text = path.read_text(encoding="utf-8")
        compose_hosts = {"apiserver", "webserver", "fileserver"}  # compose service names
        for netloc in re.findall(r"https?://([^/\s\"<]+)", text):
            host = netloc.split(":", 1)[0]
            assert host.endswith(".example.com") or host in {"www.w3.org", *compose_hosts}, netloc


def test_readme_is_a_landing_page_that_links_the_site_and_examples() -> None:
    lines = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
    assert 200 <= len(lines) <= 260, len(lines)
    assert lines[0] == "# clearml-colab-autoscaler"
    text = "\n".join(lines)
    for needle in (
        "(docs/assets/cli-quickstart.svg)",
        "(docs/assets/monitor-dashboard.svg)",
        "```mermaid",
        "https://rxho.github.io/clearml-colab-autoscaler/",
        "not affiliated with or endorsed by Google or ClearML",
        *[f"examples/{name}" for name in sorted(EXPECTED_EXAMPLES)],
        *[
            f"guides/{page}/"
            for page in ("datasets", "gpu-upgrade", "multi-account", "tpu", "observability")
        ],
    ):
        assert needle in text, needle


class _TaglessLoader(yaml.SafeLoader):
    """Ignore the `!!python/name:` tags mkdocs.yml uses for fence formatters."""


_TaglessLoader.add_multi_constructor(
    "tag:yaml.org,2002:python/name:", lambda loader, suffix, node: suffix
)


def test_mkdocs_nav_points_at_existing_pages() -> None:
    site = yaml.load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"), Loader=_TaglessLoader)
    assert site["site_name"] == "clearml-colab-autoscaler"
    assert site["site_url"] == "https://rxho.github.io/clearml-colab-autoscaler/"
    listed: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)
        elif isinstance(node, str):
            listed.append(node)

    walk(site["nav"])
    assert (ROOT / "docs" / "assets" / "mermaid.js").is_file()
    for page in listed:
        assert (ROOT / "docs" / page).is_file(), page
    # Every markdown page outside assets is reachable from the nav.
    on_disk = {str(path.relative_to(ROOT / "docs")) for path in (ROOT / "docs").rglob("*.md")}
    assert on_disk == set(listed), on_disk ^ set(listed)


def test_docs_workflow_builds_strictly_and_gates_the_deploy() -> None:
    workflow = (ROOT / ".github" / "workflows" / "docs.yml").read_text(encoding="utf-8")
    assert "uv sync --group docs" in workflow
    assert "uv run --group docs mkdocs build --strict" in workflow
    assert "actions/upload-pages-artifact@v3" in workflow
    assert "actions/deploy-pages@v4" in workflow
    gate = (
        "github.ref == 'refs/heads/main' && github.event_name != 'pull_request' "
        "&& vars.ENABLE_GITHUB_PAGES == 'true'"
    )
    assert gate in workflow
    assert "site/" in (ROOT / ".gitignore").read_text(encoding="utf-8")
