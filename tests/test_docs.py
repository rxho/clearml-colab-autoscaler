"""Docs, examples, and visual assets cannot drift from the source."""

from __future__ import annotations

import ast
import importlib.util
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest
import yaml

from clearml_colab_autoscaler import config as config_module

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DOC = ROOT / "docs" / "reference" / "configuration.md"
CONFIG_DOC_ZH = ROOT / "docs" / "reference" / "configuration.zh.md"
CONFIG_DOCS = {"en": CONFIG_DOC, "zh": CONFIG_DOC_ZH}
DOCS_DIR = ROOT / "docs"
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uff66-\uff9f]")
EXAMPLES = ROOT / "examples"
EXPECTED_EXAMPLES = {
    "quickstart_gpu",
    "tpu_v5e_torch",
    "cloud_driver_plugin",
    "docker-compose-stack",
}
SECTIONS = ["clearml", "colab", "pools", "scaler", "data_cache", "keepalive", "bootstrap"]


def test_pool_entries_are_all_documented() -> None:
    for path in CONFIG_DOCS.values():
        text = path.read_text(encoding="utf-8")
        for field in config_module.PoolConfig.__dataclass_fields__:
            assert f"| `{field}` |" in text, f"{path.name}: {field}"


def _load_generator() -> Any:
    spec = importlib.util.spec_from_file_location(
        "gen_config_docs", ROOT / "scripts" / "gen_config_docs.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _documented_keys(path: Path = CONFIG_DOC) -> dict[str, set[str]]:
    """YAML key -> set of keys, from the tables in a configuration page."""
    documented: dict[str, set[str]] = {}
    section = ""
    for line in path.read_text(encoding="utf-8").splitlines():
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


@pytest.mark.parametrize("lang", sorted(CONFIG_DOCS))
def test_configuration_reference_covers_exactly_the_yaml_keys(lang: str) -> None:
    documented = _documented_keys(CONFIG_DOCS[lang])
    assert set(documented) == set(SECTIONS)
    for section in SECTIONS:
        # `pools` is a top-level list; its entries have their own table below it.
        expected = {"pools"} if section == "pools" else set(config_module._SECTIONS[section])
        assert documented[section] == expected, section


@pytest.mark.parametrize("lang", sorted(CONFIG_DOCS))
def test_configuration_reference_names_every_scaler_config_field(lang: str) -> None:
    text = CONFIG_DOCS[lang].read_text(encoding="utf-8")
    for name, field in config_module._SECTIONS.items():
        for key, field_name in field.items():
            assert f"`COLAB_SCALER_{field_name.upper()}`" in text, f"{name}.{key}"


def test_configuration_references_match_the_generator_output() -> None:
    """Both pages are generated; a hand edit or a new field makes this fail."""
    generator = _load_generator()
    assert CONFIG_DOC.read_text(encoding="utf-8") == generator.render()
    assert CONFIG_DOC_ZH.read_text(encoding="utf-8") == generator.render_zh()


@pytest.mark.parametrize("lang", sorted(CONFIG_DOCS))
def test_account_entries_are_all_documented(lang: str) -> None:
    text = CONFIG_DOCS[lang].read_text(encoding="utf-8")
    for field in config_module.ColabAccountConfig.__dataclass_fields__:
        assert f"| `{field}` |" in text, field


def test_chinese_reference_shares_types_defaults_and_env_with_english() -> None:
    """Only prose differs: every table cell except the last must be identical."""

    def cells(path: Path) -> list[list[str]]:
        rows = [
            line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("| `")
        ]
        return [[cell.strip() for cell in row.strip("|").split("|")] for row in rows]

    english, chinese = cells(CONFIG_DOC), cells(CONFIG_DOC_ZH)
    assert len(english) == len(chinese)
    names = re.compile(r"`[^`]+`")
    for en_row, zh_row in zip(english, chinese, strict=True):
        if len(en_row) == 3:  # account entries: the type column carries prose
            continue
        assert [en_row[0], en_row[2]] == [zh_row[0], zh_row[2]], en_row[0]
        # The type differs only in the words around the brackets.
        assert en_row[1].split(" ")[0] == zh_row[1].split(" ")[0], en_row[0]
        # The env cell differs only in the word "or" between the variables.
        assert names.findall(en_row[3]) == names.findall(zh_row[3]), en_row[0]
        assert CJK.search(zh_row[-1]), en_row[0]


@pytest.mark.parametrize("lang", sorted(CONFIG_DOCS))
def test_documented_defaults_are_the_real_defaults(lang: str) -> None:
    live = config_module.ScalerConfig()
    text = CONFIG_DOCS[lang].read_text(encoding="utf-8")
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


def _walk_nav(node: Any, listed: list[str]) -> None:
    if isinstance(node, dict):
        for value in node.values():
            _walk_nav(value, listed)
    elif isinstance(node, list):
        for item in node:
            _walk_nav(item, listed)
    elif isinstance(node, str):
        listed.append(node)


def _site() -> dict[str, Any]:
    return yaml.load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"), Loader=_TaglessLoader)


def test_mkdocs_nav_points_at_existing_pages() -> None:
    site = _site()
    assert site["site_name"] == "clearml-colab-autoscaler"
    assert site["site_url"] == "https://rxho.github.io/clearml-colab-autoscaler/"
    listed: list[str] = []
    _walk_nav(site["nav"], listed)
    assert (DOCS_DIR / "assets" / "mermaid.js").is_file()
    for page in listed:
        assert (DOCS_DIR / page).is_file(), page
    # Every English page is reachable from the nav and nothing else lies around.
    on_disk = {str(path.relative_to(DOCS_DIR)) for path in DOCS_DIR.rglob("*.md")}
    english = {path for path in on_disk if not path.endswith(".zh.md")}
    assert english == set(listed), english ^ set(listed)
    # Every English page has exactly one Simplified Chinese sibling.
    assert {path[:-6] + ".md" for path in on_disk if path.endswith(".zh.md")} == english


def test_mkdocs_renders_cta_buttons_and_stable_anchor_ids() -> None:
    """The home page CTAs are attr_list buttons; zh anchors match the English ids."""
    assert "attr_list" in _site()["markdown_extensions"]
    for name in ("index.md", "index.zh.md"):
        text = (DOCS_DIR / name).read_text(encoding="utf-8")
        assert "{ .md-button .md-button--primary }" in text, name
    for name, anchor in (
        ("reference/troubleshooting.zh.md", "cold-tpu-timeouts"),
        ("reference/troubleshooting.zh.md", "cloudflare-tunnel-100-mb-request-limit"),
        ("getting-started/quickstart.zh.md", "2-public-worker-urls"),
    ):
        lines = [
            line
            for line in (DOCS_DIR / name).read_text(encoding="utf-8").splitlines()
            if line.startswith("#") and f"{{ #{anchor} }}" in line
        ]
        assert len(lines) == 1, (name, anchor)


def test_mkdocs_site_is_bilingual_with_translated_navigation() -> None:
    i18n = next(
        plugin["i18n"]
        for plugin in _site()["plugins"]
        if isinstance(plugin, dict) and "i18n" in plugin
    )
    assert i18n["docs_structure"] == "suffix"
    assert i18n["fallback_to_default"] is True
    assert i18n["reconfigure_material"] is True
    assert i18n["reconfigure_search"] is True
    languages = {language["locale"]: language for language in i18n["languages"]}
    assert set(languages) == {"en", "zh"}
    assert languages["en"]["default"] is True and languages["en"]["build"] is True
    assert languages["zh"]["build"] is True and languages["zh"]["name"] == "简体中文"
    # Every nav title has a Chinese translation.
    titles: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for title, value in node.items():
                if isinstance(value, str):
                    titles.append(title)
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(_site()["nav"])
    for title in titles:
        assert i18n["languages"][1]["nav_translations"].get(title), title


def _fences(path: Path) -> list[str]:
    """Code blocks without their comments: only the comments may be translated."""
    blocks: list[str] = []
    current: list[str] | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):
            if current is None:
                current = []
            else:
                blocks.append("\n".join(current))
                current = None
        elif current is not None and not line.lstrip().startswith("#"):
            current.append(line.split(" # ")[0].rstrip())
    assert current is None, f"unclosed fence in {path}"
    return blocks


def _english_pages() -> list[Path]:
    return sorted(path for path in DOCS_DIR.rglob("*.md") if not path.name.endswith(".zh.md"))


@pytest.mark.parametrize("page", _english_pages(), ids=lambda path: str(path.relative_to(DOCS_DIR)))
def test_chinese_pages_mirror_the_english_structure(page: Path) -> None:
    chinese = page.with_name(page.stem + ".zh.md")
    english_text = page.read_text(encoding="utf-8")
    chinese_text = chinese.read_text(encoding="utf-8")
    assert CJK.search(chinese_text), chinese
    headings = re.compile(r"^(#{1,6}) ", re.MULTILINE)
    assert [len(h) for h in headings.findall(english_text)] == [
        len(h) for h in headings.findall(chinese_text)
    ], chinese
    # Copy-paste content never differs between the two languages.
    assert _fences(page) == _fences(chinese), chinese


def test_trilingual_readmes_are_consistent() -> None:
    readmes = {
        "en": ROOT / "README.md",
        "zh": ROOT / "README.zh-CN.md",
        "ja": ROOT / "README.ja.md",
    }
    texts = {lang: path.read_text(encoding="utf-8") for lang, path in readmes.items()}
    for lang, text in texts.items():
        first = text.splitlines()[0]
        assert first == "# clearml-colab-autoscaler", lang
        for needle in (
            "(docs/assets/cli-quickstart.svg)",
            "(docs/assets/monitor-dashboard.svg)",
            "```mermaid",
            *[f"examples/{name}" for name in sorted(EXPECTED_EXAMPLES)],
            *[
                f"guides/{page}/"
                for page in ("datasets", "gpu-upgrade", "multi-account", "tpu", "observability")
            ],
        ):
            assert needle in text, f"{lang}: {needle}"
    disclaimers = {
        "en": "not affiliated with or endorsed by Google or ClearML",
        "zh": "无隶属或官方合作关系",
        "ja": "MIT ライセンスの独立した",
    }
    for lang, needle in disclaimers.items():
        assert needle in texts[lang], f"{lang}: disclaimer"
    # The switcher links every language to the other two, and marks itself.
    switchers = {
        "en": "**English** | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)",
        "zh": "[English](README.md) | **简体中文** | [日本語](README.ja.md)",
        "ja": "[English](README.md) | [简体中文](README.zh-CN.md) | **日本語**",
    }
    for lang, line in switchers.items():
        assert texts[lang].count(line) == 1, lang
    switcher = switchers["en"]
    assert texts["en"].index(switcher) < texts["en"].index("## Architecture")
    site = "https://rxho.github.io/clearml-colab-autoscaler/"
    assert f"{site}zh/" in texts["zh"] and f"{site}zh/guides/tpu/" in texts["zh"]
    # Every row of the Chinese docs table stays on the Chinese site.
    assert f"{site}zh/architecture/" in texts["zh"]
    assert "](docs/architecture.md)" not in texts["zh"]
    # Every README links the live architecture page and names the Chinese site.
    assert f"{site}architecture/" in texts["en"] and f"{site}architecture/" in texts["ja"]
    assert f"{site}zh/" in texts["en"] and "/zh/" in texts["ja"]
    assert "](docs/architecture.md)" not in texts["en"] + texts["ja"]
    assert "README.zh-CN.md" not in texts["en"].split(switchers["en"])[0]
    for lang in ("zh", "ja"):
        assert CJK.search(texts[lang])
        en_lines, lines = len(texts["en"].splitlines()), len(texts[lang].splitlines())
        assert abs(en_lines - lines) <= 8, (lang, en_lines, lines)
        assert _fences(readmes["en"]) == _fences(readmes[lang]), lang


def test_cjk_text_stays_in_the_localized_files() -> None:
    """Only the localized files may contain CJK; everything else is English."""
    tracked = subprocess.run(
        ["git", "ls-files", "--", "."], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    untracked = [
        str(path.relative_to(ROOT))
        for path in [*(DOCS_DIR.rglob("*.zh.md")), *(ROOT.glob("README.*.md"))]
        if str(path.relative_to(ROOT)) not in tracked
    ]
    allowed = {
        "README.md",  # the language switcher names the other languages
        "README.zh-CN.md",
        "README.ja.md",
        "mkdocs.yml",
        "scripts/gen_config_docs.py",
        "tests/test_docs.py",
    }

    def is_allowed(name: str) -> bool:
        return name in allowed or (name.startswith("docs/") and name.endswith(".zh.md"))

    offenders = [
        name
        for name in sorted(set(tracked) | set(untracked))
        if not is_allowed(name)
        and (ROOT / name).is_file()
        and (ROOT / name).suffix in {".md", ".py", ".yml", ".yaml", ".toml", ".svg", ".js"}
        and CJK.search((ROOT / name).read_text(encoding="utf-8", errors="ignore"))
    ]
    assert offenders == []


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


# Phrases that read as machine translation or marketing copy; none may return.
ZH_SLOP = re.compile(
    "调谐|调和|血脉|触碰|无缝协同|感知成本|认可或背书|白白消耗|公开的 worker URL"
    "|不依赖 gcloud 登录|旨在|致力于|赋能|无缝|轻松"
)
# Metric names such as GPU_UNDERUTILIZED are code, so match whole words only.
EN_SLOP = re.compile(
    r"\bseamless\b|production-grade|open-source-ready|\bflagship\b|cutting-edge"
    r"|\beffortless\b|It is worth noting|In summary|\bleverage\b|\butilize\b",
    re.IGNORECASE,
)
LOCALIZED_PATHS = [
    *(DOCS_DIR.rglob("*.zh.md")),
    ROOT / "README.zh-CN.md",
    ROOT / "README.ja.md",
]
HYPE_FREE_PATHS = [*(DOCS_DIR.rglob("*.md")), *(ROOT.glob("README*.md"))]


@pytest.mark.parametrize("path", LOCALIZED_PATHS, ids=lambda path: str(path.relative_to(ROOT)))
def test_chinese_prose_has_no_translationese(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    hits = sorted({match.group(0) for match in ZH_SLOP.finditer(text)})
    # `configuration.zh.md` is rendered from the generator; the generator is
    # covered by its own test, so the prose there counts through the page.
    assert hits == [], f"{path.relative_to(ROOT)}: {hits}"


@pytest.mark.parametrize("path", HYPE_FREE_PATHS, ids=lambda path: str(path.relative_to(ROOT)))
def test_docs_avoid_hype_words(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    hits = sorted({match.group(0).lower() for match in EN_SLOP.finditer(text)})
    assert hits == [], f"{path.relative_to(ROOT)}: {hits}"


def test_config_generator_chinese_prose_has_no_translationese() -> None:
    source = (ROOT / "scripts" / "gen_config_docs.py").read_text(encoding="utf-8")
    assert not ZH_SLOP.search(source)


def test_readmes_point_at_a_compose_service_before_compose_up() -> None:
    """Nobody should meet `no such service: colab-autoscaler` on step 4."""
    for name in ("README.md", "README.zh-CN.md", "README.ja.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        step = text[text.index("### 4.") :]
        step = step[: step.index("```bash")]
        assert "deploy/compose.colab-scaler.yaml" in step, name
        assert "examples/docker-compose-stack/" in step, name
    for name in ("quickstart.md", "quickstart.zh.md"):
        assert "deploy/compose.colab-scaler.yaml" in (
            DOCS_DIR / "getting-started" / name
        ).read_text(encoding="utf-8"), name


def test_architecture_page_is_a_timeless_reference() -> None:
    for name in ("architecture.md", "architecture.zh.md"):
        text = (DOCS_DIR / name).read_text(encoding="utf-8")
        lines = text.splitlines()
        assert 120 <= len(lines) <= 200, (name, len(lines))
        # No version diary, no imperative spec language, no stale queue names.
        assert not re.search(r"^#+ .*\(v\d", text, re.MULTILINE), name
        assert "colab-p0" not in text and "ENABLE_GITHUB_PAGES" not in text, name
        assert "! " not in text.replace("`", ""), name
        # The module tree lists each file exactly once.
        start = text.index("src/clearml_colab_autoscaler/")
        tree = text[text.rindex("```text", 0, start) : text.index("```", start)]
        entries = re.findall(r"[├└]── (\S+\.py)", tree)
        assert len(entries) == len(set(entries)) and "__init__.py" in entries, name
        assert sorted(entries) == sorted(
            path.name for path in (ROOT / "src" / "clearml_colab_autoscaler").glob("*.py")
        ), name


def test_chinese_nav_labels_match_page_titles() -> None:
    site = _site()
    i18n = next(p["i18n"] for p in site["plugins"] if isinstance(p, dict) and "i18n" in p)
    titles = {
        language["locale"]: language.get("nav_translations", {}) for language in i18n["languages"]
    }
    # `Home` keeps the product name as its H1, as the English page does.
    pages = {
        "Getting started": "getting-started/index",
        "Quickstart": "getting-started/quickstart",
        "Guides": "guides/index",
        "Multi-account pool": "guides/multi-account",
        "Native TPU": "guides/tpu",
        "GPU upgrade": "guides/gpu-upgrade",
        "Datasets": "guides/datasets",
        "Observability": "guides/observability",
        "Reference": "reference/index",
        "Configuration": "reference/configuration",
        "CLI": "reference/cli",
        "Troubleshooting": "reference/troubleshooting",
        "Architecture": "architecture",
    }
    for nav_title, page in pages.items():
        h1 = (DOCS_DIR / f"{page}.zh.md").read_text(encoding="utf-8").splitlines()[0]
        assert h1 == f"# {titles['zh'][nav_title]}", (nav_title, h1)
