"""T0046: Zero-doc-drift parity tests for SKILL.md, README.md, and docs/TROUBLESHOOTING.md."""
from __future__ import annotations

import re
from pathlib import Path

import yaml

from skydive.executor import ExecutorSettings
from skydive.mcp_server import TOOLS

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILL_PATH = Path("/home/zero/.dsh/skills/skydive/SKILL.md")
README_PATH = REPO_ROOT / "README.md"
TROUBLESHOOT_PATH = REPO_ROOT / "docs" / "TROUBLESHOOTING.md"

KNOWN_TOOL_NAMES: frozenset[str] = frozenset(t["name"] for t in TOOLS)
NON_TOOL_IDENTIFIERS: frozenset[str] = frozenset({
    "skydive_wl",
    "skydive_linux",
    "skydive_ci_dashboard",
    "skydive_win",
    "skydive_ax_state",
})
_TOOL_TOKEN_RE = re.compile(r"\bskydive_[a-z][a-z0-9_]*\b")


def find_unknown_mcp_tools(text: str) -> list[str]:
    """Return sorted list of `skydive_*` tool references not present in `skydive.mcp_server.TOOLS`."""
    found = set(_TOOL_TOKEN_RE.findall(text))
    unknown = sorted(t for t in found if t not in KNOWN_TOOL_NAMES and t not in NON_TOOL_IDENTIFIERS)
    return unknown


def parse_skill_frontmatter(text: str) -> dict:
    assert text.startswith("---\n"), "SKILL.md missing opening YAML frontmatter"
    end = text.index("\n---\n", 4)
    raw_yaml = text[4:end]
    parsed = yaml.safe_load(raw_yaml)
    assert isinstance(parsed, dict), "SKILL.md frontmatter must parse to a dict"
    return parsed


def test_skill_md_frontmatter_tools_defaults_and_priority_order():
    text = SKILL_PATH.read_text(encoding="utf-8")

    # 1. Valid YAML frontmatter
    fm = parse_skill_frontmatter(text)
    assert fm.get("name") == "skydive"
    assert isinstance(fm.get("description"), str) and len(fm["description"]) >= 20

    # 2. Every `skydive_*` tool referenced in SKILL.md exists verbatim in TOOLS, and all 19 tools are covered
    unknown = find_unknown_mcp_tools(text)
    assert unknown == [], f"SKILL.md references unknown MCP tools: {unknown}"
    referenced = set(_TOOL_TOKEN_RE.findall(text)) & KNOWN_TOOL_NAMES
    assert referenced == KNOWN_TOOL_NAMES, f"SKILL.md missing live MCP tools: {sorted(KNOWN_TOOL_NAMES - referenced)}"

    # 3. Documented defaults match live TOOLS inputSchema and ExecutorSettings verbatim
    tool_map = {t["name"]: t["inputSchema"]["properties"] for t in TOOLS}
    settings = ExecutorSettings()
    assert f"scale={tool_map['skydive_snapshot']['scale']['default']}" in text
    assert f"quality={tool_map['skydive_snapshot']['quality']['default']}" in text
    assert f"max_turns={tool_map['skydive_run_subtask']['max_turns']['default']}" in text
    assert f"press_ms={settings.press_ms}" in text
    assert f"clipboard_restore_delay_ms={settings.clipboard_restore_delay_ms}" in text
    assert f'coord_space="{settings.coord_space}"' in text
    assert f'cursor_speed="{settings.cursor_speed}"' in text
    assert "settle_ms=50" in text

    # 4. Cold-agent priority rubric: isolated seat -> procedure -> semantic (CDP/AT-SPI) -> locate -> snapshot
    idx_seat = text.index("skydive_seat_create")
    idx_proc = text.index("skydive_procedure_run")
    idx_sem = text.index("skydive_dom")
    idx_loc = text.index("skydive_locate")
    idx_snap = text.index("skydive_snapshot")
    assert idx_seat < idx_proc < idx_sem < idx_loc < idx_snap, (
        "SKILL.md must order isolated seats -> procedures -> semantic CDP/AT-SPI -> locate -> snapshot"
    )


def test_readme_and_troubleshooting_have_zero_unknown_tools_and_valid_links():
    readme = README_PATH.read_text(encoding="utf-8")
    assert find_unknown_mcp_tools(readme) == []
    assert "docs/CONTRACT_V3.md" in readme
    assert "docs/TROUBLESHOOTING.md" in readme
    assert (REPO_ROOT / "docs" / "CONTRACT_V3.md").is_file()
    assert TROUBLESHOOT_PATH.is_file()
    ts = TROUBLESHOOT_PATH.read_text(encoding="utf-8")
    assert find_unknown_mcp_tools(ts) == []


def test_docs_parity_negative_catches_fake_tool():
    sample = "Use `skydive_seat_create` and then call `skydive_fake_tool` for magic."
    unknown = find_unknown_mcp_tools(sample)
    assert unknown == ["skydive_fake_tool"], f"expected fake tool flagged, got {unknown}"
