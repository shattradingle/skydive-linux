"""Check the repository documentation against the public MCP tool catalog."""
from __future__ import annotations

import json
import re
from pathlib import Path

from seatbox.mcp_server import TOOLS

REPO_ROOT = Path(__file__).resolve().parent.parent
README_PATH = REPO_ROOT / "README.md"
TROUBLESHOOT_PATH = REPO_ROOT / "docs" / "TROUBLESHOOTING.md"

KNOWN_TOOL_NAMES: frozenset[str] = frozenset(t["name"] for t in TOOLS)
NON_TOOL_IDENTIFIERS: frozenset[str] = frozenset({
    "seatbox_wl",
    "seatbox_overlay",
    "seatbox_vs_xvfb_raw",
    "seatbox_linux",
    "seatbox_win",
    "seatbox_ax_state",
})
_TOOL_TOKEN_RE = re.compile(r"\bseatbox_[a-z][a-z0-9_]*\b")


def find_unknown_mcp_tools(text: str) -> list[str]:
    """Return sorted list of `seatbox_*` tool references not present in `seatbox.mcp_server.TOOLS`."""
    found = set(_TOOL_TOKEN_RE.findall(text))
    unknown = sorted(t for t in found if t not in KNOWN_TOOL_NAMES and t not in NON_TOOL_IDENTIFIERS)
    return unknown


def test_contract_lists_registered_tools_and_defaults():
    contract = (REPO_ROOT / "docs" / "CONTRACT_V3.md").read_text(encoding="utf-8")
    rows = dict(re.findall(r"^\| `(seatbox_\w+)` \| (.+)$", contract, re.M))
    assert rows.keys() == KNOWN_TOOL_NAMES

    tools = {tool["name"]: tool["inputSchema"]["properties"] for tool in TOOLS}
    for name, fields in {
        "seatbox_snapshot": ("scale", "quality"),
        "seatbox_batch": ("coord_space", "cursor_speed", "snapshot_after"),
        "seatbox_run_subtask": ("max_turns",),
    }.items():
        for field in fields:
            default = json.dumps(tools[name][field]["default"])
            assert f"`{field}` (`{default}`)" in rows[name]


def test_readme_and_troubleshooting_have_zero_unknown_tools_and_valid_links():
    readme = README_PATH.read_text(encoding="utf-8")
    assert find_unknown_mcp_tools(readme) == []
    assert f"{len(KNOWN_TOOL_NAMES)} stdio MCP tools" in readme
    assert "docs/CONTRACT_V3.md" in readme
    assert "docs/TROUBLESHOOTING.md" in readme
    assert "docs/BENCHMARKS_ARENA.md" in readme
    assert (REPO_ROOT / "docs" / "CONTRACT_V3.md").is_file()
    assert (REPO_ROOT / "docs" / "BENCHMARKS_ARENA.md").is_file()
    assert TROUBLESHOOT_PATH.is_file()
    ts = TROUBLESHOOT_PATH.read_text(encoding="utf-8")
    assert find_unknown_mcp_tools(ts) == []


def test_docs_parity_negative_catches_fake_tool():
    sample = "Use `seatbox_seat_create` and then call `seatbox_fake_tool` for magic."
    unknown = find_unknown_mcp_tools(sample)
    assert unknown == ["seatbox_fake_tool"], f"expected fake tool flagged, got {unknown}"
