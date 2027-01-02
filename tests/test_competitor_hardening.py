"""Regression tests for competitor-audit P1 hardening (atomic writes, consent guards, SHA256SUMS)."""
from __future__ import annotations

import hashlib
import os
import stat
import subprocess
from pathlib import Path

import pytest

from seatbox.fs_safety import atomic_write_bytes, atomic_write_text
from seatbox.provider_profiles import ProfileStore, ProviderProfile
from seatbox.safety_guard import (
    DESTRUCTIVE_VERBS_RE,
    is_safe_open_url,
    is_shell_or_interpreter,
    is_terminal_app,
    is_valid_confidence,
    needs_command_review,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
INSTALL_SH = REPO_ROOT / "scripts" / "install-linux.sh"


def test_atomic_write_enforces_0600_and_rejects_symlinks(tmp_path: Path) -> None:
    target = tmp_path / "secret.json"
    atomic_write_text(target, '{"ok": true}\n', mode=0o600)
    assert target.read_text(encoding="utf-8") == '{"ok": true}\n'
    assert stat.S_IMODE(target.lstat().st_mode) == 0o600

    # Reject symlink target without modifying pointed-to file.
    real = tmp_path / "real.txt"
    real.write_text("KEEP", encoding="utf-8")
    link = tmp_path / "link.txt"
    link.symlink_to(real)
    with pytest.raises(ValueError, match="symlink"):
        atomic_write_bytes(link, b"OVERWRITE", mode=0o600)
    assert real.read_text(encoding="utf-8") == "KEEP"

    # Reject hard-linked target when max_target_links=1.
    orig = tmp_path / "orig.txt"
    orig.write_text("ORIG", encoding="utf-8")
    hard = tmp_path / "hard.txt"
    os.link(orig, hard)
    with pytest.raises(ValueError, match="hard-linked"):
        atomic_write_bytes(orig, b"MUTATE", mode=0o600, max_target_links=1)
    assert orig.read_text(encoding="utf-8") == "ORIG"

    # Leave no stray .tmp files behind.
    assert not list(tmp_path.glob("*.tmp"))


def test_profile_store_save_uses_safe_0600_atomic_write(tmp_path: Path) -> None:
    store_path = tmp_path / "profiles.json"
    store = ProfileStore(store_path)
    store.save({"dev": ProviderProfile(name="dev", provider="openai", kind="api")})
    assert stat.S_IMODE(store_path.lstat().st_mode) == 0o600
    assert "dev" in store.load()
    assert not (tmp_path / "profiles.json.tmp").exists()


@pytest.mark.parametrize(
    "label",
    [
        "Wipe device",
        "Deactivate account",
        "Terminate instance",
        "Deploy to production",
        "Disable firewall",
        "Disable 2FA",
        "Revoke API key",
        "Force push main",
        "Factory reset",
    ],
)
def test_destructive_verbs_cover_high_impact_labels(label: str) -> None:
    assert DESTRUCTIVE_VERBS_RE.search(label), f"missed destructive label: {label}"


def test_cross_os_terminal_and_interpreter_guards() -> None:
    for term in ("kitty", "foot", "com.apple.Terminal", "powershell.exe", "pwsh.exe", "WindowsTerminal.exe", "cmd.exe", "code.exe"):
        assert is_terminal_app(term), term
    assert not is_terminal_app("org.mozilla.firefox")

    for cmd in ("python", "python3", "/usr/bin/node", "deno", "bun", "ruby", "perl", "php", "osascript", "curl", "wget", "git", "ssh"):
        assert is_shell_or_interpreter(cmd), cmd
        assert needs_command_review(cmd, "--version") is True
    assert is_shell_or_interpreter("firefox") is False
    assert needs_command_review("firefox") is False
    assert needs_command_review("/opt/custom/tool", "--flag") is True


def test_is_safe_open_url_and_valid_confidence() -> None:
    assert is_safe_open_url("https://example.com/docs") is True
    assert is_safe_open_url("http://127.0.0.1:8080") is True
    assert is_safe_open_url("mailto:user@example.com") is True

    for bad in ("//evil.example/x", r"\\server\share", "javascript:alert(1)", "file:///etc/passwd", "data:text/html,hi", "https://a.com\nX: 1", ""):
        assert is_safe_open_url(bad) is False, bad

    assert is_valid_confidence(0.0) is True
    assert is_valid_confidence(0.85) is True
    assert is_valid_confidence(1) is True
    for bad_conf in (True, False, float("nan"), float("inf"), float("-inf"), -0.1, 1.1, "0.5", None):
        assert is_valid_confidence(bad_conf) is False, repr(bad_conf)


def test_install_linux_verify_sums_strict(tmp_path: Path) -> None:
    payload = tmp_path / "artifact.bin"
    payload.write_bytes(b"seatbox-release-payload")
    digest = hashlib.sha256(payload.read_bytes()).hexdigest()

    good_sums = tmp_path / "SHA256SUMS.txt"
    good_sums.write_text(f"{digest}  artifact.bin\n", encoding="utf-8")
    ok = subprocess.run(
        ["bash", str(INSTALL_SH), "--dry-run", "--verify-sums", str(good_sums)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0, ok.stderr

    traversal_sums = tmp_path / "BAD_SUMS.txt"
    traversal_sums.write_text(f"{digest}  ../artifact.bin\n", encoding="utf-8")
    bad = subprocess.run(
        ["bash", str(INSTALL_SH), "--dry-run", "--verify-sums", str(traversal_sums)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode != 0
    assert "Unsafe path" in bad.stderr
