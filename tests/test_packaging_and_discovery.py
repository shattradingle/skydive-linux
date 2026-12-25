"""PR 1 tests: clean build, package discovery, binary resolution, and doctor diagnostics."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_find_wl_binary_precedence(monkeypatch, tmp_path):
    from skydive.native_client import find_wl_binary

    explicit = tmp_path / "explicit_wl"
    explicit.write_text("#!/bin/sh\n")
    explicit.chmod(0o755)
    path, source = find_wl_binary(explicit)
    assert path == explicit and source == "explicit"

    env_bin = tmp_path / "env_wl"
    env_bin.write_text("#!/bin/sh\n")
    env_bin.chmod(0o755)
    monkeypatch.setenv("SKYDIVE_WL_BIN", str(env_bin))
    path, source = find_wl_binary()
    assert path == env_bin and source == "env"

    monkeypatch.delenv("SKYDIVE_WL_BIN", raising=False)
    path_dir = tmp_path / "bin"
    path_dir.mkdir()
    path_bin = path_dir / "skydive_wl"
    path_bin.write_text("#!/bin/sh\n")
    path_bin.chmod(0o755)
    monkeypatch.setattr("skydive.native_client.DEFAULT_WL_BIN", tmp_path / "missing_repo_bin")
    monkeypatch.setenv("PATH", str(path_dir))
    path, source = find_wl_binary()
    assert path == path_bin and source == "path"


@pytest.mark.asyncio
async def test_doctor_reports_missing_compositor_diagnostic(monkeypatch):
    from skydive.doctor import run_doctor

    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
    rep = await run_doctor()
    assert rep["mode"] == "unavailable"
    assert rep["ok"] is False
    assert "source" in rep["binary"]
    assert rep["wayland"]["ok"] is False
    assert "WAYLAND_DISPLAY" in str(rep["wayland"].get("error", "")) or rep["wayland"].get("error") == "no_wayland_display"


def test_native_makefile_builds_from_clean_archive_parallel(tmp_path):
    """Simulate a clean checkout with zero generated files in native/gen/."""
    native_dst = tmp_path / "native"
    shutil.copytree(ROOT / "native" / "protocols", native_dst / "protocols")
    shutil.copy2(ROOT / "native" / "Makefile", native_dst / "Makefile")
    shutil.copy2(ROOT / "native" / "skydive_wl.c", native_dst / "skydive_wl.c")
    assert not (native_dst / "gen").exists()

    res = subprocess.run(
        ["make", "-C", str(native_dst), "-j4", "all"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert (native_dst / "skydive_wl").is_file()
    assert (native_dst / "gen" / "wlr-screencopy-unstable-v1-protocol.c").is_file()
    assert (native_dst / "gen" / "wlr-screencopy-unstable-v1-client-protocol.h").is_file()


def test_pyproject_setuptools_package_discovery_clean():
    """Verify setuptools discovers only the skydive package in flat layout."""
    import tomllib

    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert "build-system" in data
    find_cfg = data.get("tool", {}).get("setuptools", {}).get("packages", {}).get("find", {})
    assert "skydive*" in find_cfg.get("include", [])

    # Run setuptools PackageFinder directly on ROOT to verify only skydive is found
    from setuptools import find_packages

    pkgs = find_packages(
        where=str(ROOT),
        include=find_cfg.get("include", ["*"]),
        exclude=find_cfg.get("exclude", []),
    )
    assert "skydive" in pkgs
    assert all(p == "skydive" or p.startswith("skydive.") for p in pkgs), f"unexpected packages: {pkgs}"


def test_cli_works_outside_checkout_with_pythonpath(tmp_path):
    """CLI entrypoint must work when CWD is outside the repo."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    res = subprocess.run(
        [sys.executable, "-m", "skydive.cli", "--help"],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert res.returncode == 0
    assert "skydive" in res.stdout
