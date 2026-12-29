"""Tests for seatbox doctor capability groups, packaging extras, wheel, and clean-venv install."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from seatbox.doctor import run_doctor

REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_CAPABILITY_GROUPS = (
    "binary",
    "wayland",
    "hyprland_ipc",
    "isolated_seat",
    "browser_cdp",
    "atspi",
    "tracking",
    "pointing",
    "input_guard",
)


@pytest.mark.asyncio
async def test_doctor_v2_reports_all_9_capability_groups():
    rep = await run_doctor()
    for key in REQUIRED_CAPABILITY_GROUPS:
        assert key in rep, f"missing capability group: {key}"
    assert "cap_diff_supported" in rep["binary"]
    assert "sway_bin" in rep["isolated_seat"]
    assert "gpu_render_available" in rep["isolated_seat"]
    assert "chromium_bin" in rep["browser_cdp"]
    assert "playwright" in rep["browser_cdp"]
    assert "editable_text_binding" in rep["atspi"]
    assert "action_binding" in rep["atspi"]
    assert rep["tracking"]["backend"] in ("cv2", "numpy", "unavailable")
    assert "endpoint" in rep["pointing"] and "reachable" in rep["pointing"]
    assert "pointer_drift" in rep["input_guard"] and "isolated_seat_recommended" in rep["input_guard"]
    assert isinstance(rep["degraded"], list)


def test_doctor_v2_negative_missing_binary_and_display_exits_1_no_traceback():
    env = dict(os.environ)
    env["SEATBOX_WL_BIN"] = "/nonexistent/seatbox_wl"
    env["WAYLAND_DISPLAY"] = ""
    env["PYTHONPATH"] = str(REPO_ROOT)

    res = subprocess.run(
        [sys.executable, "-m", "seatbox.cli", "doctor", "--json"],
        cwd="/tmp",
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert res.returncode == 1
    assert "Traceback" not in res.stderr
    assert "Traceback" not in res.stdout
    data = json.loads(res.stdout)
    assert data["mode"] == "unavailable"
    assert data["ok"] is False
    assert data["binary"]["exists"] is False
    assert data.get("error") == "binary_missing"
    assert any("binary_missing" in d for d in data["degraded"])


def test_pyproject_extras_and_clean_venv_wheel_and_editable_install(tmp_path):
    import shutil

    cfg = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = cfg.get("project", {}).get("optional-dependencies", {})
    for extra in ("bench", "tracking", "browser", "all"):
        assert extra in extras, f"missing optional extra [{extra}] in pyproject.toml"

    build_meta = pytest.importorskip("setuptools.build_meta", reason="setuptools required for offline PEP 517 wheel check")

    # Keep backend outputs (build/, *.egg-info) outside the developer's checkout.
    source = tmp_path / "source"
    shutil.copytree(REPO_ROOT / "seatbox", source / "seatbox", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy2(REPO_ROOT / name, source / name)
    wheel_dir = tmp_path / "wheels"
    wheel_dir.mkdir()
    orig_cwd = os.getcwd()
    try:
        os.chdir(source)
        whl_name = build_meta.build_wheel(str(wheel_dir))
    finally:
        os.chdir(orig_cwd)
    assert whl_name.startswith("seatbox-") and whl_name.endswith(".whl")
    assert (wheel_dir / whl_name).is_file()

    # Reuse only installed dependencies for this offline editable test. CI separately
    # installs the wheel and its dependencies in a fresh interpreter.
    venv_dir = tmp_path / "venv"
    uv_bin = shutil.which("uv")
    vpy = venv_dir / "bin" / "python"
    vcli = venv_dir / "bin" / "seatbox"
    create = ([uv_bin, "venv", "--python", sys.executable] if uv_bin else [sys.executable, "-m", "venv"])
    subprocess.run([*create, "--system-site-packages", str(venv_dir)], check=True, timeout=30)
    install = ([uv_bin, "pip", "install", "--python", str(vpy)] if uv_bin else [str(vpy), "-m", "pip", "install"])
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    ires = subprocess.run(
        [*install, "--no-deps", "--no-build-isolation", "-e", str(source)],
        env=clean_env, cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert ires.returncode == 0, f"editable install failed:\n{ires.stdout}\n{ires.stderr}"
    imp = subprocess.run(
        [str(vpy), "-c", "import seatbox, pathlib; print(pathlib.Path(seatbox.__file__).resolve())"],
        cwd="/tmp",
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert imp.returncode == 0, f"import seatbox failed from /tmp:\n{imp.stderr}"
    assert str(source / "seatbox") in imp.stdout
    assert vcli.is_file() and os.access(vcli, os.X_OK), f"console script missing: {vcli}"

    cli = subprocess.run(
        [str(vcli), "--help"],
        cwd=tmp_path,
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert cli.returncode == 0, f"seatbox --help failed from /tmp:\n{cli.stderr}"
    assert "doctor" in cli.stdout
