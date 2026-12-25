"""T0044: Tests for skydive doctor v2 (all 9 capability groups), packaging extras, wheel & clean-venv install."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from skydive.doctor import run_doctor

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
    env["SKYDIVE_WL_BIN"] = "/nonexistent/skydive_wl"
    env["WAYLAND_DISPLAY"] = ""
    env["PYTHONPATH"] = str(REPO_ROOT)

    res = subprocess.run(
        [sys.executable, "-m", "skydive.cli", "doctor", "--json"],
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

    # 1. Build a PEP 517 wheel offline using setuptools.build_meta (works with or without pip)
    wheel_dir = tmp_path / "wheels"
    wheel_dir.mkdir()
    orig_cwd = os.getcwd()
    try:
        os.chdir(REPO_ROOT)
        whl_name = build_meta.build_wheel(str(wheel_dir))
    finally:
        os.chdir(orig_cwd)
    assert whl_name.startswith("skydive_linux-") and whl_name.endswith(".whl")
    assert (wheel_dir / whl_name).is_file()

    # 2. Editable install in a clean venv and verify `import skydive` + `skydive --help` from /tmp with zero PYTHONPATH
    venv_dir = tmp_path / "venv"
    uv_bin = shutil.which("uv")
    if uv_bin:
        subprocess.run(
            [uv_bin, "venv", "--system-site-packages", "--python", sys.executable, str(venv_dir)],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        vpy = venv_dir / "bin" / "python"
        vcli = venv_dir / "bin" / "skydive"
        ires = subprocess.run(
            [uv_bin, "pip", "install", "--python", str(vpy), "--no-deps", "--no-build-isolation", "-e", str(REPO_ROOT)],
            capture_output=True,
            text=True,
            timeout=60,
        )
    else:
        subprocess.run(
            [sys.executable, "-m", "venv", "--system-site-packages", str(venv_dir)],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        vpy = venv_dir / "bin" / "python"
        vcli = venv_dir / "bin" / "skydive"
        ires = subprocess.run(
            [str(vpy), "-m", "pip", "install", "--no-deps", "--no-build-isolation", "-e", str(REPO_ROOT)],
            capture_output=True,
            text=True,
            timeout=60,
        )
    assert ires.returncode == 0, f"editable install failed:\n{ires.stdout}\n{ires.stderr}"

    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    imp = subprocess.run(
        [str(vpy), "-c", "import skydive, pathlib; print(pathlib.Path(skydive.__file__).resolve())"],
        cwd="/tmp",
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert imp.returncode == 0, f"import skydive failed from /tmp:\n{imp.stderr}"
    assert str(REPO_ROOT / "skydive") in imp.stdout

    cli = subprocess.run(
        [str(vcli), "--help"],
        cwd="/tmp",
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert cli.returncode == 0, f"skydive --help failed from /tmp:\n{cli.stderr}"
    assert "doctor" in cli.stdout
