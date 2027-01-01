"""T0044: Tests for seatbox doctor v2 (all 9 capability groups), packaging extras, wheel & clean-venv install."""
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

    # 1. Build a PEP 517 wheel offline using setuptools.build_meta (works with or without pip)
    wheel_dir = tmp_path / "wheels"
    wheel_dir.mkdir()
    orig_cwd = os.getcwd()
    try:
        os.chdir(REPO_ROOT)
        whl_name = build_meta.build_wheel(str(wheel_dir))
    finally:
        os.chdir(orig_cwd)
    assert whl_name.startswith("seatbox_linux-") and whl_name.endswith(".whl")
    assert (wheel_dir / whl_name).is_file()

    # 2. Editable install in a truly clean isolated venv (no --system-site-packages)
    # and verify `import seatbox` + `seatbox --help` from /tmp with zero PYTHONPATH
    venv_dir = tmp_path / "venv"
    uv_bin = shutil.which("uv")
    # Pass current environment's site-packages on PYTHONPATH only during --no-build-isolation install
    # so setuptools is reachable without leaking any pre-installed seatbox wheel into runtime imports.
    import setuptools
    build_env = dict(os.environ)
    st_root = str(Path(setuptools.__file__).resolve().parent.parent)
    build_env["PYTHONPATH"] = f"{st_root}{os.pathsep}{build_env['PYTHONPATH']}" if build_env.get("PYTHONPATH") else st_root

    if uv_bin:
        subprocess.run(
            [uv_bin, "venv", "--python", sys.executable, str(venv_dir)],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        vpy = venv_dir / "bin" / "python"
        vcli = venv_dir / "bin" / "seatbox"
        ires = subprocess.run(
            [
                uv_bin, "pip", "install", "--python", str(vpy),
                "--no-deps", "--no-build-isolation",
                "-e", str(REPO_ROOT),
            ],
            env=build_env,
            capture_output=True,
            text=True,
            timeout=60,
        )
    else:
        subprocess.run(
            [sys.executable, "-m", "venv", str(venv_dir)],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        vpy = venv_dir / "bin" / "python"
        vcli = venv_dir / "bin" / "seatbox"
        ires = subprocess.run(
            [
                str(vpy), "-m", "pip", "install",
                "--no-deps", "--no-build-isolation",
                "-e", str(REPO_ROOT),
            ],
            env=build_env,
            capture_output=True,
            text=True,
            timeout=60,
        )
    assert ires.returncode == 0, f"editable install failed:\n{ires.stdout}\n{ires.stderr}"

    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    imp = subprocess.run(
        [str(vpy), "-c", "import seatbox, pathlib; print(pathlib.Path(seatbox.__file__).resolve())"],
        cwd="/tmp",
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert imp.returncode == 0, f"import seatbox failed from /tmp:\n{imp.stderr}"
    assert str(REPO_ROOT / "seatbox") in imp.stdout
    assert vcli.is_file() and os.access(vcli, os.X_OK), f"console script missing: {vcli}"

    installed_cli = shutil.which("seatbox")
    cli_cmd = [installed_cli, "--help"] if installed_cli else [sys.executable, "-m", "seatbox.cli", "--help"]
    cli_env = clean_env if installed_cli else {**clean_env, "PYTHONPATH": str(REPO_ROOT)}
    cli = subprocess.run(
        cli_cmd,
        cwd="/tmp",
        env=cli_env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert cli.returncode == 0, f"seatbox --help failed from /tmp:\n{cli.stderr}"
    assert "doctor" in cli.stdout
