#!/usr/bin/env bash
# Build an unpolluted checkout and exercise the installed wheel from outside its source tree.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
exec python3 - "$repo" "$@" <<'PY'
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

root = Path(sys.argv[1])
parser = argparse.ArgumentParser(prog="rehearse_clean_install.sh")
parser.add_argument("--head-only", action="store_true")
parser.add_argument("--neg-log", type=Path)
args = parser.parse_args(sys.argv[2:])
env = os.environ.copy()
for key in ("PYTHONPATH", "WAYLAND_DISPLAY", "WAYLAND_SOCKET", "DISPLAY", "SWAYSOCK",
            "HYPRLAND_INSTANCE_SIGNATURE", "DBUS_SESSION_BUS_ADDRESS", "AT_SPI_BUS_ADDRESS"):
    env.pop(key, None)

with tempfile.TemporaryDirectory(prefix="seatbox-install-") as tmp:
    work = Path(tmp)
    src, venv, wheels = work/"src", work/"venv", work/"dist"
    src.mkdir()
    wheels.mkdir()
    def run(*cmd, cwd=work, **kwargs):
        return subprocess.run(cmd, cwd=cwd, env=env, check=True, **kwargs)

    if args.head_only:
        archive = work/"source.tar"
        run("git", "archive", "HEAD", "-o", archive, cwd=root)
        run("tar", "-xf", archive, cwd=src)
    else:
        files = run("git", "ls-files", "-z", "--cached", "--others", "--exclude-standard",
                    cwd=root, stdout=subprocess.PIPE).stdout
        for item in files.split(b"\0"):
            if not item:
                continue
            rel = Path(os.fsdecode(item))
            if (root/rel).is_file():
                (src/rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root/rel, src/rel, follow_symlinks=False)
    if any((src/"native"/p).exists() for p in ("gen", "seatbox_wl", "seatbox_wl_asan")) or any(src.rglob("*.pyc")):
        raise SystemExit("Generated headers, binaries or bytecode present in source snapshot")
    run("make", "-C", src/"native", "-j4", "all")
    py = venv/"bin/python"
    cli = venv/"bin/seatbox"
    if shutil.which("uv"):
        run("uv", "build", "--wheel", "--out-dir", wheels, src)
        run("uv", "venv", "--python", sys.executable, venv)
        install = ["uv", "pip", "install", "--python", py]
    else:
        run(sys.executable, "-m", "venv", venv)
        run(py, "-m", "pip", "wheel", "--no-deps", "--wheel-dir", wheels, src)
        install = [py, "-m", "pip", "install"]
    wheel, = wheels.glob("seatbox-*.whl")
    run(*install, f"{wheel}[all,dev,tracking-cv2]")
    env["SEATBOX_WL_BIN"] = str(src/"native/seatbox_wl")
    run(cli, "--help", stdout=subprocess.DEVNULL)
    run(py, "-c", """
import json, os, subprocess, sys
from pathlib import Path
import seatbox
from seatbox.seat import SeatManager, SeatConfig
assert Path(seatbox.__file__).resolve().is_relative_to(sys.prefix)
manager = SeatManager()
try:
    created = manager.create(SeatConfig(enable_atspi=False))
    assert created["ok"], created
    report = json.loads(subprocess.check_output([sys.argv[1], "doctor", "--json"], env=created["handle"].env))
    assert report["ok"] and report["binary"]["path"] == os.environ["SEATBOX_WL_BIN"]
    print("Installed wheel passed doctor on private Sway", flush=True)
finally:
    manager.stop_all()
""", cli)
    missing = subprocess.run([cli, "doctor", "--json"], cwd=work, text=True, capture_output=True,
                             env={**env, "SEATBOX_WL_BIN": str(work/"missing")})
    if args.neg_log:
        args.neg_log.parent.mkdir(parents=True, exist_ok=True)
        args.neg_log.write_text(f"rc={missing.returncode}\n{missing.stdout}", encoding="utf-8")
    if missing.returncode != 1 or json.loads(missing.stdout).get("error") != "binary_missing":
        raise SystemExit("Missing binary was not reported correctly")
    env.pop("SEATBOX_WL_BIN")
    run(venv/"bin/ruff", "check", "seatbox", "tests", "scripts", "benchmarks", cwd=src)
    run(py, "-m", "pytest", "-q", "-m", "not integration", "--trials", "1000", "--tb=short", cwd=src)
    # Only the live AT-SPI probe needs the distribution's PyGObject bindings.
    # Add that directory last, after testing the isolated wheel and dependencies.
    gi_dir = run("/usr/bin/python3", "-c", "import gi, pathlib; print(pathlib.Path(gi.__file__).parent.parent)",
                 text=True, stdout=subprocess.PIPE).stdout.strip()
    run(py, "-c", "import pathlib, site, sys; (pathlib.Path(site.getsitepackages()[0]) / 'gi.pth').write_text(sys.argv[1])", gi_dir)
    run(py, "-m", "pytest", "-q", "-m", "integration", "tests/test_seat_manager.py", cwd=src)
    print(f"Clean installation verified for {wheel.name}")
PY
