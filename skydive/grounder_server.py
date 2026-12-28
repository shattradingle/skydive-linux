"""Lifecycle helper for local Vulkan llama-server GUI grounder (:11480)."""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx

DEFAULT_LLAMA_BIN = "/data/zero/tools/llama-vulkan/llama-server"
DEFAULT_MODEL_PATH = "/data/models/skydive/Qwen3VL-2B-Instruct-Q4_K_M.gguf"
DEFAULT_MMPROJ_PATH = "/data/models/skydive/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 11480
DEFAULT_ALIAS = "qwen3-vl:2b-instruct"


def default_pid_file(port: int = DEFAULT_PORT) -> Path:
    return Path(os.environ.get("XDG_RUNTIME_DIR", f"/tmp/skydive-run-{os.getuid()}")) / f"skydive-grounder-{port}.pid"


def _read_pid(pid_file: Path) -> int | None:
    try:
        raw = pid_file.read_text(encoding="utf-8").strip()
        return int(raw) if raw.isdigit() else None
    except OSError:
        return None


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def grounder_health(url: str = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}", timeout_s: float = 1.5) -> dict[str, Any]:
    """Return live health status of the local llama-server grounding endpoint."""
    base = url.rstrip("/")
    if base.endswith("/v1/chat/completions"):
        base = base[: -len("/v1/chat/completions")]
    try:
        resp = httpx.get(f"{base}/health", timeout=timeout_s, trust_env=False)
        ok = resp.status_code == 200 and resp.json().get("status") == "ok"
        return {"ok": ok, "url": base, "status_code": resp.status_code}
    except Exception as exc:
        return {"ok": False, "url": base, "error": str(exc)}


def resolve_grounder_paths() -> dict[str, str]:
    llama_bin = os.environ.get("SKYDIVE_LLAMA_SERVER") or (
        DEFAULT_LLAMA_BIN if Path(DEFAULT_LLAMA_BIN).is_file() else (shutil.which("llama-server") or "")
    )
    model = os.environ.get("SKYDIVE_GROUNDER_MODEL_PATH") or DEFAULT_MODEL_PATH
    mmproj = os.environ.get("SKYDIVE_GROUNDER_MMPROJ_PATH") or DEFAULT_MMPROJ_PATH
    return {"llama_bin": llama_bin, "model": model, "mmproj": mmproj}


def ensure_grounder_running(
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    image_max_tokens: int = 512,
    ctx_size: int = 4096,
    parallel: int = 2,
    wait_timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Start local Vulkan llama-server on :11480 if not already healthy."""
    base = f"http://{host}:{port}"
    cur = grounder_health(base)
    if cur["ok"]:
        return {"ok": True, "already_running": True, "url": base}

    paths = resolve_grounder_paths()
    for key in ("llama_bin", "model", "mmproj"):
        if not paths[key] or not Path(paths[key]).is_file():
            return {"ok": False, "error": f"missing_{key}:{paths[key]}"}

    pid_file = default_pid_file(port)
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    log_path = pid_file.parent / f"skydive-grounder-{port}.log"
    eff_parallel = max(1, int(parallel))
    cmd = [
        paths["llama_bin"],
        "--model", paths["model"],
        "--mmproj", paths["mmproj"],
        "--host", host,
        "--port", str(port),
        "--alias", DEFAULT_ALIAS,
        "--gpu-layers", "99",
        "--mmproj-offload",
        "--ctx-size", str(ctx_size),
        "--parallel", str(eff_parallel),
        "--flash-attn", "on",
        "--image-max-tokens", str(image_max_tokens),
    ]
    with log_path.open("ab") as log_f:
        proc = subprocess.Popen(
            cmd,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    pid_file.write_text(f"{proc.pid}\n", encoding="utf-8")

    deadline = time.monotonic() + wait_timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            pid_file.unlink(missing_ok=True)
            return {"ok": False, "error": f"llama_server_exited:{proc.returncode}", "log": str(log_path)}
        if grounder_health(base, timeout_s=0.8)["ok"]:
            return {"ok": True, "already_running": False, "pid": proc.pid, "url": base, "log": str(log_path)}
        time.sleep(0.35)
    return {"ok": False, "error": "grounder_start_timeout", "pid": proc.pid, "log": str(log_path)}


def stop_grounder(*, port: int = DEFAULT_PORT, timeout_s: float = 5.0) -> dict[str, Any]:
    """Stop the managed local llama-server grounder for `port`."""
    pid_file = default_pid_file(port)
    pid = _read_pid(pid_file)
    if pid is None:
        return {"ok": True, "stopped": False, "reason": "no_pid_file", "pid_file": str(pid_file)}
    if not _pid_alive(pid):
        pid_file.unlink(missing_ok=True)
        return {"ok": True, "stopped": False, "reason": "stale_pid", "pid": pid}
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError as exc:
        return {"ok": False, "stopped": False, "pid": pid, "error": str(exc)}
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            pid_file.unlink(missing_ok=True)
            return {"ok": True, "stopped": True, "pid": pid}
        time.sleep(0.1)
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass
    pid_file.unlink(missing_ok=True)
    return {"ok": True, "stopped": True, "forced": True, "pid": pid}
