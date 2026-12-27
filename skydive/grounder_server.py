"""Lifecycle helper for local Vulkan llama-server GUI grounder (:11480)."""
from __future__ import annotations

import os
import shutil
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

    log_path = Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp")) / "skydive-grounder.log"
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
        "--parallel", "1",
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

    deadline = time.monotonic() + wait_timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return {"ok": False, "error": f"llama_server_exited:{proc.returncode}", "log": str(log_path)}
        if grounder_health(base, timeout_s=0.8)["ok"]:
            return {"ok": True, "already_running": False, "pid": proc.pid, "url": base, "log": str(log_path)}
        time.sleep(0.35)
    return {"ok": False, "error": "grounder_start_timeout", "pid": proc.pid, "log": str(log_path)}
