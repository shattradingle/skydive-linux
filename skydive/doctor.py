"""Environment readiness check (`skydive doctor [--json]`)."""
from __future__ import annotations

import importlib.util
import shutil
from typing import Any

from .native_client import DEFAULT_WL_BIN, NativeWaylandClient


async def run_doctor() -> dict[str, Any]:
    report: dict[str, Any] = {
        "binary": {"path": str(DEFAULT_WL_BIN), "exists": DEFAULT_WL_BIN.exists()},
        "wayland": {"ok": False},
        "hyprland_ipc": {"available": False},
        "clipboard": {
            "wl_copy": bool(shutil.which("wl-copy")),
            "wl_paste": bool(shutil.which("wl-paste")),
        },
        "optional": {
            "atspi": False,
            "tracking_cv2": bool(importlib.util.find_spec("cv2") and importlib.util.find_spec("numpy")),
            "pillow": bool(importlib.util.find_spec("PIL")),
        },
    }

    try:
        import gi

        gi.require_version("Atspi", "2.0")
        from gi.repository import Atspi

        report["optional"]["atspi"] = Atspi is not None
    except (ImportError, ValueError):
        report["optional"]["atspi"] = False

    client = NativeWaylandClient()
    report["hyprland_ipc"]["available"] = client.hypr.available
    if client.hypr.available:
        report["hyprland_ipc"]["socket"] = client.hypr.sock_path
        report["hyprland_ipc"]["lua_dispatch"] = client.hypr.lua_dispatch

    if DEFAULT_WL_BIN.exists():
        try:
            info = await client.start()
            report["wayland"] = info
        except (OSError, RuntimeError, ValueError) as exc:
            report["wayland"] = {"ok": False, "error": str(exc)}
        finally:
            await client.close()

    wl = report["wayland"]
    has_cap = bool(wl.get("ok") and wl.get("has_screencopy"))
    has_input = bool(wl.get("ok") and wl.get("has_pointer") and wl.get("has_keyboard"))
    if has_cap and has_input:
        mode = "full_control"
    elif has_cap:
        mode = "read_only"
    else:
        mode = "unavailable"
    report["mode"] = mode
    report["ok"] = mode == "full_control"
    return report
