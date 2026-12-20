"""Environment readiness check (`skydive doctor [--json]`)."""
from __future__ import annotations

import importlib.util
import logging
import os
import shutil
from typing import Any

from .native_client import NativeWaylandClient, find_wl_binary

_log = logging.getLogger(__name__)


def _probe_atspi() -> tuple[bool, bool]:
    try:
        import gi

        gi.require_version("Atspi", "2.0")
        from gi.repository import Atspi
    except (ImportError, ValueError):
        return False, False
    if Atspi is None:
        return False, False
    if not (os.environ.get("AT_SPI_BUS_ADDRESS") or os.environ.get("DBUS_SESSION_BUS_ADDRESS")):
        return True, False
    try:
        return True, Atspi.get_desktop(0) is not None
    except (RuntimeError, OSError, ValueError) as exc:
        _log.debug("AT-SPI desktop probe failed: %s", exc)
        return True, False


def _collect_degraded(report: dict[str, Any]) -> list[str]:
    wl = report["wayland"]
    degraded: list[str] = []
    if not report["clipboard"]["wl_copy"] or not report["clipboard"]["wl_paste"]:
        degraded.append("clipboard_unavailable")
    if not report["optional"]["atspi_bus"]:
        degraded.append("atspi_bus_unavailable")
    if not report["hyprland_ipc"]["available"]:
        degraded.append("hyprland_ipc_unavailable")
    if wl.get("scale", 1) != 1:
        degraded.append(f"non_unit_output_scale:{wl.get('scale')}")
    if wl.get("transform", 0) != 0:
        degraded.append(f"rotated_output_transform:{wl.get('transform')}")
    return degraded


async def run_doctor() -> dict[str, Any]:
    wl_bin, wl_source = find_wl_binary()
    atspi_ok, atspi_bus_ok = _probe_atspi()
    report: dict[str, Any] = {
        "binary": {"path": str(wl_bin), "exists": wl_bin.exists(), "source": wl_source},
        "wayland": {"ok": False},
        "hyprland_ipc": {"available": False},
        "clipboard": {
            "wl_copy": bool(shutil.which("wl-copy")),
            "wl_paste": bool(shutil.which("wl-paste")),
        },
        "optional": {
            "atspi": atspi_ok,
            "atspi_bus": atspi_bus_ok,
            "tracking_cv2": bool(importlib.util.find_spec("cv2") and importlib.util.find_spec("numpy")),
            "pillow": bool(importlib.util.find_spec("PIL")),
        },
    }

    client = NativeWaylandClient(binary_path=wl_bin if wl_bin.exists() else None)
    report["hyprland_ipc"]["available"] = client.hypr.available
    if client.hypr.available:
        report["hyprland_ipc"]["socket"] = client.hypr.sock_path
        report["hyprland_ipc"]["lua_dispatch"] = client.hypr.lua_dispatch

    if not wl_bin.exists():
        report["wayland"] = {"ok": False, "error": "binary_missing"}
    elif not os.environ.get("WAYLAND_DISPLAY"):
        report["wayland"] = {"ok": False, "error": "no_wayland_display"}
    else:
        try:
            report["wayland"] = await client.start()
        except (OSError, RuntimeError, ValueError) as exc:
            report["wayland"] = {"ok": False, "error": str(exc)}
        finally:
            await client.close()

    wl = report["wayland"]
    has_cap = bool(wl.get("ok") and wl.get("has_screencopy"))
    has_input = bool(wl.get("ok") and wl.get("has_pointer") and wl.get("has_keyboard"))
    mode = "full_control" if (has_cap and has_input) else ("read_only" if has_cap else "unavailable")
    report["degraded"] = _collect_degraded(report)
    report["mode"] = mode
    report["ok"] = mode == "full_control"
    return report
