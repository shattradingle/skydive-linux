"""Security policy, scoped capabilities, endpoint credential binding, network auth, and log redaction."""
from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

_SENSITIVE_KEYS: frozenset[str] = frozenset({
    "text",
    "value",
    "content",
    "command",
    "api_key",
    "password",
    "authorization",
    "token",
    "secret",
})

_INPUT_ACTIONS: frozenset[str] = frozenset({
    "move", "click", "double_click", "right_click", "middle_click",
    "drag", "scroll", "text", "paste", "text_append", "press", "key",
    "hotkey", "hold", "release", "set_value", "activate", "ensure_checked",
})
_CLIPBOARD_ACTIONS: frozenset[str] = frozenset({"clipboard_read", "paste"})
_LAUNCH_ACTIONS: frozenset[str] = frozenset({"launch"})


@dataclass
class SecurityPolicy:
    """Scoped runtime privileges for Skydive actions and model egress."""

    allow_observe: bool = True
    allow_input: bool = True
    allow_clipboard: bool = True
    allow_launch: bool = False
    allow_image_egress: bool = True
    allowed_api_hosts: tuple[str, ...] | None = None

    def check_action(self, kind: str) -> tuple[bool, str]:
        k = kind.lower()
        if k in _LAUNCH_ACTIONS and not self.allow_launch:
            return False, "launch_disabled_by_policy"
        if k in _CLIPBOARD_ACTIONS and not self.allow_clipboard:
            return False, "clipboard_disabled_by_policy"
        if k in _INPUT_ACTIONS and not self.allow_input:
            return False, "input_disabled_by_policy"
        return True, ""


def is_loopback_host(host: str) -> bool:
    h = (host or "").strip().lower().strip("[]")
    if h in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def is_allowed_ws_origin(origin: str | None) -> bool:
    """Allow omitted Origin (non-browser local clients) or loopback origins; block cross-site browsers."""
    if not origin:
        return True
    parsed = urlparse(origin)
    if not parsed.hostname:
        return False
    return is_loopback_host(parsed.hostname)


def validate_serve_binding(host: str, *, allow_remote: bool = False, auth_token: str = "") -> None:
    """Refuse binding the HTTP/WS daemon off-loopback without explicit opt-in and authentication."""
    if is_loopback_host(host):
        return
    if not allow_remote:
        raise ValueError(
            f"Refusing to bind non-loopback host {host!r} without --allow-remote and an explicit auth token"
        )
    if not (auth_token and auth_token.strip()):
        raise ValueError(
            f"Refusing to bind non-loopback host {host!r} without an explicit auth token (--auth-token / SKYDIVE_AUTH_TOKEN)"
        )


def resolve_api_key(api_base: str, explicit_key: str = "") -> str:
    """Bind environment-derived API keys ONLY to their matching provider endpoints."""
    if explicit_key:
        return explicit_key
    host = (urlparse(api_base).hostname or "").lower()
    env_base = os.environ.get("SKYDIVE_API_BASE", "").strip()
    env_host = (urlparse(env_base).hostname or "").lower() if env_base else ""

    if env_host and host == env_host and os.environ.get("SKYDIVE_API_KEY"):
        return os.environ["SKYDIVE_API_KEY"]
    if is_loopback_host(host) and os.environ.get("SKYDIVE_API_KEY"):
        return os.environ["SKYDIVE_API_KEY"]
    if host == "openrouter.ai" or host.endswith(".openrouter.ai"):
        return os.environ.get("OPENROUTER_API_KEY") or "local"
    if host == "api.openai.com":
        return os.environ.get("OPENAI_API_KEY") or "local"
    return "local"


def validate_api_endpoint(api_base: str, allowed_hosts: tuple[str, ...] | None = None) -> tuple[bool, str]:
    parsed = urlparse(api_base)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False, f"invalid_api_base:{api_base}"
    host = parsed.hostname.lower()
    if allowed_hosts is not None:
        allowed = {h.lower() for h in allowed_hosts}
        if host not in allowed and not is_loopback_host(host):
            return False, f"disallowed_api_host:{host}"
    return True, ""


def redact_for_log(obj: Any) -> Any:
    """Recursively redact field values, commands, and credentials before logging/telemetry."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if str(k).lower() in _SENSITIVE_KEYS:
                if isinstance(v, str):
                    out[k] = f"<redacted len={len(v)}>"
                else:
                    out[k] = "<redacted>"
            else:
                out[k] = redact_for_log(v)
        return out
    if isinstance(obj, list):
        return [redact_for_log(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(redact_for_log(x) for x in obj)
    return obj
