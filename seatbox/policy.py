"""Security policy, scoped capabilities, endpoint credential binding, network auth, and log redaction."""
from __future__ import annotations

import ipaddress
import json
import os
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlsplit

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
    """Scoped runtime privileges for Seatbox actions and model egress."""

    allow_observe: bool = True
    allow_input: bool = True
    allow_clipboard: bool = True
    allow_launch: bool = False
    allow_image_egress: bool = True
    allowed_api_hosts: tuple[str, ...] | None = None
    allowed_apps: tuple[str, ...] | None = None
    allowed_domains: tuple[str, ...] | None = None
    allowed_upload_dirs: tuple[str | Path, ...] | None = None
    mask_protected_regions: bool = True
    audit_log_path: str | Path | None = None
    seat_allowed_apps: tuple[str, ...] = ("chromium", "chromium-browser", "google-chrome", "chrome", "zenity", "alacritty", "kitty", "foot")
    allow_personal_browser_profile: bool = False
    audit_events: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=500), repr=False)

    def record_audit_event(self, kind: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
        """Record a redacted security/policy audit event in memory and optional JSONL log."""
        rec = {
            "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "kind": str(kind),
            "details": redact_for_log(details or {}),
        }
        self.audit_events.append(rec)
        if self.audit_log_path is not None:
            p = Path(self.audit_log_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, separators=(",", ":"), ensure_ascii=False) + "\n")
        return rec

    def check_domain(self, url: str) -> tuple[bool, str]:
        """Validate a browser navigation URL against `allowed_domains` when configured."""
        parsed = urlparse(str(url or "").strip())
        scheme = parsed.scheme.lower()
        if scheme == "about":
            return True, ""
        if scheme not in ("http", "https") or not parsed.hostname:
            reason = f"disallowed_navigation_scheme:{scheme or 'none'}"
            self.record_audit_event("domain_denied", {"reason": reason})
            return False, reason
        host = parsed.hostname.lower()
        if self.allowed_domains is None:
            return True, ""
        for dom in self.allowed_domains:
            d = dom.strip().lower().lstrip(".")
            if not d:
                continue
            if host == d or host.endswith(f".{d}"):
                return True, ""
        reason = f"policy_denied:disallowed_domain:{host}"
        self.record_audit_event("domain_denied", {"host": host, "reason": reason})
        return False, reason

    def check_app(self, app_name: str) -> tuple[bool, str]:
        """Validate target application name/class against `allowed_apps` when configured."""
        if self.allowed_apps is None:
            return True, ""
        clean = str(app_name or "").strip().lower()
        allowed = {a.strip().lower() for a in self.allowed_apps if a and a.strip()}
        if clean in allowed:
            return True, ""
        reason = f"policy_denied:disallowed_app:{clean or 'unknown'}"
        self.record_audit_event("app_denied", {"app": clean, "reason": reason})
        return False, reason

    def check_action(self, kind: str) -> tuple[bool, str]:
        k = kind.lower()
        if k in _LAUNCH_ACTIONS and not self.allow_launch:
            return False, "launch_disabled_by_policy"
        if k in _CLIPBOARD_ACTIONS and not self.allow_clipboard:
            return False, "clipboard_disabled_by_policy"
        if k in _INPUT_ACTIONS and not self.allow_input:
            return False, "input_disabled_by_policy"
        return True, ""

    def check_seat_app(self, argv: list[str], *, allowlist: tuple[str, ...] | None = None) -> tuple[bool, str]:
        if not argv or not isinstance(argv[0], str) or not argv[0].strip():
            return False, "empty_seat_app_argv"
        allowed = allowlist if allowlist is not None else self.seat_allowed_apps
        name = Path(argv[0]).name
        if name not in allowed:
            return False, f"seat_app_not_allowlisted:{name}"
        return True, ""

    def check_browser_profile_dir(self, profile_dir: str | Path) -> tuple[bool, str]:
        if self.allow_personal_browser_profile:
            return True, ""
        resolved = Path(profile_dir).expanduser().resolve()
        home = Path.home().resolve()
        personal_roots = (
            home / ".config" / "chromium",
            home / ".config" / "google-chrome",
            home / ".config" / "BraveSoftware",
            home / ".mozilla",
        )
        for root in personal_roots:
            try:
                resolved.relative_to(root)
                return False, f"personal_browser_profile_blocked:{resolved}"
            except ValueError:
                continue
        return True, ""

    def check_upload_file(
        self,
        file_path: str | Path,
        *,
        allowed_roots: tuple[str | Path, ...] | None = None,
    ) -> tuple[bool, str]:
        """Validate a local file path for browser file-input attachment; refuse sensitive host files."""
        raw = str(file_path or "").strip()
        if not raw or "\x00" in raw:
            return False, "invalid_upload_path"
        resolved = Path(raw).expanduser().resolve()
        home = Path.home().resolve()
        forbidden_files = {
            Path("/etc/passwd").resolve(),
            Path("/etc/shadow").resolve(),
            Path("/etc/sudoers").resolve(),
            Path("/etc/gshadow").resolve(),
            (home / ".netrc").resolve(),
            (home / ".env").resolve(),
        }
        if resolved in forbidden_files:
            return False, f"sensitive_system_file_blocked:{resolved}"
        forbidden_roots = (
            Path("/etc"),
            Path("/proc"),
            Path("/sys"),
            Path("/root"),
            home / ".ssh",
            home / ".gnupg",
            home / ".aws",
            home / ".config" / "chromium",
            home / ".config" / "google-chrome",
            home / ".config" / "BraveSoftware",
            home / ".config" / "seatbox",
            home / ".local" / "share" / "seatbox",
            home / ".mozilla",
        )
        for root in forbidden_roots:
            try:
                resolved.relative_to(root.resolve())
                return False, f"sensitive_path_blocked:{resolved}"
            except ValueError:
                continue
        if not resolved.is_file():
            return False, f"upload_file_not_found:{resolved}"
        eff_allowed = allowed_roots if allowed_roots is not None else self.allowed_upload_dirs
        if eff_allowed:
            in_allowed = False
            for aroot in eff_allowed:
                try:
                    resolved.relative_to(Path(aroot).expanduser().resolve())
                    in_allowed = True
                    break
                except ValueError:
                    continue
            if not in_allowed:
                reason = f"upload_outside_allowed_workspace:{resolved}"
                self.record_audit_event("upload_denied", {"reason": reason})
                return False, reason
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
            f"Refusing to bind non-loopback host {host!r} without an explicit auth token (--auth-token / SEATBOX_AUTH_TOKEN)"
        )


def resolve_api_key(api_base: str, explicit_key: str = "") -> str:
    """Bind environment-derived API keys ONLY to their matching provider endpoints."""
    if explicit_key:
        return explicit_key
    host = (urlparse(api_base).hostname or "").lower()
    env_base = os.environ.get("SEATBOX_API_BASE", "").strip()
    env_host = (urlparse(env_base).hostname or "").lower() if env_base else ""

    if env_host and host == env_host and os.environ.get("SEATBOX_API_KEY"):
        return os.environ["SEATBOX_API_KEY"]
    if is_loopback_host(host) and os.environ.get("SEATBOX_API_KEY"):
        return os.environ["SEATBOX_API_KEY"]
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


_DEFAULT_LIVE_PROVIDER_HOSTS: dict[str, str] = {
    "live-gemini": "generativelanguage.googleapis.com",
    "gemini_live": "generativelanguage.googleapis.com",
    "live-openai": "api.openai.com",
    "openai_realtime": "api.openai.com",
}


def validate_live_ws_endpoint(
    live_url: str,
    allowed_hosts: tuple[str, ...] | None = None,
) -> tuple[bool, str]:
    """Validate a Live WebSocket URL (ws/wss scheme, valid host/port, and optional host allowlist)."""
    raw = str(live_url or "").strip()
    if not raw:
        return False, "invalid_live_url:empty"
    try:
        parsed = urlsplit(raw)
        _ = parsed.port
    except ValueError:
        return False, f"invalid_live_url:{raw}"
    if parsed.scheme.lower() not in ("ws", "wss") or not parsed.hostname:
        return False, f"invalid_live_url:{raw}"
    host = parsed.hostname.lower()
    if allowed_hosts is not None:
        allowed = {h.strip().lower() for h in allowed_hosts if h and h.strip()}
        if host not in allowed and not is_loopback_host(host):
            return False, f"disallowed_live_host:{host}"
    return True, ""


def resolve_live_api_key(transport: str, live_url: str = "", explicit_key: str = "") -> str:
    """Bind environment-derived Live WebSocket API keys ONLY to matching provider or configured/loopback hosts."""
    key = str(explicit_key or "").strip()
    if key:
        return key
    raw = str(live_url or "").strip()
    t = str(transport or "").strip().lower()
    if raw:
        try:
            host = (urlsplit(raw).hostname or "").lower()
        except ValueError:
            return ""
    else:
        host = _DEFAULT_LIVE_PROVIDER_HOSTS.get(t, "")
    if not host:
        return ""

    env_base = os.environ.get("SEATBOX_API_BASE", "").strip()
    env_host = ""
    if env_base:
        try:
            env_host = (urlsplit(env_base).hostname or "").lower()
        except ValueError:
            env_host = ""

    if t in ("live-gemini", "gemini_live") and host == "generativelanguage.googleapis.com":
        provider_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        if provider_key:
            return provider_key
    if t in ("live-openai", "openai_realtime") and host == "api.openai.com":
        provider_key = os.environ.get("OPENAI_API_KEY") or ""
        if provider_key:
            return provider_key
    if env_host and host == env_host and os.environ.get("SEATBOX_API_KEY"):
        return os.environ["SEATBOX_API_KEY"]
    if is_loopback_host(host) and os.environ.get("SEATBOX_API_KEY"):
        return os.environ["SEATBOX_API_KEY"]
    return ""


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
