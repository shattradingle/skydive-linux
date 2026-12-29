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
from urllib.parse import urlparse

from .predicates import normalize_predicate_name, validate_predicate_spec, validate_readonly_path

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
    "scroll_until", "switch_workspace", "focus_window", "select_option", "set_numeric",
    "grab_focus", "navigate", "set_input_files", "terminal_run",
})
_CLIPBOARD_ACTIONS = frozenset({"clipboard_read", "paste", "terminal_run"})
_LAUNCH_ACTIONS = frozenset({"launch", "terminal_run"})
_OBSERVE_ACTIONS = frozenset({
    "inspect", "clipboard_read", "wait_until", "scroll_until", "locate", "read_value",
    "focus_window", "switch_workspace",
    "set_value", "activate", "ensure_checked", "select_option", "set_numeric",
    "grab_focus", "navigate", "set_input_files", "terminal_run",
})


@dataclass
class SecurityPolicy:
    """Scoped runtime privileges for Seatbox actions and model egress."""

    allow_observe: bool = True
    allow_input: bool = True
    allow_clipboard: bool = True
    allow_launch: bool = False
    allow_seat_browser: bool = False
    allowed_file_roots: tuple[str | Path, ...] = ()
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
        raw = str(url or "").strip()
        try:
            parsed = urlparse(raw)
            _ = parsed.port
        except ValueError:
            return False, "invalid_navigation_url"
        if "\\" in raw or parsed.username is not None or any(ord(c) < 32 for c in raw):
            return False, "invalid_navigation_url"
        scheme = parsed.scheme.lower()
        if raw == "about:blank":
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
        k = kind.strip().lower()
        if k in _OBSERVE_ACTIONS and not self.allow_observe:
            return False, "observation_disabled_by_policy"
        if k in _LAUNCH_ACTIONS and not self.allow_launch:
            return False, "launch_disabled_by_policy"
        if k in _CLIPBOARD_ACTIONS and not self.allow_clipboard:
            return False, "clipboard_disabled_by_policy"
        if k in _INPUT_ACTIONS and not self.allow_input:
            return False, "input_disabled_by_policy"
        return True, ""

    def _check_predicate(self, name: str, spec: dict[str, Any]) -> tuple[bool, str]:
        if "cdp_url" in spec:
            return False, "cdp_url_is_server_configured"
        pred = normalize_predicate_name(name)
        if pred.startswith("file_"):
            ok, _, reason = validate_readonly_path(spec.get("path"), self.allowed_file_roots)
            return ok, reason
        if pred == "clipboard_contains" and not self.allow_clipboard:
            return False, "clipboard_disabled_by_policy"
        if pred in ("all_of", "any_of"):
            for child in spec["predicates"]:
                ok, reason = self._check_predicate(child["predicate"], child)
                if not ok:
                    return False, reason
        return True, ""

    def check_command(self, cmd: dict[str, Any], *, isolated: bool = False) -> tuple[bool, str]:
        """Authorize an entire action, including nested reads, before any side effect."""
        kind = str(cmd.get("type") or "").strip().lower()
        for key in ("allowed_roots", "allow_protected", "cdp_url", "pointing_url", "api_base"):
            if key in cmd:
                return False, f"{key}_is_server_configured"
        if kind == "launch" and isolated:
            if not (self.allow_seat_browser or self.allow_launch):
                return False, "launch_disabled_by_policy"
            if cmd.get("app") != "chromium" or "command" in cmd:
                return False, "isolated_launch_requires_chromium"
            ok, reason = self.check_app("chromium")
            if not ok:
                return ok, reason
            return self.check_domain(cmd.get("url", "about:blank"))
        ok, reason = self.check_action(kind)
        if not ok:
            return ok, reason
        if cmd.get("instant_paste") and not self.allow_clipboard:
            return False, "clipboard_disabled_by_policy"
        if kind == "locate" or cmd.get("visual_target"):
            if not self.allow_observe or not self.allow_image_egress:
                return False, "image_egress_disabled_by_policy"
            if "url" in cmd:
                return False, "pointing_url_is_server_configured"
        if kind == "navigate":
            return self.check_domain(cmd.get("url", ""))
        if kind == "terminal_run" and cmd.get("marker_file"):
            ok, _, reason = validate_readonly_path(cmd["marker_file"], self.allowed_file_roots)
            if not ok:
                return False, reason
        if kind == "set_input_files":
            files = cmd.get("files", cmd.get("path"))
            for file in files if isinstance(files, list) else [files]:
                ok, reason = self.check_upload_file(file)
                if not ok:
                    return ok, reason
        for field_name in ("predicate", "expect_predicate"):
            if cmd.get(field_name):
                name = cmd[field_name]
                ok, reason = validate_predicate_spec(name, cmd)
                if not ok:
                    return False, reason
                ok, reason = self._check_predicate(name, cmd)
                if not ok:
                    return False, reason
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
        raw = str(file_path or "")
        if not raw or raw != raw.strip() or "\x00" in raw:
            return False, "invalid_upload_path"
        try:
            resolved = Path(raw).expanduser().resolve()
        except (OSError, RuntimeError, ValueError):
            return False, "invalid_upload_path"
        home = Path.home().resolve()
        forbidden_files = {
            Path("/etc/passwd").resolve(),
            Path("/etc/shadow").resolve(),
            Path("/etc/sudoers").resolve(),
            Path("/etc/gshadow").resolve(),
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
            home / ".mozilla",
        )
        for root in forbidden_roots:
            try:
                resolved.relative_to(root.resolve())
                return False, f"sensitive_path_blocked:{resolved}"
            except ValueError:
                continue
        constraints = [roots for roots in (self.allowed_upload_dirs, allowed_roots) if roots is not None]
        if not constraints or not all(
            any(resolved.is_relative_to(Path(root).expanduser().resolve()) for root in roots)
            for roots in constraints
        ):
            reason = "upload_outside_allowed_workspace"
            self.record_audit_event("upload_denied", {"reason": reason})
            return False, reason
        if not resolved.is_file():
            return False, "upload_file_not_found"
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
    parsed = urlparse(api_base)
    host = (parsed.hostname or "").lower()
    env_base = os.environ.get("SEATBOX_API_BASE", "").strip() or "http://127.0.0.1:8795/v1"
    if api_base.rstrip("/") == env_base.rstrip("/") and os.environ.get("SEATBOX_API_KEY"):
        return os.environ["SEATBOX_API_KEY"]
    if parsed.scheme != "https" or parsed.username is not None or parsed.port not in (None, 443):
        return "local"
    if host == "openrouter.ai":
        return os.environ.get("OPENROUTER_API_KEY") or "local"
    if host == "api.openai.com":
        return os.environ.get("OPENAI_API_KEY") or "local"
    return "local"


def validate_api_endpoint(api_base: str, allowed_hosts: tuple[str, ...] | None = None) -> tuple[bool, str]:
    try:
        parsed = urlparse(api_base)
        _ = parsed.port
    except ValueError:
        return False, "invalid_api_base"
    if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None
            or parsed.query or parsed.fragment or "\\" in api_base or any(ord(c) < 33 for c in api_base)):
        return False, "invalid_api_base"
    host = parsed.hostname.lower()
    if allowed_hosts is not None:
        allowed = {h.lower() for h in allowed_hosts}
        if host not in allowed:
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
