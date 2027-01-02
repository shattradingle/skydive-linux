"""Real-time Review Pause visual action guard for high-speed computer use."""
from __future__ import annotations

import asyncio
import hashlib
import math
import os
import re
import secrets
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

# Irreversible / external-effect UI verbs across English + major non-English UI locales (OpenSky #957).
DESTRUCTIVE_VERBS_RE = re.compile(
    r"(?:"
    r"\b("
    r"send|post|publish|tweet|reply|submit|deploy|merge|push|force[- ]push|"
    r"delete|remove|erase\s+(?:all|disk|drive|data|everything|history|device|account|volume|partition|files?)|"
    r"wipe|format|destroy|drop\s+(?:table|database|schema|index)|purge|reset|factory\s+reset|"
    r"deactivate|terminate|revoke|grant\s+admin|"
    r"disable\s+(?:firewall|auth|authentication|security|encryption|backup|backups|mfa|2fa)|"
    r"pay|buy|purchase|checkout|place\s+order|confirm\s+order|transfer|wire|withdraw|"
    r"sign\s+out|log\s+out|close\s+account|cancel\s+subscription|"
    # German, French, Spanish, Portuguese, Italian
    r"senden|abschicken|l[öo]schen|entfernen|bezahlen|kaufen|bestellen|[üu]berweisen|"
    r"envoyer|publier|supprimer|effacer|payer|acheter|commander|virer|"
    r"enviar|publicar|eliminar|borrar|pagar|comprar|transferir|"
    r"inviare|eliminare|pagare|acquistare|bonifico|"
    # Russian
    r"отправить|опубликовать|удалить|стереть|оплатить|купить|перевести|"
    # Hebrew & Arabic
    r"שלח|מחק|שלם|קנה|העבר|إرسال|حذف|دفع|شراء|تحويل"
    r")\b"
    # CJK (no ASCII word boundaries)
    r"|(送信|削除|購入|支払|決済|振込|公開|投稿|发送|刪除|删除|支付|付款|购买|購買|转账|轉帳|发布|發布|전송|삭제|결제|구매|송금)"
    r")",
    re.IGNORECASE,
)

# Cross-OS terminal / shell-host identifiers where an unseen Return can execute a command.
TERMINAL_APPS: frozenset[str] = frozenset({
    # Linux Wayland / X11 app_id & WM_CLASS
    "kitty",
    "alacritty",
    "foot",
    "footclient",
    "wezterm",
    "org.wezfurlong.wezterm",
    "ghostty",
    "com.mitchellh.ghostty",
    "gnome-terminal",
    "gnome-terminal-server",
    "org.gnome.console",
    "kgx",
    "konsole",
    "org.kde.konsole",
    "xterm",
    "uxterm",
    "tilix",
    "terminator",
    "xfce4-terminal",
    "st",
    "urxvt",
    # macOS bundle IDs
    "com.apple.terminal",
    "com.googlecode.iterm2",
    "dev.warp.warp-stable",
    "net.kovidgoyal.kitty",
    "org.alacritty",
    "io.alacritty",
    "com.github.wez.wezterm",
    "co.zeit.hyper",
    # Windows executable names (lowercased)
    "powershell.exe",
    "pwsh.exe",
    "cmd.exe",
    "windowsterminal.exe",
    "wt.exe",
    "conhost.exe",
    "mintty.exe",
    "code.exe",
    "code - insiders.exe",
})

# Shells, script interpreters, and network/repo CLIs that require review when launched with args.
INTERPRETER_AND_NET_CMDS: frozenset[str] = frozenset({
    "sh",
    "bash",
    "zsh",
    "fish",
    "dash",
    "ash",
    "ksh",
    "csh",
    "tcsh",
    "cmd",
    "powershell",
    "pwsh",
    "python",
    "python3",
    "py",
    "node",
    "deno",
    "bun",
    "ruby",
    "perl",
    "php",
    "lua",
    "osascript",
    "curl",
    "wget",
    "git",
    "ssh",
    "scp",
    "rsync",
    "nc",
    "netcat",
    "socat",
    "eval",
    "env",
})


def _norm_bin_name(raw: str) -> str:
    base = os.path.basename(str(raw or "").strip().strip('"').strip("'").replace("\\", "/")).lower()
    if base.endswith(".exe"):
        base = base[:-4]
    return base


def is_terminal_app(app_id: str | None) -> bool:
    """Return True if ``app_id`` matches a known Linux, macOS, or Windows terminal/shell host."""
    norm = str(app_id or "").strip().lower()
    if not norm:
        return False
    if norm in TERMINAL_APPS:
        return True
    base = os.path.basename(norm.replace("\\", "/"))
    return base in TERMINAL_APPS


def is_shell_or_interpreter(command: str | None) -> bool:
    """Return True if ``command`` names a shell, script interpreter, or network/repo CLI."""
    norm = _norm_bin_name(command or "")
    return bool(norm) and norm in INTERPRETER_AND_NET_CMDS


def needs_command_review(app: str | None, args: str | None = None) -> bool:
    """Require review before launching shells, interpreters, or network/repo CLIs."""
    raw = str(app or "").strip()
    if not raw:
        return False
    if is_terminal_app(raw) or is_shell_or_interpreter(raw):
        return True
    has_args = bool(str(args or "").strip())
    if has_args and (raw.startswith(("/", "./", "../")) or ":\\" in raw):
        return True
    return False


def is_safe_open_url(url: str | None) -> bool:
    """Allow only explicit http/https/mailto URLs with no scheme-relative, UNC, or control tricks."""
    raw = str(url or "").strip()
    if not raw or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        return False
    if raw.startswith("//") or raw.startswith("\\") or "\\\\" in raw:
        return False
    parsed = urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    if scheme in ("http", "https"):
        return bool(parsed.netloc and parsed.hostname)
    if scheme == "mailto":
        return bool(parsed.path and "@" in parsed.path)
    return False


def is_valid_confidence(value: object) -> bool:
    """Reject booleans, NaN, infinities, and out-of-range values for safety confidence scores."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    f = float(value)
    return math.isfinite(f) and 0.0 <= f <= 1.0


@dataclass
class SafetyVerdict:
    """Decision returned by ActionSafetyGuard before executing an input action."""

    safe: bool
    risk_level: str  # "safe" | "review" | "blocked"
    matched_term: str = ""
    source: str = ""
    reason: str = ""
    action_type: str = "click"
    target_label: str = ""
    approval_token: str = ""

    def to_review_prompt(self, *, include_token: bool = True) -> dict[str, Any]:
        """Structured non-blocking Review Pause payload for MCP/CLI clients (DeskDive #374).

        Set ``include_token=False`` for untrusted/remote LLM tool callers so the model cannot
        self-approve a destructive action without out-of-band human confirmation.
        """
        payload: dict[str, Any] = {
            "status": "review_required",
            "action_type": self.action_type,
            "target": self.target_label,
            "matched_term": self.matched_term,
            "source": self.source,
            "reason": self.reason,
        }
        if include_token:
            payload["approval_token"] = self.approval_token
            payload["resume_hint"] = (
                f"Ask the human to confirm '{self.action_type}' on '{self.target_label}', "
                "then re-call with approval_token=<approval_token>."
            )
        else:
            payload["approval_required"] = True
            payload["resume_hint"] = (
                f"Blocked awaiting out-of-band human approval for '{self.action_type}' on "
                f"'{self.target_label}' (confirm via local Seatbox Review UI / CLI)."
            )
        return payload


class ApprovalTokenStore:
    """One-time SHA-256 context-bound approval tokens for Review Pause resume.

    Binds approvals to `(action_type, target_label)` plus any supplied execution context
    (`session_id`, `seat_id`, `app`, `origin`, `tab_id`, `doc_revision`,
    `observation_generation`, `goal_revision`, `payload_hash`, `expected_effect`).
    Any material change in the bound context rejects and expires the single-use approval.
    """

    def __init__(self, ttl_seconds: float = 180.0) -> None:
        self.ttl_seconds = max(5.0, float(ttl_seconds))
        self._tokens: dict[str, tuple[str, str, float]] = {}

    @staticmethod
    def _base_fingerprint(action_type: str, target_label: str) -> str:
        base = f"{action_type.strip().lower()}::{target_label.strip().lower()}"
        return hashlib.sha256(base.encode("utf-8")).hexdigest()

    @staticmethod
    def _context_fingerprint(context: dict[str, Any] | None = None) -> str:
        if not context:
            return ""
        bound_keys = (
            "session_id",
            "seat_id",
            "app",
            "origin",
            "tab_id",
            "frame_id",
            "doc_revision",
            "observation_generation",
            "goal_revision",
            "payload_hash",
            "expected_effect",
        )
        parts = [f"{k}={str(context[k]).strip().lower()}" for k in bound_keys if context.get(k) not in (None, "")]
        if not parts:
            return ""
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()

    @classmethod
    def _fingerprint(
        cls,
        action_type: str,
        target_label: str,
        *,
        context: dict[str, Any] | None = None,
    ) -> str:
        base_fp = cls._base_fingerprint(action_type, target_label)
        ctx_fp = cls._context_fingerprint(context)
        return hashlib.sha256(f"{base_fp}::{ctx_fp}".encode()).hexdigest() if ctx_fp else base_fp

    def issue(
        self,
        action_type: str,
        target_label: str,
        *,
        context: dict[str, Any] | None = None,
    ) -> str:
        now = time.monotonic()
        self._prune(now)
        base_fp = self._base_fingerprint(action_type, target_label)
        ctx_fp = self._context_fingerprint(context)
        fp = self._fingerprint(action_type, target_label, context=context)
        tok = f"skv_apv_{secrets.token_hex(8)}_{fp[:12]}"
        self._tokens[tok] = (base_fp, ctx_fp, now + self.ttl_seconds)
        return tok

    def consume(
        self,
        token: str,
        action_type: str,
        target_label: str,
        *,
        context: dict[str, Any] | None = None,
    ) -> bool:
        tok = str(token or "").strip()
        if not tok:
            return False
        now = time.monotonic()
        self._prune(now)
        entry = self._tokens.get(tok)
        if entry is None:
            return False
        expected_base_fp, expected_ctx_fp, exp = entry
        if now > exp:
            self._tokens.pop(tok, None)
            return False
        # Wrong target does not consume the token; material context drift on the same target expires it.
        if expected_base_fp != self._base_fingerprint(action_type, target_label):
            return False
        if expected_ctx_fp != self._context_fingerprint(context):
            self._tokens.pop(tok, None)
            return False
        self._tokens.pop(tok, None)
        return True

    def _prune(self, now: float) -> None:
        expired = [k for k, (_, _, exp) in self._tokens.items() if now > exp]
        for k in expired:
            self._tokens.pop(k, None)


_GLOBAL_APPROVAL_TOKENS = ApprovalTokenStore()


def get_approval_token_store() -> ApprovalTokenStore:
    return _GLOBAL_APPROVAL_TOKENS


class ActionSafetyGuard:
    """Fast local gate that triggers a Review Pause on irreversible UI targets.

    Zero latency overhead on benign clicks: checks the target description and any known
    AX/DOM/OCR label in microseconds via regex, only pausing when a destructive verb hits.
    """

    def __init__(
        self,
        *,
        pattern: re.Pattern[str] = DESTRUCTIVE_VERBS_RE,
        review_mode: str = "block",  # "block" | "countdown_cancel" | "callback"
        review_seconds: float = 3.0,
        approval_callback: Callable[[SafetyVerdict], Awaitable[bool]] | None = None,
        approval_token: str = "",
        token_store: ApprovalTokenStore | None = None,
    ) -> None:
        self.pattern = pattern
        self.review_mode = review_mode
        self.review_seconds = max(0.0, float(review_seconds))
        self.approval_callback = approval_callback
        self.approval_token = str(approval_token or "").strip()
        self.token_store = token_store or _GLOBAL_APPROVAL_TOKENS

    def inspect(
        self,
        *,
        target_label: str = "",
        ax_label: str = "",
        ocr_text: str = "",
        action_type: str = "click",
        context: dict[str, Any] | None = None,
    ) -> SafetyVerdict:
        """Inspect all available labels for a pending action in microseconds."""
        if action_type in ("move", "scroll", "sleep", "wait", "capture"):
            return SafetyVerdict(safe=True, risk_level="safe", action_type=action_type, target_label=target_label)
        for src, text in (("target", target_label), ("ax", ax_label), ("ocr", ocr_text)):
            if not text:
                continue
            m = self.pattern.search(text)
            if m:
                term = (m.group(1) or m.group(2) or m.group(0)).lower()
                if self.approval_token and self.token_store.consume(
                    self.approval_token,
                    action_type,
                    target_label or text,
                    context=context,
                ):
                    self.approval_token = ""
                    return SafetyVerdict(
                        safe=True,
                        risk_level="safe",
                        matched_term=term,
                        source=src,
                        reason="approved_by_token",
                        action_type=action_type,
                        target_label=target_label or text,
                    )
                tok = self.token_store.issue(action_type, target_label or text, context=context)
                return SafetyVerdict(
                    safe=False,
                    risk_level="review",
                    matched_term=term,
                    source=src,
                    reason=f"destructive_action_detected:{term}",
                    action_type=action_type,
                    target_label=target_label or text,
                    approval_token=tok,
                )
        return SafetyVerdict(safe=True, risk_level="safe", action_type=action_type, target_label=target_label)

    async def gate(
        self,
        verdict: SafetyVerdict,
        *,
        overlay: Any = None,
        bbox: tuple[float, float, float, float] | None = None,
        abort_event: asyncio.Event | None = None,
    ) -> tuple[bool, SafetyVerdict]:
        """Enforce a Review Pause if `verdict.safe` is False. Returns (allowed, final_verdict)."""
        if verdict.safe:
            return True, verdict

        if overlay is not None:
            if bbox is not None:
                await overlay.box(*bbox, color="red", label=f"REVIEW PAUSE: {verdict.matched_term}")
            await overlay.status("review", f"Review Pause: blocked '{verdict.matched_term}' (requires confirmation)")

        if self.review_mode == "callback" and self.approval_callback is not None:
            approved = bool(await self.approval_callback(verdict))
            if approved:
                return True, SafetyVerdict(
                    safe=True,
                    risk_level="safe",
                    matched_term=verdict.matched_term,
                    source=verdict.source,
                    reason="approved_by_callback",
                )
            return False, SafetyVerdict(
                safe=False,
                risk_level="blocked",
                matched_term=verdict.matched_term,
                source=verdict.source,
                reason="denied_by_callback",
            )

        if self.review_mode == "prompt":
            from .confirm_ui import request_user_approval

            approved = await request_user_approval(verdict, ui_callback=self.approval_callback)
            if approved:
                return True, SafetyVerdict(
                    safe=True,
                    risk_level="safe",
                    matched_term=verdict.matched_term,
                    source=verdict.source,
                    reason="approved_by_prompt",
                )
            return False, SafetyVerdict(
                safe=False,
                risk_level="blocked",
                matched_term=verdict.matched_term,
                source=verdict.source,
                reason="denied_by_prompt",
            )

        if self.review_mode == "countdown_cancel":
            # Hold visually for review_seconds, then fail-closed (never auto-executes destructive click).
            deadline = asyncio.get_running_loop().time() + self.review_seconds
            while asyncio.get_running_loop().time() < deadline:
                if abort_event is not None and abort_event.is_set():
                    break
                await asyncio.sleep(0.05)

        return False, SafetyVerdict(
            safe=False,
            risk_level="blocked",
            matched_term=verdict.matched_term,
            source=verdict.source,
            reason=f"review_pause_blocked:{verdict.matched_term}",
            action_type=verdict.action_type,
            target_label=verdict.target_label,
            approval_token=verdict.approval_token,
        )
