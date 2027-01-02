"""Persistent warm BYOS CLI provider pool with isolation, streaming deltas, and zero-stall pre-compaction.

Supports:
- `codex` (`codex app-server --listen stdio://`) with MCP/skill/hook isolation, Fast/Ultrafast tier,
  turn-ID event fencing, and instant `turn/interrupt`
- `agy` (`agy acp --agent seatbox`) with workspace agent isolation (`inheritCustomizations: false`,
  `inheritMcp: false`), session-ID multiplexed streaming, and standby session pre-warming
- `opencode` (`opencode acp`) with clean temp cwd and session-ID multiplexed streaming
- `claude` (`claude -p --input-format stream-json --output-format stream-json --strict-mcp-config`)

All warm clients share `WarmProviderPool`, which triggers non-blocking standby pre-warming and
sidecar compaction at turn 7 of 10 so turn-10 context rollover completes in ~0 ms with $0 spent on
short 1–6 turn tasks.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import shutil
import tempfile
from abc import ABC, abstractmethod

from . import __version__ as _SEATBOX_VERSION

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .timing import monotonic_ms

_log = logging.getLogger(__name__)

WARM_PROVIDER_ORDER: tuple[str, ...] = ("codex", "agy", "opencode", "claude")

_SEATBOX_AGY_AGENT_MD = """---
name: seatbox
description: Seatbox-Linux isolated desktop planner
mainAgent: true
subagent: false
inheritCustomizations: false
inheritMcp: false
---

# Instructions
Follow the desktop planner instructions provided by Seatbox-Linux. Return ONLY the requested JSON object. Do not invoke shell, file, or MCP tools.
"""

_COMPACTION_SYSTEM_PROMPT = (
    "Distill the prior desktop automation turns into <=6 concise factual bullet points. "
    "Preserve exact values, form inputs, remembered rules, and completed steps. Plain text only."
)

DeltaCallback = Callable[["TurnDelta"], Awaitable[None] | None]


@dataclass(frozen=True, slots=True)
class TurnDelta:
    kind: Literal["thought", "text"]
    text: str


@dataclass
class WarmTurnRequest:
    prompt: str
    system_prompt: str = ""
    image_paths: list[str] = field(default_factory=list)
    model: str = ""
    effort: str = "low"
    new_session: bool = False
    codex_fast: bool = False
    timeout_s: float = 60.0


@dataclass
class WarmTurnResult:
    provider: str
    text: str
    thought_text: str = ""
    latency_ms: float = 0.0
    first_token_ms: float = 0.0
    thinking_ms: float = 0.0
    warm_session_hit: bool = False
    rollover_ms: float = 0.0
    compacted: bool = False
    session_id: str = ""
    context_used_tokens: int = 0
    context_window_tokens: int = 0

    @property
    def context_ratio(self) -> float:
        if self.context_window_tokens <= 0 or self.context_used_tokens <= 0:
            return 0.0
        return min(1.0, float(self.context_used_tokens) / float(self.context_window_tokens))


def _env_context_window_override() -> int:
    raw = os.environ.get("SEATBOX_CONTEXT_WINDOW", "").strip()
    if not raw:
        return 0
    try:
        val = int(raw)
        return val if val > 0 else 0
    except ValueError:
        return 0


def _env_context_rollover_ratio(default: float = 0.75) -> float:
    raw = os.environ.get("SEATBOX_CONTEXT_ROLLOVER_RATIO", "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
        return max(0.1, min(0.98, val))
    except ValueError:
        return default


def resolve_provider_binary(name: str) -> str | None:
    env_key = f"SEATBOX_{name.upper()}_BIN"
    override = os.environ.get(env_key, "").strip()
    if override and Path(override).is_file():
        return override
    return shutil.which(name)


def probe_warm_providers(order: tuple[str, ...] = WARM_PROVIDER_ORDER) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name in order:
        path = resolve_provider_binary(name)
        out[name] = {
            "available": bool(path),
            "path": path or "",
            "transport": (
                "codex_app_server" if name == "codex"
                else "acp" if name in ("agy", "opencode")
                else "claude_stream_json"
            ),
        }
    return out


async def _emit_delta(cb: DeltaCallback | None, delta: TurnDelta) -> None:
    if cb is None or not delta.text:
        return
    res = cb(delta)
    if asyncio.iscoroutine(res):
        await res


def _build_codex_isolated_config(config_resp: dict[str, Any], skills_resp: dict[str, Any]) -> dict[str, Any]:
    """Build explicit override map disabling every user MCP server and skill for a Codex thread."""
    cfg_root = config_resp.get("config") if isinstance(config_resp.get("config"), dict) else {}
    raw_servers = cfg_root.get("mcp_servers") if isinstance(cfg_root.get("mcp_servers"), dict) else {}
    disabled_mcp = {str(k): {"enabled": False} for k in raw_servers}

    skill_rules: list[dict[str, Any]] = []
    data = skills_resp.get("data") if isinstance(skills_resp.get("data"), list) else []
    for grp in data:
        if not isinstance(grp, dict):
            continue
        for sk in grp.get("skills") or []:
            if isinstance(sk, dict) and sk.get("path"):
                skill_rules.append({"path": str(sk["path"]), "enabled": False})

    return {
        "notify": [],
        "mcp_servers": disabled_mcp,
        "skills.config": skill_rules,
        "skills.include_instructions": False,
        "skills.bundled.enabled": False,
        "cloud.skills.enabled": False,
        "features.apps": False,
        "features.plugins": False,
        "features.hooks": False,
    }


def _build_codex_server_rejection(req_id: Any, method: str) -> dict[str, Any]:
    """Immediately decline any server-initiated tool/approval request from Codex app-server."""
    low = method.lower()
    if "approval" in low or "permission" in low:
        return {"jsonrpc": "2.0", "id": req_id, "result": {"decision": "decline"}}
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"seatbox_declined:{method}"},
    }


class BaseWarmClient(ABC):
    provider: str = ""

    @abstractmethod
    def is_alive(self) -> bool:
        """Return True while the underlying CLI process or session is healthy."""

    async def prewarm_standby(self, *, model: str = "", effort: str = "low", system_prompt: str = "") -> bool:
        return False

    async def run_sidecar_prompt(
        self,
        prompt: str,
        *,
        system_prompt: str = _COMPACTION_SYSTEM_PROMPT,
        model: str = "",
        effort: str = "low",
        timeout_s: float = 20.0,
    ) -> str:
        return ""

    @abstractmethod
    async def send_turn(
        self,
        req: WarmTurnRequest,
        *,
        on_delta: DeltaCallback | None = None,
    ) -> WarmTurnResult:
        """Send one turn request and return the completed assistant result."""

    async def cancel_active_turn(self) -> None:
        return None

    async def close(self) -> None:
        return None


class WarmAcpClient(BaseWarmClient):
    """Persistent warm JSON-RPC 2.0 ACP client for `agy acp` and `opencode acp`."""

    def __init__(
        self,
        provider: Literal["agy", "opencode"],
        *,
        executable: str | None = None,
        isolated: bool = True,
        env: dict[str, str] | None = None,
    ) -> None:
        self.provider = provider
        self.executable = executable or resolve_provider_binary(provider) or ""
        self.isolated = isolated
        self.env = dict(env) if env is not None else dict(os.environ)

        self._tempdir: tempfile.TemporaryDirectory[str] | None = None
        self._cwd: Path | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._write_lock = asyncio.Lock()
        self._next_id = 1
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._session_queues: dict[str, asyncio.Queue[TurnDelta | None]] = {}
        self._active_session_id: str | None = None
        self._standby: dict[str, str] | None = None
        self._supports_sys_prompt_append = False
        self._inflight_prompt_id: int = 0

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    def _prepare_workspace(self) -> tuple[Path, list[str]]:
        if self.isolated and self.provider == "agy":
            self._tempdir = tempfile.TemporaryDirectory(prefix="seatbox-agy-")
            root = Path(self._tempdir.name)
            agents_dir = root / ".agents" / "agents"
            agents_dir.mkdir(parents=True, exist_ok=True)
            (agents_dir / "seatbox.md").write_text(_SEATBOX_AGY_AGENT_MD, encoding="utf-8")
            self._cwd = root
            return root, ["acp", "--agent", "seatbox"]
        self._tempdir = tempfile.TemporaryDirectory(prefix=f"seatbox-{self.provider}-")
        root = Path(self._tempdir.name)
        self._cwd = root
        return root, ["acp"]

    async def connect(self, timeout_s: float = 15.0) -> None:
        if self.is_alive():
            return
        if not self.executable:
            raise FileNotFoundError(f"CLI '{self.provider}' not found in PATH")
        cwd, args = self._prepare_workspace()
        self._proc = await asyncio.create_subprocess_exec(
            self.executable,
            *args,
            cwd=str(cwd),
            env=self.env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        self._reader_task = asyncio.create_task(self._reader_loop())
        init = await self._request(
            "initialize",
            {
                "protocolVersion": 1,
                "clientCapabilities": {"fs": {"readTextFile": False, "writeTextFile": False}},
                "clientInfo": {"name": "seatbox", "title": "Seatbox", "version": _SEATBOX_VERSION},
            },
            timeout_s=timeout_s,
        )
        meta = (
            init.get("agentCapabilities", {})
            .get("_meta", {})
            .get("antigravity", {})
            .get("systemPrompt", {})
        )
        self._supports_sys_prompt_append = bool(isinstance(meta, dict) and meta.get("append"))
        if self.provider == "agy":
            with contextlib.suppress(Exception):
                await self._request("authenticate", {"methodId": "oauth-personal"}, timeout_s=timeout_s)

    async def _send_json(self, obj: dict[str, Any]) -> None:
        if not self.is_alive() or self._proc is None or self._proc.stdin is None:
            raise RuntimeError(f"ACP process '{self.provider}' is not running")
        raw = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
        async with self._write_lock:
            self._proc.stdin.write(raw)
            await self._proc.stdin.drain()

    async def _request(
        self,
        method: str,
        params: dict[str, Any],
        *,
        timeout_s: float = 20.0,
        track_prompt: bool = False,
    ) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[req_id] = fut
        if track_prompt:
            self._inflight_prompt_id = req_id
        try:
            await self._send_json({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
            return await asyncio.wait_for(fut, timeout=timeout_s)
        except TimeoutError:
            self._pending.pop(req_id, None)
            if track_prompt and self._active_session_id:
                with contextlib.suppress(Exception):
                    await self._send_json({
                        "jsonrpc": "2.0",
                        "method": "session/cancel",
                        "params": {"sessionId": self._active_session_id},
                    })
                self._inflight_prompt_id = 0
            raise TimeoutError(f"ACP {self.provider} '{method}' timed out after {timeout_s}s") from None
        except Exception:
            self._pending.pop(req_id, None)
            if track_prompt and self._inflight_prompt_id == req_id:
                self._inflight_prompt_id = 0
            raise

    async def _reader_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            while True:
                line = await self._proc.stdout.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").strip()
                if not text.startswith("{"):
                    continue
                try:
                    msg = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue

                # 1. Server -> client permission request: deny cleanly so CLI never touches disk/shell
                if "id" in msg and "method" in msg:
                    req_id = msg["id"]
                    method = str(msg.get("method") or "")
                    if method == "session/request_permission":
                        options = (msg.get("params") or {}).get("options") or []
                        reject_id = None
                        for opt in options:
                            if isinstance(opt, dict) and opt.get("kind") == "reject_once" and opt.get("optionId"):
                                reject_id = str(opt["optionId"])
                                break
                        outcome = (
                            {"outcome": "selected", "optionId": reject_id}
                            if reject_id
                            else {"outcome": "cancelled"}
                        )
                        with contextlib.suppress(Exception):
                            await self._send_json({"jsonrpc": "2.0", "id": req_id, "result": {"outcome": outcome}})
                    continue

                # 2. JSON-RPC response
                if "id" in msg and isinstance(msg["id"], int):
                    rid = msg["id"]
                    if rid == self._inflight_prompt_id:
                        self._inflight_prompt_id = 0
                    fut = self._pending.pop(rid, None)
                    if fut is not None and not fut.done():
                        if "error" in msg and msg["error"] is not None:
                            err = msg["error"]
                            emsg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                            fut.set_exception(RuntimeError(f"ACP {self.provider} error: {emsg}"))
                        else:
                            res = msg.get("result")
                            fut.set_result(res if isinstance(res, dict) else {})
                    continue

                # 3. Multiplexed `session/update` notification
                if msg.get("method") == "session/update":
                    params = msg.get("params") or {}
                    upd = params.get("update") if isinstance(params.get("update"), dict) else params
                    sid = str(params.get("sessionId") or upd.get("sessionId") or self._active_session_id or "")
                    kind = str(upd.get("sessionUpdate") or upd.get("type") or "")
                    content = upd.get("content") or {}
                    chunk = str(content.get("text") or "") if isinstance(content, dict) else ""
                    if sid and chunk and sid in self._session_queues:
                        if kind == "agent_thought_chunk":
                            self._session_queues[sid].put_nowait(TurnDelta(kind="thought", text=chunk))
                        elif kind == "agent_message_chunk":
                            self._session_queues[sid].put_nowait(TurnDelta(kind="text", text=chunk))
        finally:
            self._inflight_prompt_id = 0
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(RuntimeError(f"ACP {self.provider} exited"))
            self._pending.clear()
            for q in self._session_queues.values():
                q.put_nowait(None)

    async def _create_session(self, *, model: str, effort: str, system_prompt: str) -> str:
        params: dict[str, Any] = {
            "cwd": str(self._cwd or tempfile.gettempdir()),
            "mcpServers": [],
        }
        if self.provider == "agy" and self._supports_sys_prompt_append and system_prompt:
            params["_meta"] = {"antigravity": {"systemPrompt": {"append": system_prompt}}}
        sess = await self._request("session/new", params, timeout_s=20.0)
        sid = str(sess.get("sessionId") or "")
        if not sid:
            raise RuntimeError(f"ACP {self.provider} session/new returned no sessionId")
        if model and model != "default":
            with contextlib.suppress(Exception):
                await self._request("session/set_model", {"sessionId": sid, "modelId": model}, timeout_s=8.0)
        if effort:
            with contextlib.suppress(Exception):
                await self._request(
                    "session/set_config_option",
                    {"sessionId": sid, "configId": "reasoningEffort", "value": effort},
                    timeout_s=8.0,
                )
        return sid

    async def prewarm_standby(self, *, model: str = "", effort: str = "low", system_prompt: str = "") -> bool:
        if not self.is_alive():
            await self.connect()
        if (
            self._standby
            and self._standby["model"] == model
            and self._standby["effort"] == effort
            and self._standby["system_prompt"] == system_prompt
        ):
            return True
        sid = await self._create_session(model=model, effort=effort, system_prompt=system_prompt)
        self._standby = {
            "session_id": sid,
            "model": model,
            "effort": effort,
            "system_prompt": system_prompt,
        }
        return True

    async def run_sidecar_prompt(
        self,
        prompt: str,
        *,
        system_prompt: str = _COMPACTION_SYSTEM_PROMPT,
        model: str = "",
        effort: str = "low",
        timeout_s: float = 20.0,
    ) -> str:
        if not self.is_alive():
            await self.connect()
        sid = await self._create_session(model=model, effort=effort, system_prompt=system_prompt)
        q: asyncio.Queue[TurnDelta | None] = asyncio.Queue()
        self._session_queues[sid] = q
        full_prompt = (
            f"{system_prompt}\n\n{prompt}"
            if (system_prompt and not self._supports_sys_prompt_append)
            else prompt
        )
        chunks: list[str] = []

        async def _drain() -> None:
            while True:
                item = await q.get()
                if item is None:
                    break
                if item.kind == "text":
                    chunks.append(item.text)

        drain_task = asyncio.create_task(_drain())
        try:
            res = await self._request(
                "session/prompt",
                {"sessionId": sid, "prompt": [{"type": "text", "text": full_prompt}]},
                timeout_s=timeout_s,
                track_prompt=False,
            )
            q.put_nowait(None)
            await drain_task
            out = "".join(chunks).strip()
            if not out and isinstance(res.get("text"), str):
                out = res["text"].strip()
            return out
        finally:
            self._session_queues.pop(sid, None)
            if not drain_task.done():
                drain_task.cancel()

    async def send_turn(
        self,
        req: WarmTurnRequest,
        *,
        on_delta: DeltaCallback | None = None,
    ) -> WarmTurnResult:
        t0 = monotonic_ms()
        if not self.is_alive():
            await self.connect()

        warm_hit = False
        if req.new_session or not self._active_session_id:
            if (
                self._standby
                and self._standby["model"] == req.model
                and self._standby["effort"] == req.effort
                and self._standby["system_prompt"] == req.system_prompt
            ):
                sid = self._standby["session_id"]
                self._standby = None
                warm_hit = True
            else:
                sid = await self._create_session(
                    model=req.model, effort=req.effort, system_prompt=req.system_prompt
                )
            self._active_session_id = sid
            need_inline_sys = bool(req.system_prompt and not self._supports_sys_prompt_append)
        else:
            sid = self._active_session_id
            warm_hit = True
            need_inline_sys = False

        prompt_blocks: list[dict[str, Any]] = []
        body = f"{req.system_prompt}\n\n{req.prompt}" if need_inline_sys else req.prompt
        prompt_blocks.append({"type": "text", "text": body})
        for img_path in req.image_paths:
            if img_path and Path(img_path).is_file():
                try:
                    raw = Path(img_path).read_bytes()
                    prompt_blocks.append({
                        "type": "image",
                        "mimeType": "image/jpeg",
                        "data": base64.b64encode(raw).decode("ascii"),
                    })
                except OSError:
                    pass

        q: asyncio.Queue[TurnDelta | None] = asyncio.Queue()
        self._session_queues[sid] = q
        text_parts: list[str] = []
        thought_parts: list[str] = []
        first_tok_ms = 0.0
        thought_start_ms = 0.0
        thought_end_ms = 0.0

        async def _consume() -> None:
            nonlocal first_tok_ms, thought_start_ms, thought_end_ms
            while True:
                item = await q.get()
                if item is None:
                    break
                now = monotonic_ms()
                if first_tok_ms == 0.0:
                    first_tok_ms = now - t0
                if item.kind == "thought":
                    if thought_start_ms == 0.0:
                        thought_start_ms = now
                    thought_end_ms = now
                    thought_parts.append(item.text)
                else:
                    text_parts.append(item.text)
                await _emit_delta(on_delta, item)

        consumer = asyncio.create_task(_consume())
        try:
            res = await self._request(
                "session/prompt",
                {"sessionId": sid, "prompt": prompt_blocks},
                timeout_s=req.timeout_s,
                track_prompt=True,
            )
            q.put_nowait(None)
            await consumer
            out = "".join(text_parts).strip()
            if not out and isinstance(res.get("text"), str):
                out = res["text"].strip()
            thinking_ms = (thought_end_ms - thought_start_ms) if thought_start_ms > 0.0 else 0.0
            return WarmTurnResult(
                provider=self.provider,
                text=out,
                thought_text="".join(thought_parts),
                latency_ms=round(monotonic_ms() - t0, 2),
                first_token_ms=round(first_tok_ms, 2),
                thinking_ms=round(thinking_ms, 2),
                warm_session_hit=warm_hit,
                session_id=sid,
            )
        finally:
            self._session_queues.pop(sid, None)
            if not consumer.done():
                consumer.cancel()

    async def cancel_active_turn(self) -> None:
        sid = self._active_session_id
        self._active_session_id = None
        self._inflight_prompt_id = 0
        if sid:
            q = self._session_queues.pop(sid, None)
            if q is not None:
                q.put_nowait(None)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(
                    self._send_json({"jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": sid}}),
                    timeout=0.25,
                )

    async def close(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            with contextlib.suppress(ProcessLookupError, OSError):
                self._proc.terminate()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._proc.wait(), timeout=1.5)
            if self._proc.returncode is None:
                with contextlib.suppress(ProcessLookupError, OSError):
                    self._proc.kill()
        if self._reader_task is not None and not self._reader_task.done():
            self._reader_task.cancel()
        self._proc = None
        if self._tempdir is not None:
            with contextlib.suppress(OSError):
                self._tempdir.cleanup()
            self._tempdir = None


class WarmCodexClient(BaseWarmClient):
    """Persistent warm JSON-RPC 2.0 client for `codex app-server --listen stdio://`."""

    def __init__(
        self,
        *,
        executable: str | None = None,
        isolated: bool = True,
        prefer_ultrafast: bool | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self.provider = "codex"
        self.executable = executable or resolve_provider_binary("codex") or ""
        self.isolated = isolated
        self.prefer_ultrafast = (
            prefer_ultrafast
            if prefer_ultrafast is not None
            else os.environ.get("SEATBOX_CODEX_ULTRAFAST", "").strip() == "1"
        )
        self.env = dict(env) if env is not None else dict(os.environ)

        self._tempdir: tempfile.TemporaryDirectory[str] | None = None
        self._cwd: Path | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._write_lock = asyncio.Lock()
        self._next_id = 1
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._active_thread_id: str | None = None
        self._active_model: str = ""
        self._standby: dict[str, str] | None = None

        # Active turn event routing (turn-ID fenced so interrupted turn chunks never bleed)
        self._turns: dict[str, dict[str, Any]] = {}  # thread_id -> turn state

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    async def connect(self, timeout_s: float = 12.0) -> None:
        if self.is_alive():
            return
        if not self.executable:
            raise FileNotFoundError("CLI 'codex' not found in PATH")
        self._tempdir = tempfile.TemporaryDirectory(prefix="seatbox-codex-")
        self._cwd = Path(self._tempdir.name)
        args = (
            [
                "app-server", "--listen", "stdio://",
                "-c", "notify=[]",
                "--disable", "plugins",
                "--disable", "apps",
                "--disable", "hooks",
                "-c", "skills.bundled.enabled=false",
                "-c", "cloud.skills.enabled=false",
                "-c", "skills.include_instructions=false",
            ]
            if self.isolated
            else ["app-server", "--listen", "stdio://"]
        )
        try:
            await self._spawn_and_init(args, timeout_s=timeout_s)
        except Exception:
            if not self.isolated:
                raise
            # Graceful fallback for older codex CLIs without isolation flags
            await self.close()
            self._tempdir = tempfile.TemporaryDirectory(prefix="seatbox-codex-")
            self._cwd = Path(self._tempdir.name)
            self.isolated = False
            await self._spawn_and_init(["app-server", "--listen", "stdio://"], timeout_s=timeout_s)

    async def _spawn_and_init(self, args: list[str], *, timeout_s: float) -> None:
        assert self._cwd is not None
        self._proc = await asyncio.create_subprocess_exec(
            self.executable,
            *args,
            cwd=str(self._cwd),
            env=self.env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        self._reader_task = asyncio.create_task(self._reader_loop())
        await self._request(
            "initialize",
            {"clientInfo": {"name": "seatbox", "version": _SEATBOX_VERSION}},
            timeout_s=timeout_s,
        )

    async def _send_json(self, obj: dict[str, Any]) -> None:
        if not self.is_alive() or self._proc is None or self._proc.stdin is None:
            raise RuntimeError("Codex app-server is not running")
        raw = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
        async with self._write_lock:
            self._proc.stdin.write(raw)
            await self._proc.stdin.drain()

    async def _request(self, method: str, params: dict[str, Any], *, timeout_s: float = 20.0) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[req_id] = fut
        try:
            await self._send_json({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
            return await asyncio.wait_for(fut, timeout=timeout_s)
        except TimeoutError:
            self._pending.pop(req_id, None)
            raise TimeoutError(f"Codex app-server '{method}' timed out after {timeout_s}s") from None
        except Exception:
            self._pending.pop(req_id, None)
            raise

    @staticmethod
    def _matches_turn(expected: str | None, received: str | None) -> bool:
        if not expected:
            return True
        return bool(received and expected == received)

    async def _reader_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            while True:
                line = await self._proc.stdout.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").strip()
                if not text.startswith("{"):
                    continue
                try:
                    msg = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue

                if "id" in msg and "method" in msg:
                    reply = _build_codex_server_rejection(msg["id"], str(msg.get("method") or ""))
                    with contextlib.suppress(Exception):
                        await self._send_json(reply)
                    continue

                if "id" in msg and isinstance(msg["id"], int):
                    fut = self._pending.pop(msg["id"], None)
                    if fut is not None and not fut.done():
                        if "error" in msg and msg["error"] is not None:
                            err = msg["error"]
                            emsg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                            fut.set_exception(RuntimeError(f"Codex error: {emsg}"))
                        else:
                            res = msg.get("result")
                            fut.set_result(res if isinstance(res, dict) else {})
                    continue

                method = str(msg.get("method") or "")
                params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
                tid = str(params.get("threadId") or "")
                tstate = self._turns.get(tid)
                if tstate is None:
                    continue

                if method == "turn/started":
                    turn_id = str((params.get("turn") or {}).get("id") or "")
                    if turn_id and not tstate["turn_id"]:
                        tstate["turn_id"] = turn_id
                elif method == "item/agentMessage/delta":
                    if not self._matches_turn(tstate["turn_id"], params.get("turnId")):
                        continue
                    delta = str(params.get("delta") or "")
                    if delta:
                        tstate["queue"].put_nowait(TurnDelta(kind="text", text=delta))
                elif method in ("item/reasoning/summaryTextDelta", "item/reasoning/textDelta"):
                    if not self._matches_turn(tstate["turn_id"], params.get("turnId")):
                        continue
                    delta = str(params.get("delta") or "")
                    if delta:
                        tstate["queue"].put_nowait(TurnDelta(kind="thought", text=delta))
                elif method == "item/completed":
                    if not self._matches_turn(tstate["turn_id"], params.get("turnId")):
                        continue
                    item = params.get("item") or {}
                    if isinstance(item, dict) and item.get("type") == "agentMessage" and item.get("text"):
                        tstate["fallback_text"] = str(item["text"])
                elif method == "thread/tokenUsage/updated":
                    usage = params.get("tokenUsage") or params.get("usage") or {}
                    if isinstance(usage, dict):
                        total = usage.get("total") or usage
                        if isinstance(total, dict):
                            used = int(total.get("totalTokens") or total.get("inputTokens") or 0)
                            if used > 0:
                                tstate["context_used_tokens"] = used
                        win = int(usage.get("modelContextWindow") or params.get("modelContextWindow") or 0)
                        if win > 0:
                            tstate["context_window_tokens"] = win
                elif method == "turn/completed":
                    turn = params.get("turn") or {}
                    if not self._matches_turn(tstate["turn_id"], turn.get("id")):
                        continue
                    self._turns.pop(tid, None)
                    tstate["queue"].put_nowait(None)
                    done_fut = tstate["done"]
                    if not done_fut.done():
                        err = turn.get("error")
                        err_msg = (
                            err.get("message", str(err)) if isinstance(err, dict) else (str(err) if err else "")
                        )
                        t_usage = turn.get("usage") or {}
                        used_toks = int(tstate.get("context_used_tokens") or 0)
                        win_toks = int(tstate.get("context_window_tokens") or 0)
                        if isinstance(t_usage, dict) and used_toks == 0:
                            used_toks = int(t_usage.get("totalTokens") or t_usage.get("inputTokens") or 0)
                        if isinstance(t_usage, dict) and win_toks == 0:
                            win_toks = int(t_usage.get("modelContextWindow") or 0)
                        done_fut.set_result({
                            "status": str(turn.get("status") or "completed"),
                            "error": err_msg,
                            "fallback_text": tstate["fallback_text"],
                            "context_used_tokens": used_toks,
                            "context_window_tokens": win_toks,
                        })
        finally:
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(RuntimeError("Codex app-server exited"))
            self._pending.clear()
            for tstate in list(self._turns.values()):
                tstate["queue"].put_nowait(None)
                if not tstate["done"].done():
                    tstate["done"].set_result({
                        "status": "failed",
                        "error": "Codex app-server exited before turn completed",
                        "fallback_text": tstate["fallback_text"],
                    })
            self._turns.clear()

    async def _create_thread(self, *, model: str, system_prompt: str) -> str:
        params: dict[str, Any] = {
            "cwd": str(self._cwd or tempfile.gettempdir()),
            "ephemeral": True,
            "approvalPolicy": "never",
            "sandbox": "read-only",
            "personality": "none",
            "baseInstructions": system_prompt or "Follow the user's instructions and return ONLY JSON.",
            "config": {"notify": [], "mcp_servers": {}},
        }
        if model and model != "default":
            params["model"] = model
        if self.isolated:
            with contextlib.suppress(Exception):
                cfg, skills = await asyncio.gather(
                    self._request("config/read", {"cwd": str(self._cwd)}, timeout_s=8.0),
                    self._request("skills/list", {"cwds": [str(self._cwd)], "forceReload": True}, timeout_s=8.0),
                )
                params["config"] = _build_codex_isolated_config(cfg, skills)
        resp = await self._request("thread/start", params, timeout_s=20.0)
        tid = str((resp.get("thread") or {}).get("id") or "")
        if not tid:
            raise RuntimeError("Codex thread/start returned no thread.id")
        return tid

    async def prewarm_standby(self, *, model: str = "", effort: str = "low", system_prompt: str = "") -> bool:
        if not self.is_alive():
            await self.connect()
        if (
            self._standby
            and self._standby["model"] == model
            and self._standby["system_prompt"] == system_prompt
        ):
            return True
        tid = await self._create_thread(model=model, system_prompt=system_prompt)
        self._standby = {"thread_id": tid, "model": model, "system_prompt": system_prompt}
        return True

    async def run_sidecar_prompt(
        self,
        prompt: str,
        *,
        system_prompt: str = _COMPACTION_SYSTEM_PROMPT,
        model: str = "",
        effort: str = "low",
        timeout_s: float = 20.0,
    ) -> str:
        if not self.is_alive():
            await self.connect()
        tid = await self._create_thread(model=model, system_prompt=system_prompt)
        res = await self._run_turn_on_thread(
            tid,
            WarmTurnRequest(prompt=prompt, system_prompt=system_prompt, model=model, effort=effort, timeout_s=timeout_s),
            warm_hit=False,
            on_delta=None,
        )
        return res.text

    async def _run_turn_on_thread(
        self,
        tid: str,
        req: WarmTurnRequest,
        *,
        warm_hit: bool,
        on_delta: DeltaCallback | None,
    ) -> WarmTurnResult:
        t0 = monotonic_ms()
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[TurnDelta | None] = asyncio.Queue()
        done_fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._turns[tid] = {"turn_id": None, "queue": q, "done": done_fut, "fallback_text": ""}

        inputs: list[dict[str, Any]] = [{"type": "text", "text": req.prompt}]
        for p in req.image_paths:
            if p and Path(p).is_file():
                inputs.append({"type": "localImage", "path": str(p)})

        params: dict[str, Any] = {
            "threadId": tid,
            "input": inputs,
            "effort": req.effort or "low",
        }
        if req.model and req.model != "default":
            params["model"] = req.model
        if req.codex_fast:
            params["serviceTier"] = "ultrafast" if self.prefer_ultrafast else "priority"

        text_parts: list[str] = []
        thought_parts: list[str] = []
        first_tok_ms = 0.0
        thought_start_ms = 0.0
        thought_end_ms = 0.0

        async def _consume() -> None:
            nonlocal first_tok_ms, thought_start_ms, thought_end_ms
            while True:
                item = await q.get()
                if item is None:
                    break
                now = monotonic_ms()
                if first_tok_ms == 0.0:
                    first_tok_ms = now - t0
                if item.kind == "thought":
                    if thought_start_ms == 0.0:
                        thought_start_ms = now
                    thought_end_ms = now
                    thought_parts.append(item.text)
                else:
                    text_parts.append(item.text)
                await _emit_delta(on_delta, item)

        consumer = asyncio.create_task(_consume())
        try:
            start_resp = await self._request("turn/start", params, timeout_s=min(20.0, req.timeout_s))
            turn_id = str((start_resp.get("turn") or {}).get("id") or "")
            if turn_id and tid in self._turns and not self._turns[tid]["turn_id"]:
                self._turns[tid]["turn_id"] = turn_id
            done = await asyncio.wait_for(done_fut, timeout=req.timeout_s)
            await consumer
            if done.get("error"):
                raise RuntimeError(f"Codex turn failed: {done['error']}")
            out = "".join(text_parts).strip() or str(done.get("fallback_text") or "").strip()
            thinking_ms = (thought_end_ms - thought_start_ms) if thought_start_ms > 0.0 else 0.0
            return WarmTurnResult(
                provider="codex",
                text=out,
                thought_text="".join(thought_parts),
                latency_ms=round(monotonic_ms() - t0, 2),
                first_token_ms=round(first_tok_ms, 2),
                thinking_ms=round(thinking_ms, 2),
                warm_session_hit=warm_hit,
                session_id=tid,
                context_used_tokens=int(done.get("context_used_tokens") or 0),
                context_window_tokens=int(done.get("context_window_tokens") or 0) or _env_context_window_override(),
            )
        finally:
            self._turns.pop(tid, None)
            if not consumer.done():
                q.put_nowait(None)
                consumer.cancel()

    async def send_turn(
        self,
        req: WarmTurnRequest,
        *,
        on_delta: DeltaCallback | None = None,
    ) -> WarmTurnResult:
        if not self.is_alive():
            await self.connect()
        warm_hit = False
        model_changed = bool(self._active_model and req.model and self._active_model != req.model)
        if req.new_session or model_changed or not self._active_thread_id:
            if (
                self._standby
                and self._standby["model"] == req.model
                and self._standby["system_prompt"] == req.system_prompt
            ):
                tid = self._standby["thread_id"]
                self._standby = None
                warm_hit = True
            else:
                tid = await self._create_thread(model=req.model, system_prompt=req.system_prompt)
            self._active_thread_id = tid
            self._active_model = req.model
        else:
            tid = self._active_thread_id
            warm_hit = True
        return await self._run_turn_on_thread(tid, req, warm_hit=warm_hit, on_delta=on_delta)

    async def cancel_active_turn(self) -> None:
        tid = self._active_thread_id
        self._active_thread_id = None
        if not tid:
            return
        tstate = self._turns.pop(tid, None)
        if tstate is not None:
            tstate["queue"].put_nowait(None)
            if not tstate["done"].done():
                tstate["done"].set_result({"status": "cancelled", "error": "", "fallback_text": ""})
            if tstate.get("turn_id"):
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(
                        self._send_json({
                            "jsonrpc": "2.0",
                            "id": self._next_id,
                            "method": "turn/interrupt",
                            "params": {"threadId": tid, "turnId": tstate["turn_id"]},
                        }),
                        timeout=0.25,
                    )
                    self._next_id += 1

    async def close(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            with contextlib.suppress(ProcessLookupError, OSError):
                self._proc.terminate()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._proc.wait(), timeout=1.5)
            if self._proc.returncode is None:
                with contextlib.suppress(ProcessLookupError, OSError):
                    self._proc.kill()
        if self._reader_task is not None and not self._reader_task.done():
            self._reader_task.cancel()
        self._proc = None
        if self._tempdir is not None:
            with contextlib.suppress(OSError):
                self._tempdir.cleanup()
            self._tempdir = None


class WarmClaudeClient(BaseWarmClient):
    """Persistent warm NDJSON client for `claude -p --input-format stream-json --output-format stream-json`."""

    def __init__(
        self,
        *,
        executable: str | None = None,
        isolated: bool = True,
        env: dict[str, str] | None = None,
    ) -> None:
        self.provider = "claude"
        self.executable = executable or resolve_provider_binary("claude") or ""
        self.isolated = isolated
        self.env = dict(env) if env is not None else dict(os.environ)
        self._proc: asyncio.subprocess.Process | None = None
        self._write_lock = asyncio.Lock()
        self._turn_lock = asyncio.Lock()
        self._session_id: str = ""
        self._tempdir: tempfile.TemporaryDirectory[str] | None = None

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    async def connect(self, *, system_prompt: str = "", model: str = "") -> None:
        if self.is_alive():
            return
        if not self.executable:
            raise FileNotFoundError("CLI 'claude' not found in PATH")
        self._tempdir = tempfile.TemporaryDirectory(prefix="seatbox-claude-")
        cmd = [
            self.executable,
            "-p",
            "--input-format", "stream-json",
            "--output-format", "stream-json",
            "--verbose",
        ]
        if self.isolated:
            empty_mcp = Path(self._tempdir.name) / "empty-mcp.json"
            empty_mcp.write_text('{"mcpServers":{}}', encoding="utf-8")
            cmd.extend(["--strict-mcp-config", "--mcp-config", str(empty_mcp)])
        if system_prompt:
            cmd.extend(["--system-prompt", system_prompt])
        if model and model != "default":
            cmd.extend(["--model", model])
        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=self._tempdir.name,
            env=self.env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )

    async def send_turn(
        self,
        req: WarmTurnRequest,
        *,
        on_delta: DeltaCallback | None = None,
    ) -> WarmTurnResult:
        t0 = monotonic_ms()
        if req.new_session and self.is_alive():
            await self.close()
        warm_hit = self.is_alive()
        if not warm_hit:
            await self.connect(system_prompt=req.system_prompt, model=req.model)
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None

        content: list[dict[str, Any]] = []
        for p in req.image_paths:
            if p and Path(p).is_file():
                try:
                    content.append({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": base64.b64encode(Path(p).read_bytes()).decode("ascii"),
                        },
                    })
                except OSError:
                    pass
        content.append({"type": "text", "text": req.prompt})

        msg_payload = {"type": "user", "message": {"role": "user", "content": content}}
        text_parts: list[str] = []
        thought_parts: list[str] = []
        first_tok_ms = 0.0

        async with self._turn_lock:
            raw = (json.dumps(msg_payload, separators=(",", ":")) + "\n").encode("utf-8")
            async with self._write_lock:
                self._proc.stdin.write(raw)
                await self._proc.stdin.drain()

            deadline = time.monotonic() + req.timeout_s
            ctx_used = 0
            ctx_win = _env_context_window_override()
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(f"Claude stream-json timed out after {req.timeout_s}s")
                line = await asyncio.wait_for(self._proc.stdout.readline(), timeout=rem)
                if not line:
                    raise RuntimeError("Claude stream-json exited before result")
                txt = line.decode("utf-8", errors="replace").strip()
                if not txt.startswith("{"):
                    continue
                try:
                    ev = json.loads(txt)
                except json.JSONDecodeError:
                    continue
                if not isinstance(ev, dict):
                    continue
                if ev.get("session_id"):
                    self._session_id = str(ev["session_id"])
                etype = str(ev.get("type") or "")
                if etype == "assistant":
                    blocks = (ev.get("message") or {}).get("content") or []
                    for blk in blocks:
                        if not isinstance(blk, dict):
                            continue
                        btype = blk.get("type")
                        if btype == "thinking" and blk.get("thinking"):
                            piece = str(blk["thinking"])
                            if first_tok_ms == 0.0:
                                first_tok_ms = monotonic_ms() - t0
                            thought_parts.append(piece)
                            await _emit_delta(on_delta, TurnDelta(kind="thought", text=piece))
                        elif btype == "text" and blk.get("text"):
                            piece = str(blk["text"])
                            if first_tok_ms == 0.0:
                                first_tok_ms = monotonic_ms() - t0
                            text_parts.append(piece)
                            await _emit_delta(on_delta, TurnDelta(kind="text", text=piece))
                elif etype == "result":
                    if ev.get("is_error"):
                        raise RuntimeError(f"Claude error: {ev.get('result')}")
                    if not text_parts and isinstance(ev.get("result"), str):
                        text_parts.append(ev["result"])
                    usage = ev.get("usage")
                    if isinstance(usage, dict):
                        ctx_used = int(
                            usage.get("input_tokens", 0)
                            + usage.get("cache_read_input_tokens", 0)
                            + usage.get("cache_creation_input_tokens", 0)
                            + usage.get("output_tokens", 0)
                        )
                    model_usage = ev.get("modelUsage")
                    if isinstance(model_usage, dict) and ctx_win == 0:
                        for info in model_usage.values():
                            if isinstance(info, dict) and int(info.get("contextWindow") or 0) > 0:
                                ctx_win = int(info["contextWindow"])
                                break
                    break

        return WarmTurnResult(
            provider="claude",
            text="".join(text_parts).strip(),
            thought_text="".join(thought_parts),
            latency_ms=round(monotonic_ms() - t0, 2),
            first_token_ms=round(first_tok_ms, 2),
            warm_session_hit=warm_hit,
            session_id=self._session_id,
            context_used_tokens=ctx_used,
            context_window_tokens=ctx_win,
        )

    async def close(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            with contextlib.suppress(ProcessLookupError, OSError):
                self._proc.terminate()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._proc.wait(), timeout=1.5)
            if self._proc.returncode is None:
                with contextlib.suppress(ProcessLookupError, OSError):
                    self._proc.kill()
        self._proc = None
        if self._tempdir is not None:
            with contextlib.suppress(OSError):
                self._tempdir.cleanup()
            self._tempdir = None


@dataclass
class _SessionCompactionState:
    turn_count: int = 0
    history_summaries: list[tuple[int, str]] = field(default_factory=list)
    watermark: int = 0
    compacted_summary: str = ""
    last_context_used: int = 0
    last_context_window: int = 0
    last_context_ratio: float = 0.0
    sidecar_task: asyncio.Task[None] | None = None
    prewarm_task: asyncio.Task[None] | None = None


class WarmProviderPool:
    """Manages persistent warm BYOS CLI clients with token- and turn-based zero-stall rollover."""

    def __init__(
        self,
        *,
        isolated: bool = True,
        rollover_every: int = 10,
        precompact_at: int = 7,
        context_rollover_ratio: float | None = None,
        client_factory: Callable[[str, bool], BaseWarmClient] | None = None,
        session_store: Any | None = None,
        profile_store: Any | None = None,
        profile_name: str = "",
    ) -> None:
        self.isolated = isolated
        self.rollover_every = max(3, int(rollover_every))
        self.precompact_at = max(2, min(self.rollover_every - 1, int(precompact_at)))
        self.context_rollover_ratio = (
            max(0.1, min(0.98, float(context_rollover_ratio)))
            if context_rollover_ratio is not None
            else _env_context_rollover_ratio(0.75)
        )
        self._client_factory = client_factory
        self.session_store = session_store
        self.profile_store = profile_store
        self.profile_name = str(profile_name or "").strip()
        self._clients: dict[str, BaseWarmClient] = {}
        self._compaction: dict[str, _SessionCompactionState] = {}
        self._session_last_provider: dict[str, str] = {}
        self._lock = asyncio.Lock()

    def _resolve_profile_env(self, provider: str) -> dict[str, str] | None:
        if self.profile_store is None or not self.profile_name:
            return None
        try:
            profiles = self.profile_store.load()
            profile = profiles.get(self.profile_name)
            if profile is None or (profile.provider and profile.provider != provider):
                return None
            env = dict(os.environ)
            env.update(profile.account_env())
            return env
        except Exception as exc:
            _log.debug("ignored fallback error in warm_providers:%d: %s", 1340, exc)
            return None

    def set_profile(self, profile_name: str) -> None:
        self.profile_name = str(profile_name or "").strip()

    def context_status(self, provider: str) -> dict[str, Any]:
        st = self._state(provider)
        return {
            "provider": provider,
            "turn_count": st.turn_count,
            "context_used_tokens": st.last_context_used,
            "context_window_tokens": st.last_context_window,
            "context_ratio": round(st.last_context_ratio, 4),
            "rollover_ratio": self.context_rollover_ratio,
        }

    def _make_client(self, provider: str, executable: str | None = None) -> BaseWarmClient:
        if self._client_factory is not None:
            return self._client_factory(provider, self.isolated)
        env = self._resolve_profile_env(provider)
        if provider == "codex":
            return WarmCodexClient(executable=executable, isolated=self.isolated, env=env)
        if provider in ("agy", "opencode"):
            return WarmAcpClient(provider, executable=executable, isolated=self.isolated, env=env)  # type: ignore[arg-type]
        if provider == "claude":
            return WarmClaudeClient(executable=executable, isolated=self.isolated, env=env)
        raise ValueError(f"Unsupported warm provider: {provider!r}")

    async def get_client(self, provider: str, *, executable: str | None = None) -> BaseWarmClient:
        async with self._lock:
            client = self._clients.get(provider)
            if client is None or not client.is_alive():
                if client is not None:
                    with contextlib.suppress(Exception):
                        await client.close()
                client = self._make_client(provider, executable=executable)
                self._clients[provider] = client
            return client

    def _state(self, provider: str) -> _SessionCompactionState:
        st = self._compaction.get(provider)
        if st is None:
            st = _SessionCompactionState()
            self._compaction[provider] = st
        return st

    def _spawn_precompaction(
        self,
        provider: str,
        client: BaseWarmClient,
        st: _SessionCompactionState,
        req: WarmTurnRequest,
    ) -> None:
        watermark = st.turn_count
        snapshot = list(st.history_summaries)

        async def _prewarm() -> None:
            with contextlib.suppress(Exception):
                await client.prewarm_standby(
                    model=req.model, effort=req.effort, system_prompt=req.system_prompt
                )

        async def _compact() -> None:
            lines = [f"Turn {idx}: {txt}" for idx, txt in snapshot]
            prompt = "Summarize these completed turns:\n" + "\n".join(lines)
            try:
                summary = await client.run_sidecar_prompt(
                    prompt,
                    system_prompt=_COMPACTION_SYSTEM_PROMPT,
                    model=req.model,
                    effort="low",
                    timeout_s=20.0,
                )
                if summary:
                    st.compacted_summary = summary
                    st.watermark = watermark
            except Exception as exc:
                _log.debug("ignored fallback error in warm_providers:%d: %s", 1417, exc)
                pass

        if st.prewarm_task is None or st.prewarm_task.done():
            st.prewarm_task = asyncio.create_task(_prewarm())
        if snapshot and (st.sidecar_task is None or st.sidecar_task.done()):
            st.sidecar_task = asyncio.create_task(_compact())

    async def send_turn(
        self,
        provider: str,
        req: WarmTurnRequest,
        *,
        executable: str | None = None,
        on_delta: DeltaCallback | None = None,
        turn_summary_hint: str = "",
        session_id: str | None = None,
        goal_hint: str = "",
    ) -> WarmTurnResult:
        client = await self.get_client(provider, executable=executable)
        st = self._state(provider)

        rollover_ms = 0.0
        compacted = False
        eff_req = req
        sid = (session_id or "").strip()

        # Cross-relaunch / cross-provider continuity handoff when SessionStore is attached.
        if sid and self.session_store is not None:
            prev_provider = self._session_last_provider.get(sid)
            if prev_provider is None:
                existing = self.session_store.get_session(sid)
                prev_provider = existing.active_provider if existing is not None else ""
            if prev_provider and prev_provider != provider:
                handoff = self.session_store.build_handoff_context(sid)
                if handoff:
                    eff_req = WarmTurnRequest(
                        prompt=f"{handoff}\n\n{eff_req.prompt}",
                        system_prompt=eff_req.system_prompt,
                        image_paths=list(eff_req.image_paths),
                        model=eff_req.model,
                        effort=eff_req.effort,
                        new_session=True,
                        codex_fast=eff_req.codex_fast,
                        timeout_s=eff_req.timeout_s,
                    )

        if eff_req.new_session:
            st.turn_count = 0
            st.history_summaries.clear()
            st.watermark = 0
            st.compacted_summary = ""
            st.last_context_used = 0
            st.last_context_window = 0
            st.last_context_ratio = 0.0
        elif st.turn_count >= self.rollover_every or st.last_context_ratio >= self.context_rollover_ratio:
            t_roll = monotonic_ms()
            # Zero-stall rollover: never wait on an unfinished sidecar compaction task.
            prefix_parts: list[str] = []
            if st.compacted_summary:
                prefix_parts.append(
                    f"[Pre-compacted memory (turns 1..{st.watermark})]:\n{st.compacted_summary}"
                )
                compacted = True
            delta_turns = [
                f"Turn {idx}: {txt}"
                for idx, txt in st.history_summaries
                if idx > st.watermark
            ]
            if delta_turns:
                prefix_parts.append("[Recent delta turns]:\n" + "\n".join(delta_turns))
            rolled_prompt = (
                "\n\n".join(prefix_parts) + "\n\n" + eff_req.prompt if prefix_parts else eff_req.prompt
            )
            eff_req = WarmTurnRequest(
                prompt=rolled_prompt,
                system_prompt=eff_req.system_prompt,
                image_paths=list(eff_req.image_paths),
                model=eff_req.model,
                effort=eff_req.effort,
                new_session=True,
                codex_fast=eff_req.codex_fast,
                timeout_s=eff_req.timeout_s,
            )
            st.turn_count = 0
            st.history_summaries.clear()
            st.watermark = 0
            st.compacted_summary = ""
            st.last_context_used = 0
            st.last_context_window = 0
            st.last_context_ratio = 0.0
            rollover_ms = round(monotonic_ms() - t_roll, 3)

        result = await client.send_turn(eff_req, on_delta=on_delta)
        result.rollover_ms = rollover_ms
        result.compacted = compacted

        if result.context_window_tokens <= 0:
            env_win = _env_context_window_override()
            if env_win > 0:
                result.context_window_tokens = env_win
        if result.context_used_tokens > 0:
            st.last_context_used = result.context_used_tokens
        if result.context_window_tokens > 0:
            st.last_context_window = result.context_window_tokens
        st.last_context_ratio = result.context_ratio

        st.turn_count += 1
        summary_entry = (turn_summary_hint or result.text[:180]).replace("\n", " ").strip()
        if summary_entry:
            st.history_summaries.append((st.turn_count, summary_entry[:220]))

        if sid and self.session_store is not None:
            self._session_last_provider[sid] = provider
            with contextlib.suppress(Exception):
                self.session_store.append_turn(
                    sid,
                    role="assistant",
                    provider=provider,
                    model=req.model,
                    goal=goal_hint or req.prompt[:200],
                    text=result.text,
                    receipt_status="ok",
                    verified=False,
                )

        if (
            st.turn_count == self.precompact_at
            or st.last_context_ratio >= max(0.55, self.context_rollover_ratio - 0.15)
        ):
            self._spawn_precompaction(provider, client, st, req)

        return result

    async def cancel_active(self, provider: str | None = None) -> None:
        targets = [self._clients[provider]] if (provider and provider in self._clients) else list(self._clients.values())
        for c in targets:
            with contextlib.suppress(Exception):
                await c.cancel_active_turn()

    async def close_all(self) -> None:
        for st in self._compaction.values():
            for t in (st.sidecar_task, st.prewarm_task):
                if t is not None and not t.done():
                    t.cancel()
        self._compaction.clear()
        for c in list(self._clients.values()):
            with contextlib.suppress(Exception):
                await c.close()
        self._clients.clear()


_DEFAULT_POOL: WarmProviderPool | None = None


def get_warm_provider_pool(*, isolated: bool = True) -> WarmProviderPool:
    global _DEFAULT_POOL
    if _DEFAULT_POOL is None or _DEFAULT_POOL.isolated != isolated:
        _DEFAULT_POOL = WarmProviderPool(isolated=isolated)
    return _DEFAULT_POOL
