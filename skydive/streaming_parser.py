"""Incremental parser for streamed JSON/NDJSON action commands.

Feeds raw LLM token chunks as they arrive over SSE and immediately emits:
- StreamUpdate(op="begin", ...) when a JSON command object starts
- StreamUpdate(op="delta", text_delta=...) while a `"type":"text"` command is still streaming
- StreamUpdate(op="ready", command={...}) as soon as a complete JSON command object closes
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


@dataclass
class StreamUpdate:
    op: str  # "begin" | "delta" | "ready" | "cancelled"
    command_id: int
    kind: str = ""
    command: dict[str, Any] | None = None
    text_delta: str = ""


_TEXT_TYPE_RE = re.compile(r'"type"\s*:\s*"text"')
_TEXT_FIELD_RE = re.compile(r'"text"\s*:\s*"')


class StreamingCommandParser:
    """Zero-copy-ish incremental JSON object extractor for token-streamed CUA commands.

    Supports both:
    - Line-delimited JSON objects (NDJSON)
    - Multiple JSON objects separated by whitespace/commas/fences
    - Live streaming `"text"` field extraction so typing begins before the closing `}`!
    """

    def __init__(self, enable_live_text_deltas: bool = False) -> None:
        self.enable_live_text_deltas = enable_live_text_deltas
        self._in_obj: bool = False
        self._depth: int = 0
        self._in_str: bool = False
        self._escape: bool = False
        self._saw_nested: bool = False
        self._obj_chars: list[str] = []
        self._next_cmd_id: int = 1
        self._cur_cmd_id: int = 0
        self._emitted_text_len: int = 0
        self._streaming_text_active: bool = False

    def reset(self) -> None:
        self._in_obj = False
        self._depth = 0
        self._in_str = False
        self._escape = False
        self._saw_nested = False
        self._obj_chars.clear()
        self._emitted_text_len = 0
        self._streaming_text_active = False

    def feed(self, chunk: str) -> list[StreamUpdate]:
        updates: list[StreamUpdate] = []
        if not chunk:
            return updates

        for ch in chunk:
            if not self._in_obj:
                if ch == "{":
                    self._in_obj = True
                    self._depth = 1
                    self._in_str = False
                    self._escape = False
                    self._saw_nested = False
                    self._obj_chars = ["{"]
                    self._cur_cmd_id = self._next_cmd_id
                    self._next_cmd_id += 1
                    self._emitted_text_len = 0
                    self._streaming_text_active = False
                    updates.append(StreamUpdate(op="begin", command_id=self._cur_cmd_id))
                continue

            self._obj_chars.append(ch)
            if self._in_str:
                if self._escape:
                    self._escape = False
                elif ch == "\\":
                    self._escape = True
                elif ch == '"':
                    self._in_str = False
            else:
                if ch == '"':
                    self._in_str = True
                elif ch == "{":
                    self._depth += 1
                    self._saw_nested = True
                elif ch == "}":
                    self._depth -= 1
                    if self._depth == 0:
                        raw = "".join(self._obj_chars)
                        self._in_obj = False
                        self._obj_chars.clear()
                        try:
                            cmd = json.loads(raw)
                        except json.JSONDecodeError:
                            updates.append(StreamUpdate(op="cancelled", command_id=self._cur_cmd_id))
                            continue
                        if isinstance(cmd, dict) and "type" in cmd:
                            # If we already streamed part of "text", mark remaining delta
                            if self._streaming_text_active and cmd.get("type") == "text":
                                full_txt = str(cmd.get("text", ""))
                                rem = full_txt[self._emitted_text_len:]
                                if rem:
                                    updates.append(
                                        StreamUpdate(
                                            op="delta",
                                            command_id=self._cur_cmd_id,
                                            kind="text",
                                            text_delta=rem,
                                        )
                                    )
                                cmd["_already_streamed"] = True
                            updates.append(
                                StreamUpdate(
                                    op="ready",
                                    command_id=self._cur_cmd_id,
                                    kind=str(cmd.get("type", "")),
                                    command=cmd,
                                )
                            )
                        else:
                            updates.append(StreamUpdate(op="cancelled", command_id=self._cur_cmd_id))
                        continue

        # Live text deltas only for flat top-level `"type":"text"` objects so
        # nested metadata like `{"meta":{"type":"text","text":"..."}}` cannot trigger typing.
        if self.enable_live_text_deltas and self._in_obj and self._depth == 1 and not self._saw_nested:
            partial = "".join(self._obj_chars)
            if _TEXT_TYPE_RE.search(partial):
                m = _TEXT_FIELD_RE.search(partial)
                if m:
                    tail = partial[m.end():]
                    decoded = _decode_partial_json_string(tail)
                    if len(decoded) > self._emitted_text_len:
                        delta = decoded[self._emitted_text_len:]
                        self._emitted_text_len = len(decoded)
                        self._streaming_text_active = True
                        updates.append(
                            StreamUpdate(
                                op="delta",
                                command_id=self._cur_cmd_id,
                                kind="text",
                                text_delta=delta,
                            )
                        )

        return updates


def _decode_partial_json_string(s: str) -> str:
    """Decode characters of an in-progress JSON string literal up to any incomplete escape or closing quote."""
    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == '"':
            break
        if ch == "\\":
            if i + 1 >= n:
                break  # wait for next token to complete escape
            nxt = s[i + 1]
            if nxt == "n":
                out.append("\n")
                i += 2
            elif nxt == "t":
                out.append("\t")
                i += 2
            elif nxt == "r":
                out.append("\r")
                i += 2
            elif nxt in ('"', "\\", "/"):
                out.append(nxt)
                i += 2
            elif nxt == "u":
                if i + 6 <= n:
                    try:
                        out.append(chr(int(s[i + 2 : i + 6], 16)))
                        i += 6
                    except ValueError:
                        break
                else:
                    break
            else:
                out.append(nxt)
                i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


class StepsFirstActionParser:
    """Incremental parser extracting individual step dicts inside `\"steps\": [{...}, {...}]` as each closes.

    Designed for `steps_first` prompts (`{\"steps\":[...],\"done\":false,\"reply\":\"...\"}`) so
    step 1 can dispatch immediately while later steps or `\"reply\"` are still streaming.
    """

    def __init__(self) -> None:
        self._buf: str = ""
        self._array_started: bool = False
        self._array_ended: bool = False
        self._scan_pos: int = 0
        self._in_str: bool = False
        self._escape: bool = False
        self._obj_depth: int = 0
        self._obj_start: int = -1
        self.emitted_count: int = 0

    def reset(self) -> None:
        self._buf = ""
        self._array_started = False
        self._array_ended = False
        self._scan_pos = 0
        self._in_str = False
        self._escape = False
        self._obj_depth = 0
        self._obj_start = -1
        self.emitted_count = 0

    def feed(self, chunk: str) -> list[dict[str, Any]]:
        if not chunk or self._array_ended:
            return []
        self._buf += chunk
        ready: list[dict[str, Any]] = []

        if not self._array_started:
            m = re.search(r'"steps"\s*:\s*\[', self._buf)
            if not m:
                return []
            self._array_started = True
            self._scan_pos = m.end()

        n = len(self._buf)
        i = self._scan_pos
        while i < n:
            ch = self._buf[i]
            if self._in_str:
                if self._escape:
                    self._escape = False
                elif ch == "\\":
                    self._escape = True
                elif ch == '"':
                    self._in_str = False
                i += 1
                continue

            if ch == '"':
                self._in_str = True
            elif ch == "{":
                if self._obj_depth == 0:
                    self._obj_start = i
                self._obj_depth += 1
            elif ch == "}":
                if self._obj_depth > 0:
                    self._obj_depth -= 1
                    if self._obj_depth == 0 and self._obj_start >= 0:
                        raw = self._buf[self._obj_start : i + 1]
                        self._obj_start = -1
                        try:
                            step = json.loads(raw)
                        except json.JSONDecodeError:
                            step = None
                        if isinstance(step, dict) and ("kind" in step or "action" in step or "type" in step):
                            self.emitted_count += 1
                            ready.append(step)
            elif ch == "]" and self._obj_depth == 0:
                self._array_ended = True
                i += 1
                break
            i += 1

        self._scan_pos = i
        return ready

