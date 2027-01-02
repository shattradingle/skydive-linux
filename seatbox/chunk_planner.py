"""Split-brain ChunkPlanner: Tier-0 1ms instant grammar -> Tier-1 FastActor multi-step chunks (live | dry_run | guide)."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Literal

import httpx

from .fast_actor import ActorRunResult, ActorStep, FastActor
from .instant_commands import InstantCommandRouter, describe_plan
from .planner_transport import ThinkingStallError, ThinkingStallGuard, VisionTransport, pooled_client
from .pointing import normalize_pointing_url
from .prompt_registry import PromptProfile, build_desktop_system_prompt
from .safety_guard import ActionSafetyGuard
from .streaming_parser import StepsFirstActionParser
from .timing import monotonic_ms
from .visual_memory import VisualMemoryBank, normalize_key
from .visual_stream import VisualEventStream, compose_keyframe_strip
from .warm_providers import (
    WARM_PROVIDER_ORDER,
    TurnDelta,
    WarmProviderPool,
    WarmTurnRequest,
    get_warm_provider_pool,
)


import logging

from .planner_parsing import (
    CHUNK_SYSTEM_PROMPT,
    LIVE_PROMPT,
    REACTION_PROMPT,
    DoResult,
    TieredPlannerRouter as TieredPlannerRouter,
    _compact_prefix_history,
    _extract_json_object,
    _extract_text_from_content,
    _parse_steps_list,
    detect_cli_planner,
    draw_coordinate_grid,
    extract_prompt_cache_usage,
    prune_prefix_messages,
)

_log = logging.getLogger(__name__)



_TURN1_STRATEGY_CHECKLIST = (
    "[Turn-1 Strategy Selection — decide BEFORE acting and pin in memory_set.strategy]:\n"
    "Inspect the goal instructions and screenshot, pick the matching reusable control mode, and "
    "if a Start button is visible, ALWAYS emit BOTH the Start click (@xy:X,Y) AND the local controller "
    "in the SAME Turn-1 steps list (NEVER click Start alone first when a real-time controller applies, or you will miss Round 1!):\n"
    "- Moving/shuffling identical objects after a brief reveal -> watch_and_track "
    "(click_after:true, follow_cursor:true, repeat:<total rounds>).\n"
    "- Sequential single-image previews + spoken relative time reference ('previous', 'two before', corrections) "
    "to pick from a later thumbnail grid (NEVER for parcel/order/sorting tasks) -> select_by_speech (repeat:30, track_timeout_ms:300000).\n"
    "- Sample melody/notes followed by matching motifs (possibly transposed or mid-track change) -> "
    "audio_trigger (keys:'space', sample_notes:-1, transpose:true, reset_on_pause_ms:1000, repeat:60, track_timeout_ms:300000).\n"
    "- Repeated keypress while listening for an addressed direct stop command (ignoring quotes/negations/other names) -> "
    "speech_loop (keys:'enter', interval_ms:140, addressee:'<your name>', stop_keys:'space', repeat:10, track_timeout_ms:300000).\n"
    "- Press-and-hold covering/following moving labeled fields with live voice target switching & release -> "
    "hold_and_track(voice_targets:['<field1>','<field2>',...], release_on:'show everything|let go', track_timeout_ms:300000).\n"
    "- Falling notes onto labeled piano/rhythm keys (+ partner highlight echo) -> "
    "rhythm_lanes(keys:'<comma-separated white/main keys>', black_keys:'<idx:key,...>', repeat:500, track_timeout_ms:300000).\n"
    "- Animated events with shrinking countdown cue bars ('Ready' -> 'Play now') -> "
    "watch_cue_bars(keys:'1,2,3,4,5', repeat:60, track_timeout_ms:300000).\n"
    "- Side-scrolling platformer/walker where you drag from bank to bank or build bridges across open gaps -> "
    "bridge_gaps(repeat:200, track_timeout_ms:300000) (bundle with Start click; do NOT manually drag bridges!).\n"
    "- 3D manipulation / moving-belt color sorting with a right-side orthographic 'Top view · drag' viewport and A/B/C bins -> "
    "sort_topview(repeat:60, track_timeout_ms:300000) (bundle with Start click!).\n"
    "- Freehand drawing non-gap curves/shields -> click Start, then emit ALL needed strokes in one draw_paths(paths:[[[x,y],...],...], drag_duration_ms:220).\n"
    "- Velocity-lead firing/clicking on a single fast 2D target (NOT 3D robot/conveyor/drag-sorting tasks) -> click Start, then servo_target.\n"
    "- Multi-step UI editing, sorting, scheduling, memory Q&A, or spreadsheets -> interactive chunks using "
    "click_many, drag_many, fill_cells, hotkey, memory_set, and memory_pin_crop. "
    "For spreadsheets: NEVER overwrite header row 1; aim strictly at row 2+ cell centers, match rows by label name (NOT position), and check the active Name Box.\n"
    "Every step object MUST use key 'kind' (e.g. {\"kind\":\"click\",\"target\":\"@xy:500,650\"})."
)


class ChunkPlanner:
    """Combines 1ms InstantCommandRouter + Split-Brain LLM chunk planning + FastActor execution.

    Modes:
    - `live`: executes inputs through `FastActor` + `ActionSafetyGuard` + Glass HUD overlay.
    - `dry_run`: resolves and highlights target boxes on the Glass HUD overlay, posts ZERO OS inputs.
    - `guide`: highlights targets and draws Glass HUD explanation cards, refuses ALL OS mutations.
    """

    def __init__(
        self,
        client: Any,
        *,
        overlay: Any = None,
        safety: ActionSafetyGuard | None = None,
        planner_url: str | None = None,
        planner_api_key: str | None = None,
        planner_model: str | None = None,
        planner_cli: str | None = None,
        pointing_url: str | None = None,
        pointing_model: str | None = None,
        http_client: httpx.AsyncClient | None = None,
        use_fast_ocr: bool = True,
        takeover_policy: str = "mouse_and_keyboard",
        verify_effects: bool = False,
        privacy_masking: bool = True,
        conversation_mode: str = "prefix_cache",
        max_in_prefix_images: int = 2,
        max_prefix_turns: int = 12,
        smart_reflect: bool = True,
        context_digest_fn: Any = None,
        audio_context_fn: Any = None,
        coordinate_grid: bool | str = "auto",
        enable_visual_stream: bool = False,
        guard_session_chrome: bool = True,
        realtime: bool = False,
        stream_http: bool = False,
        request_timeout_s: float | None = None,
        trace_fn: Any = None,
        audio_source: Any = None,
        reasoning_effort: str | None = None,
        json_mode: bool | None = None,
        planner_fallback_models: tuple[str, ...] | list[str] = (),
        visual_memory_max_items: int = 12,
        profile: Literal["desktop", "realtime"] | None = None,
        prompt_profile: PromptProfile | Literal["legacy"] = "auto",
        capabilities: tuple[str, ...] | list[str] | None = None,
        warm_cli: bool | None = None,
        cli_isolation: bool = True,
        codex_fast: bool | None = None,
        warm_pool: WarmProviderPool | None = None,
        thought_speculator: Any = None,
        app_memory: Any | None = None,
        session_store: Any | None = None,
        session_id: str = "",
        profile_store: Any | None = None,
        profile_name: str = "",
        ephemeral: bool = False,
    ) -> None:
        self.client = client
        self.overlay = overlay
        self.safety = safety or ActionSafetyGuard(review_mode="block")
        self.planner_url = planner_url or os.environ.get("SEATBOX_API_BASE") or os.environ.get("OPENAI_API_BASE") or ""
        self.planner_api_key = (planner_api_key if planner_api_key is not None else
                                os.environ.get("SEATBOX_API_KEY") or os.environ.get("OPENAI_API_KEY") or "")
        self.planner_model = planner_model or os.environ.get("SEATBOX_MODEL") or ""
        self.planner_fallback_models: tuple[str, ...] = tuple(
            str(m).strip() for m in (planner_fallback_models or ()) if str(m).strip()
        )
        self.planner_cli = planner_cli if planner_cli is not None else os.environ.get("SEATBOX_PLANNER_CLI", "off")
        self.prompt_profile: str = str(prompt_profile or "auto")
        if profile in ("desktop", "realtime"):
            self.profile: Literal["desktop", "realtime"] = profile
        elif realtime or self.prompt_profile == "realtime-bench":
            self.profile = "realtime"
        else:
            self.profile = "desktop"
        if capabilities is not None:
            self.capabilities: tuple[str, ...] = tuple(str(c).strip() for c in capabilities if str(c).strip())
        elif self.profile == "realtime":
            self.capabilities = ("screen", "audio", "input")
        else:
            self.capabilities = ("screen", "input", "ax", "cdp")
        self.transport_kind: str = "cli" if str(self.planner_cli).strip().lower() not in ("", "off", "none", "false", "0") else "http"
        self.warm_cli: bool = (
            bool(warm_cli)
            if warm_cli is not None
            else os.environ.get("SEATBOX_WARM_CLI", "1").strip() not in ("0", "false", "no", "off")
        )
        self.cli_isolation: bool = bool(cli_isolation)
        self.codex_fast: bool = (
            bool(codex_fast)
            if codex_fast is not None
            else os.environ.get("SEATBOX_CODEX_FAST", "").strip() in ("1", "true", "yes")
        )
        self._warm_pool: WarmProviderPool | None = warm_pool
        self.thought_speculator = thought_speculator
        self.ephemeral: bool = bool(ephemeral) or os.environ.get("SEATBOX_EPHEMERAL", "").strip() in ("1", "true", "yes")
        self.app_memory = None if self.ephemeral else app_memory
        self.session_store = None if self.ephemeral else session_store
        self.session_id: str = str(session_id or "").strip()
        self.profile_store = profile_store
        self.profile_name: str = str(profile_name or "").strip()
        self._last_warm_meta: dict[str, Any] = {}
        self.pointing_url = pointing_url
        self.pointing_model = pointing_model
        self._http_client = http_client
        self._session: httpx.AsyncClient | None = None
        self.realtime = realtime
        self.reasoning_effort = ("adaptive" if realtime else None) if reasoning_effort is None else reasoning_effort
        self.json_mode = bool(realtime) if json_mode is None else bool(json_mode)
        self._supports_reasoning_effort = True
        self._supports_json_mode = True
        self._model_cooldowns: dict[str, float] = {}
        self.transport = VisionTransport(stream=stream_http, timeout_s=request_timeout_s or (7.5 if realtime else 60))
        self.trace_fn = trace_fn
        self.audio_source = audio_source
        self._cancel = asyncio.Event()
        self._use_fast_ocr = use_fast_ocr
        self.conversation_mode = conversation_mode if conversation_mode in ("prefix_cache", "single_turn") else "prefix_cache"
        self.max_in_prefix_images = max(1, int(max_in_prefix_images))
        self.max_prefix_turns = max(2, int(max_prefix_turns))
        self.smart_reflect = bool(smart_reflect)
        self.context_digest_fn = context_digest_fn
        self.audio_context_fn = audio_context_fn or getattr(audio_source, "recent_transcript", None)
        self.coordinate_grid = coordinate_grid
        self.enable_visual_stream = bool(enable_visual_stream)
        self.guard_session_chrome = bool(guard_session_chrome)
        self._visual_stream: VisualEventStream | None = None
        self.working_memory: dict[str, Any] = {}
        self.visual_memory: VisualMemoryBank = VisualMemoryBank(max_items=visual_memory_max_items)
        self._pending_visual_recall: list[str] | None = None
        self._last_delivered_recall_keys: tuple[str, ...] = ()
        self._last_ungridded_jpeg: bytes = b""
        self._memory_goal: str = ""
        self._seen_audio_lines: set[str] = set()
        self.last_telemetry: dict[str, Any] = {}
        self.instant = InstantCommandRouter()
        self.actor = FastActor(
            client,
            overlay=overlay,
            safety=self.safety,
            pointing_url=pointing_url,
            pointing_model=pointing_model,
            http_client=http_client,
            use_fast_ocr=use_fast_ocr,
            takeover_policy=takeover_policy,
            verify_effects=verify_effects,
            privacy_masking=privacy_masking,
            guard_session_chrome=guard_session_chrome,
            audio_source=audio_source,
            classifier_fn=self._quick_classify_image,
        )

    def _resolve_system_prompt(self, *, goal: str, mode: str, digest: str) -> tuple[str, list[str]]:
        if self.prompt_profile == "legacy":
            return (LIVE_PROMPT if self.realtime else CHUNK_SYSTEM_PROMPT) + REACTION_PROMPT, ["legacy"]
        if (self.realtime or self.profile == "realtime") and self.prompt_profile == "auto":
            return LIVE_PROMPT + REACTION_PROMPT, ["realtime_live"]
        win_title = ""
        hypr = getattr(self.client, "hypr", None)
        if hypr is not None and getattr(hypr, "available", False):
            with contextlib.suppress(Exception):
                aw = hypr.active_window()
                if isinstance(aw, dict):
                    win_title = f"{aw.get('class', '')} {aw.get('title', '')}".strip()
        if self.prompt_profile == "realtime-bench":
            eff_profile: PromptProfile = "realtime-bench"
        elif self.profile == "desktop":
            eff_profile = "desktop"
        else:
            eff_profile = "auto"
        return build_desktop_system_prompt(
            goal=goal,
            window_title=win_title,
            digest=digest,
            mode=mode,
            profile=eff_profile,
            realtime=(self.profile == "realtime" and self.realtime),
        )

    async def _handle_thought_speculation(self, chunk: str, digest: str) -> None:
        spec = self.thought_speculator
        if spec is None or not chunk:
            return
        hints = spec.push_thought(chunk, digest=digest)
        for h in hints:
            if getattr(h, "kind", "") == "pre_glide" and self.overlay is not None:
                with contextlib.suppress(Exception):
                    await self.overlay.cursor(float(h.x), float(h.y))

    async def aclose(self) -> None:
        if self._warm_pool is not None:
            await self._warm_pool.close_all()
        if self._session is not None:
            await self._session.aclose()
            self._session = None

    async def _quick_classify_image(self, jpeg_bytes: bytes, prompt: str) -> dict[str, Any] | None:
        """Fast single-frame semantic JSON classification for async reactive cue controllers."""
        endpoint = normalize_pointing_url(self.planner_url) if self.planner_url else ""
        if not endpoint or not jpeg_bytes:
            return None
        http = self._session or self._http_client
        if http is None:
            return None
        now_t = time.monotonic()
        model_chain = [self.planner_model or "qwen3-vl:2b-instruct"] + [
            m for m in self.planner_fallback_models if m != self.planner_model
        ]
        ready = [m for m in model_chain if self._model_cooldowns.get(m, 0.0) <= now_t]
        ordered = ready if ready else model_chain
        img_uri = "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode("ascii")
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.planner_api_key:
            headers["Authorization"] = f"Bearer {self.planner_api_key}"
        for attempt_i, m in enumerate(ordered[:4]):
            payload: dict[str, Any] = {
                "model": m,
                "temperature": 0.0,
                "max_tokens": 128,
                "reasoning_effort": "none",
                "response_format": {"type": "json_object"},
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": img_uri}},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
            }
            try:
                resp, data = await asyncio.wait_for(
                    self.transport.send(http, endpoint, headers, payload),
                    timeout=3.0,
                )
                if resp.status_code == 429:
                    self._model_cooldowns[m] = time.monotonic() + 12.0
                    continue
                if resp.status_code in (500, 502, 503, 504):
                    self._model_cooldowns[m] = time.monotonic() + 8.0
                    if attempt_i < 2:
                        await asyncio.sleep(0.08)
                    continue
                if resp.is_error:
                    continue
                raw = _extract_text_from_content(data["choices"][0]["message"]["content"])
                return _extract_json_object(raw)
            except Exception as exc:
                _log.debug("ignored fallback error in chunk_planner:%d: %s", 338, exc)
                continue
        return None

    async def __aenter__(self) -> ChunkPlanner:
        """Keep a shared connection pool warm across execute calls and actor chunks."""
        if self._session is not None:
            raise RuntimeError("Planner session already open")
        self._session = self._http_client or pooled_client()
        self.actor._http_client = self._session
        # Pre-warm TLS connection to planner origin so Turn 1 never pays a cold handshake stall
        if self.planner_url and self._http_client is None:
            try:
                from urllib.parse import urlsplit

                parts = urlsplit(str(self.planner_url))
                if parts.scheme in ("http", "https") and parts.netloc:
                    await asyncio.wait_for(self._session.head(f"{parts.scheme}://{parts.netloc}/"), timeout=1.5)
            except Exception as exc:
                _log.debug("ignored fallback error in chunk_planner:%d: %s", 356, exc)
                pass
        return self

    async def __aexit__(self, *exc: object) -> None:
        session, self._session = self._session, None
        self.actor._http_client = self._http_client
        if session is not None and session is not self._http_client:
            await session.aclose()

    def _trace(self, event: str, **values: Any) -> None:
        if self.trace_fn is not None:
            self.trace_fn({"event": event, "at_ms": round(monotonic_ms(), 2), **values})

    def reset_memory(self) -> None:
        """Clear pinned structured working memory and pinned visual episodic memory."""
        self.working_memory.clear()
        self.visual_memory.clear()
        self._pending_visual_recall = None
        self._last_delivered_recall_keys = ()
        self._last_ungridded_jpeg = b""
        self._memory_goal = ""
        self._seen_audio_lines.clear()

    def _apply_memory_updates(
        self,
        plan_obj: dict[str, Any],
        *,
        source_jpeg: bytes | None = None,
    ) -> None:
        """Apply optional memory_set / memory_delete / memory_pin_crop / memory_recall updates."""
        mem_del = plan_obj.get("memory_delete")
        if isinstance(mem_del, list):
            for k in mem_del:
                if isinstance(k, bool) or k is None or isinstance(k, (dict, list)):
                    continue
                ks = normalize_key(k if isinstance(k, str) else str(k))
                if ks:
                    self.working_memory.pop(ks, None)
                    self.visual_memory.delete(ks)
        mem_unpin = plan_obj.get("memory_unpin")
        if isinstance(mem_unpin, list):
            for k in mem_unpin:
                ks = normalize_key(k)
                if ks:
                    self.visual_memory.delete(ks)
        mem_set = plan_obj.get("memory_set")
        if isinstance(mem_set, dict):
            for k, v in mem_set.items():
                ks = normalize_key(k if isinstance(k, str) else str(k))
                if not ks:
                    continue
                if v is None:
                    self.working_memory.pop(ks, None)
                elif isinstance(v, (str, int, float, bool)):
                    self.working_memory[ks] = v if not isinstance(v, str) else v[:240]
                else:
                    self.working_memory[ks] = json.dumps(v, ensure_ascii=False)[:240]
            while len(self.working_memory) > 24:
                oldest = next(iter(self.working_memory))
                self.working_memory.pop(oldest, None)

        crop_src = self._last_ungridded_jpeg if source_jpeg is None else source_jpeg
        pin_crops = plan_obj.get("memory_pin_crop")
        if isinstance(pin_crops, list) and crop_src:
            for entry in pin_crops:
                if not isinstance(entry, dict):
                    continue
                ks = normalize_key(entry.get("key"))
                if not ks:
                    continue
                box = entry.get("box")
                note = entry.get("note", "")
                note_s = note if isinstance(note, str) else ("" if note is None else str(note))
                self.visual_memory.pin_crop(ks, crop_src, box, note=note_s)

        raw_recall = plan_obj.get("memory_recall")
        if isinstance(raw_recall, list) and self.visual_memory.max_items > 0:
            recall_cap = max(12, self.visual_memory.max_items)
            req_keys: list[str] = []
            seen_recall: set[str] = set()
            for k in raw_recall:
                nk = normalize_key(k)
                if nk and nk not in seen_recall:
                    seen_recall.add(nk)
                    req_keys.append(nk)
                    if len(req_keys) >= recall_cap:
                        break
            self._pending_visual_recall = req_keys or None
        else:
            self._pending_visual_recall = None

    def _has_fresh_pending_visual_recall(self) -> bool:
        """True only when pending recall resolves to pinned items different from the previous turn's sheet."""
        if not self._pending_visual_recall or not self.visual_memory:
            return False
        resolved = tuple(it.key for it in self.visual_memory.select_items(self._pending_visual_recall))
        return bool(resolved) and resolved != self._last_delivered_recall_keys

    def _format_working_memory(self) -> str:
        if not self.working_memory:
            return ""
        return "[Pinned Working Memory]:\n" + json.dumps(self.working_memory, ensure_ascii=False)

    def _prepare_visual_memory_payload(self) -> tuple[bytes, str]:
        """Return (recall_sheet_jpeg, description_lines) for active/requested pinned visual crops."""
        if not self.visual_memory:
            self._last_delivered_recall_keys = ()
            return b"", ""
        recall_keys = self._pending_visual_recall
        selected = self.visual_memory.select_items(recall_keys)
        sheet_jpeg = self.visual_memory.compose_recall_sheet(keys=recall_keys)
        self._last_delivered_recall_keys = tuple(it.key for it in selected) if sheet_jpeg else ()
        all_desc = self.visual_memory.describe_items()
        if recall_keys:
            matched_keys = [it.key for it in selected]
            if matched_keys:
                header = f"Showing recalled crops: {', '.join(matched_keys)}"
            else:
                header = f"Requested recall keys not found ({', '.join(recall_keys)}); available crops:"
            return sheet_jpeg, f"{header}\n{all_desc}"
        return sheet_jpeg, all_desc

    def _recent_speech_onsets(self) -> list[tuple[float, float, str]]:
        """Return recent (perf_mono_ms, age_s, text) tuples from audio_source for audio-visual alignment."""
        src = self.audio_source
        if src is None or not hasattr(src, "speech_since"):
            return []
        try:
            events = [e for e in src.speech_since(0) if not getattr(e, "partial", False)]
        except Exception as exc:
            _log.debug("ignored fallback error in chunk_planner:%d: %s", 486, exc)
            return []
        if not events:
            return []
        now_mono = time.monotonic()
        now_perf_ms = monotonic_ms()
        out: list[tuple[float, float, str]] = []
        for ev in events[-8:]:
            age_s = max(0.0, now_mono - float(ev.onset))
            if age_s <= 20.0:
                out.append((now_perf_ms - age_s * 1000.0, age_s, str(ev.text)))
        return out

    def _pop_transient_strip(
        self,
        current_jpeg: bytes,
        *,
        speech_onsets: list[tuple[float, float, str]] | None = None,
    ) -> tuple[bytes, list[tuple[int, float, str]]]:
        vs = self._visual_stream
        if vs is None:
            return b"", []
        pinned = [ts for ts, _age, _txt in (speech_onsets or [])]
        max_f = 6 if self.realtime else 3
        transient = vs.pop_transient_keyframes(
            current_jpeg,
            max_frames=max_f,
            pinned_mono_ms=pinned or None,
        )
        vs.note_reference_frame(current_jpeg)
        if not transient:
            return b"", []
        now_ms = monotonic_ms()
        strip = compose_keyframe_strip(transient, now_mono_ms=now_ms, max_frames=max_f, tile_width=440)
        meta = [
            (idx + 1, max(0.0, (now_ms - kf.mono_ms) / 1000.0), kf.tag)
            for idx, kf in enumerate(transient)
        ]
        return strip, meta

    def steer(self, message: str) -> None:
        self.actor.steer(message)

    def abort(self) -> None:
        self._cancel.set()
        self.actor.abort()

    async def _preview_steps_without_acting(
        self,
        steps: list[ActorStep],
        *,
        mode: str,
        reply: str,
        region: tuple[int, int, int, int] | None,
        http: httpx.AsyncClient,
        hover_clear_timeout_s: float = 0.0,
    ) -> tuple[int, int, int, list[list[float]], list[list[float]]]:
        """Locate targets and draw Glass HUD highlights/arrows/cards with ZERO mouse/keyboard mutations."""
        targets: list[str] = []
        for st in steps:
            if st.kind in ("click", "select_option", "track_object") and st.target and st.target.strip().lower() not in ("@auto", "auto"):
                targets.append(st.target)
            elif st.kind == "click_many":
                targets.extend(st.targets)
            elif st.kind in ("fill_many", "fill_cells"):
                targets.extend(lbl for lbl, _ in st.fields)
            elif st.kind == "drag":
                if st.target:
                    targets.append(st.target)
                if st.drag_to:
                    targets.append(st.drag_to)
            elif st.kind == "drag_many":
                for src_lbl, dst_lbl in st.drags:
                    targets.extend([src_lbl, dst_lbl])
            elif st.kind == "annotate" and self.overlay is not None and st.card_rect is not None:
                await self.overlay.card(*st.card_rect, st.text)

        ocr_hits = 0
        vlm_calls = 0
        kv_hits = 0
        drawn_boxes: list[list[float]] = []
        drawn_arrows: list[list[float]] = []
        if targets:
            jpeg = await self.actor._capture_masked(region=region)
            res_list, ocr_hits, vlm_calls, kv_hits = await self.actor._locate_batch(
                jpeg, targets, http, region=region,
            )
            if self.overlay is not None:
                color = "amber" if mode == "dry_run" else "cyan"
                first_box: tuple[float, float, float, float] | None = None
                for lbl, r in zip(targets, res_list, strict=True):
                    if r is not None and r.status == "found":
                        sbox = self.actor._bbox_to_screen(r.bbox, region)
                        if sbox is not None:
                            drawn_boxes.append([sbox[0], sbox[1], sbox[2], sbox[3]])
                            if first_box is None:
                                first_box = sbox
                            prefix = "DRY-RUN" if mode == "dry_run" else "GUIDE"
                            await self.overlay.box(*sbox, color=color, label=f"{prefix}: {lbl}")
                        if r.point is not None:
                            sx, sy = self.actor._norm_to_screen(r.point, region)
                            await self.overlay.cursor(sx, sy)
                if mode == "guide" and first_box is not None:
                    cx = max(20.0, min(self.actor.display_size[0] - 360.0, first_box[2] + 36.0))
                    cy = max(60.0, min(self.actor.display_size[1] - 120.0, first_box[1]))
                    if reply:
                        await self.overlay.card(cx, cy, 340, 92, reply)
                    # OpenAI-Seatbox-style directional pointer arrow from callout to target box
                    ax1 = cx - 6.0 if cx > first_box[2] else cx + 346.0
                    ay1 = cy + 28.0
                    ax2 = first_box[2] + 4.0 if cx > first_box[2] else first_box[0] - 4.0
                    ay2 = 0.5 * (first_box[1] + first_box[3])
                    drawn_arrows.append([ax1, ay1, ax2, ay2])
                    if hasattr(self.overlay, "arrow"):
                        await self.overlay.arrow(ax1, ay1, ax2, ay2, color="white")

        if self.overlay is not None:
            label = f"Dry-run ({len(steps)} steps, 0 clicks)" if mode == "dry_run" else f"Guide: {reply or 'highlighted'}"
            await self.overlay.status("done", label)

        # Guide-mode hover-to-clear ergonomics (DeskDive #211): clear boxes once user points inside a box
        if mode == "guide" and hover_clear_timeout_s > 0 and drawn_boxes and self.overlay is not None:
            await self.watch_guide_hover_clear(drawn_boxes, timeout_s=hover_clear_timeout_s)

        return ocr_hits, vlm_calls, kv_hits, drawn_boxes, drawn_arrows

    async def watch_guide_hover_clear(
        self,
        boxes: list[list[float]],
        *,
        timeout_s: float = 8.0,
        poll_interval_s: float = 0.08,
    ) -> bool:
        """Auto-clear guide overlay once the user moves their pointer inside any highlighted box (DeskDive #211)."""
        hypr = getattr(self.client, "hypr", None)
        if not boxes or self.overlay is None or hypr is None or not getattr(hypr, "available", False):
            return False
        deadline = asyncio.get_running_loop().time() + max(0.1, float(timeout_s))
        while asyncio.get_running_loop().time() < deadline:
            if self.actor._check_external_abort():
                await self.overlay.clear()
                return True
            pos = hypr.cursor_pos()
            if pos is not None:
                px, py = float(pos[0]), float(pos[1])
                if any(b[0] <= px <= b[2] and b[1] <= py <= b[3] for b in boxes):
                    await self.overlay.clear()
                    return True
            await asyncio.sleep(max(0.02, poll_interval_s))
        return False

    async def _collect_context_digest(self, region: tuple[int, int, int, int] | None) -> str:
        """Optionally collect compact structured CDP/AT-SPI context for the planner (capped to 1800 chars)."""
        fn = self.context_digest_fn
        if fn is None:
            return ""
        try:
            res = fn(region)
            if asyncio.iscoroutine(res):
                res = await res
            txt = str(res or "").strip()
            return txt[:1800]
        except Exception as exc:
            _log.debug("ignored fallback error in chunk_planner:%d: %s", 648, exc)
            return ""

    async def _collect_audio_context(self) -> str:
        """Optionally collect recent live desktop/seat audio transcript (capped to 1200 chars)."""
        fn = self.audio_context_fn
        if fn is None:
            return ""
        try:
            res = fn()
            if asyncio.iscoroutine(res):
                res = await res
            txt = str(res or "").strip()
            return txt[:1200]
        except Exception as exc:
            _log.debug("ignored fallback error in chunk_planner:%d: %s", 662, exc)
            return ""

    def _render_app_memory_block(self, goal: str, *, digest: str = "") -> str:
        """Render optional bounded AppMemoryStore hint block (<250 tokens)."""
        if self.app_memory is None:
            return ""
        try:
            app_class = self._infer_app_class(digest)
            return str(
                self.app_memory.render_memory_block(
                    app_class=app_class,
                    query=goal,
                    max_tokens=200,
                )
                or ""
            )
        except Exception as exc:
            _log.debug("ignored fallback error in chunk_planner:%d: %s", 679, exc)
            return ""

    @staticmethod
    def _infer_app_class(digest: str) -> str:
        for line in (digest or "").splitlines():
            low = line.lower()
            if "window:" in low or "app:" in low or "class:" in low:
                _, _, rhs = line.partition(":")
                tok = rhs.strip().split()[0] if rhs.strip() else ""
                if tok:
                    return tok.lower()[:48]
        return ""

    async def _plan_chunk_with_cli(
        self,
        cli_name: str,
        cli_path: str,
        goal: str,
        *,
        mode: str,
        region: tuple[int, int, int, int] | None,
        history: list[str],
        digest: str = "",
        reflection_hint: str = "",
    ) -> tuple[dict[str, Any] | None, str, bool]:
        """Zero-API-key planner delegating to local authenticated claude/codex/opencode/agy CLI (DeskDive #307)."""
        raw_jpeg = await self.actor._capture_masked(region=region)
        self._last_ungridded_jpeg = raw_jpeg
        strip_jpeg, _strip_meta = self._pop_transient_strip(raw_jpeg, speech_onsets=self._recent_speech_onsets())
        recall_jpeg, visual_mem_txt = self._prepare_visual_memory_payload()
        use_grid = (
            self.coordinate_grid is True
            or (self.coordinate_grid == "auto" and self.context_digest_fn is None)
        )
        jpeg = draw_coordinate_grid(raw_jpeg) if use_grid else raw_jpeg
        hist_txt = "\n".join(f"- {h}" for h in history[-8:]) if history else "(none)"
        img_path = ""
        strip_path = ""
        recall_path = ""
        try:
            with tempfile.NamedTemporaryFile(prefix="seatbox-plan-", suffix=".jpg", delete=False) as tf:
                img_path = tf.name
                tf.write(jpeg)
            if strip_jpeg:
                with tempfile.NamedTemporaryFile(prefix="seatbox-strip-", suffix=".jpg", delete=False) as sf:
                    strip_path = sf.name
                    sf.write(strip_jpeg)
            if recall_jpeg:
                with tempfile.NamedTemporaryFile(prefix="seatbox-recall-", suffix=".jpg", delete=False) as rf:
                    recall_path = rf.name
                    rf.write(recall_jpeg)
            mem_txt = self._format_working_memory()
            system_prompt, addenda_names = self._resolve_system_prompt(goal=goal, mode=mode, digest=digest)
            turn_parts = [
                f"Mode: {mode}\nGoal: {goal}",
                f"Previous rounds:\n{hist_txt}",
            ]
            if mem_txt:
                turn_parts.append(mem_txt)
            if visual_mem_txt:
                if recall_path:
                    turn_parts.append(f"[Pinned Visual Memory] (contact sheet path: {recall_path}):\n{visual_mem_txt}")
                else:
                    turn_parts.append(f"[Pinned Visual Memory]:\n{visual_mem_txt}")
            if strip_path:
                turn_parts.append(
                    f"Recent transient screen changes strip path: {strip_path}\n"
                    "(Shows brief flash reveals/overlays captured T-X.Xs before the current screen while the previous turn ran.)"
                )
            if digest:
                turn_parts.append(f"Structured UI digest:\n{digest}")
            app_mem_txt = self._render_app_memory_block(goal, digest=digest)
            if app_mem_txt:
                turn_parts.append(app_mem_txt)
            if reflection_hint:
                turn_parts.append(f"Reflection note: {reflection_hint}")
            turn_parts.append("Inspect the attached screenshot(s) and return ONLY the JSON object.")

            # Phase 1: Warm persistent BYOS CLI session (0ms cold start, cli_isolation, streaming deltas, token/turn rollover)
            can_use_warm = (
                self.warm_cli
                and cli_name in WARM_PROVIDER_ORDER
                and (self._warm_pool is not None or (bool(cli_path) and Path(cli_path).is_file()))
            )
            if can_use_warm:
                try:
                    pool = self._warm_pool or get_warm_provider_pool(isolated=self.cli_isolation)
                    if self.session_store is not None and pool.session_store is None:
                        pool.session_store = self.session_store
                    if self.profile_store is not None and pool.profile_store is None:
                        pool.profile_store = self.profile_store
                    if self.profile_name:
                        pool.set_profile(self.profile_name)
                    img_list = [p for p in (img_path, strip_path, recall_path) if p]
                    steps_parser = StepsFirstActionParser()
                    stall_guard = ThinkingStallGuard(effort=str(self.reasoning_effort or "low"))
                    t_turn = monotonic_ms()
                    first_action_ms = 0.0

                    async def _on_delta(delta: TurnDelta) -> None:
                        nonlocal first_action_ms
                        if delta.kind == "thought":
                            if self.thought_speculator is not None:
                                await self._handle_thought_speculation(delta.text, digest)
                            if stall_guard.observe("thought", delta.text):
                                await pool.cancel_active(cli_name)
                                raise ThinkingStallError(
                                    f"ThinkingStall ({stall_guard.thinking_ms:.0f}ms) on {cli_name}"
                                )
                        else:
                            stall_guard.observe("text", delta.text)
                            emitted = steps_parser.feed(delta.text)
                            if emitted and first_action_ms == 0.0:
                                first_action_ms = round(monotonic_ms() - t_turn, 2)

                    warm_res = await pool.send_turn(
                        cli_name,
                        WarmTurnRequest(
                            prompt="\n\n".join(turn_parts),
                            system_prompt=system_prompt,
                            image_paths=img_list,
                            model=self.planner_model,
                            effort=str(self.reasoning_effort or "low"),
                            new_session=(not history),
                            codex_fast=self.codex_fast,
                            timeout_s=60.0,
                        ),
                        executable=cli_path,
                        on_delta=_on_delta,
                        turn_summary_hint=goal[:120],
                        session_id=self.session_id or None,
                        goal_hint=goal[:200],
                    )
                    self._last_warm_meta = {
                        "warm_cli_hit": warm_res.warm_session_hit,
                        "compaction_rollover_ms": warm_res.rollover_ms,
                        "thinking_ms": warm_res.thinking_ms,
                        "first_action_ms": first_action_ms or warm_res.first_token_ms,
                        "prompt_addenda": addenda_names,
                        "context_ratio": warm_res.context_ratio,
                        "context_used_tokens": warm_res.context_used_tokens,
                        "context_window_tokens": warm_res.context_window_tokens,
                    }
                    parsed = _extract_json_object(warm_res.text)
                    if parsed is not None:
                        return parsed, "", bool(strip_jpeg)
                except ThinkingStallError as exc:
                    return None, f"thinking_stall:{cli_name}:{exc}", bool(strip_jpeg)
                except Exception as exc:
                    _log.debug("ignored fallback error in chunk_planner:%d: %s", 828, exc)
                    # Cleanly fall back to legacy one-shot CLI invocation if warm transport unavailable
                    pass

            parts = [
                system_prompt,
                f"Screen screenshot path: {img_path}",
                *turn_parts,
            ]
            prompt = "\n\n".join(parts)
            fallback_cmd: list[str] | None = None
            if cli_name == "claude":
                cmd = [cli_path, "-p", prompt, "--output-format", "text"]
            elif cli_name == "codex":
                img_args = ["-i", img_path]
                if strip_path:
                    img_args += ["-i", strip_path]
                if recall_path:
                    img_args += ["-i", recall_path]
                fallback_cmd = [
                    cli_path,
                    "exec",
                    "--skip-git-repo-check",
                    "--ephemeral",
                    "-s",
                    "read-only",
                    *img_args,
                    "--",
                    prompt,
                ]
                cmd = [
                    cli_path,
                    "exec",
                    "--skip-git-repo-check",
                    "--ephemeral",
                    "-s",
                    "read-only",
                    *img_args,
                    "--ignore-user-config",
                    "--ignore-rules",
                    "--effort",
                    "low",
                    "--no-read-memories",
                    "--no-subagents",
                    "--disable",
                    "hooks",
                    "--web-search",
                    "disabled",
                    "-C",
                    str(Path(img_path).parent),
                    "--",
                    prompt,
                ]
            elif cli_name == "agy":
                cmd = [
                    cli_path,
                    "-p",
                    prompt,
                    "--output-format",
                    "text",
                    "--effort",
                    "low",
                    "--disable-slash-commands",
                    "--add-dir",
                    str(Path(img_path).parent),
                ]
            else:
                cmd = [cli_path, "run", prompt]
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=60.0)
            raw = stdout.decode("utf-8", errors="replace").strip()
            err_raw = stderr.decode("utf-8", errors="replace").strip()
            if proc.returncode != 0 and not raw and fallback_cmd is not None and "unexpected argument" in err_raw.lower():
                proc = await asyncio.create_subprocess_exec(
                    *fallback_cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=60.0)
                raw = stdout.decode("utf-8", errors="replace").strip()
                err_raw = stderr.decode("utf-8", errors="replace").strip()
            if proc.returncode != 0 and not raw:
                err_s = err_raw[:160]
                return None, f"cli_planner_failed:{cli_name}:{err_s}", bool(strip_jpeg)
            parsed = _extract_json_object(raw)
            if parsed is None:
                return None, f"cli_planner_invalid_json:{cli_name}:{raw[:120]}", bool(strip_jpeg)
            return parsed, "", bool(strip_jpeg)
        except Exception as exc:
            return None, f"cli_planner_error:{cli_name}:{type(exc).__name__}:{exc}", bool(strip_jpeg)
        finally:
            for p in (img_path, strip_path, recall_path):
                if p:
                    with contextlib.suppress(OSError):
                        os.unlink(p)

    async def _plan_chunk_with_llm(
        self,
        goal: str,
        *,
        mode: str,
        region: tuple[int, int, int, int] | None,
        history: list[str],
        http: httpx.AsyncClient,
        messages: list[dict[str, Any]] | None = None,
        round_num: int = 1,
        last_feedback: str = "",
        reflection_hint: str = "",
    ) -> tuple[dict[str, Any] | None, str, str, int, int, bool]:
        digest = await self._collect_context_digest(region)
        dsp = getattr(self.audio_source, "dsp", None)
        if dsp is not None:
            digest = (digest + "\n" + dsp.summary()).strip()
        audio_txt = await self._collect_audio_context()
        if audio_txt:
            all_lines = [ln.strip() for ln in audio_txt.splitlines() if ln.strip()]
            new_lines = [ln for ln in all_lines if ln not in self._seen_audio_lines]
            self._seen_audio_lines.update(all_lines)
            if len(self._seen_audio_lines) > 256:
                self._seen_audio_lines = set(all_lines)
            if new_lines:
                audio_block = (
                    "[NEW SPOKEN INSTRUCTION — ACT IMMEDIATELY]:\n"
                    + "\n".join(new_lines)
                    + "\n[Live Audio Transcript]:\n"
                    + audio_txt
                )
            else:
                audio_block = f"[Live Audio Transcript]:\n{audio_txt}"
            digest = f"{digest}\n{audio_block}".strip() if digest else audio_block
        endpoint = normalize_pointing_url(self.planner_url) if self.planner_url else ""
        if not endpoint:
            cli_hit = detect_cli_planner(self.planner_cli)
            if cli_hit is not None:
                obj, err, had_strip = await self._plan_chunk_with_cli(
                    cli_hit[0], cli_hit[1], goal,
                    mode=mode, region=region, history=history,
                    digest=digest, reflection_hint=reflection_hint,
                )
                return obj, err, "cli_planner", 0, 0, had_strip
            return None, "no_planner_configured: set SEATBOX_API_BASE + SEATBOX_MODEL or SEATBOX_PLANNER_CLI=auto", "chunk_planner", 0, 0, False
        model = self.planner_model or "qwen3-vl:2b-instruct"
        raw_jpeg = await self.actor._capture_masked(region=region)
        self._last_ungridded_jpeg = raw_jpeg
        speech_onsets = self._recent_speech_onsets()
        strip_jpeg, strip_meta = self._pop_transient_strip(raw_jpeg, speech_onsets=speech_onsets)
        recall_jpeg, visual_mem_txt = self._prepare_visual_memory_payload()
        self._trace("observation", jpeg=raw_jpeg, strip=strip_jpeg)
        if strip_meta and speech_onsets:
            # Align each recent utterance with the nearest numbered tile in the attached strip
            align_lines: list[str] = []
            for _ts, age_s, txt in speech_onsets[-4:]:
                best_idx, best_age, _tag = min(strip_meta, key=lambda m: abs(m[1] - age_s))
                if abs(best_age - age_s) <= 4.5:
                    align_lines.append(f'T-{age_s:.1f}s (onset at strip #{best_idx}): "{txt}"')
            if align_lines:
                align_block = "[Audio-Visual Timeline Alignment]:\n" + "\n".join(align_lines)
                digest = f"{digest}\n{align_block}".strip() if digest else align_block
        use_grid = (
            self.coordinate_grid is True
            or (self.coordinate_grid == "auto" and self.context_digest_fn is None)
        )
        jpeg = draw_coordinate_grid(raw_jpeg) if use_grid else raw_jpeg
        img_uri = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
        strip_uri = (
            "data:image/jpeg;base64," + base64.b64encode(strip_jpeg).decode("ascii")
            if strip_jpeg
            else ""
        )
        recall_uri = (
            "data:image/jpeg;base64," + base64.b64encode(recall_jpeg).decode("ascii")
            if recall_jpeg
            else ""
        )
        recall_img_num = 3 if strip_uri else 2
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.planner_api_key:
            headers["Authorization"] = f"Bearer {self.planner_api_key}"

        mem_txt = self._format_working_memory()
        app_mem_txt = self._render_app_memory_block(goal, digest=digest)
        if app_mem_txt:
            mem_txt = f"{mem_txt}\n\n{app_mem_txt}".strip() if mem_txt else app_mem_txt
        system, addenda_names = self._resolve_system_prompt(goal=goal, mode=mode, digest=digest)
        self._last_warm_meta["prompt_addenda"] = addenda_names
        use_prefix = self.conversation_mode == "prefix_cache" and messages is not None
        appended_user = False
        if use_prefix:
            assert messages is not None
            if not messages:
                messages.append({"role": "system", "content": system})
            turn_lines = [f"Round {round_num} | Mode: {mode}"]
            if round_num == 1:
                turn_lines.append(f"Goal: {goal}")
                if self.realtime and self.profile == "realtime":
                    turn_lines.append(_TURN1_STRATEGY_CHECKLIST)
            if mem_txt:
                turn_lines.append(mem_txt)
            if visual_mem_txt:
                if recall_uri:
                    turn_lines.append(
                        f"[Pinned Visual Memory] (contact sheet attached as image {recall_img_num}):\n{visual_mem_txt}"
                    )
                else:
                    turn_lines.append(f"[Pinned Visual Memory]:\n{visual_mem_txt}")
            if last_feedback:
                turn_lines.append(f"Previous round outcome: {last_feedback}")
            if strip_uri:
                turn_lines.append(
                    "[Transient screen changes strip attached as image 2: shows brief flash reveals/overlays that appeared T-X.Xs before the current screenshot.]"
                )
            if digest:
                turn_lines.append(f"Structured UI digest:\n{digest}")
            if reflection_hint:
                turn_lines.append(f"[Reflect] {reflection_hint}")
            turn_lines.append("Return ONLY valid JSON for the next chunk.")
            user_content: list[dict[str, Any]] = [{"type": "image_url", "image_url": {"url": img_uri}}]
            if strip_uri:
                user_content.append({"type": "image_url", "image_url": {"url": strip_uri}})
            if recall_uri:
                user_content.append({"type": "image_url", "image_url": {"url": recall_uri}})
            user_content.append({"type": "text", "text": "\n".join(turn_lines)})
            messages.append({"role": "user", "content": user_content})
            appended_user = True
            outbound_messages = prune_prefix_messages(
                messages,
                max_in_prefix_images=self.max_in_prefix_images,
                max_prefix_turns=self.max_prefix_turns,
            )
        else:
            hist_txt = "\n".join(f"- {h}" for h in history[-4:]) if history else "(none)"
            parts = [f"Mode: {mode}", f"Goal: {goal}", f"Previous rounds:\n{hist_txt}"]
            if mem_txt:
                parts.append(mem_txt)
            if visual_mem_txt:
                if recall_uri:
                    parts.append(
                        f"[Pinned Visual Memory] (contact sheet attached as image {recall_img_num}):\n{visual_mem_txt}"
                    )
                else:
                    parts.append(f"[Pinned Visual Memory]:\n{visual_mem_txt}")
            if strip_uri:
                parts.append(
                    "[Transient screen changes strip attached as image 2: shows brief flash reveals/overlays captured T-X.Xs before the current screen.]"
                )
            if digest:
                parts.append(f"Structured UI digest:\n{digest}")
            if reflection_hint:
                parts.append(f"[Reflect] {reflection_hint}")
            parts.append("Return JSON now.")
            st_content: list[dict[str, Any]] = [{"type": "image_url", "image_url": {"url": img_uri}}]
            if strip_uri:
                st_content.append({"type": "image_url", "image_url": {"url": strip_uri}})
            if recall_uri:
                st_content.append({"type": "image_url", "image_url": {"url": recall_uri}})
            st_content.append({"type": "text", "text": "\n".join(parts)})
            outbound_messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": st_content},
            ]

        def _rollback_dangling_user() -> None:
            nonlocal appended_user
            if appended_user and messages is not None and messages and messages[-1].get("role") == "user":
                messages.pop()
                appended_user = False

        total_ptoks = 0
        total_ctoks = 0
        recovered_400 = False
        now_t = time.monotonic()
        model_chain = [model] + [m for m in self.planner_fallback_models if m != model]
        # Prefer models not currently in 429 cooldown, while keeping primary as final fallback
        ready_models = [m for m in model_chain if self._model_cooldowns.get(m, 0.0) <= now_t]
        ordered_models = ready_models + [m for m in model_chain if m not in ready_models]
        eff_reasoning = self.reasoning_effort
        if eff_reasoning == "adaptive":
            eff_reasoning = "low" if (round_num <= 1 or bool(reflection_hint)) else "none"
        for attempt in range(2):
            model_idx = 0
            payload: dict[str, Any] = {
                "model": ordered_models[0],
                "temperature": 0.0,
                "max_tokens": 1024 if self.realtime else 4096,
                "messages": outbound_messages,
            }
            if eff_reasoning and self._supports_reasoning_effort:
                payload["reasoning_effort"] = eff_reasoning
            if self.json_mode and self._supports_json_mode:
                payload["response_format"] = {"type": "json_object"}
            try:
                resp: httpx.Response | None = None
                for http_try in range(5):
                    try:
                        resp, data = await self.transport.send(http, endpoint, headers, payload)
                    finally:
                        self._trace("request", **self.transport.last)
                    if resp.status_code in (429, 502, 503, 504) and http_try < 4:
                        if resp.status_code == 429:
                            ra_hdr = resp.headers.get("retry-after", "").strip()
                            try:
                                cd = min(30.0, max(8.0, float(ra_hdr))) if ra_hdr else 12.0
                            except ValueError:
                                cd = 12.0
                            self._model_cooldowns[payload["model"]] = time.monotonic() + cd
                        if model_idx + 1 < len(ordered_models):
                            model_idx += 1
                            payload["model"] = ordered_models[model_idx]
                            continue
                        if self.realtime:
                            if resp.status_code == 429 or http_try >= 1:
                                resp.raise_for_status()
                            await asyncio.sleep(0.35)
                            continue
                        ra = resp.headers.get("retry-after", "").strip()
                        try:
                            wait_s = min(15.0, max(1.0, float(ra))) if ra else min(10.0, 1.5 * (2 ** http_try))
                        except ValueError:
                            wait_s = min(10.0, 1.5 * (2 ** http_try))
                        await asyncio.sleep(wait_s)
                        continue
                    if resp.status_code == 400 and (
                        "reasoning_effort" in payload or "response_format" in payload
                    ):
                        # Strip optional latency/JSON params if upstream rejects them and retry immediately
                        if "reasoning_effort" in payload:
                            payload.pop("reasoning_effort", None)
                            self._supports_reasoning_effort = False
                        if "response_format" in payload:
                            payload.pop("response_format", None)
                            self._supports_json_mode = False
                        continue
                    if (
                        resp.status_code == 400
                        and not recovered_400
                        and use_prefix
                        and messages is not None
                        and len(outbound_messages) > 2
                    ):
                        # Upstream rejected long/multimodal prefix -> compact aggressively and retry once
                        recovered_400 = True
                        outbound_messages = prune_prefix_messages(
                            messages,
                            max_in_prefix_images=1,
                            max_prefix_turns=3,
                            flatten_text_only=True,
                        )
                        payload["messages"] = outbound_messages
                        continue
                    resp.raise_for_status()
                    break
                assert resp is not None
                resp.raise_for_status()
                ptoks, ctoks = extract_prompt_cache_usage(data)
                total_ptoks += ptoks
                total_ctoks += ctoks
                raw = _extract_text_from_content(data["choices"][0]["message"]["content"])
                parsed = _extract_json_object(raw)
                if parsed is not None:
                    if use_prefix and messages is not None:
                        messages.append({"role": "assistant", "content": raw})
                        appended_user = False
                        _compact_prefix_history(messages, max_in_prefix_images=self.max_in_prefix_images)
                    return parsed, "", "chunk_planner", total_ptoks, total_ctoks, bool(strip_jpeg)
                # Resilient 1-retry repair on malformed JSON (MiniSeatbox #95)
                if attempt == 0:
                    repair_msgs = list(outbound_messages) + [
                        {"role": "assistant", "content": raw},
                        {
                            "role": "user",
                            "content": 'Your reply was not valid JSON. Return ONLY a JSON object with keys "done", "reply", and "steps".',
                        },
                    ]
                    outbound_messages = repair_msgs
                    continue
                _rollback_dangling_user()
                return None, f"planner_invalid_json:{raw[:120]}", "chunk_planner", total_ptoks, total_ctoks, bool(strip_jpeg)
            except asyncio.CancelledError:
                _rollback_dangling_user()
                raise
            except Exception as exc:
                _rollback_dangling_user()
                status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else ""
                return None, f"planner_error:{type(exc).__name__}:{status}", "chunk_planner", total_ptoks, total_ctoks, bool(strip_jpeg)
        _rollback_dangling_user()
        return None, "planner_invalid_json:empty", "chunk_planner", total_ptoks, total_ctoks, bool(strip_jpeg)

    async def execute(
        self,
        instruction: str,
        *,
        mode: str = "live",  # "live" | "dry_run" | "guide"
        region: tuple[int, int, int, int] | None = None,
        max_rounds: int = 16,
        hover_clear_timeout_s: float = 0.0,
    ) -> DoResult:
        """Execute any natural-language instruction via Tier-0 1ms grammar -> Tier-1 Split-Brain ChunkPlanner."""
        t0 = monotonic_ms()
        eff_mode = mode if mode in ("live", "dry_run", "guide") else "live"
        self._cancel.clear()
        own_http = self._session is None and self._http_client is None
        http = self._session or self._http_client or pooled_client()
        self.actor._http_client = http
        try:
            # Tier 0: <1 ms deterministic instant command grammar (ZERO LLM calls, £0)
            plan = self.instant.parse(instruction, region=region)
            if plan.matched:
                described = describe_plan(plan)
                if eff_mode in ("dry_run", "guide"):
                    ocr_h, vlm_c, kv_h, g_boxes, g_arrows = await self._preview_steps_without_acting(
                        plan.steps, mode=eff_mode, reply=plan.summary, region=region, http=http,
                        hover_clear_timeout_s=hover_clear_timeout_s,
                    )
                    return DoResult(
                        ok=True,
                        status="dry_run" if eff_mode == "dry_run" else "guided",
                        mode=eff_mode,
                        route="instant_local",
                        reply=plan.summary,
                        total_ms=round(monotonic_ms() - t0, 2),
                        planner_calls=0,
                        clicks_executed=0,
                        fast_ocr_hits=ocr_h,
                        vlm_calls=vlm_c,
                        kv_cache_hits=kv_h,
                        conversation_mode=self.conversation_mode,
                        planned_steps=described,
                        guide_boxes=g_boxes,
                        guide_arrows=g_arrows,
                    )

                if plan.focus_target:
                    hypr = getattr(self.client, "hypr", None)
                    if hypr is not None and hypr.available:
                        win = hypr.find_window(window=plan.focus_target)
                        if not win:
                            return DoResult(
                                ok=False,
                                status="error",
                                mode=eff_mode,
                                route="instant_local",
                                error=f"window_not_found:{plan.focus_target}",
                                total_ms=round(monotonic_ms() - t0, 2),
                                conversation_mode=self.conversation_mode,
                                planned_steps=described,
                            )
                        hypr.focus_window(address=win.get("address"))
                        if self.overlay is not None:
                            await self.overlay.status("done", f"Focused {win.get('class') or plan.focus_target}")
                        return DoResult(
                            ok=True,
                            status="completed",
                            mode=eff_mode,
                            route="instant_local",
                            reply=f"Focused {win.get('title') or plan.focus_target}",
                            total_ms=round(monotonic_ms() - t0, 2),
                            conversation_mode=self.conversation_mode,
                            planned_steps=described,
                        )
                    return DoResult(
                        ok=False,
                        status="unavailable",
                        mode=eff_mode,
                        route="instant_local",
                        error="hyprland_ipc_unavailable",
                        total_ms=round(monotonic_ms() - t0, 2),
                        conversation_mode=self.conversation_mode,
                        planned_steps=described,
                    )

                res: ActorRunResult = await self.actor.run_chunk(plan.steps)
                return DoResult(
                    ok=res.ok,
                    status=res.status,
                    mode=eff_mode,
                    route="instant_local",
                    reply=plan.summary,
                    total_ms=round(monotonic_ms() - t0, 2),
                    planner_calls=0,
                    clicks_executed=res.clicks_executed,
                    fast_ocr_hits=res.fast_ocr_hits,
                    vlm_calls=res.vlm_calls,
                    kv_cache_hits=res.kv_cache_hits,
                    conversation_mode=self.conversation_mode,
                    planned_steps=described,
                    review_prompt=res.review_prompt,
                    takeover=res.takeover,
                    effect_warnings=res.effect_warnings,
                )

            # Tier 1: Split-brain multi-step chunk planner (prefix_cache rolling context + smart reflection)
            if self._memory_goal and self._memory_goal != instruction:
                self.reset_memory()
            self._memory_goal = instruction
            self.actor._active_goal = instruction

            if self.enable_visual_stream and hasattr(self.client, "capture"):
                self._visual_stream = VisualEventStream(
                    self.client,
                    overlay=self.overlay,
                    region=self.actor._resolve_effective_region(region),
                    mask_fn=self.actor._apply_privacy_mask,
                )
                await self._visual_stream.start()

            history: list[str] = []
            conv_messages: list[dict[str, Any]] = []
            total_clicks = 0
            total_ocr = 0
            total_vlm = 0
            total_kv = 0
            total_ptoks = 0
            total_ctoks = 0
            planner_calls = 0
            rounds_exec = 0
            reflect_triggers = 0
            transient_strips = 0
            stall_count = 0
            last_step_sig = ""
            last_feedback = ""
            pending_reflect = ""
            all_planned: list[dict[str, Any]] = []
            all_warnings: list[dict[str, Any]] = []
            last_reply = ""
            route_used = "chunk_planner"

            def _hit_rate() -> float:
                return round(total_ctoks / total_ptoks, 4) if total_ptoks > 0 else 0.0

            def _sync_telemetry() -> None:
                self.last_telemetry = {
                    "route": route_used,
                    "planner_calls": planner_calls,
                    "rounds_executed": rounds_exec,
                    "clicks_executed": total_clicks,
                    "fast_ocr_hits": total_ocr,
                    "vlm_calls": total_vlm,
                    "kv_cache_hits": total_kv,
                    "prompt_tokens": total_ptoks,
                    "cached_prompt_tokens": total_ctoks,
                    "kv_cache_hit_rate": _hit_rate(),
                    "reflection_triggers": reflect_triggers,
                    "transient_strips_attached": transient_strips,
                    "working_memory_keys": len(self.working_memory),
                    "visual_memory_keys": len(self.visual_memory),
                    "conversation_mode": self.conversation_mode,
                    "planned_steps_count": len(all_planned),
                }

            for rnd in range(1, max(1, max_rounds) + 1):
                rounds_exec = rnd
                if self.overlay is not None:
                    await self.overlay.status("working", f"Planning chunk {rnd}: {instruction[:48]}")
                if self._visual_stream is not None:
                    self._visual_stream.resume()
                turn_start = monotonic_ms()
                plan_obj, err, route_used, ptoks, ctoks, had_strip = await self._plan_chunk_with_llm(
                    instruction,
                    mode=eff_mode,
                    region=region,
                    history=history,
                    http=http,
                    messages=conv_messages if self.conversation_mode == "prefix_cache" else None,
                    round_num=rnd,
                    last_feedback=last_feedback,
                    reflection_hint=pending_reflect,
                )
                pending_reflect = ""
                planner_calls += 1
                total_ptoks += ptoks
                total_ctoks += ctoks
                if had_strip:
                    transient_strips += 1
                _sync_telemetry()
                self._trace("plan", latency_ms=round(monotonic_ms() - turn_start, 2),
                            round=rnd, route=route_used, ok=plan_obj is not None,
                            kinds=[str(s.get("kind", "")) for s in ((plan_obj or {}).get("steps") or []) if isinstance(s, dict)])
                if self._cancel.is_set():
                    return DoResult(ok=False, status="aborted", mode=eff_mode, route=route_used,
                                    total_ms=round(monotonic_ms() - t0, 2))
                if plan_obj is None:
                    return DoResult(
                        ok=False,
                        status="unavailable" if err.startswith("no_planner_configured") else "error",
                        mode=eff_mode,
                        route=route_used,
                        total_ms=round(monotonic_ms() - t0, 2),
                        planner_calls=planner_calls,
                        clicks_executed=total_clicks,
                        fast_ocr_hits=total_ocr,
                        vlm_calls=total_vlm,
                        kv_cache_hits=total_kv,
                        conversation_mode=self.conversation_mode,
                        rounds_executed=rounds_exec,
                        prompt_tokens=total_ptoks,
                        cached_prompt_tokens=total_ctoks,
                        kv_cache_hit_rate=_hit_rate(),
                        warm_cli_hit=bool(self._last_warm_meta.get("warm_cli_hit", False)),
                        compaction_rollover_ms=float(self._last_warm_meta.get("compaction_rollover_ms", 0.0)),
                        thinking_ms=float(self._last_warm_meta.get("thinking_ms", 0.0)),
                        first_action_ms=float(self._last_warm_meta.get("first_action_ms", 0.0)),
                        prompt_addenda=list(self._last_warm_meta.get("prompt_addenda") or []),
                        reflection_triggers=reflect_triggers,
                        transient_strips_attached=transient_strips,
                        working_memory=dict(self.working_memory),
                        planned_steps=all_planned,
                        effect_warnings=all_warnings,
                        error=err,
                    )

                self._apply_memory_updates(plan_obj, source_jpeg=self._last_ungridded_jpeg)
                _sync_telemetry()
                last_reply = str(plan_obj.get("reply") or "")
                raw_steps = plan_obj.get("steps") if isinstance(plan_obj.get("steps"), list) else []
                try:
                    steps = _parse_steps_list(raw_steps, region)
                except (TypeError, ValueError, OverflowError):
                    last_feedback = "Invalid action fields. Check numeric types and required parameters."
                    continue
                all_planned.extend(s for s in raw_steps if isinstance(s, dict))

                if bool(plan_obj.get("done")) and not steps:
                    if self.overlay is not None:
                        await self.overlay.status("done", last_reply or "Done")
                    return DoResult(
                        ok=True,
                        status="completed" if eff_mode == "live" else ("dry_run" if eff_mode == "dry_run" else "guided"),
                        mode=eff_mode,
                        route=route_used,
                        reply=last_reply,
                        total_ms=round(monotonic_ms() - t0, 2),
                        planner_calls=planner_calls,
                        clicks_executed=total_clicks,
                        fast_ocr_hits=total_ocr,
                        vlm_calls=total_vlm,
                        kv_cache_hits=total_kv,
                        conversation_mode=self.conversation_mode,
                        rounds_executed=rounds_exec,
                        prompt_tokens=total_ptoks,
                        cached_prompt_tokens=total_ctoks,
                        kv_cache_hit_rate=_hit_rate(),
                        warm_cli_hit=bool(self._last_warm_meta.get("warm_cli_hit", False)),
                        compaction_rollover_ms=float(self._last_warm_meta.get("compaction_rollover_ms", 0.0)),
                        thinking_ms=float(self._last_warm_meta.get("thinking_ms", 0.0)),
                        first_action_ms=float(self._last_warm_meta.get("first_action_ms", 0.0)),
                        prompt_addenda=list(self._last_warm_meta.get("prompt_addenda") or []),
                        reflection_triggers=reflect_triggers,
                        transient_strips_attached=transient_strips,
                        working_memory=dict(self.working_memory),
                        planned_steps=all_planned,
                        effect_warnings=all_warnings,
                    )

                if eff_mode in ("dry_run", "guide"):
                    ocr_h, vlm_c, kv_h, g_boxes, g_arrows = await self._preview_steps_without_acting(
                        steps, mode=eff_mode, reply=last_reply, region=region, http=http,
                        hover_clear_timeout_s=hover_clear_timeout_s,
                    )
                    total_ocr += ocr_h
                    total_vlm += vlm_c
                    total_kv += kv_h
                    return DoResult(
                        ok=True,
                        status="dry_run" if eff_mode == "dry_run" else "guided",
                        mode=eff_mode,
                        route=route_used,
                        reply=last_reply,
                        total_ms=round(monotonic_ms() - t0, 2),
                        planner_calls=planner_calls,
                        clicks_executed=0,
                        fast_ocr_hits=total_ocr,
                        vlm_calls=total_vlm,
                        kv_cache_hits=total_kv,
                        conversation_mode=self.conversation_mode,
                        rounds_executed=rounds_exec,
                        prompt_tokens=total_ptoks,
                        cached_prompt_tokens=total_ctoks,
                        kv_cache_hit_rate=_hit_rate(),
                        warm_cli_hit=bool(self._last_warm_meta.get("warm_cli_hit", False)),
                        compaction_rollover_ms=float(self._last_warm_meta.get("compaction_rollover_ms", 0.0)),
                        thinking_ms=float(self._last_warm_meta.get("thinking_ms", 0.0)),
                        first_action_ms=float(self._last_warm_meta.get("first_action_ms", 0.0)),
                        prompt_addenda=list(self._last_warm_meta.get("prompt_addenda") or []),
                        reflection_triggers=reflect_triggers,
                        transient_strips_attached=transient_strips,
                        working_memory=dict(self.working_memory),
                        planned_steps=all_planned,
                        guide_boxes=g_boxes,
                        guide_arrows=g_arrows,
                    )

                if not steps and not bool(plan_obj.get("done")) and not self.realtime and not self._has_fresh_pending_visual_recall():
                    stall_count += 1
                    reflect_triggers += 1
                    last_feedback = "status=empty_plan, clicks=0 (zero actions returned with done=false)"
                    history.append(f"Round {rnd} {last_feedback}")
                    pending_reflect = (
                        "Your previous turn returned zero actions (empty 'steps' array) with done=false. "
                        "Emit concrete UI actions (click, fill_many, select_option, scroll, or hotkey) to finish the task, "
                        "or set done=true only once every requirement is complete."
                    )
                    continue

                if not steps and self.realtime and not bool(plan_obj.get("done")) and not self._has_fresh_pending_visual_recall():
                    # Event-driven wait on no-op turns: avoid tight-loop API polling during animations/transitions/partner turns.
                    base_vis = self._visual_stream.events_recorded if self._visual_stream is not None else 0
                    base_aud = (
                        len([e for e in self.audio_source.speech_since(0) if not getattr(e, "partial", False)])
                        if self.audio_source is not None and hasattr(self.audio_source, "speech_since")
                        else 0
                    )
                    wait_start = time.monotonic()
                    min_wait_end = wait_start + 1.2
                    wait_end = wait_start + 6.0
                    while time.monotonic() < wait_end and not self._cancel.is_set():
                        if time.monotonic() >= min_wait_end:
                            if self._visual_stream is not None and (self._visual_stream.events_recorded - base_vis) >= 4:
                                break
                            if (
                                self.audio_source is not None
                                and hasattr(self.audio_source, "speech_since")
                                and len([e for e in self.audio_source.speech_since(0) if not getattr(e, "partial", False)]) > base_aud
                            ):
                                break
                        await asyncio.sleep(0.08)

                if self._visual_stream is not None:
                    self._visual_stream.pause()
                try:
                    run_res = await self.actor.run_chunk(steps)
                finally:
                    if self._visual_stream is not None:
                        self._visual_stream.resume()
                total_clicks += run_res.clicks_executed
                if run_res.clicks_executed > 0 and run_res.status == "completed" and not bool(plan_obj.get("done")):
                    # Give compositor/browser >=1 frame to render UI transitions (e.g. dismissing Start modal)
                    await asyncio.sleep(0.065)
                self._trace("actions", status=run_res.status, clicks=run_res.clicks_executed,
                            steps=[{"kind": o.kind, "elapsed_ms": o.elapsed_ms, "status": o.status,
                                    "metrics": {k: v for k, v in o.detail.items() if isinstance(v, (int, float))}}
                                   for o in run_res.steps])
                total_ocr += run_res.fast_ocr_hits
                total_vlm += run_res.vlm_calls
                total_kv += run_res.kv_cache_hits
                all_warnings.extend(run_res.effect_warnings)
                _sync_telemetry()

                if run_res.status in ("blocked_safety", "aborted", "user_takeover"):
                    return DoResult(
                        ok=False,
                        status=run_res.status,
                        mode=eff_mode,
                        route=route_used,
                        reply=last_reply,
                        total_ms=round(monotonic_ms() - t0, 2),
                        planner_calls=planner_calls,
                        clicks_executed=total_clicks,
                        fast_ocr_hits=total_ocr,
                        vlm_calls=total_vlm,
                        kv_cache_hits=total_kv,
                        conversation_mode=self.conversation_mode,
                        rounds_executed=rounds_exec,
                        prompt_tokens=total_ptoks,
                        cached_prompt_tokens=total_ctoks,
                        kv_cache_hit_rate=_hit_rate(),
                        warm_cli_hit=bool(self._last_warm_meta.get("warm_cli_hit", False)),
                        compaction_rollover_ms=float(self._last_warm_meta.get("compaction_rollover_ms", 0.0)),
                        thinking_ms=float(self._last_warm_meta.get("thinking_ms", 0.0)),
                        first_action_ms=float(self._last_warm_meta.get("first_action_ms", 0.0)),
                        prompt_addenda=list(self._last_warm_meta.get("prompt_addenda") or []),
                        reflection_triggers=reflect_triggers,
                        transient_strips_attached=transient_strips,
                        working_memory=dict(self.working_memory),
                        planned_steps=all_planned,
                        review_prompt=run_res.review_prompt,
                        takeover=run_res.takeover,
                        effect_warnings=all_warnings,
                    )
                if run_res.status == "steered":
                    last_feedback = f"Steered by user: {run_res.steering_message}"
                    history.append(f"Round {rnd} steered by user: {run_res.steering_message}")
                    instruction = run_res.steering_message
                    self.actor._active_goal = instruction
                    stall_count = 0
                    continue
                if run_res.ok and bool(plan_obj.get("done")):
                    return DoResult(
                        ok=True,
                        status="completed",
                        mode=eff_mode,
                        route=route_used,
                        reply=last_reply,
                        total_ms=round(monotonic_ms() - t0, 2),
                        planner_calls=planner_calls,
                        clicks_executed=total_clicks,
                        fast_ocr_hits=total_ocr,
                        vlm_calls=total_vlm,
                        kv_cache_hits=total_kv,
                        conversation_mode=self.conversation_mode,
                        rounds_executed=rounds_exec,
                        prompt_tokens=total_ptoks,
                        cached_prompt_tokens=total_ctoks,
                        kv_cache_hit_rate=_hit_rate(),
                        warm_cli_hit=bool(self._last_warm_meta.get("warm_cli_hit", False)),
                        compaction_rollover_ms=float(self._last_warm_meta.get("compaction_rollover_ms", 0.0)),
                        thinking_ms=float(self._last_warm_meta.get("thinking_ms", 0.0)),
                        first_action_ms=float(self._last_warm_meta.get("first_action_ms", 0.0)),
                        prompt_addenda=list(self._last_warm_meta.get("prompt_addenda") or []),
                        reflection_triggers=reflect_triggers,
                        transient_strips_attached=transient_strips,
                        working_memory=dict(self.working_memory),
                        planned_steps=all_planned,
                        effect_warnings=all_warnings,
                    )

                # Track stalls for smart reflection without false-triggering on scroll/key steps (MiniSeatbox #100)
                step_sig = json.dumps(raw_steps, sort_keys=True)
                nav_only = bool(steps) and all(st.kind in ("scroll", "key", "hotkey", "wait_settle") for st in steps)
                not_found_targets = [
                    str(o.detail.get("target") or "")
                    for o in run_res.steps
                    if o.status == "not_found"
                ]
                blocked_chrome = [
                    str(o.detail.get("chrome_control") or o.detail.get("target") or "")
                    for o in run_res.steps
                    if o.status == "blocked_chrome"
                ]
                had_problem = (
                    run_res.status == "escalate_planner"
                    or bool(run_res.effect_warnings)
                    or (not nav_only and step_sig == last_step_sig)
                )
                last_step_sig = step_sig
                if had_problem:
                    stall_count += 1
                else:
                    stall_count = 0

                fb_bits = [f"status={run_res.status}", f"clicks={run_res.clicks_executed}"]
                if run_res.steps and run_res.steps[-1].status != "ok":
                    fb_bits.append(f"last action={run_res.steps[-1].kind}:{run_res.steps[-1].status}")
                if not_found_targets:
                    fb_bits.append(f"not_found={not_found_targets}")
                if blocked_chrome:
                    fb_bits.append(
                        f"blocked_chrome_control={blocked_chrome} (do NOT click header/audio/exit chrome unless explicitly asked)"
                    )
                if run_res.effect_warnings:
                    fb_bits.append(f"warnings={len(run_res.effect_warnings)} (no visual change)")
                last_feedback = ", ".join(fb_bits)
                reply_snip = f" reply={last_reply[:600]!r}" if last_reply else ""
                history.append(f"Round {rnd} {last_feedback}{reply_snip}")

                if self.smart_reflect and stall_count >= 2:
                    reflect_triggers += 1
                    pending_reflect = (
                        f"Two consecutive rounds stalled ({last_feedback}). "
                        "Re-read the current screen carefully and pick a different action, scroll, hotkey, or exact visible label."
                    )
                    stall_count = 0

            return DoResult(
                ok=False,
                status="max_rounds",
                error=f"reached max_rounds={max_rounds} without done=true",
                mode=eff_mode,
                route=route_used,
                reply=last_reply,
                total_ms=round(monotonic_ms() - t0, 2),
                planner_calls=planner_calls,
                clicks_executed=total_clicks,
                fast_ocr_hits=total_ocr,
                vlm_calls=total_vlm,
                kv_cache_hits=total_kv,
                conversation_mode=self.conversation_mode,
                rounds_executed=rounds_exec,
                prompt_tokens=total_ptoks,
                cached_prompt_tokens=total_ctoks,
                kv_cache_hit_rate=_hit_rate(),
                reflection_triggers=reflect_triggers,
                transient_strips_attached=transient_strips,
                working_memory=dict(self.working_memory),
                planned_steps=all_planned,
                effect_warnings=all_warnings,
                profile=self.profile,
                transport=self.transport_kind,
                capabilities=list(self.capabilities),
            )
        finally:
            self._last_ungridded_jpeg = b""
            if self._visual_stream is not None:
                with contextlib.suppress(Exception):
                    await self._visual_stream.stop()
                self._visual_stream = None
            if own_http:
                self.actor._http_client = None
                await http.aclose()
