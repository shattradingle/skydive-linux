"""Split-brain ChunkPlanner: Tier-0 1ms instant grammar -> Tier-1 FastActor multi-step chunks (live | dry_run | guide)."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from typing import Any

import httpx

from .fast_actor import ActorRunResult, ActorStep, FastActor
from .instant_commands import InstantCommandRouter, describe_plan
from .pointing import normalize_pointing_url
from .safety_guard import ActionSafetyGuard
from .timing import monotonic_ms

_SUPPORTED_CLI_BRAINS: tuple[str, ...] = ("claude", "codex", "opencode")


def detect_cli_planner(preferred: str = "auto") -> tuple[str, str] | None:
    """Detect an installed authenticated local coding CLI for zero-API-key planning (DeskDive #307, OpenSky #1002)."""
    pref = str(preferred or "").strip().lower()
    if pref in ("off", "none", "false", "0"):
        return None
    order = (pref,) if pref in _SUPPORTED_CLI_BRAINS else _SUPPORTED_CLI_BRAINS
    for name in order:
        path = shutil.which(name)
        if path:
            return name, path
    return None

CHUNK_SYSTEM_PROMPT = """You are Skydive's high-speed Linux desktop planner.
Given a user goal, the current screen image, and optional visible UI labels, emit a compact JSON object with a multi-step action chunk that executes locally at 30+ actions/sec without waiting per click.

Return ONLY valid JSON:
{
  "done": false,
  "reply": "short 1-line summary or answer for the user",
  "steps": [
    {"kind": "click", "target": "Analytics"},
    {"kind": "wait_settle"},
    {"kind": "click_many", "targets": ["Views", "Likes", "Apply Filter"]},
    {"kind": "fill_many", "fields": [["Recipient", "a@b.com"], ["Subject", "Hi"]]},
    {"kind": "drag", "target": "Card A", "drag_to": "In Progress"},
    {"kind": "hotkey", "keys": "ctrl+l"},
    {"kind": "type_text", "text": "hello"},
    {"kind": "scroll", "scroll_dy": 120},
    {"kind": "annotate", "card_rect": [100, 100, 320, 90], "text": "Look here"}
  ]
}

Rules:
- Batch consecutive clicks on the same screen into one "click_many" and consecutive form inputs into one "fill_many".
- Always emit {"kind": "wait_settle"} after clicking a tab/navigation link that changes the view.
- Set "done": true with "steps": [] once the goal is complete or if you are only answering a question.
- In GUIDE mode, emit only {"kind": "annotate", ...} or target clicks to highlight — the runtime will highlight targets without clicking.
"""


@dataclass
class DoResult:
    """Unified receipt from ChunkPlanner.execute() across live, dry_run, and guide modes."""

    ok: bool
    status: str  # "completed" | "dry_run" | "guided" | "blocked_safety" | "aborted" | "steered" | "user_takeover" | "unavailable" | "error"
    mode: str  # "live" | "dry_run" | "guide"
    route: str  # "instant_local" | "chunk_planner" | "cli_planner" | "none"
    reply: str = ""
    total_ms: float = 0.0
    planner_calls: int = 0
    clicks_executed: int = 0
    fast_ocr_hits: int = 0
    vlm_calls: int = 0
    kv_cache_hits: int = 0
    planned_steps: list[dict[str, Any]] = field(default_factory=list)
    review_prompt: dict[str, Any] | None = None
    takeover: dict[str, Any] | None = None
    effect_warnings: list[dict[str, Any]] = field(default_factory=list)
    guide_boxes: list[list[float]] = field(default_factory=list)
    error: str = ""


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _parse_steps_list(raw_steps: list[Any], default_region: tuple[int, int, int, int] | None) -> list[ActorStep]:
    out: list[ActorStep] = []
    for item in raw_steps:
        if not isinstance(item, dict):
            continue
        reg = item.get("region")
        step_reg = tuple(int(v) for v in reg) if isinstance(reg, list) and len(reg) == 4 else default_region
        crect = item.get("card_rect")
        card_rect = tuple(int(v) for v in crect) if isinstance(crect, list) and len(crect) == 4 else None
        raw_fields = item.get("fields") or []
        fields = [
            (str(p[0]), str(p[1]))
            for p in raw_fields
            if isinstance(p, (list, tuple)) and len(p) == 2
        ]
        out.append(
            ActorStep(
                kind=str(item.get("kind") or "click"),
                target=str(item.get("target") or ""),
                targets=[str(t) for t in (item.get("targets") or [])],
                fields=fields,
                drag_to=str(item.get("drag_to") or ""),
                drag_steps=int(item.get("drag_steps", 12)),
                drag_duration_ms=float(item.get("drag_duration_ms", 110.0)),
                scroll_dx=float(item.get("scroll_dx", 0.0)),
                scroll_dy=float(item.get("scroll_dy", 0.0)),
                text=str(item.get("text") or ""),
                keys=item.get("keys") if item.get("keys") is not None else "",
                key_code=int(item.get("key_code", 0)),
                clear_first=bool(item.get("clear_first", True)),
                instant_paste=item.get("instant_paste"),
                region=step_reg,  # type: ignore[arg-type]
                card_rect=card_rect,  # type: ignore[arg-type]
                click_delay_ms=float(item.get("click_delay_ms", 18.0)),
                wait_after=bool(item.get("wait_after", False)),
                button=str(item.get("button") or "left"),
                click_count=int(item.get("click_count", 1)),
                zoom_refine=bool(item.get("zoom_refine", False)),
                verify_effect=item.get("verify_effect"),
            )
        )
    return out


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
    ) -> None:
        self.client = client
        self.overlay = overlay
        self.safety = safety or ActionSafetyGuard(review_mode="block")
        self.planner_url = planner_url or os.environ.get("SKYDIVE_API_BASE") or os.environ.get("OPENAI_API_BASE") or ""
        self.planner_api_key = planner_api_key or os.environ.get("SKYDIVE_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        self.planner_model = planner_model or os.environ.get("SKYDIVE_MODEL") or ""
        self.planner_cli = planner_cli if planner_cli is not None else os.environ.get("SKYDIVE_PLANNER_CLI", "off")
        self.pointing_url = pointing_url
        self.pointing_model = pointing_model
        self._http_client = http_client
        self._use_fast_ocr = use_fast_ocr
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
        )

    def steer(self, message: str) -> None:
        self.actor.steer(message)

    def abort(self) -> None:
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
    ) -> tuple[int, int, int, list[list[float]]]:
        """Locate targets and draw Glass HUD highlights/cards with ZERO mouse/keyboard mutations."""
        targets: list[str] = []
        for st in steps:
            if st.kind == "click" and st.target:
                targets.append(st.target)
            elif st.kind == "click_many":
                targets.extend(st.targets)
            elif st.kind == "fill_many":
                targets.extend(lbl for lbl, _ in st.fields)
            elif st.kind == "drag":
                if st.target:
                    targets.append(st.target)
                if st.drag_to:
                    targets.append(st.drag_to)
            elif st.kind == "annotate" and self.overlay is not None and st.card_rect is not None:
                await self.overlay.card(*st.card_rect, st.text)

        ocr_hits = 0
        vlm_calls = 0
        kv_hits = 0
        drawn_boxes: list[list[float]] = []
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
                if mode == "guide" and reply and first_box is not None:
                    cx = max(20.0, min(self.actor.display_size[0] - 360.0, first_box[2] + 18.0))
                    cy = max(60.0, min(self.actor.display_size[1] - 120.0, first_box[1]))
                    await self.overlay.card(cx, cy, 340, 92, reply)

        if self.overlay is not None:
            label = f"Dry-run ({len(steps)} steps, 0 clicks)" if mode == "dry_run" else f"Guide: {reply or 'highlighted'}"
            await self.overlay.status("done", label)

        # Guide-mode hover-to-clear ergonomics (DeskDive #211): clear boxes once user points inside a box
        if mode == "guide" and hover_clear_timeout_s > 0 and drawn_boxes and self.overlay is not None:
            await self.watch_guide_hover_clear(drawn_boxes, timeout_s=hover_clear_timeout_s)

        return ocr_hits, vlm_calls, kv_hits, drawn_boxes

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

    async def _plan_chunk_with_cli(
        self,
        cli_name: str,
        cli_path: str,
        goal: str,
        *,
        mode: str,
        region: tuple[int, int, int, int] | None,
        history: list[str],
    ) -> tuple[dict[str, Any] | None, str]:
        """Zero-API-key planner delegating to local authenticated claude/codex/opencode CLI (DeskDive #307)."""
        jpeg = await self.actor._capture_masked(region=region)
        hist_txt = "\n".join(f"- {h}" for h in history[-4:]) if history else "(none)"
        with tempfile.NamedTemporaryFile(prefix="skydive-plan-", suffix=".jpg", delete=False) as tf:
            tf.write(jpeg)
            img_path = tf.name
        prompt = (
            f"{CHUNK_SYSTEM_PROMPT}\n\n"
            f"Screen screenshot path: {img_path}\n"
            f"Mode: {mode}\nGoal: {goal}\nPrevious rounds:\n{hist_txt}\n"
            "Inspect the screenshot if supported and return ONLY the JSON object."
        )
        if cli_name == "claude":
            cmd = [cli_path, "-p", prompt, "--output-format", "text"]
        elif cli_name == "codex":
            cmd = [cli_path, "exec", prompt]
        else:
            cmd = [cli_path, "run", prompt]
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=45.0)
            raw = stdout.decode("utf-8", errors="replace").strip()
            if proc.returncode != 0 and not raw:
                err_s = stderr.decode("utf-8", errors="replace").strip()[:160]
                return None, f"cli_planner_failed:{cli_name}:{err_s}"
            parsed = _extract_json_object(raw)
            if parsed is None:
                return None, f"cli_planner_invalid_json:{cli_name}:{raw[:120]}"
            return parsed, ""
        except Exception as exc:
            return None, f"cli_planner_error:{cli_name}:{type(exc).__name__}:{exc}"
        finally:
            with contextlib.suppress(OSError):
                os.unlink(img_path)

    async def _plan_chunk_with_llm(
        self,
        goal: str,
        *,
        mode: str,
        region: tuple[int, int, int, int] | None,
        history: list[str],
        http: httpx.AsyncClient,
    ) -> tuple[dict[str, Any] | None, str, str]:
        endpoint = normalize_pointing_url(self.planner_url) if self.planner_url else ""
        if not endpoint:
            cli_hit = detect_cli_planner(self.planner_cli)
            if cli_hit is not None:
                obj, err = await self._plan_chunk_with_cli(
                    cli_hit[0], cli_hit[1], goal, mode=mode, region=region, history=history,
                )
                return obj, err, "cli_planner"
            return None, "no_planner_configured: set SKYDIVE_API_BASE + SKYDIVE_MODEL or SKYDIVE_PLANNER_CLI=auto", "chunk_planner"
        model = self.planner_model or "qwen3-vl:2b-instruct"
        jpeg = await self.actor._capture_masked(region=region)
        img_uri = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
        hist_txt = "\n".join(f"- {h}" for h in history[-4:]) if history else "(none)"
        user_txt = f"Mode: {mode}\nGoal: {goal}\nPrevious rounds:\n{hist_txt}\nReturn JSON now."
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.planner_api_key:
            headers["Authorization"] = f"Bearer {self.planner_api_key}"
        payload = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 512,
            "messages": [
                {"role": "system", "content": CHUNK_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": img_uri}},
                        {"type": "text", "text": user_txt},
                    ],
                },
            ],
        }
        try:
            resp = await http.post(endpoint, headers=headers, json=payload, timeout=30.0)
            resp.raise_for_status()
            data = resp.json()
            raw = str(data["choices"][0]["message"]["content"])
            parsed = _extract_json_object(raw)
            if parsed is None:
                return None, f"planner_invalid_json:{raw[:120]}", "chunk_planner"
            return parsed, "", "chunk_planner"
        except Exception as exc:
            return None, f"planner_error:{type(exc).__name__}:{exc}", "chunk_planner"

    async def execute(
        self,
        instruction: str,
        *,
        mode: str = "live",  # "live" | "dry_run" | "guide"
        region: tuple[int, int, int, int] | None = None,
        max_rounds: int = 4,
        hover_clear_timeout_s: float = 0.0,
    ) -> DoResult:
        """Execute any natural-language instruction via Tier-0 1ms grammar -> Tier-1 Split-Brain ChunkPlanner."""
        t0 = monotonic_ms()
        eff_mode = mode if mode in ("live", "dry_run", "guide") else "live"
        own_http = self._http_client is None
        http = self._http_client or httpx.AsyncClient(trust_env=False, timeout=30.0)
        try:
            # Tier 0: <1 ms deterministic instant command grammar (ZERO LLM calls, £0)
            plan = self.instant.parse(instruction, region=region)
            if plan.matched:
                described = describe_plan(plan)
                if eff_mode in ("dry_run", "guide"):
                    ocr_h, vlm_c, kv_h, g_boxes = await self._preview_steps_without_acting(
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
                        planned_steps=described,
                        guide_boxes=g_boxes,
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
                            planned_steps=described,
                        )
                    return DoResult(
                        ok=False,
                        status="unavailable",
                        mode=eff_mode,
                        route="instant_local",
                        error="hyprland_ipc_unavailable",
                        total_ms=round(monotonic_ms() - t0, 2),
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
                    planned_steps=described,
                    review_prompt=res.review_prompt,
                    takeover=res.takeover,
                    effect_warnings=res.effect_warnings,
                )

            # Tier 1: Split-brain multi-step chunk planner (bounded rounds)
            history: list[str] = []
            total_clicks = 0
            total_ocr = 0
            total_vlm = 0
            total_kv = 0
            planner_calls = 0
            all_planned: list[dict[str, Any]] = []
            all_warnings: list[dict[str, Any]] = []
            last_reply = ""
            route_used = "chunk_planner"

            for rnd in range(1, max(1, max_rounds) + 1):
                if self.overlay is not None:
                    await self.overlay.status("working", f"Planning chunk {rnd}: {instruction[:48]}")
                plan_obj, err, route_used = await self._plan_chunk_with_llm(
                    instruction, mode=eff_mode, region=region, history=history, http=http,
                )
                planner_calls += 1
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
                        planned_steps=all_planned,
                        effect_warnings=all_warnings,
                        error=err,
                    )

                last_reply = str(plan_obj.get("reply") or "")
                raw_steps = plan_obj.get("steps") if isinstance(plan_obj.get("steps"), list) else []
                steps = _parse_steps_list(raw_steps, region)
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
                        planned_steps=all_planned,
                        effect_warnings=all_warnings,
                    )

                if eff_mode in ("dry_run", "guide"):
                    ocr_h, vlm_c, kv_h, g_boxes = await self._preview_steps_without_acting(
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
                        planned_steps=all_planned,
                        guide_boxes=g_boxes,
                    )

                run_res = await self.actor.run_chunk(steps)
                total_clicks += run_res.clicks_executed
                total_ocr += run_res.fast_ocr_hits
                total_vlm += run_res.vlm_calls
                total_kv += run_res.kv_cache_hits
                all_warnings.extend(run_res.effect_warnings)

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
                        planned_steps=all_planned,
                        review_prompt=run_res.review_prompt,
                        takeover=run_res.takeover,
                        effect_warnings=all_warnings,
                    )
                if run_res.status == "steered":
                    history.append(f"Round {rnd} steered by user: {run_res.steering_message}")
                    instruction = run_res.steering_message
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
                        planned_steps=all_planned,
                        effect_warnings=all_warnings,
                    )
                history.append(f"Round {rnd} status={run_res.status} clicks={run_res.clicks_executed}")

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
                planned_steps=all_planned,
                effect_warnings=all_warnings,
            )
        finally:
            if own_http:
                await http.aclose()
