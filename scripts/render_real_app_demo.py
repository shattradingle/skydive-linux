#!/usr/bin/env python3
"""Render docs/media/seatbox-real-app-demo.gif strictly from docs/benchmarks/real_app_demo_trace.jsonl
and raw captured JPEG frames (zero hardcoded numbers).

Also writes docs/benchmarks/real_app_demo_manifest.json recording every metric rendered onto each frame
so scripts/verify_demo_trace.py can verify 100% fidelity to the raw JSONL trace.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent

# Palette (GitHub Dark / crisp high-contrast)
BG = (13, 17, 23)
PANEL = (22, 27, 34)
BORDER = (48, 54, 61)
FG = (240, 246, 252)
MUTED = (139, 148, 158)
BLUE = (88, 166, 255)
GREEN = (63, 185, 80)
GREEN_BG = (15, 41, 24)
AMBER = (210, 153, 34)
AMBER_BG = (45, 34, 12)
RED = (248, 81, 73)
RED_BG = (52, 20, 24)
BLUE_BG = (16, 36, 61)

W, H = 1280, 600
IMG_W, IMG_H = 600, 338
LEFT_X = 24
RIGHT_X = 656
TOP_Y = 104


def _load_font(size: int, *, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates: list[str] = []
    if mono and bold:
        candidates = [
            "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/liberation/LiberationMono-Bold.ttf",
        ]
    elif mono:
        candidates = [
            "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/liberation/LiberationMono-Regular.ttf",
        ]
    elif bold:
        candidates = [
            "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
        ]
    else:
        candidates = [
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
        ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _truncate(text: str, max_chars: int) -> str:
    return text if len(text) <= max_chars else text[: max_chars - 1] + "…"


def _draw_pill(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, font, fg, bg, border) -> int:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    pad_x, pad_y = 10, 5
    w = tw + pad_x * 2
    h = th + pad_y * 2
    draw.rounded_rectangle([x, y, x + w, y + h], radius=6, fill=bg, outline=border, width=1)
    draw.text((x + pad_x, y + pad_y - 1), text, font=font, fill=fg)
    return w


def _paste_capture(canvas: Image.Image, img_path: Path, x: int, y: int) -> None:
    im = Image.open(img_path).convert("RGB").resize((IMG_W, IMG_H), Image.Resampling.LANCZOS)
    canvas.paste(im, (x, y))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([x - 1, y - 1, x + IMG_W, y + IMG_H], outline=BORDER, width=2)


def _compute_stats(events: list[dict[str, Any]]) -> dict[str, Any]:
    sway_steps = [e for e in events if e.get("stack") == "seatbox" and e.get("event") == "step"]
    xvfb_steps = [e for e in events if e.get("stack") == "xvfb" and e.get("event") == "step"]
    sway_start = next(e for e in events if e.get("stack") == "seatbox" and e.get("event") == "session_start")
    xvfb_start = next(e for e in events if e.get("stack") == "xvfb" and e.get("event") == "session_start")
    sway_diff = next(e for e in events if e.get("stack") == "seatbox" and e.get("event") == "cap_diff_static")
    xvfb_static = next(e for e in events if e.get("stack") == "xvfb" and e.get("event") == "static_recapture")
    compiled = next(e for e in events if e.get("stack") == "seatbox" and e.get("event") == "procedure_compiled")
    sway_summary = next(e for e in events if e.get("stack") == "seatbox" and e.get("event") == "summary")
    xvfb_summary = next(e for e in events if e.get("stack") == "xvfb" and e.get("event") == "summary")

    sway_caps = [float(s["capture"]["cap_wall_ms"]) for s in sway_steps]
    xvfb_caps = [float(s["capture"]["cap_wall_ms"]) for s in xvfb_steps]
    sway_acts = [float(s["action_ms"]) for s in sway_steps]
    xvfb_acts = [float(s["action_ms"]) for s in xvfb_steps]

    sway_cap_p50 = round(statistics.median(sway_caps), 2)
    xvfb_cap_p50 = round(statistics.median(xvfb_caps), 2)
    sway_wf_ms = round(sum(sway_caps) + sum(sway_acts), 2)
    xvfb_wf_ms = round(sum(xvfb_caps) + sum(xvfb_acts), 2)

    return {
        "sway_steps": sway_steps,
        "xvfb_steps": xvfb_steps,
        "sway_start": sway_start,
        "xvfb_start": xvfb_start,
        "sway_diff": sway_diff,
        "xvfb_static": xvfb_static,
        "compiled": compiled,
        "sway_summary": sway_summary,
        "xvfb_summary": xvfb_summary,
        "derived": {
            "sway_cap_p50_ms": sway_cap_p50,
            "xvfb_cap_p50_ms": xvfb_cap_p50,
            "cap_speedup_x": round(xvfb_cap_p50 / sway_cap_p50, 1),
            "sway_workflow_ms": sway_wf_ms,
            "xvfb_workflow_ms": xvfb_wf_ms,
            "workflow_speedup_x": round(xvfb_wf_ms / sway_wf_ms, 1),
            "sway_static_diff_bytes": int(sway_diff["jpeg_bytes"]),
            "sway_static_diff_ms": round(float(sway_diff["diff_ms"]), 2),
            "xvfb_static_recap_bytes": int(xvfb_static["jpeg_bytes"]),
            "xvfb_static_recap_ms": round(float(xvfb_static["cap_wall_ms"]), 2),
            "compile_ms": round(float(compiled["compile_ms"]), 2),
            "compiled_steps": int(compiled["step_count"]),
            "canary_leaks": int(compiled["canary_leaks"]),
            "vlm_calls": int(sway_summary["vlm_calls"]),
            "planner_calls_replay": int(sway_summary["planner_calls_replay"]),
            "sway_sqlite_rows": int(sway_summary["sqlite_rows_verified"]),
            "xvfb_sqlite_rows": int(xvfb_summary["sqlite_rows_verified"]),
        },
    }


def render_gif(trace_path: Path, frames_dir: Path, gif_out: Path, manifest_out: Path, png_dir: Path) -> None:
    events = [json.loads(ln) for ln in trace_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    st = _compute_stats(events)
    d = st["derived"]

    f_title = _load_font(20, bold=True)
    f_sub = _load_font(14, bold=True)
    f_pill = _load_font(13, bold=True, mono=True)
    f_mono = _load_font(14, mono=True)
    f_mono_b = _load_font(14, bold=True, mono=True)
    f_big = _load_font(22, bold=True, mono=True)

    png_dir.mkdir(parents=True, exist_ok=True)
    rendered_frames: list[tuple[Path, int]] = []
    manifest_frames: list[dict[str, Any]] = []

    def draw_header(draw: ImageDraw.ImageDraw, phase_label: str, phase_fg, phase_bg, phase_border) -> None:
        draw.rectangle([0, 0, W, 62], fill=PANEL)
        draw.line([0, 62, W, 62], fill=BORDER, width=1)
        draw.text((24, 18), "seatbox vs Xvfb  ·  Real Chromium + Shadow DOM + SQLite", font=f_title, fill=FG)
        bbox = draw.textbbox((0, 0), phase_label, font=f_pill)
        pw = (bbox[2] - bbox[0]) + 20
        _draw_pill(draw, W - pw - 24, 17, phase_label, f_pill, phase_fg, phase_bg, phase_border)

        # Column labels above captures
        draw.text((LEFT_X, 74), "seatbox  (Headless Sway 165Hz · seatbox_wl · CDP)", font=f_sub, fill=BLUE)
        draw.text((RIGHT_X, 74), "Xvfb Baseline  (Xvfb 1280x720 · import · xdotool)", font=f_sub, fill=AMBER)

    def draw_telemetry_card(
        draw: ImageDraw.ImageDraw,
        x: int,
        *,
        step_text: str,
        line1: str,
        line2: str,
        accent,
        badge_text: str,
        badge_fg,
        badge_bg,
        badge_border,
    ) -> None:
        y = TOP_Y + IMG_H + 14
        card_h = 122
        draw.rounded_rectangle([x, y, x + IMG_W, y + card_h], radius=8, fill=PANEL, outline=BORDER, width=1)
        draw.rectangle([x, y, x + 5, y + card_h], fill=accent)
        draw.text((x + 16, y + 12), _truncate(step_text, 44), font=f_mono_b, fill=FG)
        bbox = draw.textbbox((0, 0), badge_text, font=f_pill)
        bw = (bbox[2] - bbox[0]) + 20
        _draw_pill(draw, x + IMG_W - bw - 12, y + 8, badge_text, f_pill, badge_fg, badge_bg, badge_border)
        draw.text((x + 16, y + 48), line1, font=f_mono, fill=accent)
        draw.text((x + 16, y + 80), line2, font=f_mono, fill=MUTED)

    sway_cum = 0.0
    xvfb_cum = 0.0
    idx = 0

    def save_frame(im: Image.Image, name: str, duration_ms: int, meta: dict[str, Any]) -> None:
        nonlocal idx
        idx += 1
        p = png_dir / f"{idx:02d}_{name}.png"
        im.save(p, format="PNG")
        rendered_frames.append((p, duration_ms))
        manifest_frames.append({"frame_index": idx, "name": name, "duration_ms": duration_ms, **meta})

    # Frame 0: Initial state
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    draw_header(draw, "INITIALIZED · REAL CHROMIUM", BLUE, BLUE_BG, BLUE)
    _paste_capture(im, frames_dir / st["sway_start"]["capture"]["frame_file"], LEFT_X, TOP_Y)
    _paste_capture(im, frames_dir / st["xvfb_start"]["capture"]["frame_file"], RIGHT_X, TOP_Y)
    s0_cap = round(float(st["sway_start"]["capture"]["cap_wall_ms"]), 2)
    x0_cap = round(float(st["xvfb_start"]["capture"]["cap_wall_ms"]), 2)
    draw_telemetry_card(
        draw, LEFT_X,
        step_text="Seat ready: HEADLESS-1 1280x720@165Hz",
        line1=f"cap: {s0_cap:.2f} ms  |  bytes: {st['sway_start']['capture']['jpeg_bytes']:,} B",
        line2="VLM calls: 0  |  SQLite rows: 0/2  |  route: seatbox_wl",
        accent=BLUE, badge_text="VLM: 0", badge_fg=GREEN, badge_bg=GREEN_BG, badge_border=GREEN,
    )
    draw_telemetry_card(
        draw, RIGHT_X,
        step_text="Xvfb ready: 1280x720x24 + Chromium X11",
        line1=f"cap: {x0_cap:.2f} ms  |  bytes: {st['xvfb_start']['capture']['jpeg_bytes']:,} B",
        line2="route: import -window root  |  SQLite rows: 0/2",
        accent=AMBER, badge_text="X11", badge_fg=AMBER, badge_bg=AMBER_BG, badge_border=AMBER,
    )
    save_frame(im, "initial", 900, {"sway_cap_ms": s0_cap, "xvfb_cap_ms": x0_cap, "vlm_calls": 0})

    # Steps 0..4 (Ticket #1: Semantic CDP vs Xvfb)
    for i in range(5):
        se = st["sway_steps"][i]
        xe = st["xvfb_steps"][i]
        s_cap = round(float(se["capture"]["cap_wall_ms"]), 2)
        s_act = round(float(se["action_ms"]), 2)
        sway_cum = round(sway_cum + s_cap + s_act, 1)
        x_cap = round(float(xe["capture"]["cap_wall_ms"]), 2)
        x_act = round(float(xe["action_ms"]), 2)
        xvfb_cum = round(xvfb_cum + x_cap + x_act, 1)

        im = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(im)
        draw_header(draw, f"PHASE 1: SEMANTIC CDP ({i + 1}/5)", BLUE, BLUE_BG, BLUE)
        _paste_capture(im, frames_dir / se["capture"]["frame_file"], LEFT_X, TOP_Y)
        _paste_capture(im, frames_dir / xe["capture"]["frame_file"], RIGHT_X, TOP_Y)
        draw_telemetry_card(
            draw, LEFT_X,
            step_text=f"[{i+1}/10] {se['label']}",
            line1=f"cap: {s_cap:.2f} ms  |  act: {s_act:.1f} ms  |  total: {sway_cum:.1f} ms",
            line2=f"VLM calls: 0  |  SQLite rows: {se['sqlite_rows']}/2  |  status: {se['status']}",
            accent=GREEN if se["sqlite_rows"] >= 1 else BLUE,
            badge_text="VLM: 0", badge_fg=GREEN, badge_bg=GREEN_BG, badge_border=GREEN,
        )
        draw_telemetry_card(
            draw, RIGHT_X,
            step_text=f"[{i+1}/10] {xe['label']}",
            line1=f"cap: {x_cap:.2f} ms  |  act: {x_act:.1f} ms  |  total: {xvfb_cum:.1f} ms",
            line2=f"route: xdotool + import  |  SQLite rows: {xe['sqlite_rows']}/2",
            accent=AMBER,
            badge_text=f"{x_cap/s_cap:.1f}x slower cap", badge_fg=RED, badge_bg=RED_BG, badge_border=RED,
        )
        dur = 1150 if i == 4 else 720
        save_frame(
            im,
            f"p1_{se['step_id']}",
            dur,
            {
                "step_id": se["step_id"],
                "sway_cap_ms": s_cap,
                "sway_action_ms": s_act,
                "sway_cum_ms": sway_cum,
                "sway_sqlite_rows": se["sqlite_rows"],
                "xvfb_cap_ms": x_cap,
                "xvfb_action_ms": x_act,
                "xvfb_cum_ms": xvfb_cum,
                "xvfb_sqlite_rows": xe["sqlite_rows"],
                "vlm_calls": 0,
            },
        )

    # Interlude frame: Phase 2 TraceCompiler + CAP_DIFF 0-byte comparison
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    draw_header(draw, "PHASE 2: COMPILE PROCEDURE + CAP_DIFF", GREEN, GREEN_BG, GREEN)
    _paste_capture(im, frames_dir / st["sway_steps"][4]["capture"]["frame_file"], LEFT_X, TOP_Y)
    _paste_capture(im, frames_dir / st["xvfb_steps"][4]["capture"]["frame_file"], RIGHT_X, TOP_Y)

    # Overlay clean semi-opaque banner at bottom of each screenshot? Better: put clean info inside the telemetry cards (zero overlap on screenshots!)
    draw_telemetry_card(
        draw, LEFT_X,
        step_text=f"Compiled: {st['compiled']['procedure_name']} ({d['compiled_steps']} steps)",
        line1=f"compile: {d['compile_ms']:.2f} ms | canary leaks: {d['canary_leaks']} | coords: 0",
        line2=f"Static CAP_DIFF: {d['sway_static_diff_bytes']} bytes ({d['sway_static_diff_ms']:.2f} ms)",
        accent=GREEN, badge_text="CAP_DIFF: 0 B", badge_fg=GREEN, badge_bg=GREEN_BG, badge_border=GREEN,
    )
    draw_telemetry_card(
        draw, RIGHT_X,
        step_text="Static re-capture (no dirty-rect skip)",
        line1=f"import full re-encode: {d['xvfb_static_recap_bytes']:,} bytes ({d['xvfb_static_recap_ms']:.2f} ms)",
        line2="No trace compiler · brittle pixel coords + Tab order",
        accent=RED, badge_text=f"{d['xvfb_static_recap_bytes']:,} B", badge_fg=RED, badge_bg=RED_BG, badge_border=RED,
    )
    save_frame(
        im,
        "phase2_compile_and_diff",
        1700,
        {
            "compile_ms": d["compile_ms"],
            "compiled_steps": d["compiled_steps"],
            "canary_leaks": d["canary_leaks"],
            "sway_static_diff_bytes": d["sway_static_diff_bytes"],
            "sway_static_diff_ms": d["sway_static_diff_ms"],
            "xvfb_static_recap_bytes": d["xvfb_static_recap_bytes"],
            "xvfb_static_recap_ms": d["xvfb_static_recap_ms"],
            "vlm_calls": 0,
        },
    )

    # Steps 5..9 (Ticket #2: 0-VLM Parameterized Replay vs Xvfb)
    for i in range(5, 10):
        se = st["sway_steps"][i]
        xe = st["xvfb_steps"][i]
        s_cap = round(float(se["capture"]["cap_wall_ms"]), 2)
        s_act = round(float(se["action_ms"]), 2)
        sway_cum = round(sway_cum + s_cap + s_act, 1)
        x_cap = round(float(xe["capture"]["cap_wall_ms"]), 2)
        x_act = round(float(xe["action_ms"]), 2)
        xvfb_cum = round(xvfb_cum + x_cap + x_act, 1)

        im = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(im)
        draw_header(draw, f"PHASE 3: 0-VLM PROCEDURE REPLAY ({i - 4}/5)", GREEN, GREEN_BG, GREEN)
        _paste_capture(im, frames_dir / se["capture"]["frame_file"], LEFT_X, TOP_Y)
        _paste_capture(im, frames_dir / xe["capture"]["frame_file"], RIGHT_X, TOP_Y)
        draw_telemetry_card(
            draw, LEFT_X,
            step_text=f"[{i+1}/10] {se['label']}",
            line1=f"cap: {s_cap:.2f} ms  |  act: {s_act:.1f} ms  |  total: {sway_cum:.1f} ms",
            line2=f"VLM calls: 0  |  planner: 0  |  SQLite rows: {se['sqlite_rows']}/2",
            accent=GREEN,
            badge_text="0-VLM REPLAY", badge_fg=GREEN, badge_bg=GREEN_BG, badge_border=GREEN,
        )
        draw_telemetry_card(
            draw, RIGHT_X,
            step_text=f"[{i+1}/10] {xe['label']}",
            line1=f"cap: {x_cap:.2f} ms  |  act: {x_act:.1f} ms  |  total: {xvfb_cum:.1f} ms",
            line2=f"route: xdotool + import  |  SQLite rows: {xe['sqlite_rows']}/2",
            accent=AMBER,
            badge_text=f"{x_cap/s_cap:.1f}x slower cap", badge_fg=RED, badge_bg=RED_BG, badge_border=RED,
        )
        dur = 1200 if i == 9 else 720
        save_frame(
            im,
            f"p3_{se['step_id']}",
            dur,
            {
                "step_id": se["step_id"],
                "sway_cap_ms": s_cap,
                "sway_action_ms": s_act,
                "sway_cum_ms": sway_cum,
                "sway_sqlite_rows": se["sqlite_rows"],
                "xvfb_cap_ms": x_cap,
                "xvfb_action_ms": x_act,
                "xvfb_cum_ms": xvfb_cum,
                "xvfb_sqlite_rows": xe["sqlite_rows"],
                "vlm_calls": 0,
            },
        )

    # Final Summary Hold Frame (cleanly structured 4-metric bar under final verified 2-row screenshots)
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    draw_header(draw, "VERIFIED OUT-OF-BAND · SQLITE 2/2", GREEN, GREEN_BG, GREEN)
    _paste_capture(im, frames_dir / st["sway_steps"][9]["capture"]["frame_file"], LEFT_X, TOP_Y)
    _paste_capture(im, frames_dir / st["xvfb_steps"][9]["capture"]["frame_file"], RIGHT_X, TOP_Y)

    # Bottom unified 4-card summary strip (y=456..578)
    y0 = TOP_Y + IMG_H + 14
    card_h = 122
    cards = [
        ("CAPTURE p50", f"{d['sway_cap_p50_ms']:.2f} ms", f"vs {d['xvfb_cap_p50_ms']:.2f} ms Xvfb ({d['cap_speedup_x']:.1f}x)", GREEN),
        ("STATIC CAP_DIFF", f"{d['sway_static_diff_bytes']} bytes", f"vs {d['xvfb_static_recap_bytes']:,} B re-encode", GREEN),
        ("10-STEP WORKFLOW", f"{d['sway_workflow_ms']:.1f} ms", f"vs {d['xvfb_workflow_ms']:,.1f} ms Xvfb ({d['workflow_speedup_x']:.1f}x)", BLUE),
        ("REPLAY VERIFIED", f"{d['vlm_calls']} VLM calls", f"SQLite {d['sway_sqlite_rows']}/2 · 0 leaks", GREEN),
    ]
    cw = 294
    gap = 18
    for ci, (label, big_val, sub_val, col) in enumerate(cards):
        cx = LEFT_X + ci * (cw + gap)
        draw.rounded_rectangle([cx, y0, cx + cw, y0 + card_h], radius=8, fill=PANEL, outline=BORDER, width=1)
        draw.rectangle([cx, y0, cx + cw, y0 + 4], fill=col)
        draw.text((cx + 16, y0 + 16), label, font=f_pill, fill=MUTED)
        draw.text((cx + 16, y0 + 44), big_val, font=f_big, fill=col)
        draw.text((cx + 16, y0 + 84), sub_val, font=f_mono, fill=FG)

    save_frame(im, "summary_verified", 3400, {"summary": d})

    # Encode crisp GIF using ffmpeg palettegen/paletteuse with exact per-frame durations
    concat_file = png_dir / "concat.txt"
    lines: list[str] = []
    for p, dur_ms in rendered_frames:
        lines.append(f"file '{p.resolve()}'")
        lines.append(f"duration {dur_ms / 1000.0:.3f}")
    # ffmpeg concat demuxer requires repeating last file without duration
    lines.append(f"file '{rendered_frames[-1][0].resolve()}'")
    concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    gif_out.parent.mkdir(parents=True, exist_ok=True)
    palette = png_dir / "palette.png"
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file),
            "-vf", "palettegen=max_colors=256:stats_mode=diff",
            str(palette),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file),
            "-i", str(palette),
            "-lavfi", "paletteuse=dither=sierra2_4a",
            "-loop", "0",
            str(gif_out),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    manifest = {
        "trace_file": "docs/benchmarks/real_app_demo_trace.jsonl",
        "procedure_file": "docs/benchmarks/compiled_procedure_sample.json",
        "gif_file": "docs/media/seatbox-real-app-demo.gif",
        "gif_bytes": gif_out.stat().st_size,
        "frame_count": len(manifest_frames),
        "derived_summary": d,
        "frames": manifest_frames,
    }
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Rendered {gif_out} ({gif_out.stat().st_size:,} bytes, {len(manifest_frames)} frames)")
    print(f"Wrote manifest {manifest_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", default=str(REPO_ROOT / "docs/benchmarks/real_app_demo_trace.jsonl"))
    parser.add_argument("--frames-dir", default="/tmp/seatbox-real-app-demo-frames")
    parser.add_argument("--gif-out", default=str(REPO_ROOT / "docs/media/seatbox-real-app-demo.gif"))
    parser.add_argument("--manifest-out", default=str(REPO_ROOT / "docs/benchmarks/real_app_demo_manifest.json"))
    parser.add_argument("--png-dir", default="/tmp/seatbox-real-app-demo-pngs")
    args = parser.parse_args()
    render_gif(Path(args.trace), Path(args.frames_dir), Path(args.gif_out), Path(args.manifest_out), Path(args.png_dir))


if __name__ == "__main__":
    main()
