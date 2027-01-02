"""ScreenSpot zero-shot GUI grounding evaluator for any Seatbox grounder endpoint.

Evaluates a local Vulkan llama-server (or any OpenAI-compatible vision endpoint) against a
JSONL dataset of `{image_path, instruction, bbox: [x1, y1, x2, y2], width, height}` samples
using normalized `0..1` boxes (or auto-detected pixel boxes). Reports hit accuracy, mean L2
center error, and p50/p95 latency.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

from seatbox.grounder_server import parse_grounder_point


@dataclass
class GroundingSampleResult:
    index: int
    instruction: str
    hit: bool
    pred_xy: list[float] | None
    center_l2: float | None
    latency_ms: float
    error: str = ""


def evaluate_point_in_bbox(
    pred_norm_xy: tuple[float, float] | None,
    bbox_norm: tuple[float, float, float, float],
) -> tuple[bool, float | None]:
    """Return `(inside_bbox, center_l2_distance)` in normalized `[0, 1]` coordinates."""
    if pred_norm_xy is None:
        return False, None
    px, py = pred_norm_xy
    x1, y1, x2, y2 = bbox_norm
    inside = (x1 <= px <= x2) and (y1 <= py <= y2)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    l2 = math.hypot(px - cx, py - cy)
    return inside, round(l2, 5)


def normalize_bbox(raw_bbox: list[float], width: int, height: int) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = (float(v) for v in raw_bbox[:4])
    if max(abs(x1), abs(y1), abs(x2), abs(y2)) > 1.5:
        w = max(1.0, float(width))
        h = max(1.0, float(height))
        x1, x2 = x1 / w, x2 / w
        y1, y2 = y1 / h, y2 / h
    return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))


def summarize_results(results: list[GroundingSampleResult], *, profile: str, endpoint: str) -> dict[str, Any]:
    n = len(results)
    hits = sum(1 for r in results if r.hit)
    l2s = [r.center_l2 for r in results if r.center_l2 is not None]
    lats = [r.latency_ms for r in results if not r.error]
    return {
        "profile": profile,
        "endpoint": endpoint,
        "samples": n,
        "hits": hits,
        "hit_accuracy": round(hits / n, 4) if n else 0.0,
        "mean_l2": round(sum(l2s) / len(l2s), 5) if l2s else None,
        "latency_p50_ms": round(statistics.median(lats), 1) if lats else None,
        "latency_p95_ms": round(sorted(lats)[min(len(lats) - 1, int(0.95 * len(lats)))], 1) if lats else None,
        "errors": sum(1 for r in results if r.error),
    }


_DIVE_RIL_SYSTEM = (
    "RIL visual reflex. Coordinates x,y are integers 0..1000 normalized to the image. "
    "Never click when asked to highlight/show/annotate — use annotate!x,y. "
    "Emit ONLY one «...» command. Never think or explain.\n"
    'Verbs: click!x,y | dbl!x,y | rclick!x,y | annotate!x,y | type!"txt" | key!combo | '
    'scroll!dir,n | open!"url" | app!"name" | switch!"target" | confirm!act | '
    'wait_speech! | noop! | stop! | escalate!plan,"why" | done!"msg"'
)


def parse_dive_ril_point(raw_text: str) -> tuple[float, float] | None:
    """Parse a Dive-Vision RIL coordinate response (`click!x,y` / `annotate!x,y`) into `[0, 1]` `(x, y)`."""
    import re

    m = re.search(r"(?:click|dbl|rclick|annotate)!\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)", str(raw_text or ""))
    if not m:
        return None
    x = max(0.0, min(1.0, float(m.group(1)) / 1000.0))
    y = max(0.0, min(1.0, float(m.group(2)) / 1000.0))
    return (x, y)


def query_grounder_endpoint(
    client: httpx.Client,
    endpoint: str,
    *,
    image_path: Path,
    instruction: str,
    profile: str,
    model: str = "",
) -> tuple[tuple[float, float] | None, float, str]:
    raw_bytes = image_path.read_bytes()
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
    if str(profile or "").strip().lower() == "dive-vision-0.8b":
        # Dive-Vision 0.8B v2.5 uses zero-think RIL via chat completions (avoids randomized media_marker).
        payload: dict[str, Any] = {
            "temperature": 0.0,
            "max_tokens": 32,
            "stop": ["»", "<|im_end|>"],
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {"role": "system", "content": _DIVE_RIL_SYSTEM},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                        {"type": "text", "text": f'SPEECH[final]: "click {instruction}"'},
                    ],
                },
            ],
        }
        if model:
            payload["model"] = model
        from seatbox.live_session import normalize_openai_chat_url

        url = normalize_openai_chat_url(endpoint)
        t0 = time.monotonic()
        resp = client.post(url, json=payload)
        dt_ms = (time.monotonic() - t0) * 1000.0
        if resp.status_code != 200:
            return None, round(dt_ms, 1), f"http_{resp.status_code}"
        msg = (((resp.json().get("choices") or [{}])[0]).get("message") or {})
        text = str(msg.get("content") or msg.get("reasoning_content") or "")
        pt = parse_dive_ril_point(text)
        if pt is None:
            pt = parse_grounder_point(text, profile=profile)
        return pt, round(dt_ms, 1), ""

    payload = {
        "temperature": 0.0,
        "max_tokens": 96,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    {
                        "type": "text",
                        "text": (
                            f'Locate the UI element: "{instruction}". '
                            'Respond with JSON only: {"found": true, "point": [x, y]} using 0..1000 coords.'
                        ),
                    },
                ],
            }
        ],
    }
    if model:
        payload["model"] = model
    from seatbox.live_session import normalize_openai_chat_url

    url = normalize_openai_chat_url(endpoint)

    t0 = time.monotonic()
    resp = client.post(url, json=payload)
    dt_ms = (time.monotonic() - t0) * 1000.0
    if resp.status_code != 200:
        return None, round(dt_ms, 1), f"http_{resp.status_code}"
    data = resp.json()
    msg = (((data.get("choices") or [{}])[0]).get("message") or {})
    text = str(msg.get("content") or msg.get("reasoning_content") or "")
    pt = parse_grounder_point(text, profile=profile)
    return pt, round(dt_ms, 1), ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate a Seatbox grounder endpoint on a ScreenSpot-format JSONL file.")
    ap.add_argument("--dataset", required=True, help="Path to JSONL with image_path, instruction, bbox, width, height")
    ap.add_argument("--endpoint", default="http://127.0.0.1:11480")
    ap.add_argument("--profile", default="qwen3vl-2b")
    ap.add_argument("--model", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=15.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    ds_path = Path(args.dataset)
    lines = [ln for ln in ds_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.limit > 0:
        lines = lines[: args.limit]

    results: list[GroundingSampleResult] = []
    with httpx.Client(timeout=args.timeout, trust_env=False) as client:
        for idx, line in enumerate(lines):
            item = json.loads(line)
            img_p = Path(item["image_path"])
            if not img_p.is_absolute():
                img_p = (ds_path.parent / img_p).resolve()
            bbox = normalize_bbox(item["bbox"], int(item.get("width", 1000)), int(item.get("height", 1000)))
            try:
                pt, lat_ms, err = query_grounder_endpoint(
                    client,
                    args.endpoint,
                    image_path=img_p,
                    instruction=str(item["instruction"]),
                    profile=args.profile,
                    model=args.model,
                )
            except Exception as exc:
                pt, lat_ms, err = None, 0.0, f"{type(exc).__name__}:{exc}"
            hit, l2 = evaluate_point_in_bbox(pt, bbox)
            results.append(
                GroundingSampleResult(
                    index=idx,
                    instruction=str(item["instruction"]),
                    hit=hit,
                    pred_xy=list(pt) if pt is not None else None,
                    center_l2=l2,
                    latency_ms=lat_ms,
                    error=err,
                )
            )

    summary = summarize_results(results, profile=args.profile, endpoint=args.endpoint)
    out = {"summary": summary, "results": [asdict(r) for r in results]}
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
