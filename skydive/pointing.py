"""Single-target and presence-first pointing with AX preference, crop remapping, and local Qwen3-VL llama-server."""
from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any

import httpx

DEFAULT_POINTING_URL = "http://127.0.0.1:11480/v1/chat/completions"
DEFAULT_POINTING_MODEL = "qwen3-vl:2b-instruct"


def normalize_pointing_url(url: str | None) -> str:
    raw = (url or os.environ.get("SKYDIVE_POINTING_URL", DEFAULT_POINTING_URL)).strip().rstrip("/")
    if raw.endswith("/chat/completions"):
        return raw
    if raw.endswith("/v1"):
        return raw + "/chat/completions"
    if "://" in raw and raw.count("/") == 2:
        return raw + "/v1/chat/completions"
    return raw

# Legacy bare [x1,y1,x2,y2] grammar (kept for backwards compatibility with locate_target)
BBOX_ARRAY_GRAMMAR = 'root ::= "[" num "," num "," num "," num "]"\nnum ::= [0-9]{1,4}\n'

# Presence-aware grammar requiring an explicit found / absent / ambiguous decision before dispatch
PRESENCE_BBOX_GRAMMAR = (
    'root ::= found | absent | ambiguous\n'
    'found ::= "{\\"status\\":\\"found\\",\\"bbox_2d\\":[" num "," num "," num "," num "]}"\n'
    'absent ::= "{\\"status\\":\\"absent\\"}"\n'
    'ambiguous ::= "{\\"status\\":\\"ambiguous\\",\\"count\\":" count "}"\n'
    'num ::= [0-9]{1,4}\n'
    'count ::= [2-9] | [1-9][0-9]\n'
)

PRESENCE_ONLY_GRAMMAR = (
    'root ::= "{\\"status\\":\\"found\\"}" | "{\\"status\\":\\"absent\\"}" | '
    '"{\\"status\\":\\"ambiguous\\",\\"count\\":" count "}"\n'
    'count ::= [2-9] | [1-9][0-9]\n'
)


@dataclass
class PointingResult:
    """Structured presence + localization outcome."""

    status: str  # "found" | "absent" | "ambiguous" | "error"
    point: tuple[float, float] | None = None
    bbox: tuple[float, float, float, float] | None = None
    source: str = "vision_full"  # "ax" | "vision_crop" | "vision_full" | "tracker"
    match_count: int = 0
    reason: str = ""
    corroborated: bool = False


def _strip_reasoning_tags(text: str) -> str:
    """Strip <think>...</think> (including unclosed mid-thought) reasoning traces before JSON parse (DeskDive #341)."""
    s = str(text or "").strip()
    if "<think>" in s:
        s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL | re.IGNORECASE).strip()
        if "<think>" in s:
            s = s.split("<think>", 1)[0].strip()
    if "</think>" in s:
        s = s.split("</think>", 1)[1].strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", s, re.S)
    return fenced[1].strip() if fenced else s


def _normalize_box_coords(
    box: list[Any],
    *,
    image_size: tuple[int, int] | None = None,
) -> list[float]:
    """Normalize [0..1] unit fractions, [0..1000] norm1000, or raw pixel boxes cleanly to [0..1000] (DeskDive #341)."""
    if not (isinstance(box, list) and len(box) == 4 and all(type(n) in (int, float) and math.isfinite(float(n)) for n in box)):
        raise ValueError("Expected 4 numeric box coordinates")
    vals = [float(v) for v in box]
    if any(v < 0 for v in vals):
        raise ValueError("Negative coordinate in box")
    # Unit-fraction coordinates [0.0 .. 1.0]
    if max(vals) <= 1.0 and any(0.0 < v < 1.0 for v in vals):
        return [v * 1000.0 for v in vals]
    # Raw pixel coordinates exceeding 1000 -> normalize using image_size
    if max(vals) > 1000.0:
        if image_size is not None and image_size[0] > 0 and image_size[1] > 0:
            iw, ih = float(image_size[0]), float(image_size[1])
            return [
                max(0.0, min(1000.0, vals[0] / iw * 1000.0)),
                max(0.0, min(1000.0, vals[1] / ih * 1000.0)),
                max(0.0, min(1000.0, vals[2] / iw * 1000.0)),
                max(0.0, min(1000.0, vals[3] / ih * 1000.0)),
            ]
        raise ValueError("Expected one normalized box")
    return vals


def _is_norm_coord(n: object) -> bool:
    return type(n) in (int, float) and 0 <= n <= 1000


def _box_center(box: object, *, image_size: tuple[int, int] | None = None) -> tuple[float, float]:
    norm = _normalize_box_coords(box, image_size=image_size) if isinstance(box, list) else None
    if norm is None:
        raise ValueError("Expected one normalized box")
    left, top, right, bottom = norm
    if left >= right or top >= bottom:
        raise ValueError("Empty or inverted box")
    return (left + right) / 2, (top + bottom) / 2


_XML_POINT_RE = re.compile(
    r"<point(?:\s+[^>]*?x\s*=\s*['\"]?([0-9.]+)['\"]?\s+y\s*=\s*['\"]?([0-9.]+)['\"]?[^>]*?/?>|>\s*([0-9.]+)\s*,\s*([0-9.]+)\s*</point>)",
    re.IGNORECASE,
)
_CLICK_CALL_RE = re.compile(r"click\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\)", re.IGNORECASE)


def _unrotate_norm_point(nx: float, ny: float, rotation: int) -> tuple[float, float]:
    rot = int(rotation) % 360
    if rot == 90:
        return ny, 1000.0 - nx
    if rot == 180:
        return 1000.0 - nx, 1000.0 - ny
    if rot == 270:
        return 1000.0 - ny, nx
    return nx, ny


def parse_coordinate_contract(
    raw: Any,
    *,
    units: str | None = None,
    image_size: tuple[int, int] | None = None,
    crop_origin: tuple[int, int] | None = None,
    crop_size: tuple[int, int] | None = None,
    display_size: tuple[int, int] | None = None,
    dpi_scale: float = 1.0,
    rotation: int = 0,
) -> tuple[float, float]:
    """Unified coordinate contract (Task 1) normalizing pixels, 0..1, or 0..1000 into canonical 0..1000 display space.

    Accepts lists (`[x, y]`, `[x1, y1, x2, y2]`), structured dicts (`{"point": ..., "units": "pixels"}`,
    `{"point_2d": ...}`, `{"bbox_2d": ...}`), `<point x="..." y="..."/>`, `<point>x, y</point>`,
    and `click(x, y)` strings. Rejects out-of-range, negative, or ambiguous unit inputs.
    """
    eff_units = str(units or "").strip().lower()
    val = raw
    if isinstance(raw, str):
        cleaned = _strip_reasoning_tags(raw)
        m_xml = _XML_POINT_RE.search(cleaned)
        m_clk = _CLICK_CALL_RE.search(cleaned)
        if m_xml:
            xs = m_xml.group(1) if m_xml.group(1) is not None else m_xml.group(3)
            ys = m_xml.group(2) if m_xml.group(2) is not None else m_xml.group(4)
            val = [float(xs), float(ys)]
        elif m_clk:
            val = [float(m_clk.group(1)), float(m_clk.group(2))]
        else:
            val = json.loads(cleaned)

    if isinstance(val, dict):
        if not eff_units and val.get("units"):
            eff_units = str(val["units"]).strip().lower()
        keys = val.keys() & {"point", "point_2d", "bbox_2d"}
        if len(keys) != 1:
            raise ValueError("Coordinate object must define exactly one of point, point_2d, or bbox_2d")
        val = val[keys.pop()]

    if not isinstance(val, (list, tuple)) or len(val) not in (2, 4):
        raise ValueError("Expected 2-element point or 4-element box")
    nums = [float(v) for v in val]
    if any(not math.isfinite(v) or v < 0.0 for v in nums):
        raise ValueError("Coordinates must be finite and non-negative")

    if len(nums) == 4:
        if nums[0] >= nums[2] or nums[1] >= nums[3]:
            raise ValueError("Empty or inverted bounding box")
        px, py = (nums[0] + nums[2]) / 2.0, (nums[1] + nums[3]) / 2.0
    else:
        px, py = nums[0], nums[1]

    # Convert to canonical 0..1000 inside image/crop space according to declared (or inferred) units
    if eff_units in ("0..1", "unit", "fraction"):
        if px > 1.0 or py > 1.0:
            raise ValueError(f"Unit coordinate out of [0,1] range: {(px, py)}")
        nx, ny = px * 1000.0, py * 1000.0
    elif eff_units in ("pixels", "px", "screen"):
        ref_size = crop_size or image_size or display_size
        if ref_size is None or ref_size[0] <= 0 or ref_size[1] <= 0:
            raise ValueError("Pixel coordinates require positive image_size/crop_size")
        scale = max(0.25, float(dpi_scale))
        rw, rh = float(ref_size[0]) * scale, float(ref_size[1]) * scale
        if px > rw or py > rh:
            raise ValueError(f"Pixel coordinate {(px, py)} exceeds bounds {(rw, rh)}")
        nx, ny = (px / rw) * 1000.0, (py / rh) * 1000.0
    elif eff_units in ("0..1000", "norm1000", "normalized"):
        if px > 1000.0 or py > 1000.0:
            raise ValueError(f"Normalized coordinate out of [0,1000] range: {(px, py)}")
        nx, ny = px, py
    elif not eff_units:
        # Backward-compatible inference when units omitted
        if max(px, py) <= 1.0 and (0.0 < px < 1.0 or 0.0 < py < 1.0):
            nx, ny = px * 1000.0, py * 1000.0
        elif max(px, py) > 1000.0:
            ref_size = crop_size or image_size or display_size
            if ref_size is None or ref_size[0] <= 0 or ref_size[1] <= 0:
                raise ValueError("Out-of-range coordinate without declared image_size")
            if px > ref_size[0] or py > ref_size[1]:
                raise ValueError(f"Coordinate {(px, py)} exceeds image_size {ref_size}")
            nx, ny = (px / float(ref_size[0])) * 1000.0, (py / float(ref_size[1])) * 1000.0
        else:
            nx, ny = px, py
    else:
        raise ValueError(f"Unknown coordinate units: {eff_units!r}")

    if rotation:
        nx, ny = _unrotate_norm_point(nx, ny, rotation)

    # Remap from crop space into full display space when crop_origin & display_size are provided
    if crop_origin is not None and crop_size is not None and display_size is not None:
        dw, dh = max(1, int(display_size[0])), max(1, int(display_size[1]))
        cx, cy = int(crop_origin[0]), int(crop_origin[1])
        cw, ch = max(1, int(crop_size[0])), max(1, int(crop_size[1]))
        full_x = cx + (nx / 1000.0) * cw
        full_y = cy + (ny / 1000.0) * ch
        nx = max(0.0, min(1000.0, (full_x / float(dw)) * 1000.0))
        ny = max(0.0, min(1000.0, (full_y / float(dh)) * 1000.0))

    return round(nx, 3), round(ny, 3)


def locate_target_consensus(
    candidates: list[PointingResult],
    *,
    tolerance_norm: float = 25.0,
) -> PointingResult:
    """Compare independent grounding candidates and require spatial agreement before returning 'found'."""
    valid = [c for c in candidates if c is not None and c.status == "found" and c.point is not None]
    if len(valid) < 2:
        return PointingResult(
            status="ambiguous" if any(c.status == "ambiguous" for c in candidates if c) else "absent",
            reason="insufficient_consensus_candidates",
            corroborated=False,
        )
    p0, p1 = valid[0].point, valid[1].point
    assert p0 is not None and p1 is not None
    dist = math.hypot(p0[0] - p1[0], p0[1] - p1[1])
    if dist <= float(tolerance_norm):
        avg = (round((p0[0] + p1[0]) / 2.0, 2), round((p0[1] + p1[1]) / 2.0, 2))
        return PointingResult(
            status="found",
            point=avg,
            bbox=valid[0].bbox,
            source="consensus",
            match_count=1,
            reason=f"consensus_dist={dist:.1f}",
            corroborated=True,
        )
    return PointingResult(
        status="ambiguous",
        point=None,
        source="consensus_disagreed",
        match_count=len(valid),
        reason=f"consensus_disagreed_dist={dist:.1f}_gt_{tolerance_norm:.1f}",
        corroborated=False,
    )


def parse_point(text: str, *, image_size: tuple[int, int] | None = None) -> tuple[float, float]:
    cleaned = _strip_reasoning_tags(text)
    if _XML_POINT_RE.search(cleaned) or _CLICK_CALL_RE.search(cleaned):
        return parse_coordinate_contract(cleaned, image_size=image_size)
    value = json.loads(cleaned)
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    from_dict = isinstance(value, dict)
    if from_dict:
        if value.get("units"):
            return parse_coordinate_contract(value, image_size=image_size)
        keys = value.keys() & {"point", "point_2d", "bbox_2d"}
        if len(keys) != 1:
            raise ValueError("Expected one point")
        key = keys.pop()
        value = value[key]
        if key == "bbox_2d":
            return _box_center(value, image_size=image_size)
    if not from_dict and isinstance(value, list) and len(value) == 4:
        return _box_center(value, image_size=image_size)
    if not (isinstance(value, list) and len(value) == 2 and all(type(n) in (int, float) and math.isfinite(float(n)) for n in value)):
        raise ValueError("Expected one normalized point")
    px, py = float(value[0]), float(value[1])
    if px < 0 or py < 0:
        raise ValueError("Expected one normalized point")
    if max(px, py) <= 1.0 and (0.0 < px < 1.0 or 0.0 < py < 1.0):
        return (px * 1000.0, py * 1000.0)
    if max(px, py) > 1000.0:
        if image_size is not None and image_size[0] > 0 and image_size[1] > 0:
            return (
                max(0.0, min(1000.0, px / image_size[0] * 1000.0)),
                max(0.0, min(1000.0, py / image_size[1] * 1000.0)),
            )
        raise ValueError("Expected one normalized point")
    return (px, py)


def _parse_status_dict(obj: dict[str, Any], raw: str, source: str) -> PointingResult:
    st = str(obj.get("status", "")).strip().lower()
    if st == "absent":
        return PointingResult(status="absent", source=source, match_count=0, reason="model_reported_absent")
    if st == "ambiguous":
        cnt = int(obj.get("count", 2) or 2)
        return PointingResult(status="ambiguous", source=source, match_count=max(2, cnt), reason="model_reported_ambiguous")
    if st != "found":
        return PointingResult(status="error", source=source, reason=f"unknown_status:{st}")
    if "bbox_2d" in obj:
        try:
            box = obj["bbox_2d"]
            pt = _box_center(box)
            return PointingResult(
                status="found", point=pt,
                bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                source=source, match_count=1,
            )
        except ValueError as exc:
            return PointingResult(status="error", source=source, reason=f"invalid_bbox:{exc}")
    if "point" in obj or "point_2d" in obj:
        try:
            return PointingResult(status="found", point=parse_point(raw), source=source, match_count=1)
        except ValueError as exc:
            return PointingResult(status="error", source=source, reason=f"invalid_point:{exc}")
    return PointingResult(status="found", point=None, source=source, match_count=1)


def parse_pointing_response(
    text: str,
    *,
    source: str = "vision_full",
    image_size: tuple[int, int] | None = None,
) -> PointingResult:
    """Parse structured presence/bbox output, keeping parse errors distinct from 'absent'."""
    try:
        raw = _strip_reasoning_tags(text)
        obj = json.loads(raw)
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        return PointingResult(status="error", source=source, reason=f"parse_error:{exc}")

    if isinstance(obj, dict) and "status" in obj:
        return _parse_status_dict(obj, raw, source)

    try:
        pt = parse_point(raw, image_size=image_size)
        bbox = None
        if isinstance(obj, list) and len(obj) == 4:
            norm = _normalize_box_coords(obj, image_size=image_size)
            bbox = (norm[0], norm[1], norm[2], norm[3])
        return PointingResult(status="found", point=pt, bbox=bbox, source=source, match_count=1)
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        return PointingResult(status="error", source=source, reason=f"parse_error:{exc}")


def remap_crop_point(
    pt: tuple[float, float],
    crop_rect: tuple[int, int, int, int],
    display_size: tuple[int, int],
) -> tuple[float, float]:
    """Map a 0..1000 normalized point inside `crop_rect` (rx, ry, rw, rh) to 0..1000 full-display coords."""
    rx, ry, rw, rh = crop_rect
    dw, dh = max(1, display_size[0]), max(1, display_size[1])
    gx_px = rx + (pt[0] / 1000.0) * rw
    gy_px = ry + (pt[1] / 1000.0) * rh
    gx = max(0.0, min(1000.0, gx_px / dw * 1000.0))
    gy = max(0.0, min(1000.0, gy_px / dh * 1000.0))
    return (gx, gy)


def _locate_via_ax(
    ax: Any,
    description: str,
    display_size: tuple[int, int],
) -> PointingResult | None:
    """Return unique AX hit or 'ambiguous' if multiple AX controls match; None if AX cannot decide."""
    if ax is None or not hasattr(ax, "all_nodes"):
        return None
    desc_l = description.strip().lower()
    if not desc_l:
        return None
    nodes = ax.all_nodes()
    exact = [n for n in nodes if n.name.strip().lower() == desc_l and "disabled" not in n.states]
    matches = exact or [n for n in nodes if desc_l in n.name.strip().lower() and "disabled" not in n.states]
    if len(matches) > 1:
        return PointingResult(
            status="ambiguous",
            source="ax",
            match_count=len(matches),
            reason=f"ax_multiple_matches:{len(matches)}",
        )
    if len(matches) == 1:
        node = matches[0]
        center = node.center()
        if center is None:
            return None  # Degenerate or missing bounds -> fall back to visual crop
        dw, dh = max(1, display_size[0]), max(1, display_size[1])
        nx = max(0.0, min(1000.0, center[0] / dw * 1000.0))
        ny = max(0.0, min(1000.0, center[1] / dh * 1000.0))
        return PointingResult(
            status="found",
            point=(nx, ny),
            source="ax",
            match_count=1,
            corroborated=True,
        )
    return None


async def _post_vision(
    client: httpx.AsyncClient,
    endpoint: str,
    model_name: str,
    image_uri: str,
    prompt: str,
    *,
    grammar: str | None = None,
    max_tokens: int = 48,
) -> str:
    payload: dict[str, object] = {
        "model": model_name,
        "temperature": 0,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image_uri}},
            {"type": "text", "text": prompt},
        ]}],
    }
    if grammar:
        payload["grammar"] = grammar
    response = await client.post(endpoint, json=payload)
    response.raise_for_status()
    return str(response.json()["choices"][0]["message"]["content"])


async def locate_target(
    jpeg: bytes,
    description: str,
    *,
    url: str | None = None,
    model: str | None = None,
    use_grammar: bool = True,
    client: httpx.AsyncClient | None = None,
) -> tuple[float, float]:
    endpoint = normalize_pointing_url(url)
    model_name = model or os.environ.get("SKYDIVE_POINTING_MODEL", DEFAULT_POINTING_MODEL)
    image = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    prompt = f"Locate the {description}. Output its bounding box in JSON format."
    grammar = BBOX_ARRAY_GRAMMAR if use_grammar else None
    max_tokens = 20 if use_grammar else 48

    if client is not None:
        raw = await _post_vision(client, endpoint, model_name, image, prompt, grammar=grammar, max_tokens=max_tokens)
        return parse_point(raw)

    async with httpx.AsyncClient(trust_env=False, timeout=30) as temp_client:
        raw = await _post_vision(temp_client, endpoint, model_name, image, prompt, grammar=grammar, max_tokens=max_tokens)
        return parse_point(raw)


def _ocr_tsv_hits(
    gray_arr: Any,
    scale: int,
    target_tokens: list[str],
    env: dict[str, str],
) -> list[tuple[float, float, int, int, int, int]]:
    from PIL import Image

    img = Image.fromarray(gray_arr)
    up = img.resize((img.width * scale, img.height * scale), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    up.save(buf, format="PNG")
    proc = subprocess.run(
        ["tesseract", "stdin", "stdout", "--psm", "11", "tsv"],
        input=buf.getvalue(),
        env=env,
        capture_output=True,
        timeout=15.0,
    )
    if proc.returncode != 0:
        return []

    words: list[tuple[tuple[int, int, int], str, int, int, int, int]] = []
    for ln in proc.stdout.decode("utf-8", errors="ignore").splitlines()[1:]:
        cols = ln.split("\t")
        if len(cols) < 12:
            continue
        raw_w = cols[11].strip().strip(".,:;!?[]()'\"’‘“”").lower()
        if not raw_w:
            continue
        try:
            line_key = (int(cols[2]), int(cols[3]), int(cols[4]))
            x = int(cols[6]) // scale
            y = int(cols[7]) // scale
            bw = int(cols[8]) // scale
            bh = int(cols[9]) // scale
        except ValueError:
            continue
        if bw > 0 and bh > 0:
            words.append((line_key, raw_w, x, y, x + bw, y + bh))

    n_tok = len(target_tokens)
    hits: list[tuple[float, float, int, int, int, int]] = []
    for i in range(len(words) - n_tok + 1):
        span = words[i : i + n_tok]
        if n_tok > 1 and any(w[0] != span[0][0] for w in span[1:]):
            continue
        if [w[1] for w in span] == target_tokens:
            x1 = min(w[2] for w in span)
            y1 = min(w[3] for w in span)
            x2 = max(w[4] for w in span)
            y2 = max(w[5] for w in span)
            hits.append(((x1 + x2) / 2.0, (y1 + y2) / 2.0, x1, y1, x2, y2))
    return hits


def locate_target_ocr(
    jpeg: bytes,
    description: str,
    *,
    crop_rect: tuple[int, int, int, int] | None = None,
    display_size: tuple[int, int] = (1920, 1080),
) -> PointingResult:
    """Local Tesseract TSV text locator using a dual-pass border-suppressed RGB contrast filter."""
    if not shutil.which("tesseract"):
        return PointingResult(status="unavailable", source="local_ocr", reason="tesseract_not_installed")
    tokens = [t.strip(".,:;!?[]()'\"’‘“”").lower() for t in description.strip().split() if t.strip(".,:;!?[]()'\"’‘“”")]
    if not tokens:
        return PointingResult(status="error", source="local_ocr", reason="empty_description")
    try:
        import numpy as np
        from PIL import Image, ImageFilter
    except ImportError as exc:
        return PointingResult(status="unavailable", source="local_ocr", reason=f"pillow_numpy_unavailable:{exc}")

    try:
        img_rgb = Image.open(io.BytesIO(jpeg)).convert("RGB")
        iw, ih = max(1, img_rgb.width), max(1, img_rgb.height)
        rgb = np.asarray(img_rgb)
        min_ch = rgb.min(axis=2)
        blur_min = np.asarray(Image.fromarray(min_ch).filter(ImageFilter.BoxBlur(radius=9)))
        bright_on_color = np.where((min_ch > 180) & (blur_min > 180), 255, 255 - min_ch).astype(np.uint8)
        max_ch = rgb.max(axis=2)
        dark_on_light = np.where(max_ch > 150, 255, max_ch).astype(np.uint8)

        env = dict(os.environ)
        env["OMP_THREAD_LIMIT"] = "1"
        hits = _ocr_tsv_hits(bright_on_color, 2, tokens, env)
        hits.extend(_ocr_tsv_hits(dark_on_light, 2, tokens, env))
    except Exception as exc:
        return PointingResult(status="error", source="local_ocr", reason=f"ocr_failed:{exc}")

    dedup: list[tuple[float, float, int, int, int, int]] = []
    for h in hits:
        if not any(abs(h[0] - d[0]) < 16 and abs(h[1] - d[1]) < 16 for d in dedup):
            dedup.append(h)

    if not dedup:
        return PointingResult(status="absent", source="local_ocr", match_count=0, reason="ocr_not_found")
    if len(dedup) > 1:
        return PointingResult(
            status="ambiguous",
            source="local_ocr",
            match_count=len(dedup),
            reason=f"ocr_multiple_matches:{len(dedup)}",
        )

    cx, cy, x1, y1, x2, y2 = dedup[0]
    norm_pt = (max(0.0, min(1000.0, cx / iw * 1000.0)), max(0.0, min(1000.0, cy / ih * 1000.0)))
    norm_bbox = (
        max(0.0, min(1000.0, x1 / iw * 1000.0)),
        max(0.0, min(1000.0, y1 / ih * 1000.0)),
        max(0.0, min(1000.0, x2 / iw * 1000.0)),
        max(0.0, min(1000.0, y2 / ih * 1000.0)),
    )
    if crop_rect is not None:
        norm_pt = remap_crop_point(norm_pt, crop_rect, display_size)
    return PointingResult(
        status="found",
        point=norm_pt,
        bbox=norm_bbox,
        source="local_ocr",
        match_count=1,
    )


async def locate_target_checked(
    jpeg: bytes,
    description: str,
    *,
    ax: Any = None,
    crop_rect: tuple[int, int, int, int] | None = None,
    display_size: tuple[int, int] = (1920, 1080),
    strategy: str = "structured",  # "structured" | "two_stage"
    corroborate: bool = False,
    corroborate_url: str | None = None,
    corroborate_model: str | None = None,
    corroborate_jpeg: bytes | None = None,
    url: str | None = None,
    model: str | None = None,
    use_grammar: bool = True,
    client: httpx.AsyncClient | None = None,
) -> PointingResult:
    """Presence-first localization: unique AX -> window crop / full frame with explicit absent/ambiguous."""
    ax_hit = _locate_via_ax(ax, description, display_size)
    if ax_hit is not None:
        return ax_hit

    endpoint = normalize_pointing_url(url)
    model_name = model or os.environ.get("SKYDIVE_POINTING_MODEL", DEFAULT_POINTING_MODEL)
    image = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    source = "vision_crop" if crop_rect is not None else "vision_full"

    async def _run(http: httpx.AsyncClient) -> PointingResult:
        if strategy == "two_stage":
            p_prompt = (
                f'Is the "{description}" uniquely visible? Reply JSON: '
                '{"status":"found"} or {"status":"absent"} or {"status":"ambiguous","count":N}.'
            )
            raw_p = await _post_vision(
                http, endpoint, model_name, image, p_prompt,
                grammar=PRESENCE_ONLY_GRAMMAR if use_grammar else None,
                max_tokens=24,
            )
            p_res = parse_pointing_response(raw_p, source=source)
            if p_res.status != "found":
                return p_res
            loc_prompt = (
                f'Locate the "{description}". Output JSON: '
                '{"status":"found","bbox_2d":[x1,y1,x2,y2]} or {"status":"absent"}.'
            )
            raw_loc = await _post_vision(
                http, endpoint, model_name, image, loc_prompt,
                grammar=PRESENCE_BBOX_GRAMMAR if use_grammar else None,
                max_tokens=40,
            )
            res = parse_pointing_response(raw_loc, source=source)
        else:
            prompt = (
                f'Locate the "{description}" if uniquely visible. Output JSON: '
                '{"status":"found","bbox_2d":[x1,y1,x2,y2]}, {"status":"absent"}, '
                'or {"status":"ambiguous","count":N}.'
            )
            raw = await _post_vision(
                http, endpoint, model_name, image, prompt,
                grammar=PRESENCE_BBOX_GRAMMAR if use_grammar else None,
                max_tokens=40,
            )
            res = parse_pointing_response(raw, source=source)

        if res.status == "found" and res.point is not None:
            if corroborate:
                c_endpoint = corroborate_url or endpoint
                c_model = corroborate_model or model_name
                c_jpeg = corroborate_jpeg if corroborate_jpeg is not None else jpeg
                independent = (
                    (c_endpoint != endpoint)
                    or (c_model != model_name)
                    or (c_jpeg != jpeg)
                )
                if not independent:
                    # Do not pretend re-asking the same model on the exact same image is corroboration.
                    res.corroborated = False
                    res.reason = res.reason or "no_independent_corroborator"
                else:
                    c_image = "data:image/jpeg;base64," + base64.b64encode(c_jpeg).decode("ascii")
                    c_prompt = (
                        f'Confirm whether "{description}" is still uniquely present. '
                        'Output {"status":"found"} or {"status":"absent"} or {"status":"ambiguous","count":N}.'
                    )
                    raw_c = await _post_vision(
                        http, c_endpoint, c_model, c_image, c_prompt,
                        grammar=PRESENCE_ONLY_GRAMMAR if use_grammar else None,
                        max_tokens=24,
                    )
                    c_res = parse_pointing_response(raw_c, source=source)
                    if c_res.status != "found":
                        return PointingResult(
                            status=c_res.status if c_res.status in ("absent", "ambiguous") else "error",
                            source=source,
                            reason=f"corroboration_failed:{c_res.status}",
                        )
                    res.corroborated = True
            if crop_rect is not None:
                res.point = remap_crop_point(res.point, crop_rect, display_size)
        return res

    try:
        if client is not None:
            return await _run(client)
        async with httpx.AsyncClient(trust_env=False, timeout=30) as temp_client:
            return await _run(temp_client)
    except (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError, httpx.HTTPStatusError, OSError) as exc:
        return PointingResult(
            status="unavailable",
            source=source,
            match_count=0,
            reason=f"grounder_unreachable:{type(exc).__name__}",
        )


async def locate_targets_kv_cached(
    jpeg: bytes,
    descriptions: list[str],
    *,
    url: str | None = None,
    model: str | None = None,
    use_grammar: bool = True,
    client: httpx.AsyncClient | None = None,
    should_stop: Any = None,
) -> list[PointingResult]:
    """Locate multiple UI targets on one static JPEG, exploiting llama-server's KV image-token cache.

    Reuses the identical base64 `image_url` prefix across every target so target #1 pays vision
    prefill (~580 ms on RX 6600) and targets #2..N hit KV cache (~200 ms each) with full
    single-target bbox accuracy.
    """
    if not descriptions:
        return []
    endpoint = normalize_pointing_url(url)
    model_name = model or os.environ.get("SKYDIVE_POINTING_MODEL", DEFAULT_POINTING_MODEL)
    image_uri = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    grammar = BBOX_ARRAY_GRAMMAR if use_grammar else None
    max_tokens = 20 if use_grammar else 48

    async def _run(http: httpx.AsyncClient) -> list[PointingResult]:
        results: list[PointingResult] = []
        for idx, desc in enumerate(descriptions):
            if should_stop is not None and should_stop():
                results.append(PointingResult(status="unavailable", source="vision_full", match_count=0, reason="aborted"))
                continue
            prompt = f'Locate "{desc}". Output bbox_2d as [x1,y1,x2,y2] (0..1000).'
            try:
                raw = await _post_vision(
                    http,
                    endpoint,
                    model_name,
                    image_uri,
                    prompt,
                    grammar=grammar,
                    max_tokens=max_tokens,
                )
                src = "vision_kv_cache" if idx > 0 else "vision_full"
                results.append(parse_pointing_response(raw, source=src))
            except (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError, httpx.HTTPStatusError, OSError) as exc:
                results.append(PointingResult(
                    status="unavailable",
                    source="vision_full",
                    match_count=0,
                    reason=f"grounder_unreachable:{type(exc).__name__}",
                ))
        return results

    if client is not None:
        return await _run(client)
    async with httpx.AsyncClient(trust_env=False, timeout=30) as temp_client:
        return await _run(temp_client)


async def locate_target_zoom_refine(
    jpeg: bytes,
    description: str,
    *,
    coarse: PointingResult | None = None,
    crop_px: int = 448,
    url: str | None = None,
    model: str | None = None,
    use_grammar: bool = True,
    client: httpx.AsyncClient | None = None,
) -> PointingResult:
    """Opt-in 2-pass HiDPI zoom-crop grounding (DeskDive #342): coarse locate -> 1:1 native crop refine."""
    from PIL import Image

    with Image.open(io.BytesIO(jpeg)) as im:
        iw, ih = max(1, im.width), max(1, im.height)
        rgb = im.convert("RGB")

    base = coarse
    if base is None:
        res_list = await locate_targets_kv_cached(
            jpeg, [description], url=url, model=model, use_grammar=use_grammar, client=client,
        )
        base = res_list[0] if res_list else PointingResult(status="absent", source="vision_full")
    if base.status != "found" or base.point is None:
        return base

    cx = int(round((base.point[0] / 1000.0) * iw))
    cy = int(round((base.point[1] / 1000.0) * ih))
    half = max(64, int(crop_px) // 2)
    x1 = max(0, min(iw - 1, cx - half))
    y1 = max(0, min(ih - 1, cy - half))
    x2 = min(iw, x1 + min(iw, half * 2))
    y2 = min(ih, y1 + min(ih, half * 2))
    x1 = max(0, x2 - min(iw, half * 2))
    y1 = max(0, y2 - min(ih, half * 2))
    cw, ch = max(1, x2 - x1), max(1, y2 - y1)

    crop_img = rgb.crop((x1, y1, x2, y2))
    buf = io.BytesIO()
    crop_img.save(buf, format="JPEG", quality=92, subsampling=0)
    crop_jpeg = buf.getvalue()

    refined_list = await locate_targets_kv_cached(
        crop_jpeg, [description], url=url, model=model, use_grammar=use_grammar, client=client,
    )
    refined = refined_list[0] if refined_list else None
    if refined is None or refined.status != "found" or refined.point is None:
        return base

    mapped_pt = remap_crop_point(refined.point, (x1, y1, cw, ch), (iw, ih))
    mapped_bbox = None
    if refined.bbox is not None:
        p1 = remap_crop_point((refined.bbox[0], refined.bbox[1]), (x1, y1, cw, ch), (iw, ih))
        p2 = remap_crop_point((refined.bbox[2], refined.bbox[3]), (x1, y1, cw, ch), (iw, ih))
        mapped_bbox = (p1[0], p1[1], p2[0], p2[1])
    return PointingResult(
        status="found",
        point=mapped_pt,
        bbox=mapped_bbox or base.bbox,
        source="vision_zoom_crop",
        match_count=1,
        corroborated=True,
    )
