"""Visual privacy redaction for protected password / 2FA fields before VLM image egress.

Fast-path invariant:
  - When no protected bounding boxes exist, returns the original JPEG bytes untouched
    with 0 PIL decode/encode cost.
  - When protected nodes with valid bounds exist, paints solid (0, 0, 0) black boxes over
    those exact regions (mapped from logical display coordinates into JPEG image space).
"""
from __future__ import annotations

import io
import re
from collections.abc import Iterable
from typing import Any

from PIL import Image, ImageDraw

_SENSITIVE_FIELD = re.compile(
    r"password|passwd|passcode|(?:^|[^a-z])(?:2fa|t?otp)(?:$|[^a-z])|verification[ _-]?code|one[ _-]?time[ _-]?code",
    re.IGNORECASE,
)


def sensitive_name(name: str) -> bool:
    return bool(_SENSITIVE_FIELD.search(name))


def is_sensitive_node(node: Any) -> bool:
    role = str(getattr(node, "role", "")).strip().lower()
    states = {str(s).lower() for s in getattr(node, "states", ())}
    name = str(getattr(node, "name", "")).strip().lower()
    return bool(
        getattr(node, "protected", False) or role == "password text" or states & {"protected", "secret"}
        or sensitive_name(name)
    )


def extract_protected_rects(
    *,
    ax_nodes: Iterable[Any] = (),
    dom_elements: Iterable[dict[str, Any]] = (),
) -> list[tuple[int, int, int, int]]:
    """Collect logical (x, y, w, h) bounding boxes for password/protected/2FA fields."""
    rects: list[tuple[int, int, int, int]] = []
    for node in ax_nodes:
        if not is_sensitive_node(node):
            continue
        if not getattr(node, "bounds_valid", True):
            continue
        b = getattr(node, "bounds", None)
        if isinstance(b, (tuple, list)) and len(b) == 4:
            x, y, w, h = (int(v) for v in b)
            if w > 0 and h > 0:
                rects.append((x, y, w, h))

    for el in dom_elements:
        if not isinstance(el, dict):
            continue
        if not el.get("protected"):
            continue
        b = el.get("bounds") or el.get("rect")
        if isinstance(b, (tuple, list)) and len(b) == 4:
            x, y, w, h = (int(v) for v in b)
            if w > 0 and h > 0:
                rects.append((x, y, w, h))
        elif isinstance(b, dict) and all(k in b for k in ("x", "y", "width", "height")):
            x, y, w, h = int(b["x"]), int(b["y"]), int(b["width"]), int(b["height"])
            if w > 0 and h > 0:
                rects.append((x, y, w, h))

    return rects


def mask_jpeg_regions(
    jpeg_bytes: bytes,
    rects: list[tuple[int, int, int, int]],
    *,
    src_size: tuple[int, int],
    crop_bbox: tuple[int, int, int, int] | None = None,
    quality: int = 82,
    pad_px: int = 2,
) -> tuple[bytes, int]:
    """Paint solid black (0, 0, 0) boxes over protected rects on outbound JPEG bytes.

    Returns (possibly_masked_jpeg_bytes, masked_rect_count).
    Zero decode/encode overhead when `rects` is empty.
    """
    if not rects or not jpeg_bytes:
        return jpeg_bytes, 0

    src_w = max(1, int(src_size[0]))
    src_h = max(1, int(src_size[1]))

    with Image.open(io.BytesIO(jpeg_bytes)) as im:
        rgb = im.convert("RGB")
    iw, ih = rgb.size

    if crop_bbox is not None:
        cx, cy, cw, ch = (int(v) for v in crop_bbox)
        cw = max(1, cw)
        ch = max(1, ch)
        sx = iw / float(cw)
        sy = ih / float(ch)
        ox, oy = cx, cy
    else:
        sx = iw / float(src_w)
        sy = ih / float(src_h)
        ox, oy = 0, 0

    draw = ImageDraw.Draw(rgb)
    masked = 0
    for rx, ry, rw, rh in rects:
        x1 = int((rx - ox) * sx) - pad_px
        y1 = int((ry - oy) * sy) - pad_px
        x2 = int((rx - ox + rw) * sx) + pad_px
        y2 = int((ry - oy + rh) * sy) + pad_px
        if x2 <= 0 or y2 <= 0 or x1 >= iw or y1 >= ih:
            continue
        x1 = max(0, min(iw - 1, x1))
        y1 = max(0, min(ih - 1, y1))
        x2 = max(x1, min(iw - 1, x2))
        y2 = max(y1, min(ih - 1, y2))
        draw.rectangle([x1, y1, x2, y2], fill=(0, 0, 0))
        masked += 1

    if masked == 0:
        return jpeg_bytes, 0

    out = io.BytesIO()
    rgb.save(out, format="JPEG", quality=int(quality), subsampling=0)
    return out.getvalue(), masked


def outbound_jpeg(runtime: Any, frame: Any, *, crop: tuple[int, int, int, int] | None = None) -> tuple[bytes, int]:
    """Apply one image policy to MCP, HTTP, WebSocket, pointing and agent output.

    Never modify the shared frame. Known protected controls with unreliable bounds
    require masking the entire image. Unexposed controls cannot be inferred from AX.
    """
    policy = getattr(getattr(runtime, "executor", None), "policy", None)
    if policy is not None and (not policy.allow_observe or not policy.allow_image_egress):
        raise PermissionError("image_egress_disabled_by_policy")
    ax = getattr(runtime, "ax", None)
    if ax is None or not frame.jpeg_bytes or (policy and not policy.mask_protected_regions):
        return frame.jpeg_bytes, 0
    try:
        known = [{"bounds": n.bounds if n.bounds_valid else None} for n in ax.all_nodes() if is_sensitive_node(n)]
        if hasattr(ax, "privacy_nodes"):
            known.extend(ax.privacy_nodes())
    except Exception:
        # A failed scan must not expose pixels or lose a completed action's receipt.
        known = [{"bounds": None}]
    if not known:
        return frame.jpeg_bytes, 0
    client = runtime.client
    ox = int(getattr(client, "logical_x", 0))
    oy = int(getattr(client, "logical_y", 0))
    size = (frame.src_width, frame.src_height)
    region = getattr(frame, "logical_diff_bbox", None) or crop
    rects = set()
    for node in known:
        if not node.get("bounds"):
            rects = {region or (0, 0, *size)}
            break
        x, y, w, h = node["bounds"]
        rects.add((x - ox, y - oy, w, h))
    return mask_jpeg_regions(frame.jpeg_bytes, sorted(rects), src_size=size, crop_bbox=region)
