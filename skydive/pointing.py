"""Single-target pointing with a local Qwen3-VL llama-server."""
from __future__ import annotations

import base64
import json
import os
import re

import httpx

DEFAULT_POINTING_URL = "http://127.0.0.1:11480/v1/chat/completions"
DEFAULT_POINTING_MODEL = "qwen3-vl:2b-instruct"
# Constrains llama-server to emit bare [x1,y1,x2,y2] (saves ~23 wasted tokens / ~185 ms).
BBOX_ARRAY_GRAMMAR = 'root ::= "[" num "," num "," num "," num "]"\nnum ::= [0-9]{1,4}\n'


def _is_norm_coord(n: object) -> bool:
    return type(n) in (int, float) and 0 <= n <= 1000


def _box_center(box: object) -> tuple[float, float]:
    if not (isinstance(box, list) and len(box) == 4 and all(_is_norm_coord(n) for n in box)):
        raise ValueError("Expected one normalized box")
    left, top, right, bottom = box
    if left >= right or top >= bottom:
        raise ValueError("Empty or inverted box")
    return (left + right) / 2, (top + bottom) / 2


def parse_point(text: str) -> tuple[float, float]:
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text.strip(), re.S)
    value = json.loads(fenced[1] if fenced else text)
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    from_dict = isinstance(value, dict)
    if from_dict:
        keys = value.keys() & {"point", "point_2d", "bbox_2d"}
        if len(keys) != 1:
            raise ValueError("Expected one point")
        key = keys.pop()
        value = value[key]
        if key == "bbox_2d":
            return _box_center(value)
    if not from_dict and isinstance(value, list) and len(value) == 4:
        return _box_center(value)
    if not (isinstance(value, list) and len(value) == 2 and all(_is_norm_coord(n) for n in value)):
        raise ValueError("Expected one normalized point")
    return tuple(value)


async def locate_target(
    jpeg: bytes,
    description: str,
    *,
    url: str | None = None,
    model: str | None = None,
    use_grammar: bool = True,
    client: httpx.AsyncClient | None = None,
) -> tuple[float, float]:
    endpoint = url or os.environ.get("SKYDIVE_POINTING_URL", DEFAULT_POINTING_URL)
    model_name = model or os.environ.get("SKYDIVE_POINTING_MODEL", DEFAULT_POINTING_MODEL)
    image = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    prompt = f"Locate the {description}. Output its bounding box in JSON format."
    payload: dict[str, object] = {
        "model": model_name,
        "temperature": 0,
        "max_tokens": 20 if use_grammar else 48,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image}},
            {"type": "text", "text": prompt},
        ]}],
    }
    if use_grammar:
        payload["grammar"] = BBOX_ARRAY_GRAMMAR

    if client is not None:
        response = await client.post(endpoint, json=payload)
        response.raise_for_status()
        return parse_point(response.json()["choices"][0]["message"]["content"])

    async with httpx.AsyncClient(trust_env=False, timeout=30) as temp_client:
        response = await temp_client.post(endpoint, json=payload)
        response.raise_for_status()
        return parse_point(response.json()["choices"][0]["message"]["content"])
