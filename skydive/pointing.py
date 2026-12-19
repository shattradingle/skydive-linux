"""Single-target pointing with a local Qwen3-VL llama-server."""
import base64
import json
import re

import httpx


def parse_point(text: str) -> tuple[float, float]:
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text.strip(), re.S)
    value = json.loads(fenced[1] if fenced else text)
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    if isinstance(value, dict):
        keys = value.keys() & {"point", "point_2d", "bbox_2d"}
        if len(keys) != 1:
            raise ValueError("Expected one point")
        key = keys.pop()
        value = value[key]
        if key == "bbox_2d":
            if not (isinstance(value, list) and len(value) == 4 and
                    all(type(n) in (int, float) and 0 <= n <= 1000 for n in value)):
                raise ValueError("Expected one normalized box")
            left, top, right, bottom = value
            if left >= right or top >= bottom:
                raise ValueError("Empty or inverted box")
            return (left + right) / 2, (top + bottom) / 2
    if not (isinstance(value, list) and len(value) == 2 and
            all(type(n) in (int, float) and 0 <= n <= 1000 for n in value)):
        raise ValueError("Expected one normalized point")
    return tuple(value)


async def locate_target(jpeg: bytes, description: str) -> tuple[float, float]:
    image = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    prompt = f"Locate the {description}. Output its bounding box in JSON format."
    async with httpx.AsyncClient(trust_env=False, timeout=30) as client:
        response = await client.post("http://127.0.0.1:11480/v1/chat/completions", json={
            "model": "qwen3-vl:2b-instruct", "temperature": 0, "max_tokens": 48,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": image}},
                {"type": "text", "text": prompt},
            ]}],
        })
        response.raise_for_status()
        return parse_point(response.json()["choices"][0]["message"]["content"])
