#!/usr/bin/env python3
"""Benchmark local vision coordinate localization on seeded synthetic images."""

import argparse
import base64
import io
import json
import random
import re
import statistics
import time
import urllib.request

from PIL import Image, ImageDraw


URL = "http://127.0.0.1:11479/api/chat"
SIDE = 60


def make_image(size, seed, input_size):
    rng = random.Random(seed)
    x = rng.randrange(size - SIDE + 1)
    y = rng.randrange(size - SIDE + 1)
    image = Image.new("RGB", (size, size), "black")
    ImageDraw.Draw(image).rectangle((x, y, x + SIDE - 1, y + SIDE - 1), fill="red")
    output = io.BytesIO()
    if input_size != size:
        image = image.resize((input_size, input_size), Image.Resampling.LANCZOS)
    image.save(output, format="PNG")
    return base64.b64encode(output.getvalue()).decode("ascii"), (x + SIDE / 2, y + SIDE / 2)


def parse_pair(text):
    match = re.search(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", text)
    return (float(match.group(1)), float(match.group(2))) if match else None


def run_one(model, size, seed, input_size, llama):
    encoded, (cx, cy) = make_image(size, seed, input_size)
    prompt = "Point to the red square. Output the point coordinates in JSON format."
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt, "images": [encoded]}],
        "stream": True, "think": False,
        "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 32},
    }
    url = URL
    if llama:
        url = "http://127.0.0.1:11480/v1/chat/completions"
        payload = {
            "model": model, "stream": True, "temperature": 0, "max_tokens": 32,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}},
                {"type": "text", "text": prompt},
            ]}],
        }
    request = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    first_content = full_pair = None
    text = ""
    with urllib.request.urlopen(request, timeout=120) as response:
        for line in response:
            if not line.strip():
                continue
            if llama:
                if not line.startswith(b"data:"):
                    continue
                line = line[5:].strip()
                if line == b"[DONE]":
                    break
            item = json.loads(line)
            if "error" in item:
                raise RuntimeError(item["error"])
            if llama:
                choices = item.get("choices")
                chunk = choices[0]["delta"].get("content") if choices else None
            else:
                chunk = item.get("message", {}).get("content")
            if chunk:
                if first_content is None:
                    first_content = time.perf_counter() - started
                text += chunk
                if full_pair is None and parse_pair(text) is not None:
                    full_pair = time.perf_counter() - started
    pair = parse_pair(text)
    hit = pair is not None and all(
        0 <= value <= 1000 and center - SIDE / 2 <= round(value * (size - 1) / 1000) < center + SIDE / 2
        for value, center in zip(pair, (cx, cy), strict=True)
    )
    return first_content, full_pair, hit, text.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen3-vl:2b-instruct")
    parser.add_argument("--llama", action="store_true", help="Use local llama-server on port 11480")
    parser.add_argument("--size", type=int, default=448)
    parser.add_argument("--seed", type=int, default=0, help="First seed (warmup), followed by consecutive test seeds")
    parser.add_argument("--input-size", type=int, help="Resize the same scene before inference")
    parser.add_argument("-n", type=int, default=5, help="measured samples, excluding warmup")
    args = parser.parse_args()
    if args.size < SIDE or args.n < 1:
        parser.error("--size must be at least 60 and -n must be positive")

    if args.input_size is None:
        args.input_size = args.size
    if args.input_size < 1:
        parser.error("--input-size must be positive")
    print(f"Warmup: model={args.model}, size={args.size}, input={args.input_size}", flush=True)
    run_one(args.model, args.size, args.seed, args.input_size, args.llama)
    firsts, pairs, hits = [], [], 0
    for i in range(args.n):
        first, pair_time, hit, answer = run_one(args.model, args.size, args.seed + i + 1, args.input_size, args.llama)
        if first is not None:
            firsts.append(first)
        if pair_time is not None:
            pairs.append(pair_time)
        hits += int(hit)
        print(f"{i + 1}/{args.n}: first={first if first is not None else float('nan'):.3f}s "
              f"pair={pair_time if pair_time is not None else float('nan'):.3f}s "
              f"hit={'yes' if hit else 'no'} answer={answer!r}")
    print(f"first-content median: {statistics.median(firsts):.3f}s ({len(firsts)}/{args.n} samples)" if firsts else "first-content median: unavailable")
    print(f"coordinate-pair median: {statistics.median(pairs):.3f}s ({len(pairs)}/{args.n} samples)" if pairs else "coordinate-pair median: unavailable")
    print(f"hits: {hits}/{args.n}")
    if not pairs:
        raise SystemExit("No coordinate predictions received")


if __name__ == "__main__":
    main()
