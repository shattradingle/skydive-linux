#!/usr/bin/env python3
"""Add captions beneath the unmodified Sway captures and record the actual GIF frame count."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CAPTIONS = {
    "desk": ("Open a shipping manifest", "GTK 4", 1550),
    "chooser": ("Choose a local file", "Native file chooser", 1000),
    "file": ("Enter the CSV filename", "Wayland keyboard", 1350),
    "loaded": ("Read the shipment reference", "AT-SPI", 1850),
    "filled": ("Fill the carrier’s form", "Chromium · CDP", 1750),
    "receipt": ("Verify the saved collection", "Browser + SQLite", 2600),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render(output: Path, frames: Path) -> None:
    evidence = output / "benchmarks"
    trace = evidence / "real_app_demo_trace.jsonl"
    procedure = evidence / "compiled_procedure_sample.json"
    gif = output / "media/seatbox-real-app-demo.gif"
    gif.parent.mkdir(parents=True, exist_ok=True)
    events = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    images = []
    delays = []
    font = ImageFont.truetype("DejaVuSans.ttf", size=26)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", size=23)
    sources = [e["data"] for e in events if e["kind"] == "capture"]
    for index, (name, source) in enumerate(zip(CAPTIONS, sources, strict=True), 1):
        path = frames / f"{name}.jpg"
        if name != source["name"] or sha256(path) != source["sha256"]:
            raise ValueError(f"{name} capture differs from the trace")
        with Image.open(path) as capture:
            width, height = capture.size
            if (width, height) != (source["width"], source["height"]):
                raise ValueError(f"{name} capture has wrong dimensions")
            frame = Image.new("RGB", (width, height + 92), "#071e25")
            frame.paste(capture)
        caption, channel, duration = CAPTIONS[name]
        draw = ImageDraw.Draw(frame)
        center = height + 46
        draw.text((40, center), f"{index:02} / {len(sources):02}", font=bold, fill="#ffcf83", anchor="lm")
        draw.text((182, center), caption, font=font, fill="#fffaf0", anchor="lm")
        draw.text((width - 40, center), channel, font=bold, fill="#b1ddd5", anchor="rm")
        draw.line((0, height, width * index // len(sources), height), fill="#ffcf83", width=5)
        images.append(frame.quantize(colors=256, dither=Image.Dither.NONE))
        delays.append(duration)
    images[0].save(gif, save_all=True, append_images=images[1:], duration=delays, loop=0, optimize=False, disposal=2)
    with Image.open(gif) as recorded:
        if recorded.n_frames != len(images):
            raise ValueError("encoder did not retain every step")
        manifest = {
            "frame_count": recorded.n_frames, "dimensions": list(recorded.size),
            "duration_ms": delays, "source_frames": [s["sha256"] for s in sources],
            "gif_bytes": gif.stat().st_size, "gif_sha256": sha256(gif),
            "trace_sha256": sha256(trace), "procedure_sha256": sha256(procedure),
        }
    (evidence / "real_app_demo_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Rendered {len(images)} captures into {gif} ({gif.stat().st_size:,} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "docs")
    parser.add_argument("--frames-dir", type=Path, required=True)
    args = parser.parse_args()
    render(args.output_dir, args.frames_dir)
