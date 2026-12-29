#!/usr/bin/env python3
"""Check the cross-app action order, independent result, compiled steps and decoded GIF."""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

from PIL import Image

from render_real_app_demo import CAPTIONS, sha256


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify(root: Path) -> int:
    data = root / "benchmarks"
    trace = data / "real_app_demo_trace.jsonl"
    procedure = data / "compiled_procedure_sample.json"
    gif = root / "media/seatbox-real-app-demo.gif"
    manifest = json.loads((data / "real_app_demo_manifest.json").read_text(encoding="utf-8"))
    for name, path in (("gif", gif), ("trace", trace), ("procedure", procedure)):
        require(sha256(path) == manifest[name + "_sha256"], f"{name} digest differs")
    events = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    times = [e["ms"] for e in events]
    require(all(0 <= v < math.inf for v in times) and times == sorted(times), "non-monotonic trace")
    order, actions, frames = [], [], []
    for event in events:
        kind, details = event["kind"], event["data"]
        if kind == "action":
            require(details["result"]["ok"] is True, "unsuccessful action")
            actions.append(details)
            order.append(details["cmd"]["type"])
        elif kind == "capture":
            frames.append(details)
            order.append(details["name"])
        else:
            order.append(kind)
    require(order == [
        "launch", "wait_until", "desk", "activate", "chooser", "hotkey", "text", "file", "press",
        "read_value", "readback", "loaded", "set_value", "filled", "activate", "sqlite", "receipt",
    ], "unexpected workflow")
    require(actions[0]["cmd"]["app"] == "chromium" and actions[1]["result"]["status"] == "verified",
            "browser did not start")
    require(actions[2]["result"]["route"] == "atspi_action" and actions[2]["cmd"]["target"] == "Open manifest",
            "GTK action missing")
    require(actions[3]["cmd"]["keys"] == ["ctrl", "l"] and actions[4]["cmd"]["text"] == "manifest.csv"
            and actions[5]["cmd"]["key"] == "enter", "unexpected file selection")
    for action, route in zip(actions[-3:], ("atspi_direct", "browser_cdp", "browser_cdp"), strict=True):
        result = action["result"]
        require(result["route"] == route and result["verified"] is True and result["status"] == "verified",
                f"unverified {route} step")
    ref = events[10]["data"]["reference"]
    require(ref == "NW-8419" and actions[-2]["cmd"]["value"] == ref
            and events[-2]["data"] == {"reference": ref, "rows": 1}, "native field, form and database disagree")
    require(actions[-1]["cmd"]["expect_predicate"] == "dom_url_matches"
            and actions[-1]["cmd"]["pattern"] == "/collected$", "collection postcondition missing")
    compiled = json.loads(procedure.read_text(encoding="utf-8"))
    steps = compiled["collect_parcel"]["steps"]
    require(len(steps) == 2 and ref not in json.dumps(compiled), "invalid parameterization")
    for step, action in zip(steps, actions[-2:], strict=True):
        cmd = {"type": step["action_type"], **step["extra"]}
        if step["param_key"]:
            require(step["param_key"] == "reference", "unexpected parameter")
            cmd["value"] = ref
        if step["predicate"]:
            cmd["expect_predicate"] = step["predicate"]
        require(not step["target"] and cmd == action["cmd"], "compiled step does not reproduce the trace")
    sources = [s["sha256"] for s in frames]
    require([f["name"] for f in frames] == list(CAPTIONS) and manifest["source_frames"] == sources
            and len(set(sources)) == len(frames) and all(re.fullmatch("[0-9a-f]{64}", s) for s in sources),
            "missing or repeated source capture")
    require(manifest["gif_bytes"] == gif.stat().st_size, "wrong GIF byte count")
    with Image.open(gif) as im:
        require(im.format == "GIF" and im.n_frames == len(frames) == manifest["frame_count"], "GIF frame count")
        require(list(im.size) == manifest["dimensions"] and im.info["loop"] == 0, "GIF dimensions or loop")
        require(manifest["duration_ms"] == [item[2] for item in CAPTIONS.values()], "unexpected frame timing")
        for index, source in enumerate(frames):
            im.seek(index)
            im.load()
            require(im.size == (source["width"], source["height"] + 92), "inconsistent capture size")
            require(im.info["duration"] == manifest["duration_ms"][index], "wrong GIF delay")
    return len(frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "docs")
    print(f"Verified {verify(parser.parse_args().output_dir)} GIF frames, GTK readback, browser receipt and SQLite row")
