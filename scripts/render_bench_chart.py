#!/usr/bin/env python3
"""Publish a measured latency range for each capture and click backend."""
from __future__ import annotations

import argparse
import math
import subprocess
from html import escape
from pathlib import Path

from benchmark_results import CAPTURE, CLICK, CSV, SVG, Key, Stats, load_summary


def render_svg(stats: dict[Key, Stats]) -> str:
    rows = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1096" height="754" viewBox="0 0 1096 754">',
        '<title>Latency by capture and input backend, in milliseconds</title>',
        '<rect width="1096" height="754" fill="#fbfaf6"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#182f34">',
    ]

    def label(x, y, text, size=16, weight=400, color="#182f34", anchor="start"):
        rows.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                    f'fill="{color}" text-anchor="{anchor}">{escape(text)}</text>')

    n = next(iter(stats.values())).n
    label(38, 47, "How long until the pixels arrive?", 30, 700)
    label(38, 78, f"{n} trials per row    /    Time in ms    /    Logarithmic scale    /    Lower is faster", 17, color="#485f63")
    low = min(0, math.floor(math.log10(min(s.median for s in stats.values()))))
    high = math.ceil(math.log10(max(10, max(s.p95 for s in stats.values()))))

    def axis(ms: float) -> float:
        return round(397 + 423 * (math.log10(ms) - low) / (high - low), 2)

    for top, title, case, res, names in (
        (130, "Changing frame   /   1080p", "capture_changing", "1920x1080", CAPTURE),
        (471, "Click to verified pixels   /   720p", "click_e2e", "1280x720", CLICK),
    ):
        label(38, top, title, 19, 700)
        for x, heading in ((943, "Median"), (1054, "p95")):
            label(x, top, heading, 16, 700, anchor="end")
        for power in range(low, high + 1):
            for multiplier in ((1, 3) if power < high else (1,)):
                value = multiplier * 10**power
                x = axis(value)
                label(x, top, f"{value:g}", 14, color="#485f63", anchor="middle")
                rows.append(f'<path d="M{x} {top+14}v{len(names)*45}" stroke="#d5deda"/>')
        for i, name in enumerate(sorted(names, key=lambda k: stats[case, k, res].median)):
            s = stats[case, name, res]
            y = top + 37 + i * 45
            a, b = axis(s.median), axis(s.p95)
            color = "#006e65" if name.startswith("seatbox") else "#485f63"
            label(38, y + 6, names[name], 17, 700 if name.startswith("seatbox") else 400, color)
            rows.append(f'<path d="M{a} {y}H{b}m0 -6v12" stroke="{color}" stroke-width="3"/>')
            rows.append(f'<circle cx="{a}" cy="{y}" r="6" fill="{color}"/>')
            for x, number in ((943, s.median), (1054, s.p95)):
                label(x, y + 6, f"{number:.2f}", 17, color=color, anchor="end")
    label(38, 733, "Each dot marks the median. The line extends to the 95th percentile.", 15, color="#485f63")
    return "\n".join([*rows, "</g></svg>", ""])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=CSV)
    parser.add_argument("--svg-out", type=Path, default=SVG)
    parser.add_argument("--png-out", type=Path, default=SVG.with_suffix(".png"))
    args = parser.parse_args()
    args.svg_out.write_text(render_svg(load_summary(args.csv)), encoding="utf-8")
    subprocess.run(["rsvg-convert", "-o", args.png_out, args.svg_out], check=True)


if __name__ == "__main__":
    main()
