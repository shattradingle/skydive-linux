#!/usr/bin/env python3
"""Render docs/media/seatbox-vs-xvfb-chart.svg and .png strictly from docs/benchmarks/seatbox_vs_xvfb_raw.csv.
Zero hardcoded benchmark numbers."""
from __future__ import annotations

import argparse
import csv
import math
import statistics
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def _pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))
    return float(s[idx])


def load_summary(csv_path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            key = (row["benchmark"], row["stack"], row["resolution"])
            groups[key].append(row)
    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    for key, rows in groups.items():
        lats = [float(r["latency_ms"]) for r in rows]
        bvals = [int(r["output_bytes"]) for r in rows]
        srv_rss = float(rows[0]["server_rss_mb"])
        dmn_rss = float(rows[0]["daemon_rss_mb"])
        cpu_50 = float(rows[0]["cpu_50f_ms"])
        out[key] = {
            "n": len(rows),
            "p50": round(statistics.median(lats), 2),
            "p95": round(_pct(lats, 0.95), 2),
            "p99": round(_pct(lats, 0.99), 2),
            "bytes": int(statistics.median(bvals)),
            "unchanged": sum(1 for b in bvals if b == 0),
            "total_rss_mb": round(srv_rss + dmn_rss, 1),
            "cpu_50f_ms": round(cpu_50, 1),
        }
    return out


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_svg(summary: dict[tuple[str, str, str], dict[str, Any]]) -> str:
    # Canvas: 1200 x 676 dark-mode publication chart
    W, H = 1200, 676
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>",
        '  text { font-family: "DejaVu Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }',
        '  .mono { font-family: "DejaVu Sans Mono", ui-monospace, Menlo, Consolas, monospace; }',
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#0d1117" rx="12"/>',
        # Header
        '<text x="36" y="44" fill="#f0f6fc" font-size="20" font-weight="700">seatbox_wl (Headless Sway) vs persistent XShm vs grim vs Xvfb  —  Measured Latency (N=50)</text>',
        '<text x="36" y="68" fill="#8b949e" font-size="13" class="mono">Source: docs/benchmarks/seatbox_vs_xvfb_raw.csv  ·  AMD Ryzen 5 5600  ·  Matched GTK3 scene  ·  Lower is better</text>',
        '<line x1="36" y1="84" x2="1164" y2="84" stroke="#30363d" stroke-width="1"/>',
    ]

    # Panel A (Left): Full-frame capture p50 (and p95 whisker) @ 1920x1080
    # Panel B (Right): End-to-End Click -> Redraw -> Verified Pixel Change @ 1280x720
    # Bottom Strip: 1280x720 capture p50 + CAP_DIFF 0-byte & CPU/50f callout

    def draw_hbar_panel(
        px: int, py: int, pw: int, ph: int,
        title: str, subtitle: str,
        items: list[tuple[str, str, float, float, str, str]],
        max_val: float,
    ) -> None:
        parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="#161b22" stroke="#30363d" stroke-width="1"/>')
        parts.append(f'<text x="{px + 20}" y="{py + 30}" fill="#f0f6fc" font-size="16" font-weight="700">{_esc(title)}</text>')
        parts.append(f'<text x="{px + 20}" y="{py + 50}" fill="#8b949e" font-size="12" class="mono">{_esc(subtitle)}</text>')

        bar_x = px + 20
        bar_max_w = pw - 215
        row_y0 = py + 76
        row_h = (ph - 94) / max(1, len(items))

        for idx, (label, _sublabel, p50, p95, color, extra) in enumerate(items):
            ry = row_y0 + idx * row_h
            parts.append(f'<text x="{bar_x}" y="{ry + 12}" fill="#e6edf3" font-size="13" font-weight="600">{_esc(label)}</text>')
            parts.append(f'<text x="{px + pw - 20}" y="{ry + 12}" fill="#8b949e" font-size="11" text-anchor="end" class="mono">{_esc(extra)}</text>')

            track_y = ry + 20
            track_h = 18
            parts.append(f'<rect x="{bar_x}" y="{track_y}" width="{bar_max_w}" height="{track_h}" rx="4" fill="#0d1117"/>')
            w50 = max(6.0, min(bar_max_w, (p50 / max_val) * bar_max_w))
            w95 = max(w50, min(bar_max_w, (p95 / max_val) * bar_max_w))
            # p95 faint bar behind p50
            parts.append(f'<rect x="{bar_x}" y="{track_y}" width="{w95:.1f}" height="{track_h}" rx="4" fill="{color}" fill-opacity="0.28"/>')
            parts.append(f'<rect x="{bar_x}" y="{track_y}" width="{w50:.1f}" height="{track_h}" rx="4" fill="{color}"/>')

            val_txt = f"{p50:.2f} ms (p95 {p95:.2f})"
            parts.append(f'<text x="{px + pw - 20}" y="{track_y + 13}" fill="{color}" font-size="12" font-weight="700" text-anchor="end" class="mono">{_esc(val_txt)}</text>')

    s_cap1080_165 = summary[("capture_full", "seatbox_wl_cap_165hz", "1920x1080")]
    s_diff1080 = summary[("capture_static_diff", "seatbox_wl_cap_diff_165hz", "1920x1080")]
    s_xshm1080 = summary[("capture_full", "xvfb_xshm_turbojpeg", "1920x1080")]
    s_cap1080_60 = summary[("capture_full", "seatbox_wl_cap_60hz", "1920x1080")]
    s_grim1080 = summary[("capture_full", "grim_jpeg_165hz", "1920x1080")]
    s_imp1080 = summary[("capture_full", "xvfb_import_jpeg", "1920x1080")]
    s_ff1080 = summary[("capture_full", "xvfb_ffmpeg_x11grab", "1920x1080")]

    left_items = [
        ("Xvfb + XShmGetImage (C99)", "", s_xshm1080["p50"], s_xshm1080["p95"], "#a371f7", f"unpaced X11 · {s_xshm1080['cpu_50f_ms']:.0f} ms CPU"),
        ("seatbox_wl CAP_DIFF (static)", "", s_diff1080["p50"], s_diff1080["p95"], "#56d364", f"0 B ({s_diff1080['unchanged']}/{s_diff1080['n']}) · {s_diff1080['cpu_50f_ms']:.0f} ms CPU"),
        ("seatbox_wl CAP (Sway 165Hz)", "", s_cap1080_165["p50"], s_cap1080_165["p95"], "#3fb950", f"{s_cap1080_165['cpu_50f_ms']:.0f} ms CPU/50f"),
        ("seatbox_wl CAP (Sway 60Hz)", "", s_cap1080_60["p50"], s_cap1080_60["p95"], "#58a6ff", f"60Hz paced · {s_cap1080_60['cpu_50f_ms']:.0f} ms CPU"),
        ("grim -t jpeg -q 75 (Sway 165Hz)", "", s_grim1080["p50"], s_grim1080["p95"], "#d29922", f"{s_grim1080['cpu_50f_ms']:.0f} ms CPU/50f"),
        ("Xvfb + ImageMagick import", "", s_imp1080["p50"], s_imp1080["p95"], "#f0883e", f"{s_imp1080['cpu_50f_ms']:.0f} ms CPU/50f"),
        ("Xvfb + ffmpeg x11grab", "", s_ff1080["p50"], s_ff1080["p95"], "#f85149", f"{s_ff1080['cpu_50f_ms']:.0f} ms CPU/50f"),
    ]
    max_left = max(x[3] for x in left_items) * 1.05
    draw_hbar_panel(
        36, 104, 554, 412,
        "Full-Frame Capture @ 1920x1080 (ms)",
        "Solid = p50  ·  Faint = p95  ·  N=50 steady-state",
        left_items,
        max_left,
    )

    c_sway165 = summary[("click_e2e", "seatbox_wl_click_e2e_165hz", "1280x720")]
    c_sway60 = summary[("click_e2e", "seatbox_wl_click_e2e_60hz", "1280x720")]
    c_xshm = summary[("click_e2e", "xvfb_xtest_xshm_click_e2e", "1280x720")]
    c_imp = summary[("click_e2e", "xvfb_xdotool_import_click_e2e", "1280x720")]
    c_ff = summary[("click_e2e", "xvfb_xdotool_ffmpeg_click_e2e", "1280x720")]

    right_items = [
        ("seatbox_wl Click -> Redraw (165Hz)", "", c_sway165["p50"], c_sway165["p95"], "#3fb950", f"{c_sway165['cpu_50f_ms']:.0f} ms CPU/50f"),
        ("seatbox_wl Click -> Redraw (60Hz)", "", c_sway60["p50"], c_sway60["p95"], "#58a6ff", f"{c_sway60['cpu_50f_ms']:.0f} ms CPU/50f"),
        ("Xvfb + XTest + XShm (C99)", "", c_xshm["p50"], c_xshm["p95"], "#a371f7", f"{c_xshm['p50']/c_sway165['p50']:.1f}x slower · {c_xshm['cpu_50f_ms']:.0f} ms CPU"),
        ("Xvfb + xdotool + import", "", c_imp["p50"], c_imp["p95"], "#f0883e", f"{c_imp['p50']/c_sway165['p50']:.1f}x slower · {c_imp['cpu_50f_ms']:.0f} ms CPU"),
        ("Xvfb + xdotool + ffmpeg x11grab", "", c_ff["p50"], c_ff["p95"], "#f85149", f"{c_ff['p50']/c_sway165['p50']:.1f}x slower · {c_ff['cpu_50f_ms']:.0f} ms CPU"),
    ]
    max_right = max(x[3] for x in right_items) * 1.05
    draw_hbar_panel(
        610, 104, 554, 412,
        "Click -> Redraw -> Verified Pixel Change @ 1280x720",
        "Moving target (0 cache hits)  ·  Solid = p50  ·  Faint = p95",
        right_items,
        max_right,
    )

    # Bottom 4 summary callout cards (strictly from raw CSV)
    s_cap720_165 = summary[("capture_full", "seatbox_wl_cap_165hz", "1280x720")]
    s_imp720 = summary[("capture_full", "xvfb_import_jpeg", "1280x720")]
    cards = [
        (
            "1080p CAPTURE SPEEDUP",
            f"{s_imp1080['p50'] / s_cap1080_165['p50']:.1f}x vs Xvfb import",
            f"{s_cap1080_165['p50']:.2f} ms vs {s_imp1080['p50']:.2f} ms ({s_grim1080['p50'] / s_cap1080_165['p50']:.1f}x vs grim)",
            "#3fb950",
        ),
        (
            "CLICK -> VERIFIED REDRAW",
            f"{c_xshm['p50'] / c_sway165['p50']:.1f}x vs XShm (C99)",
            f"{c_sway165['p50']:.2f} vs {c_xshm['p50']:.2f} ms · {c_imp['p50'] / c_sway165['p50']:.0f}x vs CLI",
            "#58a6ff",
        ),
        (
            "STATIC-SCREEN BYTES",
            f"{s_diff1080['bytes']} bytes (CAP_DIFF)",
            f"vs {s_xshm1080['bytes']:,} B XShm · {s_xshm1080['cpu_50f_ms'] / s_diff1080['cpu_50f_ms']:.1f}x less CPU",
            "#56d364",
        ),
        (
            "CPU / 50 FRAMES (1080p)",
            f"{s_imp1080['cpu_50f_ms'] / s_cap1080_165['cpu_50f_ms']:.0f}x lower CPU",
            f"{s_cap1080_165['cpu_50f_ms']:.0f} vs {s_imp1080['cpu_50f_ms']:.0f} ms · 720p {s_cap720_165['p50']:.2f}/{s_imp720['p50']:.2f} ms",
            "#d29922",
        ),
    ]
    cy = 534
    ch = 114
    cw = 268
    gap = 18
    for i, (k, v, sub, col) in enumerate(cards):
        cx = 36 + i * (cw + gap)
        parts.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="8" fill="#161b22" stroke="#30363d" stroke-width="1"/>')
        parts.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="4" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{cx + 16}" y="{cy + 26}" fill="#8b949e" font-size="11" font-weight="700" class="mono">{_esc(k)}</text>')
        parts.append(f'<text x="{cx + 16}" y="{cy + 62}" fill="{col}" font-size="20" font-weight="700" class="mono">{_esc(v)}</text>')
        parts.append(f'<text x="{cx + 16}" y="{cy + 92}" fill="#c9d1d9" font-size="11.5" class="mono">{_esc(sub)}</text>')

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_png_from_svg(svg_path: Path, png_path: Path, chromium_bin: str) -> None:
    with tempfile.TemporaryDirectory(prefix="svg2png-") as td:
        html = Path(td) / "chart.html"
        html.write_text(
            f'<!doctype html><html><body style="margin:0;padding:0;background:#0d1117;overflow:hidden;">'
            f'<img src="file://{svg_path.resolve()}" width="1200" height="676" style="display:block;"/>'
            f"</body></html>",
            encoding="utf-8",
        )
        subprocess.run(
            [
                chromium_bin,
                "--headless",
                "--disable-gpu",
                "--no-first-run",
                "--hide-scrollbars",
                "--window-size=1200,676",
                "--force-device-scale-factor=2",
                f"--screenshot={png_path.resolve()}",
                f"file://{html.resolve()}",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=str(REPO_ROOT / "docs/benchmarks/seatbox_vs_xvfb_raw.csv"))
    parser.add_argument("--svg-out", default=str(REPO_ROOT / "docs/media/seatbox-vs-xvfb-chart.svg"))
    parser.add_argument("--png-out", default=str(REPO_ROOT / "docs/media/seatbox-vs-xvfb-chart.png"))
    parser.add_argument("--chromium-bin", default="/usr/bin/chromium")
    args = parser.parse_args()

    summary = load_summary(Path(args.csv))
    svg = build_svg(summary)
    svg_out = Path(args.svg_out)
    svg_out.parent.mkdir(parents=True, exist_ok=True)
    svg_out.write_text(svg, encoding="utf-8")
    png_out = Path(args.png_out)
    render_png_from_svg(svg_out, png_out, args.chromium_bin)
    print(f"Wrote {svg_out} ({svg_out.stat().st_size:,} B) and {png_out} ({png_out.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
