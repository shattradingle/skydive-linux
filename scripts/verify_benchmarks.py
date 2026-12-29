#!/usr/bin/env python3
"""Zero-dependency stdlib verifier for docs/benchmarks/seatbox_vs_xvfb_raw.csv.

Recomputes p50/p95/p99 latencies, output byte sizes, RSS, and CPU/50f strictly from raw CSV
and verifies exact numeric consistency against README.md (and optional extra files such as
the published blog post). Exits non-zero on any mismatch.
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = REPO_ROOT / "docs/benchmarks/seatbox_vs_xvfb_raw.csv"
DEFAULT_README = REPO_ROOT / "README.md"

EXPECTED_GROUPS: tuple[tuple[str, str, str], ...] = (
    ("capture_full", "seatbox_wl_cap_165hz", "1280x720"),
    ("capture_static_diff", "seatbox_wl_cap_diff_165hz", "1280x720"),
    ("capture_full", "grim_jpeg_165hz", "1280x720"),
    ("capture_full", "seatbox_wl_cap_60hz", "1280x720"),
    ("capture_full", "xvfb_xshm_turbojpeg", "1280x720"),
    ("capture_full", "xvfb_import_jpeg", "1280x720"),
    ("capture_full", "xvfb_ffmpeg_x11grab", "1280x720"),
    ("capture_full", "seatbox_wl_cap_165hz", "1920x1080"),
    ("capture_static_diff", "seatbox_wl_cap_diff_165hz", "1920x1080"),
    ("capture_full", "grim_jpeg_165hz", "1920x1080"),
    ("capture_full", "seatbox_wl_cap_60hz", "1920x1080"),
    ("capture_full", "xvfb_xshm_turbojpeg", "1920x1080"),
    ("capture_full", "xvfb_import_jpeg", "1920x1080"),
    ("capture_full", "xvfb_ffmpeg_x11grab", "1920x1080"),
    ("click_e2e", "seatbox_wl_click_e2e_165hz", "1280x720"),
    ("click_e2e", "seatbox_wl_click_e2e_60hz", "1280x720"),
    ("click_e2e", "xvfb_xtest_xshm_click_e2e", "1280x720"),
    ("click_e2e", "xvfb_xdotool_import_click_e2e", "1280x720"),
    ("click_e2e", "xvfb_xdotool_ffmpeg_click_e2e", "1280x720"),
)


def _pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))
    return float(s[idx])


def recompute(csv_path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            groups[(row["benchmark"], row["stack"], row["resolution"])].append(row)

    out: dict[tuple[str, str, str], dict[str, Any]] = {}
    for key in EXPECTED_GROUPS:
        rows = groups.get(key)
        if not rows or len(rows) < 50:
            raise AssertionError(f"Expected >=50 samples for {key}, found {len(rows or [])}")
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
            "zero_byte_frames": sum(1 for b in bvals if b == 0),
            "total_rss_mb": round(srv_rss + dmn_rss, 1),
            "cpu_50f_ms": round(cpu_50, 1),
        }
    return out


def verify_doc_matches(doc_path: Path, stats: dict[tuple[str, str, str], dict[str, Any]], *, require_full_table: bool) -> None:
    text = doc_path.read_text(encoding="utf-8")
    if require_full_table:
        # Every group's exact p50 and p95 must appear verbatim in README.md
        for key in EXPECTED_GROUPS:
            st = stats[key]
            p50_tok = f"{st['p50']:.2f} ms"
            p95_tok = f"{st['p95']:.2f} ms"
            if p50_tok not in text:
                raise AssertionError(f"{doc_path}: missing exact p50 '{p50_tok}' for {key}")
            if p95_tok not in text:
                raise AssertionError(f"{doc_path}: missing exact p95 '{p95_tok}' for {key}")
    else:
        # Blog post table must match all 12 displayed 1080p capture & 720p click_e2e rows verbatim
        blog_keys = (
            ("capture_full", "seatbox_wl_cap_165hz", "1920x1080"),
            ("capture_static_diff", "seatbox_wl_cap_diff_165hz", "1920x1080"),
            ("capture_full", "xvfb_xshm_turbojpeg", "1920x1080"),
            ("capture_full", "seatbox_wl_cap_60hz", "1920x1080"),
            ("capture_full", "grim_jpeg_165hz", "1920x1080"),
            ("capture_full", "xvfb_import_jpeg", "1920x1080"),
            ("capture_full", "xvfb_ffmpeg_x11grab", "1920x1080"),
            ("click_e2e", "seatbox_wl_click_e2e_165hz", "1280x720"),
            ("click_e2e", "seatbox_wl_click_e2e_60hz", "1280x720"),
            ("click_e2e", "xvfb_xtest_xshm_click_e2e", "1280x720"),
            ("click_e2e", "xvfb_xdotool_import_click_e2e", "1280x720"),
            ("click_e2e", "xvfb_xdotool_ffmpeg_click_e2e", "1280x720"),
        )
        for key in blog_keys:
            st = stats[key]
            for label, tok in (
                ("p50", f"{st['p50']:.2f} ms"),
                ("p95", f"{st['p95']:.2f} ms"),
                ("bytes", f"{st['bytes']:,}"),
                ("rss", f"{st['total_rss_mb']:.1f} MB"),
                ("cpu", f"{st['cpu_50f_ms']:,.1f} ms"),
            ):
                if tok not in text:
                    raise AssertionError(f"{doc_path}: missing exact {label} '{tok}' for {key}")


def print_table(stats: dict[tuple[str, str, str], dict[str, Any]]) -> None:
    print(f"{'Benchmark':20s} {'Stack':30s} {'Res':10s} {'N':>3s} {'p50 ms':>8s} {'p95 ms':>8s} {'p99 ms':>8s} {'Bytes':>8s} {'RSS MB':>7s} {'CPU/50f':>9s}")
    print("-" * 121)
    for key in EXPECTED_GROUPS:
        b, s, r = key
        st = stats[key]
        print(
            f"{b:20s} {s:30s} {r:10s} {st['n']:3d} "
            f"{st['p50']:8.2f} {st['p95']:8.2f} {st['p99']:8.2f} "
            f"{st['bytes']:8d} {st['total_rss_mb']:7.1f} {st['cpu_50f_ms']:9.1f}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--readme", default=str(DEFAULT_README))
    parser.add_argument("--skip-readme", action="store_true", help="Only verify CSV integrity and print table")
    parser.add_argument("--blog", default="", help="Optional blog HTML path to cross-check headline numbers")
    parser.add_argument("--print-table", action="store_true")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"FAIL: raw CSV not found: {csv_path}", file=sys.stderr)
        return 1

    stats = recompute(csv_path)
    # Anti-faking invariant: CAP_DIFF static must emit 0 bytes on 100% of samples
    for res in ("1280x720", "1920x1080"):
        d = stats[("capture_static_diff", "seatbox_wl_cap_diff_165hz", res)]
        assert d["bytes"] == 0 and d["zero_byte_frames"] == d["n"], f"CAP_DIFF non-zero bytes at {res}: {d}"

    if args.print_table:
        print_table(stats)

    if not args.skip_readme:
        verify_doc_matches(Path(args.readme), stats, require_full_table=True)

    if args.blog:
        verify_doc_matches(Path(args.blog), stats, require_full_table=False)

    print(
        f"BENCHMARKS_VERIFIED OK: {len(EXPECTED_GROUPS)} groups (N>={min(v['n'] for v in stats.values())} each, "
        f"total {sum(v['n'] for v in stats.values())} raw samples) | "
        f"1080p cap p50: {stats[('capture_full', 'seatbox_wl_cap_165hz', '1920x1080')]['p50']:.2f} ms vs "
        f"{stats[('capture_full', 'xvfb_import_jpeg', '1920x1080')]['p50']:.2f} ms Xvfb | "
        f"click E2E p50: {stats[('click_e2e', 'seatbox_wl_click_e2e_165hz', '1280x720')]['p50']:.2f} ms vs "
        f"{stats[('click_e2e', 'xvfb_xdotool_import_click_e2e', '1280x720')]['p50']:.2f} ms Xvfb"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
