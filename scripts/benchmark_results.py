"""Read the benchmark evidence, checking the frame seen in every trial."""
from __future__ import annotations

import csv
import math
import random
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "docs/benchmarks/seatbox_vs_xvfb_raw.csv"
SVG = ROOT / "docs/media/seatbox-vs-xvfb-chart.svg"
CAPTURE = {
    "seatbox_wl_cap_165hz": "Seatbox · 165 Hz",
    "seatbox_wl_cap_60hz": "Seatbox · 60 Hz",
    "xvfb_xshm_turbojpeg": "Xvfb · XShm + TurboJPEG",
    "grim_jpeg_165hz": "Sway · grim at 165 Hz",
    "xvfb_import_jpeg": "Xvfb · ImageMagick",
    "xvfb_ffmpeg_x11grab": "Xvfb · FFmpeg",
}
CLICK = {
    "seatbox_wl_click_e2e_165hz": "Seatbox · 165 Hz",
    "seatbox_wl_click_e2e_60hz": "Seatbox · 60 Hz",
    "xvfb_xtest_xshm_click_e2e": "Xvfb · XTest + XShm",
    "xvfb_xdotool_import_click_e2e": "Xvfb · xdotool + ImageMagick",
    "xvfb_xdotool_ffmpeg_click_e2e": "Xvfb · xdotool + FFmpeg",
}
DIFF = {"seatbox_wl_cap_diff_165hz": "Seatbox · 165 Hz"}
CASES = {"capture_changing": CAPTURE, "capture_static": CAPTURE, "capture_static_diff": DIFF, "click_e2e": CLICK}
Key = tuple[str, str, str]


@dataclass(frozen=True)
class Stats:
    n: int
    median: float
    p95: float
    mean_bytes: float
    cpu: float


def _targets(n: int) -> list[tuple[int, int]]:
    """Replay the GTK target generator independently, including the three warmups."""
    rng = random.Random(45)
    x, y = rng.randrange(100, 1180), rng.randrange(100, 620)
    targets = []
    for _ in range(n + 3):
        previous = x, y
        while abs(x - previous[0]) < 110 and abs(y - previous[1]) < 110:
            x, y = rng.randrange(80, 1200), rng.randrange(80, 640)
        targets.append((x, y))
    return targets[3:]


def load_summary(path: Path) -> dict[Key, Stats]:
    groups = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            groups[row["benchmark"], row["stack"], row["resolution"]].append(row)
    expected = {
        (case, stack, res)
        for case, stacks in CASES.items()
        for stack in stacks
        for res in (("1280x720",) if case == "click_e2e" else ("1280x720", "1920x1080"))
    }
    if groups.keys() != expected:
        raise ValueError(f"unexpected or missing groups: {groups.keys() ^ expected}")
    n = len(next(iter(groups.values())))
    if not 50 <= n < 32768 or any(len(rows) != n for rows in groups.values()):
        raise ValueError("expected at least 50 trials and equal sample counts for every group")
    targets = _targets(n)
    results = {}
    for key, rows in groups.items():
        case = key[0]
        counters = ("server_rss_mb", "daemon_rss_mb", "cpu_50f_ms")
        times, sizes = [], []
        for i, row in enumerate(rows, 1):
            elapsed, size = float(row["latency_ms"]), int(row["output_bytes"])
            if (None in row or int(row["sample_idx"]) != i or not math.isfinite(elapsed) or elapsed <= 0
                    or size < 0 or (size == 0) != (case == "capture_static_diff")
                    or int(row["changed"]) != int(case in ("click_e2e", "capture_changing"))
                    or any(row[k] != rows[0][k] or not 0 <= float(row[k]) < math.inf for k in counters)):
                raise ValueError(f"invalid trial {i} in {key}")
            marker = row["observed"]
            if case == "click_e2e":
                if math.dist(tuple(map(int, marker.split("x"))), targets[i - 1]) > 3:
                    raise ValueError(f"wrong target at trial {i} in {key}")
            elif marker != str(i if case == "capture_changing" else 0):
                raise ValueError(f"wrong frame at trial {i} in {key}")
            times.append(elapsed)
            sizes.append(size)
        results[key] = Stats(n, statistics.median(times), sorted(times)[math.ceil(0.95 * n) - 1],
                             statistics.mean(sizes), float(rows[0]["cpu_50f_ms"]))
    return results


def table(stats: dict[Key, Stats], *, compact: bool = False) -> str:
    if compact:
        lines = ["| Stack | Changing 1080p | Static 1080p | Click to pixels at 720p |", "|---|---:|---:|---:|"]
        for capture, click in zip(list(CAPTURE)[:3], list(CLICK)[:3], strict=True):
            cells = [stats[case, capture, "1920x1080"] for case in ("capture_changing", "capture_static")]
            cells.append(stats["click_e2e", click, "1280x720"])
            lines.append(f"| {CAPTURE[capture]} | " + " | ".join(f"{s.median:.2f} / {s.p95:.2f}" for s in cells) + " |")
    else:
        lines = ["| Workload | Stack | Pixels | n | p50 ms | p95 ms | Mean bytes | CPU ms / 50 |",
                 "|---|---|---:|---:|---:|---:|---:|---:|"]
        for (case, stack, res), s in sorted(stats.items()):
            lines.append(f"| {case} | {CASES[case][stack]} | {res} | {s.n} | {s.median:.2f} | "
                         f"{s.p95:.2f} | {s.mean_bytes:.0f} | {s.cpu:.1f} |")
    return "\n".join(lines)
