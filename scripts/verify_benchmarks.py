#!/usr/bin/env python3
"""Verify every benchmark group, observed frame and generated publication."""
import argparse
from pathlib import Path

from benchmark_results import CSV, ROOT, SVG, load_summary, table
from render_bench_chart import render_svg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=CSV)
    parser.add_argument("--readme", type=Path, default=ROOT / "README.md")
    parser.add_argument("--skip-readme", action="store_true", help="Check the CSV alone")
    parser.add_argument("--print-table", action="store_true")
    parser.add_argument("--print-readme", action="store_true", help="Print the compact Markdown table")
    args = parser.parse_args()
    stats = load_summary(args.csv)
    if args.print_readme:
        print(table(stats, compact=True))
    if args.print_table:
        print(table(stats))
    if not args.skip_readme:
        if table(stats, compact=True) not in args.readme.read_text(encoding="utf-8"):
            parser.error("README latency table differs from the CSV")
        if render_svg(stats) != SVG.read_text(encoding="utf-8"):
            parser.error("SVG differs from the CSV, run scripts/render_bench_chart.py")
    print(f"Verified {sum(s.n for s in stats.values())} trials across {len(stats)} groups")


if __name__ == "__main__":
    main()
