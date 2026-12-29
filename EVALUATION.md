# Evaluation

## Integration tests

The integration suite exercises capture and input on Sway, Chromium DOM actions, GTK accessibility, clipboard handling, and scripted workflows with checks against application state. A clean test run reports skips for unavailable dependencies. Use `-rs` to see the reasons.

Install the dependencies in the README. The wider suite uses GTK4 and its introspection typelib, an AT-SPI registry, Chromium, Playwright, Zenity, a Wayland terminal such as Foot, Tesseract, and LibreOffice. Some native tests build a sanitizer-enabled executable with `make -C native asan`. The [CI workflow](.github/workflows/ci.yml) shows how to run the suite on a private compositor with an isolated D-Bus session.

```bash
python -m pytest -q -rs -m integration
python -m pytest -q tests/test_chaos_soak.py --trials=1000
```

The chaos suite uses fault injection, with a separate native Sway subset. The mixed workflow tests exercise hand-written actions on controlled fixtures. Cases that fail verification remain visible in the test output or generated scorecards.

## Capture latency

In a private Sway session, run:

```bash
python benchmarks/bench_latency.py -n 100 --diff --json > capture.json
```

The script reports the sample count and warm-run p50 and p95. `cap_full` measures scaled JPEG capture. `cap_diff` measures repeated capture of a static scene with an existing frame hash. The paths use different quality and scaling settings. The report includes the number of frames whose hash stayed the same. Record the compositor, output resolution, hardware, and command with any result you share.

To compare two runs, hold the scene and configuration constant:

```bash
python benchmarks/bench_report.py --baseline capture-before.json --current capture-after.json
```

## Desktop task replay

```bash
python benchmarks/bench_rl_scorecard.py --capture-on-step --json-out replay.json
```

The runner starts its own Sway seats. The full catalog has 24 tasks across terminal and SQLite, Chromium, GTK4, and office workflows. It runs reference actions, a replay limited to the terminal and GTK4 tasks, and a blind-click control. Application state determines completion. The reference actions were written for these tasks. The harness expects trusted actions. Its shell action runs commands with the current Unix account’s permissions.

With `--capture-on-step`, the environment overhead includes Wayland screencopy and frame hashing. Total step latency also includes the action and any waits. The scorecard reports completion on this fixed catalog. It does not measure autonomous model performance or human time savings.
