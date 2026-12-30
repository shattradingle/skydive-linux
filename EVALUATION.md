# Evaluation

## Integration tests

The integration suite exercises capture and input on Sway, Chromium DOM actions, GTK accessibility, clipboard handling, and scripted workflows with checks against application state. A clean test run reports skips for unavailable dependencies. Use `-rs` to see the reasons.

Install the dependencies in the README. The wider suite uses GTK4 and its introspection typelib, an AT-SPI registry, Chromium, Playwright, Zenity, a Wayland terminal such as Foot, Tesseract, and LibreOffice. Some native tests build a sanitizer-enabled executable with `make -C native asan`. The [CI workflow](.github/workflows/ci.yml) shows how to run the suite on a private compositor with an isolated D-Bus session.

```bash
python -m pytest -q -rs -m integration
python -m pytest -q tests/test_chaos_soak.py --trials=1000
```

The chaos suite uses fault injection, with a separate native Sway subset. The mixed workflow tests exercise hand-written actions on controlled fixtures. Cases that fail verification remain visible in the test output or generated scorecards.

## Cross-application demo

Use a Linux checkout installed as in the README, GTK 4.10 or later, Chromium, Playwright, and the distro packages `gir1.2-gtk-4.0 python3-gi-cairo fonts-dejavu-core`. Set `SEATBOX_CHROMIUM_BIN` to the browser executable if it is outside `PATH`. Run as a regular user. The demo starts a private seat and a local HTTP service.

```sh
out=$(mktemp -d)
WLR_RENDERER=pixman GSK_RENDERER=cairo python scripts/run_real_app_demo.py --output-dir "$out"
python scripts/verify_demo_trace.py --output-dir "$out"
python scripts/verify_demo_trace.py
```

The first verifier checks the new recording. The second checks the published files. The GTK fixture selects a CSV through a native file chooser. Seatbox reads the reference from the accessible field, enters it in Chromium and checks the resulting receipt against a separate SQLite query. Each captured frame has a caption and an edited display duration. The JSONL trace records the actions. The verification script checks their order, the captured evidence and the decoded GIF. Running the live demo is the way to check the interaction itself.

## Comparing capture backends

The published run used a Ryzen 5 5600 with 12 logical CPUs on Linux, headless Sway 1.12 with pixman at 60 and 165 Hz, and unpaced Xvfb. Install the README dependencies plus `xvfb libx11-dev libxtst-dev libxext-dev grim ffmpeg imagemagick xdotool python3-gi-cairo gir1.2-gtk-3.0 librsvg2-bin`. Run the benchmark without other heavy workloads. These commands replace the raw CSV and charts in the checkout.

```sh
python benchmarks/bench_vs_xvfb.py -n 50
python scripts/render_bench_chart.py
python scripts/verify_benchmarks.py --skip-readme --print-readme
```

Update the README table from the new measurements and run `python scripts/verify_benchmarks.py`. Without `--skip-readme` it checks the table and the SVG against the CSV. To validate the checked-in run, use just the last command.

Each case has three warmups and 50 measured samples. Reported latency is the median and nearest-rank p95 in milliseconds. The chart uses a logarithmic time axis. The GTK3 scene runs on both display servers.

- Static capture allows JPEG reuse. Static diff checks for an empty image payload.
- Changing capture advances a deterministic scene before the timer starts. The harness decodes the frame sequence after each timed capture. A stale image invalidates the run.
- Click timing starts before input and ends when the next target is found in the returned JPEG. Each backend pays for the same image decoding and target detection on every poll.
- The persistent X11 helper uses MIT-SHM, XTest and TurboJPEG. The other X11 and grim tools pay process startup costs. JPEG quality is 75 where supported. FFmpeg uses its own `-q:v 6` scale. The resulting images can differ in size and quality.
- CPU time is normalized to 50 trials and includes the display server and backend processes over the measurement loop, including redraw waits. It excludes the GTK scene and the Python driver. RSS can include shared pages. Neither metric represents whole-system resource use.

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

Install `jq` and the `sqlite3` command-line tool for the terminal tasks. Run from the repository root with the same Python environment as the GTK4 and browser fixtures.

```bash
python -m benchmarks.bench_rl_scorecard --capture-on-step --json-out replay.json
```

The runner starts its own Sway seats. The full catalog has 24 tasks across terminal and SQLite, Chromium, GTK4, and office workflows. It runs reference actions, a replay limited to the terminal and GTK4 tasks, and a blind-click control. Application state determines completion. The reference actions were written for these tasks. The harness expects trusted actions. Its shell action runs commands with the current Unix account’s permissions.

With `--capture-on-step`, the environment overhead includes Wayland screencopy and frame hashing. Total step latency also includes the action and any waits. The scorecard reports completion on this fixed catalog. It does not measure autonomous model performance or human time savings.
