# Contributing to seatbox

Thanks for helping improve `seatbox`!

## Development Setup

```bash
# Debian / Ubuntu
sudo apt-get install gcc make pkg-config libwayland-dev wayland-protocols \
  libwayland-bin libxkbcommon-dev libturbojpeg0-dev libcairo2-dev python3-venv

# Arch Linux
sudo pacman -S gcc make pkgconf wayland wayland-protocols libxkbcommon libjpeg-turbo cairo python

make -C native -j4 all
python3 -m venv --system-site-packages .venv
. .venv/bin/activate
python -m pip install -e '.[all]' pytest pytest-asyncio ruff
```

With Nix:

```bash
nix develop
```

## Checks Before Opening a PR

```bash
# C99 daemon (-Werror + ASan/UBSan)
make -C native clean && make -C native -j4 all && make -C native asan

# Python lint
ruff check seatbox tests scripts bench_models.py bench_screenspot.py bench_latency.py bench_click.py bench_rl_scorecard.py benchmarks

# Unit tests (display-free)
pytest -q -m "not integration"

# Integration tests (requires Sway, D-Bus, Chromium, GTK4)
pytest -q -rs -m integration
```

## Benchmark & Prompt Integrity

- Keep general-purpose defaults free of benchmark-specific prompt hints. Opt-in benchmark profiles belong in dedicated modules (such as `seatbox/prompt_profiles_arena.py`) behind an explicit flag or environment variable.
- Keep published benchmark scores separated by exact commit SHA and harness configuration. Never pool scores across commits or drop inconvenient runs without explicit disclosure.
- Never commit secrets, personal paths, or generated artifacts.
