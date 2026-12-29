"""Shared pytest CLI options for Seatbox soak & certification harnesses."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def native_asan(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the actual sanitizer target once in a clean, disposable source tree."""
    src = Path(__file__).resolve().parents[1] / "native"
    dst = tmp_path_factory.mktemp("native")
    shutil.copytree(src / "protocols", dst / "protocols")
    for name in ("seatbox_wl.c", "Makefile"):
        shutil.copy2(src / name, dst / name)
    subprocess.run(["make", "-C", str(dst), "-j4", "asan"], check=True, timeout=90)
    return dst / "seatbox_wl_asan"


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--trials",
        action="store",
        default=80,
        type=int,
        help="Number of seeded perturbation trials for tests/test_chaos_soak.py (default: 80, CI: 1000)",
    )
    parser.addoption(
        "--inject-unguarded-bug",
        action="store_true",
        default=False,
        help="Negative control: disable observation_id guard to prove chaos harness catches decoy mutations",
    )
