"""Shared pytest CLI options for Skydive soak & certification harnesses."""
from __future__ import annotations

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--trials",
        action="store",
        default=1000,
        type=int,
        help="Number of seeded perturbation trials for tests/test_chaos_soak.py (default: 1000)",
    )
    parser.addoption(
        "--inject-unguarded-bug",
        action="store_true",
        default=False,
        help="Negative control: disable observation_id guard to prove chaos harness catches decoy mutations",
    )
