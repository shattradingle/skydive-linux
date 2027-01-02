"""Unit tests for the standalone SkyBench runners (no browser or network required)."""
from __future__ import annotations

from pathlib import Path

import pytest

from benchmarks.skybench_eval import _load_skybench, build_parser as build_eval_parser
from benchmarks.skybench_runner import build_parser as build_runner_parser


def test_skybench_runner_parser_defaults() -> None:
    args = build_runner_parser().parse_args(["--prompt", "Fill form", "--url", "http://127.0.0.1:9999/abc/"])
    assert args.model == "gemini-2.5-flash"
    assert args.steps == 40
    assert args.planner_key_env == "GOOGLE_API_KEY"
    assert args.use_gpu is False


def test_skybench_eval_parser_defaults() -> None:
    args = build_eval_parser().parse_args(
        ["--skybench-dir", "/tmp/skybench", "--out-dir", "/tmp/out"]
    )
    assert args.challenge == "job-application"
    assert args.seeds == "101,102,103,104,105"
    assert args.where == "cloud"
    assert args.billing == "api"


def test_load_skybench_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="skybench.py"):
        _load_skybench(tmp_path)
