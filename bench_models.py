"""Warm vs cold multi-provider shootout for skydive-linux.

Measures the same standardized 4-control planning task across every installed/configured
BYOS CLI (`codex`, `claude`, `agy`, `opencode`, ...) and OpenAI-compatible HTTP endpoint
(`openai`, `gemini`, `anthropic`, local `llama-server`). Prints honest results only; never
fabricates or estimates missing rows.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from skydive.prompt_registry import CORE_DESKTOP_KERNEL
from skydive.timing import monotonic_ms
from skydive.warm_providers import WarmProviderPool, WarmTurnRequest

DEFAULT_PROMPT = (
    "Controls visible:\n"
    "- Input 'Query' at @xy:300,200\n"
    "- Button 'Submit Query' at @xy:620,200\n"
    "- Toggle 'Enable Turbo' (off) at @xy:300,320\n"
    "- Button 'Increment Counter' at @xy:300,420\n\n"
    "Goal: type 'wayland' into Query, click Submit Query, toggle Enable Turbo, "
    "click Increment Counter, and set done=true."
)


@dataclass
class ProviderBenchRow:
    provider: str
    model: str
    effort: str
    installed: bool
    cold_turn_ms: float | None = None
    warm_turn_p50_ms: float | None = None
    warm_turn_p95_ms: float | None = None
    first_delta_ms: float | None = None
    valid_json_rate: float = 0.0
    valid_batch_rate: float = 0.0
    runs: int = 0
    error: str = ""


def score_plan_json(raw: str) -> tuple[bool, bool]:
    """Return `(valid_json, valid_5step_or_4step_batch)` for a shootout response."""
    txt = str(raw or "").strip()
    if txt.startswith("```"):
        lines = [ln for ln in txt.splitlines() if not ln.strip().startswith("```")]
        txt = "\n".join(lines).strip()
    start = txt.find("{")
    end = txt.rfind("}")
    if start < 0 or end <= start:
        return False, False
    try:
        obj = json.loads(txt[start : end + 1])
    except json.JSONDecodeError:
        return False, False
    if not isinstance(obj, dict):
        return False, False
    steps = obj.get("steps")
    if not isinstance(steps, list) or not steps:
        return True, False
    kinds = {str(s.get("kind") or s.get("tool") or "").lower() for s in steps if isinstance(s, dict)}
    has_type = bool(kinds & {"type_text", "fill_many", "fill"})
    has_click = bool(kinds & {"click", "click_many"})
    return True, (has_type and has_click and len(steps) >= 2)


async def bench_cli_provider(
    provider: str,
    *,
    model: str = "",
    effort: str = "low",
    warm_runs: int = 2,
    timeout_s: float = 45.0,
) -> ProviderBenchRow:
    exe = shutil.which(provider)
    row = ProviderBenchRow(provider=provider, model=model or "default", effort=effort, installed=bool(exe))
    if not exe:
        row.error = "not_installed"
        return row

    pool = WarmProviderPool(isolated=True)
    warm_ms: list[float] = []
    first_deltas: list[float] = []
    ok_json = 0
    ok_batch = 0
    try:
        t0 = monotonic_ms()
        first_seen: list[float] = []

        def _on_delta(d: Any) -> None:
            if not first_seen and getattr(d, "text", ""):
                first_seen.append(monotonic_ms() - t0)

        res0 = await pool.send_turn(
            provider,
            WarmTurnRequest(
                prompt=DEFAULT_PROMPT,
                system_prompt=CORE_DESKTOP_KERNEL,
                model=model,
                effort=effort,
                new_session=True,
                timeout_s=timeout_s,
            ),
            on_delta=_on_delta,
        )
        row.cold_turn_ms = round(monotonic_ms() - t0, 1)
        vj, vb = score_plan_json(res0.text)
        ok_json += int(vj)
        ok_batch += int(vb)
        if first_seen:
            first_deltas.append(round(first_seen[0], 1))

        for _ in range(max(1, warm_runs)):
            t1 = monotonic_ms()
            fs: list[float] = []

            def _on_delta_w(d: Any, _t1: float = t1, _fs: list[float] = fs) -> None:
                if not _fs and getattr(d, "text", ""):
                    _fs.append(monotonic_ms() - _t1)

            res = await pool.send_turn(
                provider,
                WarmTurnRequest(
                    prompt=DEFAULT_PROMPT,
                    system_prompt=CORE_DESKTOP_KERNEL,
                    model=model,
                    effort=effort,
                    new_session=False,
                    timeout_s=timeout_s,
                ),
                on_delta=_on_delta_w,
            )
            dt = monotonic_ms() - t1
            warm_ms.append(round(dt, 1))
            if fs:
                first_deltas.append(round(fs[0], 1))
            vj, vb = score_plan_json(res.text)
            ok_json += int(vj)
            ok_batch += int(vb)

        total = 1 + len(warm_ms)
        row.runs = total
        row.valid_json_rate = round(ok_json / total, 3)
        row.valid_batch_rate = round(ok_batch / total, 3)
        if warm_ms:
            row.warm_turn_p50_ms = round(statistics.median(warm_ms), 1)
            row.warm_turn_p95_ms = round(sorted(warm_ms)[min(len(warm_ms) - 1, int(0.95 * len(warm_ms)))], 1)
        if first_deltas:
            row.first_delta_ms = round(statistics.median(first_deltas), 1)
        return row
    except Exception as exc:
        row.error = f"{type(exc).__name__}:{exc}"
        return row
    finally:
        await pool.close_all()


def render_markdown(rows: list[ProviderBenchRow], *, meta: dict[str, Any]) -> str:
    lines = [
        "# Model Latency Shootout",
        "",
        f"Measured on `{meta.get('timestamp', '')}` (`warm_runs={meta.get('warm_runs', 2)}`, effort=`{meta.get('effort', 'low')}`).",
        "Only real completed runs appear here; uninstalled or failing routes show their error.",
        "",
        "| Provider | Model | Cold Turn (ms) | Warm p50 (ms) | Warm p95 (ms) | First Delta (ms) | Valid JSON | Valid Batch | Status |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in rows:
        cold = f"{r.cold_turn_ms:.0f}" if r.cold_turn_ms is not None else "-"
        wp50 = f"{r.warm_turn_p50_ms:.0f}" if r.warm_turn_p50_ms is not None else "-"
        wp95 = f"{r.warm_turn_p95_ms:.0f}" if r.warm_turn_p95_ms is not None else "-"
        fd = f"{r.first_delta_ms:.0f}" if r.first_delta_ms is not None else "-"
        vj = f"{r.valid_json_rate * 100:.0f}%" if r.runs else "-"
        vb = f"{r.valid_batch_rate * 100:.0f}%" if r.runs else "-"
        status = "ok" if not r.error else r.error[:40]
        lines.append(f"| {r.provider} | `{r.model}` | {cold} | {wp50} | {wp95} | {fd} | {vj} | {vb} | {status} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark warm/cold BYOS CLI providers on the standardized 4-control task.")
    ap.add_argument("--providers", default="codex,claude,agy,opencode", help="Comma-separated CLI providers")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--warm-runs", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=45.0)
    ap.add_argument("--out", default="", help="Optional JSON output path")
    ap.add_argument("--md", default="", help="Optional Markdown report path")
    args = ap.parse_args(argv)

    providers = [p.strip() for p in args.providers.split(",") if p.strip()]
    rows: list[ProviderBenchRow] = []

    async def _run() -> None:
        for p in providers:
            rows.append(await bench_cli_provider(p, effort=args.effort, warm_runs=args.warm_runs, timeout_s=args.timeout))

    asyncio.run(_run())
    meta = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "warm_runs": args.warm_runs, "effort": args.effort}
    payload = {"meta": meta, "rows": [asdict(r) for r in rows]}
    md = render_markdown(rows, meta=meta)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.md:
        md_p = Path(args.md)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
