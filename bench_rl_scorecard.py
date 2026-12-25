#!/usr/bin/env python3
"""Reproducible Harbor/OSWorld-style RL harness scorecard over SkydiveRLEnv (T0054).

Evaluates real Linux desktop tasks (Terminal/SQLite, Chromium CDP, GTK4, LibreOffice/Cross-App)
inside isolated headless Sway seats with deterministic out-of-band state verifiers.

NOTE: The built-in policies (`skydive-semantic-v3`, `atspi-terminal-ablation`,
`blind-pixel-unverified`) are deterministic scripted checks (reference-action replay,
adapter ablation, and blind-click negative control) used to verify the environment and
its out-of-band oracles. They are NOT live VLM `pass@1` model evaluations.
Zero mocked desktops, zero hardcoded timings, zero fake speedup numbers.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from skydive.rl_env import FAILURE_TAXONOMY, RLTaskSpec, SkydiveRLEnv
from skydive.rl_tasks import build_default_task_catalog
from skydive.timing import monotonic_ms


def _p95(vals: list[float]) -> float:
    if not vals:
        return 0.0
    ordered = sorted(vals)
    idx = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    return float(ordered[idx])


def _sway_pids() -> set[int]:
    r = subprocess.run(["pgrep", "-x", "sway"], capture_output=True, text=True)
    if r.returncode != 0:
        return set()
    return {int(x) for x in r.stdout.split() if x.isdigit()}


async def _run_policy_episode(
    env: SkydiveRLEnv,
    task: RLTaskSpec,
    policy_name: str,
) -> dict[str, Any]:
    """Execute one real episode under the named policy and grade strictly via out-of-band verify()."""
    t0 = monotonic_ms()
    await env.reset(task.task_id)

    claimed_success = False
    step_overheads: list[float] = []
    total_step_times: list[float] = []
    steps_taken = 0

    if policy_name == "skydive-semantic-v3":
        all_ok = True
        for act in task.reference_actions:
            sr = await env.step(act)
            steps_taken += 1
            step_overheads.append(float(sr.info.get("env_step_ms", 0.0)))
            total_step_times.append(float(sr.info.get("total_step_ms", 0.0)))
            if act.get("type") != "finish" and not sr.info.get("ok"):
                all_ok = False
                break
            if sr.done:
                break
        claimed_success = all_ok

    elif policy_name == "atspi-terminal-ablation":
        # Ablation policy lacking Browser CDP & LibreOffice adapters: abstains cleanly on unsupported domains
        if task.needs_browser or task.needs_office:
            sr = await env.step({"type": "finish"})
            steps_taken += 1
            step_overheads.append(float(sr.info.get("env_step_ms", 0.0)))
            total_step_times.append(float(sr.info.get("total_step_ms", 0.0)))
            claimed_success = False
        else:
            all_ok = True
            for act in task.reference_actions:
                sr = await env.step(act)
                steps_taken += 1
                step_overheads.append(float(sr.info.get("env_step_ms", 0.0)))
                total_step_times.append(float(sr.info.get("total_step_ms", 0.0)))
                if act.get("type") != "finish" and not sr.info.get("ok"):
                    all_ok = False
                    break
                if sr.done:
                    break
            claimed_success = all_ok

    elif policy_name == "blind-pixel-unverified":
        # Blind coordinate baseline: clicks center of headless Sway seat and claims completion without oracle checks
        sr1 = await env.step({"type": "click", "x": 640, "y": 360})
        sr2 = await env.step({"type": "finish"})
        steps_taken = 2
        step_overheads.extend([float(sr1.info.get("env_step_ms", 0.0)), float(sr2.info.get("env_step_ms", 0.0))])
        total_step_times.extend([float(sr1.info.get("total_step_ms", 0.0)), float(sr2.info.get("total_step_ms", 0.0))])
        claimed_success = True

    else:
        raise ValueError(f"Unknown RL policy/model {policy_name!r}")

    vr = await env.verify()
    wall_ms = round(monotonic_ms() - t0, 2)
    false_completion = bool(claimed_success and not vr.passed)

    return {
        "task_id": task.task_id,
        "category": task.category,
        "policy": policy_name,
        "passed": vr.passed,
        "reward": vr.reward,
        "claimed_success": claimed_success,
        "false_completion": false_completion,
        "failure_category": vr.failure_category if not vr.passed else "",
        "oracle_detail": vr.oracle_detail,
        "steps": steps_taken,
        "wall_ms": wall_ms,
        "env_step_overheads_ms": step_overheads,
        "total_step_times_ms": total_step_times,
    }


async def run_scorecard(
    *,
    policies: list[str],
    task_ids: list[str] | None = None,
    episode_timeout_s: float = 45.0,
    capture_on_step: bool = False,
) -> dict[str, Any]:
    catalog = build_default_task_catalog()
    selected_ids = task_ids if task_ids else sorted(catalog.keys())
    before_sway = _sway_pids()

    model_summaries: list[dict[str, Any]] = []
    all_episodes: list[dict[str, Any]] = []

    for policy in policies:
        env = SkydiveRLEnv(tasks=catalog, capture_on_step=capture_on_step)
        episodes: list[dict[str, Any]] = []
        try:
            for tid in selected_ids:
                t_ep0 = monotonic_ms()
                try:
                    ep = await asyncio.wait_for(
                        _run_policy_episode(env, catalog[tid], policy),
                        timeout=episode_timeout_s,
                    )
                except asyncio.TimeoutError:
                    ep = {
                        "task_id": tid,
                        "category": catalog[tid].category,
                        "policy": policy,
                        "passed": False,
                        "reward": 0.0,
                        "claimed_success": False,
                        "false_completion": False,
                        "failure_category": "timeout",
                        "oracle_detail": f"episode_timeout:{episode_timeout_s}s",
                        "steps": 0,
                        "wall_ms": round(monotonic_ms() - t_ep0, 2),
                        "env_step_overheads_ms": [],
                        "total_step_times_ms": [],
                    }
                episodes.append(ep)
                all_episodes.append(ep)
        finally:
            await env.close()

        total = len(episodes)
        passed = sum(1 for e in episodes if e["passed"])
        claimed = sum(1 for e in episodes if e["claimed_success"])
        false_c = sum(1 for e in episodes if e["false_completion"])
        walls = [float(e["wall_ms"]) for e in episodes]
        env_steps = [ms for e in episodes for ms in e["env_step_overheads_ms"]]
        total_steps = [ms for e in episodes for ms in e.get("total_step_times_ms", [])]
        tax = {k: 0 for k in FAILURE_TAXONOMY}
        for e in episodes:
            fc = e["failure_category"]
            if fc:
                tax[fc] = tax.get(fc, 0) + 1

        by_cat: dict[str, dict[str, int]] = {}
        for e in episodes:
            c = e["category"]
            by_cat.setdefault(c, {"passed": 0, "total": 0})
            by_cat[c]["total"] += 1
            if e["passed"]:
                by_cat[c]["passed"] += 1

        kind_map = {
            "skydive-semantic-v3": "scripted_oracle_replay",
            "atspi-terminal-ablation": "scripted_ablation_replay",
            "blind-pixel-unverified": "blind_click_negative_control",
        }
        model_summaries.append({
            "model_or_policy": policy,
            "policy_kind": kind_map.get(policy, "unknown"),
            "total_tasks": total,
            "passed": passed,
            "pass_at_1": round(passed / max(1, total), 4),
            "claimed_success": claimed,
            "false_completions": false_c,
            "false_completion_rate": round(false_c / max(1, claimed), 4),
            "wall_p50_ms": round(statistics.median(walls), 2) if walls else 0.0,
            "wall_p95_ms": round(_p95(walls), 2) if walls else 0.0,
            "env_step_p50_ms": round(statistics.median(env_steps), 3) if env_steps else 0.0,
            "env_step_p95_ms": round(_p95(env_steps), 3) if env_steps else 0.0,
            "total_step_p50_ms": round(statistics.median(total_steps), 2) if total_steps else 0.0,
            "total_step_p95_ms": round(_p95(total_steps), 2) if total_steps else 0.0,
            "failure_taxonomy": tax,
            "by_category": by_cat,
        })

    orphan_sway = len(_sway_pids() - before_sway)
    return {
        "schema_version": "2",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": "SkydiveRLEnv (headless Sway + real Linux apps + out-of-band verifiers)",
        "evaluation_type": "scripted_oracle_replay_sanity_check",
        "live_vlm_evaluated": False,
        "capture_on_step": capture_on_step,
        "simulated_only": False,
        "task_count": len(selected_ids),
        "task_ids": selected_ids,
        "orphan_sway_pids": orphan_sway,
        "models": model_summaries,
        "episodes": all_episodes,
    }


def render_scorecard_markdown(data: dict[str, Any]) -> str:
    cap_mode = "enabled (real Wayland screencopy + hash per step)" if data.get("capture_on_step") else "disabled (dispatch overhead only)"
    lines = [
        "# Skydive Verifiable Linux RL Harness — Oracle-Replay Sanity Check",
        "",
        f"- **Generated (UTC):** `{data['generated_at_utc']}`",
        f"- **Environment:** `{data['environment']}`",
        f"- **Evaluation Type:** `{data.get('evaluation_type', 'scripted_oracle_replay_sanity_check')}` (**no live VLM evaluated**)",
        f"- **`capture_on_step`:** `{cap_mode}`",
        f"- **Tasks Evaluated:** `{data['task_count']}` real Linux tasks (Terminal/SQLite, Chromium CDP, GTK4, LibreOffice/Cross-App)",
        f"- **Orphan Sway PIDs:** `{data['orphan_sway_pids']}`",
        "",
        "> **Scope note:** Built-in entries replay author-written reference actions (`scripted_oracle_replay`), an adapter-ablated replay (`scripted_ablation_replay`), and a blind-click negative control. They verify the RL environment and out-of-band state oracles end-to-end — they are **not** autonomous VLM `pass@1` benchmark scores.",
        "",
        "## Scripted Harness & Verifier Sanity Check",
        "",
        "| Harness Entry | Kind | Oracle Verified | False Completion Rate | Wall p50 (ms) | Wall p95 (ms) | Env Overhead p50/p95 (ms) | Total Step p50/p95 (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in data["models"]:
        lines.append(
            f"| `{m['model_or_policy']}` | `{m.get('policy_kind', 'scripted')}` | "
            f"**{m['passed']}/{m['total_tasks']} ({m['pass_at_1'] * 100:.1f}%)** | "
            f"{m['false_completions']}/{m['claimed_success']} ({m['false_completion_rate'] * 100:.1f}%) | "
            f"{m['wall_p50_ms']:.1f} | {m['wall_p95_ms']:.1f} | "
            f"{m['env_step_p50_ms']:.3f} / {m['env_step_p95_ms']:.3f} | "
            f"{m.get('total_step_p50_ms', 0.0):.2f} / {m.get('total_step_p95_ms', 0.0):.2f} |"
        )
    lines.extend(["", "## Failure Taxonomy Breakdown", ""])
    for m in data["models"]:
        nonzero = {k: v for k, v in m["failure_taxonomy"].items() if v > 0}
        lines.append(f"- **`{m['model_or_policy']}`:** `{nonzero or {'none': 0}}` — by category: `{m['by_category']}`")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run reproducible RL harness oracle-replay sanity check over real headless Sway Linux tasks.")
    ap.add_argument(
        "--policies",
        default="skydive-semantic-v3,atspi-terminal-ablation,blind-pixel-unverified",
        help="Comma-separated list of scripted harness checks to evaluate.",
    )
    ap.add_argument("--tasks", default="", help="Optional comma-separated subset of task IDs (default: all 24).")
    ap.add_argument("--episode-timeout-s", type=float, default=45.0, help="Per-episode timeout in seconds (default 45.0).")
    ap.add_argument("--capture-on-step", action="store_true", help="Capture a real Wayland frame on every step to measure true obs+step latency.")
    ap.add_argument("--out", default="", help="Optional Markdown scorecard path.")
    ap.add_argument("--json-out", default="", help="Optional JSON scorecard path.")
    args = ap.parse_args(argv)

    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    task_ids = [t.strip() for t in args.tasks.split(",") if t.strip()] or None

    data = asyncio.run(
        run_scorecard(
            policies=policies,
            task_ids=task_ids,
            episode_timeout_s=args.episode_timeout_s,
            capture_on_step=args.capture_on_step,
        )
    )
    md = render_scorecard_markdown(data)

    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")
    if args.json_out:
        jp = Path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(md)
    return 0 if data["orphan_sway_pids"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
