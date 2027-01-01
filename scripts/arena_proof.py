"""Offline verification of Seatbox-Arena ladder exports. No model or browser."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

TASKS = dict(zip(
    "A1 A2 B1 B2 B3 C1 C2 D1 D2 E1 E2 E3 E4".split(),
    "cups penguin that chorus foley stop studio courier festival duet desk mask robot".split(), strict=True,
))
CORE = ("A1", "C2", "D1", "D2", "E2")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def check_export(code: str, data: dict) -> dict:
    require(data["mode"] == "ladder", "wrong mode")
    rounds = data["rounds"]
    if code == "A1":
        require(data["game"] == "A1-cups" and data["player"]["type"] == "agent", "wrong game or player")
        require(data["seedBase"] == "A1-official-v1", "wrong seed")
        scores = [r["score"]["points"] for r in rounds]
        require(all(r["points"] == n for r, n in zip(rounds, scores, strict=True)), "points mismatch")
        complete = len(rounds) == 10 and bool(data.get("endedAt"))
        score = data["score"]
        require(score == sum(scores), "wrong sum")
        flags = data["summary"].get("flags", [])
    else:
        require(data["id"] == TASKS[code] and data["role"] == "agent" and data["lang"] == "en", "wrong task or role")
        require(data["seed"] == "live-01" and int(data["initialLevel"]) == 1, "nonstandard ladder")
        require(all(r["id"] == data["id"] and r["mode"] == "ladder" and r["role"] == "agent"
                    and r["lang"] == "en" for r in rounds), "wrong round identity")
        valid = [r for r in rounds if not r["voided"]]
        require(len(valid) == data["valid"] and len(valid) <= 5, "valid count mismatch")
        require(data["passed"] == sum(bool(r["pass"]) for r in valid), "pass count mismatch")
        scores = [r["score"] for r in valid]
        score = data["average"]
        require(scores and score == math.floor(statistics.mean(scores) + .5), "wrong official average")
        complete = data["complete"] is True and len(valid) == len(rounds) == 5
        flags = ["voided"] if len(valid) != len(rounds) else []
    require(type(score) in (int, float) and 0 <= score <= 1000, "score outside range")
    require(all(type(n) in (int, float) and 0 <= n <= 1000 for n in scores), "round score outside range")
    levels = [int(r["level"]) for r in rounds]
    if complete:
        expected = [level for level in range(1, 6) for _ in range(2 if code == "A1" else 1)]
        require(levels == expected, "level sequence mismatch")
    return dict(score=score, rounds=scores, levels=levels, complete=complete, flags=flags)


def reference(readme: Path) -> dict:
    line = next(line for line in readme.read_text().splitlines() if line.startswith(("| Skydive |", "| Seatbox |")))
    parts = [float(x) for x in line.strip("|").split("|")[1:]]
    vals = dict(zip(TASKS, parts[:-1], strict=True))
    require(round(statistics.mean(vals.values()), 1) == parts[-1], "reference mismatch")
    return vals


def verify_task(root: Path, code: str) -> dict:
    from PIL import Image

    folder = root / code
    row = json.loads((folder / "result.json").read_text())
    require(row["code"] == code and row["manifest"] == digest(root / "manifest.json"), "configuration mismatch")
    for name, expected in row["hashes"].items():
        path = folder / name
        require(path.resolve().is_relative_to(folder.resolve()) and digest(path) == expected, f"changed {code}/{name}")
    if row["status"] != "scored":
        require(row["score"] is None, "unverified score")
        return row
    for filename in ("official.json", "prompt.txt", "final.jpg", "events.jsonl", "initial.jpg"):
        require(filename in row["hashes"], f"missing {code}/{filename}")
    for name in ("initial.jpg", "final.jpg"):
        with Image.open(folder / name) as im:
            im.verify()
    require(row["hashes"]["initial.jpg"] != row["hashes"]["final.jpg"], "unchanged screenshot")
    computed = check_export(code, json.loads((folder / "official.json").read_text()))
    require(all(row[key] == val for key, val in computed.items()), "export mismatch")
    require(row["audio"]["sink_count"] == 1 and row["audio"]["streams"] >= 1, "private audio probe missing")
    events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
    require(any(e["event"] == "plan" and e["ok"] for e in events), "missing successful planner turn")
    require(any(e["event"] == "input" for e in events), "missing native inputs")
    plans = [e["latency_ms"] for e in events if e["event"] == "plan" and e["ok"]]
    require(row["plan_ms"] == plans, "timing mismatch")
    return row


def summarize(root: Path) -> dict:
    manifest = json.loads((root / "manifest.json").read_text())
    require(digest(root / "reference.md") == manifest["reference_sha256"], "reference changed")
    ref = reference(root / "reference.md")
    rows = {c: verify_task(root, c) for c in manifest["tasks"] if (root / c / "result.json").is_file()}
    passed = {c: r["score"] for c, r in rows.items() if r.get("complete") and not r.get("flags") and r["status"] == "scored"}
    tasks = {k: {**{a: v for a, v in row.items() if a not in ("hashes", "plan_ms")}, "reference": ref[k],
                 "delta": passed[k] - ref[k] if k in passed else None,
                 "median_plan_ms": statistics.median(row["plan_ms"]) if row["plan_ms"] else None}
             for k, row in rows.items()}

    def avg(keys, values):
        return round(statistics.mean(values[c] for c in keys), 1) if all(c in values for c in keys) else None

    return dict(tasks=tasks, attempted=len(rows), verified=len(passed),
                missing=[c for c in manifest["tasks"] if c not in passed],
                core5=avg(CORE, passed), all13=avg(TASKS, passed),
                reference_core5=avg(CORE, ref), reference_all13=avg(TASKS, ref))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--require-all", action="store_true")
    root = (args := ap.parse_args()).directory
    summary = summarize(root)
    require(json.loads((root / "summary.json").read_text()) == summary, "summary mismatch")
    for code, r in summary["tasks"].items():
        print(code, r["status"], r["score"], "complete", r["complete"], r.get("rounds", []))
    print({k: v for k, v in summary.items() if k != "tasks"})
    return int(bool(summary["missing"]) or args.require_all and summary["verified"] != len(TASKS))


if __name__ == "__main__":
    raise SystemExit(main())
