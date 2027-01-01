"""Idempotent store migrations and byte-identical rollback helpers (T0047, REQ-12)."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .procedures import procedure_from_dict, validate_procedure

TARGET_PROCEDURES_SCHEMA_VERSION = "3"
_SUPPORTED_SOURCE_VERSIONS = frozenset({"1", "2", "3"})


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _make_backup_path(path: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    candidate = path.with_name(f"{path.name}.{stamp}.bak")
    suffix = 1
    while candidate.exists():
        candidate = path.with_name(f"{path.name}.{stamp}.{suffix}.bak")
        suffix += 1
    return candidate


def migrate_procedures_store(
    path: str | Path,
    *,
    target_version: str = TARGET_PROCEDURES_SCHEMA_VERSION,
) -> dict[str, Any]:
    """Idempotently upgrade a `procedures.json` store from schema v1/v2 to v3 with timestamped `.bak` backup.

    Never overwrites or truncates malformed/corrupted files, and never leaves `.tmp` artifacts behind.
    """
    store_path = Path(path)
    if not store_path.exists():
        return {
            "ok": False,
            "status": "not_found",
            "path": str(store_path),
            "migrated_count": 0,
            "already_current": False,
            "backup_path": None,
            "target_version": target_version,
            "error": f"procedures store does not exist: {store_path}",
        }

    try:
        raw_bytes = store_path.read_bytes()
        raw_text = raw_bytes.decode("utf-8")
        parsed = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {
            "ok": False,
            "status": "corrupt_store",
            "path": str(store_path),
            "migrated_count": 0,
            "already_current": False,
            "backup_path": None,
            "target_version": target_version,
            "error": f"corrupt procedures store JSON: {exc}",
        }

    if not isinstance(parsed, dict):
        return {
            "ok": False,
            "status": "corrupt_store",
            "path": str(store_path),
            "migrated_count": 0,
            "already_current": False,
            "backup_path": None,
            "target_version": target_version,
            "error": f"corrupt procedures store: expected top-level JSON object, got {type(parsed).__name__}",
        }

    upgraded: dict[str, dict[str, Any]] = {}
    from_versions: set[str] = set()
    migrated_count = 0

    for key, entry in parsed.items():
        if not isinstance(key, str) or not isinstance(entry, dict):
            return {
                "ok": False,
                "status": "corrupt_store",
                "path": str(store_path),
                "migrated_count": 0,
                "already_current": False,
                "backup_path": None,
                "target_version": target_version,
                "error": f"corrupt procedure entry {key!r}: expected JSON object",
            }
        try:
            proc = procedure_from_dict(entry)
        except (TypeError, ValueError) as exc:
            return {
                "ok": False,
                "status": "corrupt_store",
                "path": str(store_path),
                "migrated_count": 0,
                "already_current": False,
                "backup_path": None,
                "target_version": target_version,
                "error": f"corrupt procedure {key!r}: {exc}",
            }
        valid, verr = validate_procedure(proc)
        if not valid:
            return {
                "ok": False,
                "status": "corrupt_store",
                "path": str(store_path),
                "migrated_count": 0,
                "already_current": False,
                "backup_path": None,
                "target_version": target_version,
                "error": f"invalid procedure {key!r}: {verr}",
            }

        cur_ver = str(entry.get("schema_version") or "1")
        if cur_ver not in _SUPPORTED_SOURCE_VERSIONS:
            return {
                "ok": False,
                "status": "unsupported_version",
                "path": str(store_path),
                "migrated_count": 0,
                "already_current": False,
                "backup_path": None,
                "target_version": target_version,
                "error": f"unsupported schema_version {cur_ver!r} in procedure {key!r}",
            }
        from_versions.add(cur_ver)

        new_entry = dict(entry)
        if cur_ver != target_version:
            new_entry["schema_version"] = target_version
            migrated_count += 1
        upgraded[key] = new_entry

    if migrated_count == 0:
        return {
            "ok": True,
            "status": "noop",
            "path": str(store_path),
            "migrated_count": 0,
            "total_entries": len(upgraded),
            "already_current": True,
            "from_versions": sorted(from_versions),
            "target_version": target_version,
            "backup_path": None,
            "error": "",
        }

    backup_path = _make_backup_path(store_path)
    _atomic_write_bytes(backup_path, raw_bytes)
    new_bytes = (json.dumps(upgraded, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    _atomic_write_bytes(store_path, new_bytes)

    return {
        "ok": True,
        "status": "migrated",
        "path": str(store_path),
        "migrated_count": migrated_count,
        "total_entries": len(upgraded),
        "already_current": False,
        "from_versions": sorted(from_versions),
        "target_version": target_version,
        "backup_path": str(backup_path),
        "error": "",
    }


def rollback_procedures_store(path: str | Path, backup_path: str | Path) -> dict[str, Any]:
    """Atomically restore `procedures.json` from a `.bak` backup file (byte-identical restoration)."""
    store_path = Path(path)
    bak_path = Path(backup_path)
    if not bak_path.exists():
        return {
            "ok": False,
            "status": "backup_not_found",
            "path": str(store_path),
            "backup_path": str(bak_path),
            "error": f"backup file does not exist: {bak_path}",
        }
    bak_bytes = bak_path.read_bytes()
    _atomic_write_bytes(store_path, bak_bytes)
    return {
        "ok": True,
        "status": "rolled_back",
        "path": str(store_path),
        "backup_path": str(bak_path),
        "restored_bytes": len(bak_bytes),
        "error": "",
    }
