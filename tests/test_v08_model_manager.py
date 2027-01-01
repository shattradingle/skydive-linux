"""Tests for SHA-256-verified model_manager pack installation and verification."""
from __future__ import annotations

import hashlib
from pathlib import Path

import httpx

from seatbox.model_manager import install_pack, list_packs, remove_pack, verify_pack


def test_model_manager_install_verify_tamper_and_remove(tmp_path: Path) -> None:
    payload = b"gguf-mock-payload-12345"
    good_sha = hashlib.sha256(payload).hexdigest()

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=payload)

    manifest = {
        "mock-pack": {
            "license": "Apache-2.0",
            "source": "https://example.invalid/mock",
            "approx_mb": 1,
            "files": [
                {"name": "model.gguf", "url": "https://example.invalid/model.gguf", "sha256": good_sha},
            ],
        }
    }
    client = httpx.Client(transport=httpx.MockTransport(_handler))
    res = install_pack("mock-pack", models_dir=tmp_path, manifest=manifest, http_client=client)
    assert res["ok"] is True
    assert verify_pack("mock-pack", models_dir=tmp_path, manifest=manifest)["ok"] is True

    # Tamper -> verify detects mismatch
    (tmp_path / "mock-pack" / "model.gguf").write_bytes(b"corrupted")
    assert verify_pack("mock-pack", models_dir=tmp_path, manifest=manifest)["ok"] is False

    # Archive-style remove
    rm_res = remove_pack("mock-pack", models_dir=tmp_path)
    assert rm_res["ok"] is True and rm_res["removed"] is True
    assert not (tmp_path / "mock-pack").exists()
    assert Path(rm_res["archived_to"]).is_dir()


def test_model_manager_rejects_bad_sha_and_unpinned(tmp_path: Path) -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"wrong-bytes")

    unpinned = {
        "u": {"license": "Apache-2.0", "source": "x", "approx_mb": 1, "files": [{"name": "a.gguf", "url": "https://example.invalid/a", "sha256": ""}]}
    }
    client = httpx.Client(transport=httpx.MockTransport(_handler))
    assert install_pack("u", models_dir=tmp_path, manifest=unpinned, http_client=client)["error"].startswith("unpinned_sha256")

    bad_pin = {
        "b": {"license": "Apache-2.0", "source": "x", "approx_mb": 1, "files": [{"name": "a.gguf", "url": "https://example.invalid/a", "sha256": "0" * 64}]}
    }
    res = install_pack("b", models_dir=tmp_path, manifest=bad_pin, http_client=client)
    assert res["ok"] is False and res["error"] == "sha256_mismatch:a.gguf"
    assert not list((tmp_path / "b").iterdir())
    assert isinstance(list_packs(models_dir=tmp_path), list)
