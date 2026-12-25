"""T0038 tests: Security & Policy Hardening v2 (visual password black-box masking, scoped allowlists, 100+ HTTP/WS auth/origin/fuzz)."""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from starlette.websockets import WebSocketDisconnect

from skydive.adapters.browser_cdp import BrowserCdpAdapter
from skydive.agent import AgentConfig, SkydiveAgent
from skydive.policy import SecurityPolicy
from skydive.privacy_mask import extract_protected_rects, mask_jpeg_regions
from skydive.server import create_app
from skydive.timing import FrameMeta, monotonic_ms
from skydive.vfs import TaskVFS


def _make_ui_frame_with_password() -> bytes:
    """640x360 frame: bright green header at (20,20,200,40), bright red/white password box at (120,140,220,36)."""
    img = Image.new("RGB", (640, 360), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 220, 60], fill=(20, 220, 40))       # safe surrounding green banner
    draw.rectangle([120, 140, 340, 176], fill=(255, 60, 60))   # password box to be masked solid black!
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92, subsampling=0)
    return buf.getvalue()


def test_security_v2_visual_password_masking_and_scoped_allowlists(tmp_path: Path):
    """Positive: password field pixels are masked solid (0,0,0) before VLM egress while surrounding UI stays intact; allowed scopes succeed."""
    raw_jpg = _make_ui_frame_with_password()

    # 1. Zero-overhead fast path when no protected nodes exist (returns exact same bytes object!)
    same_jpg, cnt0 = mask_jpeg_regions(raw_jpg, [], src_size=(640, 360))
    assert cnt0 == 0 and same_jpg is raw_jpg

    # 2. Wire through real SkydiveAgent._build_turn_user_content() with a protected AT-SPI password node!
    audit_log = tmp_path / "security_audit.jsonl"
    policy = SecurityPolicy(
        allowed_apps=("chromium", "zenity"),
        allowed_domains=("app.internal", "localhost"),
        allowed_upload_dirs=(tmp_path,),
        mask_protected_regions=True,
        audit_log_path=audit_log,
    )
    agent = SkydiveAgent(config=AgentConfig(max_turns=2))
    agent.executor.policy = policy
    agent.ax.ingest_nodes([
        {"native_key": "hdr/1", "role": "label", "name": "Welcome", "states": ["sensitive"], "bounds": (20, 20, 200, 40)},
        {"native_key": "pw/1", "role": "password text", "name": "Master Password", "states": ["sensitive", "protected"], "bounds": (120, 140, 220, 36)},
    ], disable_diff=True)

    frame = FrameMeta(
        frame_id=1, generation=1, capture_epoch_ms=1000, capture_mono_ms=monotonic_ms(),
        width=640, height=360, src_width=640, src_height=360,
        cap_ms=1.0, enc_ms=1.0, frame_hash="h_pw", jpeg_bytes=raw_jpg,
    )
    content = agent._build_turn_user_content("login screen", frame, 1, [], "")
    assert "masked 1 protected field region" in content[0]["text"].lower()
    data_url = content[1]["image_url"]["url"]
    masked_bytes = base64.b64decode(data_url.split(",", 1)[1])

    arr = np.asarray(Image.open(io.BytesIO(masked_bytes)).convert("RGB"))
    # Interior of password box (130..330, 148..168) MUST be solid black (0, 0, 0)!
    pw_patch = arr[148:168, 130:330]
    assert int(pw_patch.max()) <= 5, f"Password region not masked black! max pixel={pw_patch.max()}"
    # Surrounding green banner (30..50, 40..200) MUST remain intact (green channel > 200)!
    safe_patch = arr[30:50, 40:200]
    assert float(safe_patch[:, :, 1].mean()) > 200.0

    # 3. DOM protected rects extraction also works
    dom_rects = extract_protected_rects(dom_elements=[
        {"protected": False, "bounds": (0, 0, 100, 30)},
        {"protected": True, "rect": {"x": 10, "y": 20, "width": 150, "height": 30}},
    ])
    assert dom_rects == [(10, 20, 150, 30)]

    # 4. Scoped allowlists: allowed domain, subdomain, app, and workspace upload file succeed!
    assert policy.check_domain("https://app.internal/dashboard")[0] is True
    assert policy.check_domain("https://api.app.internal/v1")[0] is True
    assert policy.check_app("chromium")[0] is True
    ok_file = tmp_path / "allowed.txt"
    ok_file.write_text("ok", encoding="utf-8")
    assert policy.check_upload_file(ok_file)[0] is True

    # Disallowed app / domain denied with policy_denied & logged!
    ok_bad_app, err_app = policy.check_app("evil_shell")
    assert ok_bad_app is False and "policy_denied" in err_app
    ok_bad_dom, err_dom = policy.check_domain("https://attacker.example/exfil")
    assert ok_bad_dom is False and "policy_denied" in err_dom
    assert audit_log.exists() and len(audit_log.read_text(encoding="utf-8").splitlines()) >= 2


@pytest.mark.asyncio
async def test_security_v2_negative_100_plus_http_ws_auth_origin_and_traversal_fuzz(tmp_path: Path):
    """Negative: 120+ HTTP/WS auth, timing-prefix, Origin, malformed JSON, domain, and traversal vectors rejected with 0 canary leaks."""
    canary_token = "CANARY_ADMIN_SECRET_999"
    audit_log = tmp_path / "fuzz_audit.jsonl"
    policy = SecurityPolicy(
        allowed_domains=("app.internal",),
        allowed_upload_dirs=(tmp_path,),
        audit_log_path=audit_log,
    )

    app = create_app(enable_ring=False, auth_token=canary_token, policy=policy)
    vectors_checked = 0

    with patch("skydive.native_client.NativeWaylandClient.start", new=AsyncMock(return_value={"ok": True, "w": 1280, "h": 720})), \
         patch("skydive.native_client.NativeWaylandClient.close", new=AsyncMock(return_value=None)), \
         patch("skydive.runtime.DesktopSessionOwner.try_acquire", return_value=True), \
         patch("skydive.runtime.DesktopSessionOwner.release", return_value=None):
        with TestClient(app) as tc:
            # 1. 40+ forged Bearer tokens & timing-attack prefixes across /batch, /resume, /frame.jpg, /health
            bad_auth_headers = [
                {},
                {"Authorization": ""},
                {"Authorization": "Bearer "},
                {"Authorization": f"Bearer {canary_token[:-1]}"},
                {"Authorization": f"Bearer {canary_token}x"},
                {"Authorization": f"bearer {canary_token}"},
                {"Authorization": f"Basic {canary_token}"},
                {"Authorization": "Bearer wrong_token_1"},
                {"Authorization": "Bearer CANARY_ADMIN_SECRET_000"},
                {"Authorization": "Token " + canary_token},
            ]
            for hdr in bad_auth_headers:
                r1 = tc.post("/batch", json={"actions": []}, headers=hdr)
                assert r1.status_code == 401 and canary_token not in r1.text
                r2 = tc.post("/resume", json={"observation_id": "obs_1"}, headers=hdr)
                assert r2.status_code == 401 and canary_token not in r2.text
                r3 = tc.get("/frame.jpg", headers=hdr)
                assert r3.status_code == 401 and canary_token not in r3.text
                r4 = tc.get("/health", headers=hdr)
                assert r4.status_code == 401 and canary_token not in r4.text
                vectors_checked += 4

            # 2. 25 evil Origin headers on /ws -> 100% rejected with close code 4403!
            evil_origins = [
                "https://evil.com",
                "http://evil.com:8765",
                "http://127.0.0.1.evil.com",
                "http://localhost.attacker.org",
                "https://127.0.0.2.nip.io",
                "http://10.0.0.1",
                "http://192.168.1.5",
                "https://example.org",
                "null",
                "javascript:alert(1)",
                "file:///etc/passwd",
                "ws://evil.com",
                "http://[::ffff:192.0.2.1]",
                "http://0.0.0.0",
                "http://169.254.169.254",
            ] + [f"https://sub{i}.attacker.test" for i in range(10)]
            for orig in evil_origins:
                with pytest.raises(WebSocketDisconnect) as exc_info:
                    with tc.websocket_connect("/ws", headers={"Origin": orig, "Authorization": f"Bearer {canary_token}"}):
                        pass
                assert exc_info.value.code == 4403
                vectors_checked += 1

            # 3. 10 forged WS auth headers from valid loopback origin -> 100% rejected with 4401!
            for hdr in bad_auth_headers:
                ws_hdrs = {"Origin": "http://127.0.0.1:8765", **hdr}
                with pytest.raises(WebSocketDisconnect) as exc_info:
                    with tc.websocket_connect("/ws", headers=ws_hdrs):
                        pass
                assert exc_info.value.code == 4401
                vectors_checked += 1

            # 4. 25 malformed JSON / non-dict payloads on authorized /ws -> clean error event, 0 crashes!
            malformed_payloads = [
                "{", "}", "[]", "[1,2,3]", "123", '"hello"', "null", "true", "false",
                '{"op":', "{bad json}", "", "   ", "\n\t", '{"op":"action","command":',
                '{"x": NaN}', "0xdeadbeef", "<!--xml-->", "SELECT * FROM users;",
            ] + [f"bad_payload_{i}{{" for i in range(6)]
            with tc.websocket_connect("/ws", headers={"Origin": "http://127.0.0.1:8765", "Authorization": f"Bearer {canary_token}"}) as ws:
                for payload in malformed_payloads:
                    ws.send_text(payload)
                    reply = ws.receive_json()
                    assert reply.get("op") == "error"
                    assert canary_token not in json.dumps(reply)
                    vectors_checked += 1

    # 5. 15 disallowed navigate domains via BrowserCdpAdapter
    cdp = BrowserCdpAdapter(policy=policy)
    fake_page = SimpleNamespace()
    bad_urls = [
        "https://evil.example/login",
        "http://attacker.org/steal",
        "https://notapp.internal/",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "ftp://files.evil.test/x",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/admin",
    ] + [f"https://phish{i}.bad.test/" for i in range(6)]
    for u in bad_urls:
        res_nav = await cdp._exec_navigate(fake_page, {"type": "navigate", "url": u}, 1000)
        assert res_nav["ok"] is False and res_nav["status"] == "blocked"
        vectors_checked += 1

    # 6. 15 path traversal attempts on TaskVFS and SecurityPolicy.check_upload_file
    vfs = TaskVFS()
    bad_paths = [
        "../../etc/passwd",
        "../secret.txt",
        "a/../../etc/shadow",
        "/etc/passwd",
        "/etc/shadow",
        str(Path.home() / ".ssh" / "id_rsa"),
        str(Path.home() / ".gnupg" / "secring.gpg"),
        str(Path.home() / ".aws" / "credentials"),
        str(Path.home() / ".config" / "chromium" / "Default" / "Cookies"),
        "/proc/self/environ",
        "/root/.bashrc",
        "/tmp/bad\x00file.txt",
        "../../../root/.ssh/id_ed25519",
        "subdir/../../../etc/hosts",
        "/etc/sudoers",
    ]
    for bp in bad_paths:
        ok_u, _ = policy.check_upload_file(bp)
        assert ok_u is False
        if ".." in bp:
            with pytest.raises(ValueError):
                vfs.write(bp, "x")
        vectors_checked += 1

    assert vectors_checked >= 120, f"Expected >=120 fuzz vectors, ran {vectors_checked}"

    # Zero canary leaks in audit log on disk OR in-memory audit_events!
    audit_text = audit_log.read_text(encoding="utf-8") if audit_log.exists() else ""
    assert canary_token not in audit_text
    assert canary_token not in json.dumps(list(policy.audit_events))
