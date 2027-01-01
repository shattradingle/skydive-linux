"""Tests for v0.8 audience filtering, multilingual instant commands, and overlay PATH/RING commands."""
from __future__ import annotations

import pytest

from seatbox.audience_filter import filter_utterance
from seatbox.instant_commands import InstantCommandRouter
from seatbox.overlay import OverlayClient


def test_audience_filter_gates_echo_filler_aside_and_confidence() -> None:
    assert not filter_utterance("").allow
    assert filter_utterance("scroll down", echo_gated=True).reason == "echo"
    assert filter_utterance("uh umm...", duration_s=0.8).reason == "filler"
    assert filter_utterance("hey guys welcome back to my channel").reason == "aside"
    assert filter_utterance("click submit", no_speech_prob=0.9).reason == "low_confidence"
    assert filter_utterance("click submit", avg_logprob=-1.8).reason == "low_confidence"
    assert filter_utterance("stop", duration_s=0.12).allow
    assert filter_utterance("scroll down a little", duration_s=0.9, avg_logprob=-0.2, no_speech_prob=0.05).allow


def test_multilingual_instant_commands_including_unspaced_cjk() -> None:
    router = InstantCommandRouter()
    p_es = router.parse("nueva pestaña")
    assert p_es.matched and p_es.steps[0].keys == "ctrl+t"

    p_fr = router.parse("fermer l'onglet")
    assert p_fr.matched and p_fr.steps[0].keys == "ctrl+w"

    p_de = router.parse("neu laden")
    assert p_de.matched and p_de.steps[0].keys == "ctrl+r"

    p_zh = router.parse("向下滚动")
    assert p_zh.matched and p_zh.kind == "scroll" and p_zh.steps[0].scroll_dy > 0

    p_zh_n = router.parse("上滚6")
    assert p_zh_n.matched and p_zh_n.steps[0].scroll_dy == -240.0


@pytest.mark.asyncio
async def test_overlay_client_path_and_ring_wire_format() -> None:
    sent: list[str] = []
    ov = OverlayClient(binary="/nonexistent")

    async def _fake_send(cmd: str, *, wait_ack: bool = False) -> None:
        sent.append(cmd)

    ov._send = _fake_send  # type: ignore[method-assign]
    await ov.path([(10, 20), (30, 40), (50, 60)], color="amber", width=4.0)
    await ov.ring(100, 200, 28, color="cyan", label="target")
    await ov.clear_paths()
    await ov.clear_rings()
    assert sent[0] == "PATH amber 4.0 10 20 30 40 50 60"
    assert sent[1] == "RING 100 200 28 cyan target"
    assert sent[2:] == ["CLEAR_PATHS", "CLEAR_RINGS"]
