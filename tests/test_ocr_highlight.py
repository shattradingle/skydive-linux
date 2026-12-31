import io

import pytest

from skydive.fast_ocr import FastOCR, OCRWord

Image = pytest.importorskip("PIL.Image")


@pytest.mark.parametrize("prose", [False, True])
def test_bright_text_recovery_respects_existing_prose(monkeypatch, prose):
    def word(text, x):
        return OCRWord((1, 1, 1), text, x, 30, x + 40, 50)

    original = [word("press", 35), word("apply", 80), word("now", 125)] if prose else []
    ocr = FastOCR.__new__(FastOCR)
    ocr._available = True
    scans = []

    def scan(data, w, h):
        scans.append((w, h))
        if len(scans) == 2:
            assert set(data) == {0, 255}
            return [word("apply", 80)]
        return original

    monkeypatch.setattr(ocr, "_scan_gray_bytes", scan)
    img = Image.new("L", (200, 80), 35)
    img.paste(250, box=(82, 32, 110, 48))
    jpeg = io.BytesIO()
    img.save(jpeg, format="JPEG")
    result, = ocr.locate_targets(jpeg.getvalue(), ["Apply"])
    if prose:
        assert result is None
    else:
        assert result.point == (500, 500)
        assert len(scans) == 2


def test_wave64_cursor_occluded_multiword_button_match():
    """Wave 64: leading/trailing 1-char cursor occlusion matches multi-word labels without relaxing single words."""
    from skydive.fast_ocr import _match_phrase

    words = [
        OCRWord((1, 1, 1), "step", 954, 528, 1025, 567),
        OCRWord((1, 1, 1), "one", 1024, 532, 1108, 571),
    ]
    hit = _match_phrase(words, ["step", "done"], 1280, 800, require_isolated_single=True)
    assert hit is not None and hit.status == "found"
    # Single-word queries must NOT fuzzy-drop a leading/trailing character
    assert _match_phrase([words[1]], ["done"], 1280, 800, require_isolated_single=False) is None
    # Exact matches still work identically and win over occluded candidates
    words_both = words + [
        OCRWord((2, 1, 1), "step", 100, 100, 160, 130),
        OCRWord((2, 1, 1), "done", 170, 100, 230, 130),
    ]
    hit_exact = _match_phrase(words_both, ["step", "done"], 1280, 800, require_isolated_single=True)
    assert hit_exact is not None and hit_exact.point[0] < 200.0

