"""Independent temporal reference tasks built from randomly positioned image tiles."""

import numpy as np
import pytest

from seatbox.visual_timeline import VisualTimeline, relative_offset


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("Please use the previous item", -1),
        ("Two places back, actually THIS", 0),
        ("That photo. Sorry, the second one after this.", 2),
        ("Three steps earlier", -3),
        ("The next image, no, two before this one", -2),
        ("Go back two pictures, keep that one.", -2),
        ("Skip ahead three slides, save it", 3),
        ("This one, wait no, two pictures ahead", 2),
        ("Don't take that", None),
        ("weather forecast", None),
    ],
)
def test_deixis(phrase, expected):
    assert relative_offset(phrase) == expected


def canvas(tiles):
    cv2 = pytest.importorskip("cv2")
    rgb = np.full((360, 640, 3), 22, dtype=np.uint8)
    for sample, x, y, w, h in tiles:
        rgb[y : y + h, x : x + w] = 245
        m = round(w * 0.04)
        rgb[y + m : y + h - m, x + m : x + w - m] = cv2.resize(
            sample, (w - 2 * m, h - 2 * m), interpolation=cv2.INTER_NEAREST
        )
    return rgb


def articles(seed):
    rng = np.random.default_rng(seed)
    return [rng.integers(40, 240, size=(5, 7, 3), dtype=np.uint8) for _ in range(4)]


def preview(memory, items, origin=(105, 68)):
    for i, sample in enumerate(items):
        frame = canvas([(sample, *origin, 284, 195)])
        for t in (0.0, 0.2, 0.4, 0.6, 0.8):
            assert memory.update(frame, i + t) is None


@pytest.mark.parametrize("seed", [7, 13, 120, 184])
def test_corrected_reference_in_reordered_gallery(seed):
    rng = np.random.default_rng(seed)
    samples = articles(seed)
    memory = VisualTimeline()
    preview(memory, samples, tuple(rng.integers(10, 144, size=2)))
    memory.hear("Choose this one", 2.4, 3.2)
    memory.hear("Actually go two back", 3.3, 3.9)
    order = list(rng.permutation(4))
    y = int(rng.integers(30, 209))
    grid = canvas([(samples[j], 12 + 155 * k, y, 132, 92) for k, j in enumerate(order)])
    assert memory.update(grid, 4.1) is None
    result = memory.update(grid, 4.2)
    assert result is not None
    x_norm, y_norm = result.point
    assert abs(x_norm * 0.64 - (78 + 155 * order.index(0))) < 3
    assert abs(y_norm * 0.36 - (y + 46)) < 3
    memory.clear(4.3)
    memory.hear("the next one", 3.4, 4.5)
    assert memory.update(grid, 4.7) is None
    assert memory.reference() is None


def test_no_selection_ambiguous_absent_or_stale():
    memory = VisualTimeline(retention_s=5)
    a, b, c, d = articles(44)
    preview(memory, [a, b, c])
    memory.hear("two earlier", 1.4, 2.1)
    assert memory.reference() is None
    memory.hear("one before", 2.2, 2.9)
    assert memory.reference() is not None
    for group in ((a, a), (b, d)):
        grid = canvas([(group[0], 120, 100, 133, 95), (group[1], 380, 100, 133, 95)])
        for t in (3.2, 3.4, 3.6):
            assert memory.update(grid, t) is None
    assert memory.update(grid, 10.0) is None
    assert memory.reference() is None
