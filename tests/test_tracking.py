import pytest

cv2 = pytest.importorskip("cv2")
import numpy as np

from skydive.tracking import TargetTemplate


def encode(image):
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 98])
    assert ok
    return buf.tobytes()


def scene():
    rng = np.random.default_rng(4)
    image = np.zeros((220, 320, 3), np.uint8)
    patch = rng.integers(20, 230, (45, 45, 3), dtype=np.uint8)
    cv2.rectangle(patch, (3, 3), (41, 41), (20, 230, 70), 3)
    image[40:85, 50:95] = patch
    return image, patch


def test_finds_moved_target():
    image, patch = scene()
    tracker = TargetTemplate(encode(image), 226, 284, radius=18)
    moved = np.zeros_like(image)
    moved[130:175, 210:255] = patch
    result = tracker.find(encode(moved))
    assert result is not None
    assert result[0] == pytest.approx(725, abs=12)
    assert result[1] == pytest.approx(695, abs=12)


def test_duplicate_is_ambiguous():
    image, patch = scene()
    tracker = TargetTemplate(encode(image), 226, 284, radius=18)
    duplicate = image.copy()
    duplicate[130:175, 210:255] = patch
    assert tracker.find(encode(duplicate)) is None


def test_wrong_color_and_absent_are_rejected():
    image, _ = scene()
    tracker = TargetTemplate(encode(image), 226, 284, radius=18)
    wrong = np.zeros_like(image)
    cv2.rectangle(wrong[130:175, 210:255], (3, 3), (41, 41), (220, 20, 180), 3)
    assert tracker.find(encode(wrong)) is None
    assert tracker.find(encode(np.zeros_like(image))) is None


def test_flat_or_clipped_template_rejected():
    flat = np.full((120, 120, 3), 80, np.uint8)
    with pytest.raises(ValueError):
        TargetTemplate(encode(flat), 500, 500, radius=20)
    image, _ = scene()
    with pytest.raises(ValueError):
        TargetTemplate(encode(image), 0, 0, radius=20)


def test_geometry_change_rejected():
    image, _ = scene()
    tracker = TargetTemplate(encode(image), 226, 284, radius=18)
    with pytest.raises(ValueError, match="geometry"):
        tracker.find(encode(np.zeros((221, 320, 3), np.uint8)))


def test_coarse_match_and_frame_guards():
    from types import SimpleNamespace
    from skydive.tracking import TrackedTarget

    image = np.zeros((270, 480, 3), np.uint8)
    image[64:87, 64:87] = (0, 0, 255)
    frame = SimpleNamespace(jpeg_bytes=encode(image), generation=1, frame_id=1,
                            src_width=1280, src_height=720, frame_hash="a")
    tracker = TrackedTarget(frame, (156, 278))
    assert tracker.propose(frame) is None
    frame.frame_id = 2
    assert tracker.propose(frame)["type"] == "click"
    frame.frame_id = 3
    assert tracker.propose(frame) is None
    frame.frame_hash = "b"
    frame.generation = 2
    assert tracker.propose(frame) is None
    frame.generation = 1
    frame.src_width = 1200
    assert tracker.propose(frame) is None
    frame.src_width = 1280
    image[160:183, 300:323] = (0, 0, 255)
    frame.jpeg_bytes = encode(image)
    assert tracker.propose(frame) is None
    image[64:87, 64:87] = 0
    frame.frame_id = 4
    frame.jpeg_bytes = encode(image)
    assert tracker.propose(frame)["x"] == pytest.approx(650, abs=5)
