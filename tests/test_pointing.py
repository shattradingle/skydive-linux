import pytest

from skydive.pointing import parse_point


def test_single_point():
    assert parse_point('```json\n[{"point_2d":[144,252],"label":"target"}]\n```') == (144, 252)
    assert parse_point('[0,1000]') == (0, 1000)


@pytest.mark.parametrize("text", [
    "[]", "[1,2,3]", "[[1,2],[3,4]]", "[true,5]", "[-1,0]", "[5,1001]",
    "[NaN,0]", "click [1,2]", '{"point":[1,2],"point_2d":[3,4]}', '{"bbox":[1,2]}',
])
def test_reject_invalid_points(text):
    with pytest.raises(ValueError):
        parse_point(text)


def test_box_center():
    assert parse_point('[{"bbox_2d":[125,225,198,345]}]') == (161.5, 285)


@pytest.mark.parametrize("box", ["[1,2,3]", "[0,0,1001,5]", "[1,2,1,8]", "[0,5,3,2]"])
def test_invalid_box(box):
    with pytest.raises(ValueError):
        parse_point('{"bbox_2d":' + box + '}')
