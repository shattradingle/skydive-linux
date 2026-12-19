import httpx
import pytest

from skydive.pointing import BBOX_ARRAY_GRAMMAR, locate_target, parse_point


def test_single_point():
    assert parse_point('```json\n[{"point_2d":[144,252],"label":"target"}]\n```') == (144, 252)
    assert parse_point('[0,1000]') == (0, 1000)


@pytest.mark.parametrize("text", [
    "[]", "[1,2,3]", "[[1,2],[3,4]]", "[true,5]", "[-1,0]", "[5,1001]",
    "[NaN,0]", "click [1,2]", '{"point":[1,2],"point_2d":[3,4]}', '{"bbox":[1,2]}',
    '{"point":[1,2,3,4]}', "[1,2,1,8]", "[0,5,3,2]", "[0,0,1001,5]", "[true,0,5,5]",
])
def test_reject_invalid_points(text):
    with pytest.raises(ValueError):
        parse_point(text)


def test_box_center():
    assert parse_point('[{"bbox_2d":[125,225,198,345]}]') == (161.5, 285)
    assert parse_point('[125,225,198,345]') == (161.5, 285)


@pytest.mark.parametrize("box", ["[1,2,3]", "[0,0,1001,5]", "[1,2,1,8]", "[0,5,3,2]"])
def test_invalid_box(box):
    with pytest.raises(ValueError):
        parse_point('{"bbox_2d":' + box + '}')


@pytest.mark.asyncio
async def test_locate_target_uses_grammar_and_reuses_client():
    import json

    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content.decode()))
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "[100,200,300,400]"}}]
        })

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        pt = await locate_target(b"\xff\xd8\xff\xd9", "Apply button", client=client)
        assert pt == (200.0, 300.0)
        assert seen[0]["grammar"] == BBOX_ARRAY_GRAMMAR
        assert seen[0]["max_tokens"] == 20

        pt2 = await locate_target(b"\xff\xd8\xff\xd9", "Apply button", use_grammar=False, client=client)
        assert pt2 == (200.0, 300.0)
        assert "grammar" not in seen[1]
        assert seen[1]["max_tokens"] == 48
