"""An early exit or forged summary must never become a leaderboard score."""
import pytest

from scripts.arena_proof import check_export


def ladder():
    shared = dict(id="studio", lang="en", role="agent", mode="ladder")
    rounds = [dict(**shared, level=i + 1, score=800 + i, voided=False, **{"pass": True}) for i in range(5)]
    return dict(**shared, seed="live-01", initialLevel="1", complete=True, valid=5, passed=5, average=802, rounds=rounds)


def test_full_and_partial_ladder():
    raw = ladder()
    assert check_export("C2", raw)["complete"]
    raw.update(complete=False, valid=2, passed=2, average=801, rounds=raw["rounds"][:2])
    assert not check_export("C2", raw)["complete"]
    raw["complete"] = True
    assert not check_export("C2", raw)["complete"]


@pytest.mark.parametrize(("key", "value"), [
    ("role", "human"), ("mode", "single"), ("average", 999), ("passed", 2),
    ("valid", 3), ("seed", "different"), ("initialLevel", 2), ("id", "desk"),
])
def test_reject_inconsistent_export(key, value):
    raw = ladder()
    raw[key] = value
    with pytest.raises(ValueError):
        check_export("C2", raw)


def test_reject_duplicate_round():
    raw = ladder()
    raw["rounds"][-1]["level"] = 4
    with pytest.raises(ValueError):
        check_export("C2", raw)
