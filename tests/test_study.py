import json
import sqlite3
from contextlib import closing
from dataclasses import replace

import pytest

from pivotferry.analysis import aggregate, paired, wilson
from pivotferry.artifacts import export
from pivotferry.rollout import Episode
from pivotferry.study import Journal, plan_grid, study


def start(i, win):
    return Episode(
        i, "lag", win, 80 if win else 300, 1.0, 0.91, 5.0, 0.3, 1, 1, 18, 181, 0.2, [2.1]
    )


def test_contrasts_pair_by_id_not_insertion_order():
    base = [start(3, True), start(1, False), start(2, False)]
    other = [start(1, True), start(2, True), start(3, False)]
    result = paired(base, other, 300)
    assert result["gained"] == [1, 2] and result["lost"] == [3]
    assert result["success"]["delta"] == pytest.approx(1 / 3)
    assert result["steps"]["delta"] == pytest.approx(-220 / 3)
    assert aggregate(base)["successes"] == 1
    assert paired(base, other, 300) == paired(base, other[::-1], 300)
    with pytest.raises(ValueError):
        paired(base, other[:-1])
    with pytest.raises(ValueError):
        paired(base, [*other[:-1], other[0]])
    with pytest.raises(ValueError):
        aggregate([base[0], replace(base[1], regime="clean")])


def test_wilson_intervals_are_not_degenerate_at_extremes():
    assert wilson(0, 10)[0] == pytest.approx(0)
    assert wilson(10, 10)[1] == pytest.approx(1)
    assert 0.7 < wilson(10, 10)[0] < 0.8


def test_journal_refuses_mixed_protocols_and_conflicting_commits(tmp_path):
    with closing(sqlite3.connect(tmp_path / "db")) as db:
        journal = Journal(db, {"x": 1})
        journal.commit("a", start(1, False))
        assert journal.get("a", "lag", 1) == start(1, False)
        with pytest.raises(sqlite3.IntegrityError):
            journal.commit("a", start(1, True))
        with pytest.raises(ValueError):
            Journal(db, {"x": 2})


def test_balanced_order_and_detect_invalid_grid():
    plan = plan_grid(["flow", "brake"], ["lag", "switch"], 76, 5)
    assert len(plan) == len(set(plan)) == 20
    for k in range(5):
        assert {s for _, _, s in plan[k * 4 : k * 4 + 4]} == {76 + k}
    with pytest.raises(ValueError):
        plan_grid(["flow", "flow"], ["lag"], 1, 1)


def test_complete_study_can_resume_without_a_second_rollout(policy, tmp_path, monkeypatch):
    model = tmp_path / "small.safetensors"
    export(policy, model, 5)
    args = ({"flow": model}, tmp_path / "run", ["flow", "brake"], ["lag"], 36, 2)
    first = study(*args, limit=3)

    def never_again(*args, **kwargs):
        raise AssertionError

    monkeypatch.setattr("pivotferry.study.rollout", never_again)
    second = study(*args, limit=3)
    on_disk = json.loads((tmp_path / "run" / "summary.json").read_text())
    assert first == second == on_disk
