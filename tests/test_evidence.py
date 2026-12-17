import json

import pytest

from pivotferry.audit import audit
from pivotferry.rollout import Episode
from pivotferry.study import _finish


def test_report_reconstruction_and_tamper_checks(tmp_path):
    recipe = {
        "first": 10,
        "count": 2,
        "limit": 300,
        "regimes": ["clean"],
        "arms": {"flow": {}, "brake": {}},
    }

    def example(seed, win):
        return Episode(
            seed,
            "clean",
            win,
            50 if win else 300,
            0.9,
            0.8,
            3.2,
            0.17,
            3,
            1,
            4,
            11,
            0.12,
            [1.1, 5.0, 107.0],
        )

    results = {
        "clean": {
            "flow": [example(10, False), example(11, True)],
            "brake": [example(10, True), example(11, True)],
        }
    }
    _finish(tmp_path, recipe, results)
    r = audit(tmp_path)
    assert r["episodes"] == 4 and r["calls"] == 12 and r["wins"]["clean"]["brake"] == 2
    doc = tmp_path / "summary.json"
    source = json.loads(doc.read_text())
    source["results"]["clean"]["arms"]["brake"]["successes"] = 0
    doc.write_text(json.dumps(source))
    with pytest.raises(ValueError):
        audit(tmp_path)
    _finish(tmp_path, recipe, results)
    file = tmp_path / "latencies.csv"
    raw = file.read_text()
    file.write_text(raw.replace("107.0", "57.0"))
    with pytest.raises(ValueError):
        audit(tmp_path)
    file.write_text(raw + raw.splitlines()[-1] + "\n")
    with pytest.raises(ValueError):
        audit(tmp_path)
