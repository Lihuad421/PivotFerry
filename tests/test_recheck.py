import copy
import json
from contextlib import closing
from dataclasses import asdict

import pytest

from pivotferry.planner import Control
from pivotferry.recheck import main, recheck
from pivotferry.rollout import make_env, rollout


@pytest.fixture
def trace(policy):
    with closing(make_env()) as env:
        summary, rows = rollout(env, policy, Control(mode="single"), 441, "lag", limit=5, log=True)
    return {"first": {"result": asdict(summary), "frames": rows}}


def test_fresh_commands_reproduce_a_partial_run(trace, tmp_path, capsys):
    file = tmp_path / "trace.json"
    file.write_text(json.dumps(trace))
    main([str(file)])
    checked = json.loads(capsys.readouterr().out)["first"]
    assert checked["steps"] == 5 and not checked["ended_by_env"]
    assert checked["max_abs_state_delta"] <= 1e-6


@pytest.mark.parametrize(
    "field", ["before", "after", "action", "applied", "reward", "success", "tick"]
)
def test_locates_first_mismatch(trace, field):
    row = trace["first"]["frames"][2]
    if isinstance(row[field], list):
        row[field][0] += 0.5
    else:
        row[field] = 99
    with pytest.raises(ValueError, match="first: tick 3"):
        recheck(trace)


def test_does_not_reuse_recorded_observations(trace):
    rows = trace["first"]["frames"]
    rows[1]["after"][0] += 1
    rows[2]["before"][0] += 1
    with pytest.raises(ValueError, match="tick 2: post-action"):
        recheck(trace)


def test_pairing_summary_and_input_guards(trace, tmp_path):
    trace["second"] = copy.deepcopy(trace["first"])
    assert recheck(trace)["first"] == recheck(trace)["second"]
    trace["second"]["result"]["seed"] += 1
    with pytest.raises(ValueError, match="different seed"):
        recheck(trace)
    trace["first"]["result"]["peak"] = 2
    with pytest.raises(ValueError, match="peak differs"):
        recheck(trace)
    with pytest.raises(ValueError):
        recheck({})
    file = tmp_path / "bad.json"
    file.write_text("[]")
    with pytest.raises(SystemExit) as exc:
        main([str(file)])
    assert exc.value.code == 2
