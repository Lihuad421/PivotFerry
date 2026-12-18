"""Test the exact distributed weights, without adding tools to the installed package."""

import hashlib
import json
import runpy
from pathlib import Path

import pytest

from pivotferry.artifacts import load

ROOT = Path(__file__).resolve().parents[1]
util = runpy.run_path(str(ROOT / "tools" / "restore.py"))


def test_evaluated_artifact_is_reconstructible(tmp_path):
    dest = tmp_path / "policy.safetensors"
    data = util["restore"]()
    record = json.loads((ROOT / "evidence/training/flow-latest.json").read_bytes())
    assert hashlib.sha256(data).hexdigest() == record["sha256"]
    util["publish"](data, dest)
    util["publish"](data, dest)
    policy = load(dest)
    assert sum(p.numel() for p in policy.parameters()) == 953376
    assert not policy.training and policy.cfg.mode == "flow"
    with pytest.raises(FileExistsError):
        util["publish"](b"other", dest)
    assert dest.read_bytes() == data


def test_detects_changed_layer(tmp_path):
    src = ROOT / "models/flow/layers"
    for file in src.glob("*.json"):
        (tmp_path / file.name).write_bytes(file.read_bytes())
    small = tmp_path / "small.json"
    weights = json.loads(small.read_bytes())
    weights["freq"][0] += 0.01
    small.write_text(json.dumps(weights))
    with pytest.raises(ValueError, match="checkpoint"):
        util["restore"](tmp_path)


@pytest.mark.parametrize("bad", [[[True]], [[float("inf")]], [], [[1, 2]]])
def test_rejects_invalid_values(bad):
    with pytest.raises(ValueError):
        util["pack"](bad, [1, 1])
