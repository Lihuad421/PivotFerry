import hashlib
import json
import re
from zipfile import ZipFile

import numcodecs
import numpy as np
import pytest

from pivotferry import data
from pivotferry.artifacts import export
from pivotferry.cli import main
from pivotferry.viewer import page


def test_download_is_atomic_and_never_overwrites_unknown_files(tmp_path, monkeypatch):
    good = b"official replay bytes"
    monkeypatch.setattr(data, "DIGEST", hashlib.sha256(good).hexdigest())
    monkeypatch.setattr(data, "SIZE", len(good))

    class Response:
        body = good

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def raise_for_status(self):
            pass

        def iter_content(self, _):
            yield self.body[:2]
            yield self.body[2:]

    source = Response()
    monkeypatch.setattr(data.requests, "get", lambda *a, **k: source)
    folder = tmp_path / "cache"
    path = data.fetch(folder)
    assert path.read_bytes() == good
    assert data.fetch(folder) == path
    path.write_bytes(b"mine")
    with pytest.raises(ValueError, match="Move it aside"):
        data.fetch(folder)
    assert path.read_bytes() == b"mine"
    for i, blob in enumerate((good + b"x", good[:4])):
        source.body = blob
        failed = tmp_path / str(i)
        with pytest.raises(ValueError):
            data.fetch(failed)
        assert list(failed.iterdir()) == []


def test_zarr_padded_chunk_decode_and_training_entrypoint(tmp_path, demo, monkeypatch):
    archive = tmp_path / "shapes.zip"
    codec = numcodecs.Blosc(cname="zstd", clevel=3)
    with ZipFile(archive, "w") as out:
        for name, source in [
            ("data/state", demo.state),
            ("data/action", demo.action),
            ("meta/episode_ends", demo.ends),
        ]:
            prefix = data.ROOT + name + "/"
            rows = 7
            shape = (rows, *source.shape[1:])
            meta = {
                "filters": None,
                "order": "C",
                "compressor": codec.get_config(),
                "shape": source.shape,
                "chunks": shape,
                "dtype": source.dtype.str,
            }
            out.writestr(prefix + ".zarray", json.dumps(meta))
            for i, offset in enumerate(range(0, len(source), rows)):
                chunk = source[offset : offset + rows]
                padded = np.zeros(shape, dtype=source.dtype)
                padded[: len(chunk)] = chunk
                out.writestr(prefix + str(i) + ".0" * (source.ndim - 1), codec.encode(padded))
    with pytest.raises(ValueError):
        data.Replay.load(archive)
    monkeypatch.setattr(data, "DIGEST", data.sha256(archive))
    replay = data.Replay.load(archive)
    for attr in ("state", "action", "ends"):
        np.testing.assert_array_equal(getattr(replay, attr), getattr(demo, attr))
    from pivotferry.config import Network, Schedule
    from pivotferry.train import train_archive

    train_archive(
        archive,
        tmp_path / "trained",
        Network(width=32, blocks=1),
        Schedule(steps=2, batch=4, validation=1),
    )
    assert (tmp_path / "trained" / "source.json").exists()


def test_cli_offline_viewer_marks_success_and_logs_the_actual_commands(tmp_path, policy):
    model = tmp_path / "tiny.safetensors"
    out = tmp_path / "check.html"
    trace = tmp_path / "check.json"
    export(policy, model, 1)
    main(
        ["replay", "--model", str(model), "--out", str(out), "--trace", str(trace), "--limit", "4"]
    )
    html = out.read_text(encoding="utf-8")
    tables = json.loads(trace.read_text(encoding="utf-8"))
    assert "{{trace}}" not in html
    match = re.search(r'id="payload">(.+?)</script>', html)
    assert match
    payload = json.loads(match.group(1))
    for item in payload["runs"]:
        data = tables[item["name"]]
        assert len(data["frames"]) == 4 and item["rows"] == data["frames"]
        assert "action" in item["rows"][1] and "applied" in item["rows"][1]
    with pytest.raises(SystemExit):
        main(["replay", "--model", str(model), "--out", str(model)])
    with pytest.raises(SystemExit):
        main(["replay", "--model", str(model), "--arms", "bc"])
    with pytest.raises(ValueError):
        page({})


def test_names_in_viewer_are_json_not_html(policy):
    from contextlib import closing

    from pivotferry.planner import Control
    from pivotferry.rollout import make_env, rollout

    with closing(make_env()) as env:
        ep, frames = rollout(env, policy, Control(mode="single"), 3, limit=2, log=True)
    assert "</script><b>" not in page({"</script><b>": (ep, frames)})
    with pytest.raises(ValueError):
        page({"flow": (ep, frames[:-1])})


def test_cli_can_export_a_minimal_study(tmp_path, policy):
    model = tmp_path / "flow" / "policy-000003.safetensors"
    export(policy, model, 3)
    main(
        [
            "study",
            "--models",
            str(tmp_path),
            "--step",
            "3",
            "--count",
            "1",
            "--limit",
            "3",
            "--arms",
            "flow",
            "--regimes",
            "clean",
            "--out",
            str(tmp_path / "data"),
        ]
    )
    assert (tmp_path / "data" / "episodes.csv").is_file()
