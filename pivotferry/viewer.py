"""Build a self-contained local trace comparison. No CDN or network calls."""

from __future__ import annotations

import json
from dataclasses import asdict
from importlib.resources import files
from pathlib import Path

from .artifacts import staging
from .frames import GOAL, OUTLINE
from .rollout import Episode


def page(runs: dict[str, tuple[Episode, list[dict]]]) -> str:
    if not 1 <= len(runs) <= 2:
        raise ValueError("select one or two controllers")
    if len({(ep.seed, ep.regime) for ep, _ in runs.values()}) != 1:
        raise ValueError("a paired replay needs the same start and perturbations")
    payload = {"goal": GOAL.tolist(), "shape": OUTLINE.tolist(), "runs": []}
    for name, (episode, rows) in runs.items():
        if not rows or len(rows) != episode.steps:
            raise ValueError("missing frames")
        if any(r["tick"] != i for i, r in enumerate(rows, 1)):
            raise ValueError("ticks must be contiguous")
        payload["runs"].append({"name": name, "summary": asdict(episode), "rows": rows})
    raw = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    template = files("pivotferry").joinpath("viewer.html").read_text(encoding="utf-8")
    return template.replace("{{trace}}", raw)


def publish(path: Path, runs: dict[str, tuple[Episode, list[dict]]]) -> None:
    html = page(runs)
    with staging(path) as tmp:
        tmp.write_text(html, encoding="utf-8")
