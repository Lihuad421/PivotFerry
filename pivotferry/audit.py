"""Rebuild the study from portable CSVs. No models, physics or pickle required."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from .analysis import aggregate, paired
from .rollout import Episode
from .study import plan_grid


def _table(path: Path) -> dict:
    items = {}
    with path.open(encoding="utf8", newline="") as file:
        for row in csv.DictReader(file):
            key = row.pop("arm"), row.pop("regime"), int(row.pop("seed"))
            if key in items:
                raise ValueError("duplicate episode key")
            items[key] = row
    return items


def _same(actual, expected) -> bool:
    if isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(
            _same(v, expected[k]) for k, v in actual.items()
        )
    if isinstance(actual, list):
        return len(actual) == len(expected) and all(
            _same(a, b) for a, b in zip(actual, expected, strict=True)
        )
    if isinstance(actual, float):
        # episodes.csv rounds state-derived values to seven decimal places.
        return math.isclose(actual, expected, abs_tol=1.1e-7, rel_tol=1e-10)
    return actual == expected


def audit(folder: Path) -> dict:
    saved = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    config = saved["recipe"]
    arms = list(config["arms"])
    plan = plan_grid(arms, config["regimes"], config["first"], config["count"])
    table = _table(folder / "episodes.csv")
    durations = _table(folder / "latencies.csv")
    if set(plan) != set(table) or table.keys() != durations.keys():
        raise ValueError("missing or unexpected observations")
    data = {regime: {key: [] for key in arms} for regime in config["regimes"]}
    for key in plan:
        name, regime, seed = key
        row = table[key]
        calls = [float(x) for x in durations[key]["calls_ms"].split()]
        if (
            not calls
            or any(not math.isfinite(v) or v < 0 for v in calls)
            or len(calls) != int(row["decisions"])
            or not _same(sum(calls), float(row["planning_ms"]))
            or sum(t > 100 for t in calls) != int(row["slow_calls"])
        ):
            raise ValueError(f"invalid planning times for {key}")
        ep = Episode(
            seed,
            regime,
            bool(int(row["success"])),
            int(row["steps"]),
            float(row["peak"]),
            float(row["final"]),
            float(row["terminal_error"]),
            float(row["backslide"]),
            int(row["decisions"]),
            int(row["innovations"]),
            int(row["shadows"]),
            int(row["simulated_ticks"]),
            float(row["mean_retention"]),
            calls,
        )
        if (
            row["success"] not in {"0", "1"}
            or not 1 <= ep.decisions <= ep.steps <= config["limit"]
            or not 0 <= ep.final <= ep.peak <= 1
            or not 0 <= ep.backslide <= ep.peak + 1e-7
            or min(ep.shadows, ep.simulated_ticks, ep.innovations) < 0
            or not 0 <= ep.mean_retention <= 1
            or not 0 <= ep.terminal_error < math.inf
        ):
            raise ValueError(f"invalid episode for {key}")
        data[regime][name].append(ep)
    report = {}
    for regime, groups in data.items():
        means = {k: aggregate(v) for k, v in groups.items()}
        comparisons = {}
        if "brake" in groups:
            comparisons = {k: paired(v, groups["brake"]) for k, v in groups.items() if k != "brake"}
        report[regime] = {"arms": means, "brake_minus": comparisons}
    if not _same(report, saved["results"]):
        raise ValueError("summary differs from per-episode evidence")
    return {
        "episodes": len(plan),
        "calls": sum(
            len(ep.calls_ms)
            for group in data.values()
            for values in group.values()
            for ep in values
        ),
        "wins": {
            regime: {k: row["successes"] for k, row in result["arms"].items()}
            for regime, result in report.items()
        },
    }
