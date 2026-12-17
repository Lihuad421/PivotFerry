"""Paired inference over starts, never over highly correlated frames."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict

import numpy as np

from .rollout import Episode


def wilson(wins: int, total: int) -> list[float]:
    if not 0 <= wins <= total or not total:
        raise ValueError("invalid counts")
    z = 1.95996398454
    p = wins / total
    center = (p + z * z / (2 * total)) / (1 + z * z / total)
    error = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / (1 + z * z / total)
    return [max(0.0, center - error), min(1.0, center + error)]


def _index(episodes: Sequence[Episode]) -> dict[int, Episode]:
    data = {ep.seed: ep for ep in episodes}
    if len(data) != len(episodes) or len({ep.regime for ep in episodes}) != 1:
        raise ValueError("expected unique starts from one nonempty regime")
    return data


def aggregate(episodes: Sequence[Episode]) -> dict:
    _index(episodes)
    wins = sum(int(ep.success) for ep in episodes)
    latencies = np.array([ms for ep in episodes for ms in ep.calls_ms])
    if not len(latencies):
        raise ValueError("no policy calls recorded")
    calls = sum(e.decisions for e in episodes)
    return {
        "n": len(episodes),
        "successes": wins,
        "success": wins / len(episodes),
        "wilson_95": wilson(wins, len(episodes)),
        "mean": {
            key: float(np.mean([getattr(ep, key) for ep in episodes]))
            for key in (
                "steps",
                "peak",
                "final",
                "backslide",
                "terminal_error",
                "decisions",
                "innovations",
                "shadows",
                "simulated_ticks",
                "mean_retention",
            )
        },
        "ticks_per_plan": sum(e.simulated_ticks for e in episodes) / calls,
        "plan_latency_ms_p50_p95": np.percentile(latencies, [50, 95]).tolist(),
        "over_100ms": float((latencies > 100).mean()),
        "failed_starts": [e.seed for e in episodes if not e.success],
    }


def paired(
    reference: Sequence[Episode],
    treatment: Sequence[Episode],
    resamples: int = 4000,
    seed: int = 313,
) -> dict:
    a, b = _index(reference), _index(treatment)
    if a.keys() != b.keys() or reference[0].regime != treatment[0].regime:
        raise ValueError("only identical starts and regimes may be paired")
    if resamples < 100:
        raise ValueError("use at least 100 bootstrap samples")
    order = sorted(a)
    result = {}
    rng = np.random.default_rng(seed)
    # Bounded-memory batches even for long evaluations.
    for attr in ("success", "steps", "backslide", "peak"):
        diff = np.array([float(getattr(b[i], attr)) - float(getattr(a[i], attr)) for i in order])
        boot = np.empty(resamples)
        size = max(1, 65536 // len(diff))
        for start in range(0, resamples, size):
            count = min(size, resamples - start)
            index = rng.integers(len(diff), size=(count, len(diff)))
            boot[start : start + count] = diff[index].mean(1)
        result[attr] = {
            "delta": float(diff.mean()),
            "bootstrap_95": np.quantile(boot, [0.025, 0.975]).tolist(),
        }
    result["gained"] = [i for i in order if b[i].success and not a[i].success]
    result["lost"] = [i for i in order if a[i].success and not b[i].success]
    return result


def flat(ep: Episode) -> dict:
    row = asdict(ep)
    times = row.pop("calls_ms")
    row["success"] = int(ep.success)
    row["planning_ms"] = float(sum(times))
    row["slow_calls"] = sum(t > 100 for t in times)
    return {
        key: round(value, 7) if isinstance(value, float) else value for key, value in row.items()
    }
