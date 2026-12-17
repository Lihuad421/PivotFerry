"""Select a push together with a defensible point at which to interrupt it.

The flow is a proposal distribution. Ranking never has access to ground-truth
contacts, future observations, the simulator's hidden state or reward.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .actuator import Hypothesis
from .config import bounded_int
from .frames import F, boundary, pose_error, rotate
from .shadow import Shadow


@dataclass(frozen=True, slots=True)
class Control:
    mode: str = "brake"
    draws: int = 10
    prefix: int = 8
    solver_steps: int = 8
    method: str = "euler"
    finalists: int = 3
    dwell: int = 3
    risk: float = 0.24
    threshold: float = 6.0
    identify: bool = True
    monitor: bool = True
    inverse: str = "off"

    def __post_init__(self) -> None:
        if self.mode not in {"single", "medoid", "endpoint", "brake"}:
            raise ValueError(f"unknown controller: {self.mode}")
        if self.inverse not in {"mixed", "all", "off"}:
            raise ValueError("inverse must be mixed, all or off")
        if self.method not in {"euler", "midpoint"}:
            raise ValueError("method must be euler or midpoint")
        bounded_int("prefix", self.prefix, 1, 64)
        bounded_int("draws", self.draws, 1, 256)
        bounded_int("solver_steps", self.solver_steps, 1, 128)
        bounded_int("finalists", self.finalists, 1, 256)
        bounded_int("dwell", self.dwell, 0, 12)
        if not 0 <= self.risk <= 1 or not 0 < self.threshold <= 1e4:
            raise ValueError("invalid controller risk or threshold")


@dataclass(frozen=True)
class Plan:
    commands: F
    expected: F | None
    index: int
    cut: int
    value: float
    trials: int
    disagreement: float
    simulated_ticks: int = 0


def clearance(state: F) -> F:
    body = rotate(state[..., :2] - state[..., 2:4], -state[..., 4])
    return boundary(body)[1].min(axis=-1).clip(0, 200)


def support(paths: F) -> F:
    """Mean distance to the other proposals. A medoid avoids averaging action modes."""
    pairwise = paths[:, None] - paths[None, :]
    return np.linalg.norm(pairwise, axis=-1).mean(axis=(1, 2))


def _hold_cost(states: F) -> F:
    # The pose term is in pixels. Penalise distant free-space travel lightly.
    return pose_error(states[..., 2:]) + 0.065 * clearance(states)


def _risk(gains: F, masses: F, weight: float) -> float:
    return float((1 - weight) * (gains @ masses) + weight * gains.min())


def _screen(states: F, paths: F, density: F) -> list[tuple[int, int]]:
    """Find the best cut of each sample, including early stops.

    A contact-free approach still needs a useful gradient. The bounded
    clearance term resolves those ties without encouraging wall slams.
    """
    cost = _hold_cost(states)
    length = paths.shape[1]
    age = (np.arange(length) + 1) / length
    scores = cost + 0.018 * density[:, None] - 0.9 * age
    cuts = np.argmin(scores, axis=1)
    order = np.argsort(scores[np.arange(len(cuts)), cuts], kind="stable")
    return [(int(j), int(cuts[j]) + 1) for j in order]


def choose(prev: F, now: F, paths: F, models: list[Hypothesis], control: Control) -> Plan:
    if (
        paths.ndim != 3
        or paths.shape[0] == 0
        or paths.shape[1] < control.prefix
        or paths.shape[2] != 2
    ):
        raise ValueError("invalid candidate batch")
    if not np.isfinite(paths).all() or np.any((paths < 0) | (paths > 512)):
        raise ValueError("commands outside the workspace")
    if control.mode == "single":
        return Plan(paths[0, : control.prefix], None, 0, control.prefix, 0.0, 0, 0.0)
    density = support(paths)
    if control.mode == "medoid":
        i = int(np.argmin(density))
        return Plan(paths[i, : control.prefix], None, i, control.prefix, float(-density[i]), 0, 0.0)
    if not models or not np.isclose(sum(h.mass for h in models), 1):
        raise ValueError("invalid actuator posterior")
    traces = np.stack([Shadow(prev, now, models[0]).run(candidate).states for candidate in paths])
    trials = len(paths)
    ticks = paths.shape[0] * paths.shape[1]
    if control.mode == "endpoint":
        end_cost = _hold_cost(traces[:, -1])
        i = int(np.argmin(end_cost))
        return Plan(
            paths[i, : control.prefix],
            traces[i, : control.prefix],
            i,
            len(paths[i]),
            float(-end_cost[i]),
            trials,
            0.0,
            ticks,
        )
    shortlist = _screen(traces, paths, density)[: control.finalists]
    weights = np.asarray([h.mass for h in models])
    first = np.array([now[:2]])
    immediate = np.stack([Shadow(prev, now, h).run(first, control.dwell).after for h in models])
    reference = _hold_cost(immediate)
    trials += len(models)
    ticks += len(models) * (1 + control.dwell)
    best = None
    for index, cut in shortlist:
        proposal = paths[index, :cut]
        stopped = np.stack(
            [Shadow(prev, now, h).run(proposal, control.dwell).after for h in models]
        )
        trials += len(models)
        ticks += len(models) * (cut + control.dwell)
        gains = reference - _hold_cost(stopped)
        # A command that only passes through the goal at high speed is fragile.
        # Penalise residual drift after braking, using the dominant hypothesis.
        coast = abs(float(pose_error(stopped[0, 2:]) - pose_error(traces[index, cut - 1, 2:])))
        value = (
            _risk(gains, weights, control.risk) - 0.10 * coast - 0.018 * density[index] + 0.04 * cut
        )
        execute = min(cut, control.prefix)
        if best is None or value > best.value:
            best = Plan(
                proposal[:execute],
                traces[index, :execute],
                index,
                cut,
                value,
                0,
                float(np.ptp(gains)),
            )
    assert best is not None
    return Plan(
        best.commands,
        best.expected,
        best.index,
        best.cut,
        best.value,
        trials,
        best.disagreement,
        ticks,
    )
