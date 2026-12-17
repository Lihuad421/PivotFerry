"""Evaluation boundary. Only this module may access the benchmark's simulator."""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass

import numpy as np

from .config import bounded_int
from .control import Driver
from .frames import F, pose_error
from .planner import Control
from .policy import Policy

REGIMES = ("clean", "lag", "switch")


class Channel:
    """Causal action fault injection. The controller is never passed this object."""

    def __init__(self, regime: str, start: F):
        if regime not in REGIMES:
            raise ValueError(f"unknown regime {regime}")
        self.regime = regime
        self.last = np.array(start, dtype=float)
        self.tick = 0

    def apply(self, command: F) -> F:
        n = self.tick
        self.tick += 1
        if self.regime == "clean":
            coefficient = 0.0
        elif self.regime == "lag":
            coefficient = 0.55
        else:
            # Unannounced changes and a two-command outage, repeated every 90 steps.
            phase = n % 90
            coefficient = 0.08 if phase < 24 or phase >= 75 else 0.64
            if 46 <= phase < 48:
                coefficient = 1.0
        self.last = (1 - coefficient) * command + coefficient * self.last
        return self.last.copy()


def make_env():
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import gym_pusht  # noqa: F401 -- environment registration
    import gymnasium as gym

    return gym.make("gym_pusht/PushT-v0", obs_type="state")


@dataclass(frozen=True)
class Episode:
    seed: int
    regime: str
    success: bool
    steps: int
    peak: float
    final: float
    terminal_error: float
    backslide: float
    decisions: int
    innovations: int
    shadows: int
    simulated_ticks: int
    mean_retention: float
    calls_ms: list[float]


def rollout(
    env,
    model: Policy,
    cfg: Control,
    seed: int,
    regime: str = "clean",
    limit: int = 300,
    log: bool = False,
) -> tuple[Episode, list[dict]]:
    """Stop on the environment's success bit. Never count peak reward as success."""
    bounded_int("episode length", limit, 1, 300)
    bounded_int("seed", seed, 0, 2**31 - 1)
    observation, _ = env.reset(seed=seed)
    channel = Channel(regime, observation[:2])
    # One independent stream per episode, invariant to scheduling and restarts.
    driver = Driver(model, cfg, seed + 895)
    peak = fall = 0.0
    shadows = interrupts = ticks = 0
    latencies = []
    rows = []
    estimates = []
    for step in range(1, limit + 1):
        before = observation.copy()
        start = time.perf_counter_ns()
        command, info = driver.act(before)
        elapsed = (time.perf_counter_ns() - start) * 1e-6
        if info.planned:
            latencies.append(round(elapsed, 4))
        actual = channel.apply(command)
        observation, reward, terminated, truncated, extra = env.step(actual)
        success = bool(extra["is_success"])
        if success != bool(terminated):
            raise RuntimeError("environment termination contract changed")
        reward = float(reward)
        estimates.append(info.retention)
        peak = max(peak, reward)
        fall = max(fall, peak - reward)
        shadows += info.predictions
        ticks += info.simulated_ticks
        interrupts += int(info.reason == "innovation")
        if log:
            rows.append(
                {
                    "tick": step,
                    "before": before.tolist(),
                    "action": command.tolist(),
                    "applied": actual.tolist(),
                    "after": observation.tolist(),
                    "reward": reward,
                    "success": success,
                    "decision": asdict(info),
                }
            )
        if terminated or truncated:
            break
    result = Episode(
        seed,
        regime,
        success,
        step,
        peak,
        reward,
        float(pose_error(observation[2:])),
        fall,
        len(latencies),
        interrupts,
        shadows,
        ticks,
        float(np.mean(estimates)),
        latencies,
    )
    return result, rows
