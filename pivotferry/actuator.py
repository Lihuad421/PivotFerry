"""Observation-only state reconstruction for a kinematic position servo.

The real simulator lives in the evaluation module. The controller sees five
numbers and its last command. It estimates command retention online instead
of being told the evaluator's perturbation schedule.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .frames import F

DT = 0.01
SUBSTEPS = 10
KP = 100.0
KD = 20.0


def response() -> np.ndarray:
    """Map [position - setpoint, velocity] at 10 Hz through 10 servo updates."""
    damping = 1 - KD * DT
    step = np.array([[1 - KP * DT**2, DT * damping], [-KP * DT, damping]])
    return np.linalg.matrix_power(step, SUBSTEPS)


TRANSITION = response()


def propagate(position: F, velocity: F, setpoint: F) -> tuple[F, F]:
    offset = position - setpoint
    a, b = TRANSITION
    return setpoint + a[0] * offset + a[1] * velocity, b[0] * offset + b[1] * velocity


@dataclass(frozen=True)
class Hypothesis:
    retention: float
    target: F
    speed: F
    mass: float


class Observer:
    """Interacting candidate servo responses with a small regime-change prior.

    At each measurement, predict before seeing the new position, score the
    position innovation, then invert the first row of the servo transition.
    This prevents optimistic residuals from post-update scoring.
    """

    def __init__(
        self, start: F, grid: tuple[float, ...] = (0.0, 0.24, 0.48, 0.72), sigma: float = 1.5
    ):
        if np.shape(start) != (2,) or not np.isfinite(start).all():
            raise ValueError("invalid initial position")
        if not grid or len(set(grid)) != len(grid) or any(not (0 <= v < 1) for v in grid):
            raise ValueError("expected distinct retention fractions")
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("sigma must be positive")
        self.grid = np.asarray(grid, dtype=float)
        self.sigma = sigma
        self.position = np.array(start, dtype=float)
        self.targets = np.tile(self.position, (len(grid), 1))
        self.speeds = np.zeros_like(self.targets)
        self.probability = np.full(len(grid), 1 / len(grid))
        self.innovation = 0.0

    def update(self, command: F, measured: F) -> float:
        if (
            np.shape(command) != (2,)
            or np.shape(measured) != (2,)
            or not (np.isfinite(command).all() and np.isfinite(measured).all())
        ):
            raise ValueError("observer requires two finite 2-vectors")
        target = command + self.grid[:, None] * (self.targets - command)
        prediction, _ = propagate(self.position, self.speeds, target)
        errors = np.linalg.norm(prediction - measured, axis=-1)
        self.innovation = float(self.probability @ errors)
        # Heavy tails make occasional dropped observations less destructive.
        likelihood = (1 + (errors / self.sigma) ** 2 / 3) ** -2
        p = (0.95 * self.probability + 0.05 / len(errors)) * likelihood
        self.probability = p / p.sum()
        inferred = (measured - target - TRANSITION[0, 0] * (self.position - target)) / TRANSITION[
            0, 1
        ]
        _, velocity = propagate(self.position, inferred, target)
        self.speeds = velocity.clip(-3000, 3000)
        self.targets = target
        self.position = np.array(measured, dtype=float)
        return self.innovation

    def hypotheses(self, limit: int = 2) -> list[Hypothesis]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        ids = np.argsort(-self.probability, kind="stable")[:limit]
        mass = self.probability[ids] / self.probability[ids].sum()
        return [
            Hypothesis(float(self.grid[i]), self.targets[i].copy(), self.speeds[i].copy(), float(p))
            for i, p in zip(ids, mass, strict=True)
        ]

    def compensate(self, desired: F, penalty: float = 0.03, limit: float = 28.0) -> F:
        """Invert uncertain target lag subject to a bounded command correction.

        Minimise posterior squared setpoint error plus penalty*||u-desired||².
        Every model gets the *same* issued command. Propagate its own setpoint
        separately. This is an open-loop candidate transform, not a measurement.
        """
        if desired.ndim < 2 or desired.shape[-1] != 2 or not np.isfinite(desired).all():
            raise ValueError("expected finite [..., horizon, 2] targets")
        if not np.isfinite([penalty, limit]).all() or min(penalty, limit) < 0:
            raise ValueError("invalid regularisation")
        output = np.empty_like(desired, dtype=float)
        target = self.targets.copy()
        lag = self.grid[:, None]
        gain = 1 - lag
        denominator = penalty + float(self.probability @ (1 - self.grid) ** 2)
        weights = self.probability[:, None] * gain * lag
        for tick in range(desired.shape[-2]):
            nominal = desired[..., tick, :]
            error = nominal[..., None, :] - target
            delta = (weights * error).sum(axis=-2) / denominator
            size = np.linalg.norm(delta, axis=-1, keepdims=True)
            applied = np.clip(
                nominal + delta * np.minimum(1.0, limit / np.maximum(size, 1e-9)), 0.0, 512.0
            )
            target = gain * applied[..., None, :] + lag * target
            output[..., tick, :] = applied
        return output

    @property
    def estimate(self) -> float:
        return float(self.grid @ self.probability)
