"""Independent short-horizon contact model for candidate assessment.

Pymunk is the only shared physics dependency. This module never imports the
benchmark, clones its state or queries its reward function. Each hypothesis
starts in a fresh contact space, so warm-start impulses cannot leak between
counterfactuals. All distances are measured in scene pixels.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, sin

import numpy as np
import pymunk as pm

from .actuator import DT, KD, KP, SUBSTEPS, Hypothesis
from .frames import F, wrap


@dataclass(frozen=True)
class Trace:
    states: F
    reached: int

    @property
    def after(self) -> F:
        return self.states[-1]


class Shadow:
    """Rebuild the table from geometry and a pair of causal observations."""

    def __init__(self, prev: F, now: F, h: Hypothesis):
        self.world = pm.Space()
        self.world.damping = 0.0
        self.h = h
        self.tool = pm.Body(body_type=pm.Body.KINEMATIC)
        self.tool.position = tuple(now[:2])
        self.tool.velocity = tuple(h.speed)
        self.body = pm.Body(1.0, 3000.0)
        self.body.center_of_gravity = (0.0, 45.0)
        self.body.angle = float(now[4])
        self.body.position = tuple(now[2:4])
        # An observed displacement approximates velocity at the frame boundary.
        a, b = float(prev[4]), float(now[4])
        cog_shift = 45 * np.array([sin(a) - sin(b), cos(b) - cos(a)])
        self.body.velocity = tuple((now[2:4] - prev[2:4] + cog_shift) * 10)
        self.body.angular_velocity = float(10 * wrap(b - a))
        walls = [(5.0, 5.0), (506.0, 5.0), (506.0, 506.0), (5.0, 506.0)]
        shapes = [
            pm.Segment(self.world.static_body, walls[i - 1], corner, 2.0)
            for i, corner in enumerate(walls)
        ]
        for half, y0, y1 in ((60.0, 0.0, 30.0), (15.0, 30.0, 120.0)):
            shapes.append(pm.Poly(self.body, [(-half, y0), (half, y0), (half, y1), (-half, y1)]))
        self.world.add(self.body, self.tool, pm.Circle(self.tool, 15.0), *shapes)
        self.target = tuple(h.target)

    def advance(self, x: float, y: float) -> tuple[float, ...]:
        retain = self.h.retention
        tx = x + retain * (self.target[0] - x)
        ty = y + retain * (self.target[1] - y)
        self.target = (tx, ty)
        tool = self.tool
        for _ in range(SUBSTEPS):
            px, py = tool.position
            vx, vy = tool.velocity
            tool.velocity = (
                vx + DT * (KP * (tx - px) - KD * vx),
                vy + DT * (KP * (ty - py) - KD * vy),
            )
            self.world.step(DT)
        return (*tool.position, *self.body.position, self.body.angle)

    def run(self, commands: F, brake: int = 0) -> Trace:
        """Freeze the final observed tool position for a short active braking suffix."""
        if len(commands) == 0 or commands.shape != (len(commands), 2) or brake < 0:
            raise ValueError("expected a nonempty sequence of 2D targets and nonnegative brake")
        if not np.isfinite(commands).all():
            raise ValueError("non-finite command")
        result = np.empty((len(commands) + brake, 5))
        for i, (x, y) in enumerate(commands.tolist()):
            result[i] = self.advance(x, y)
        stop = self.tool.position
        for i in range(brake):
            result[len(commands) + i] = self.advance(*stop)
        return Trace(result, len(commands))
