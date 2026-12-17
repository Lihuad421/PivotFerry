"""Geometry shared by the data loader, policy and controller.

World coordinates match the simulator: x points right, y points down. The
reported block position is its top-edge centre, *not* its centre of mass.
All transforms accept leading batch dimensions.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

F = NDArray[np.floating]
GOAL = np.array([256.0, 256.0, np.pi / 4])
# Vertices in the rigid body's local coordinates. No simulator import here.
OUTLINE = np.array(
    [
        [-60, 0],
        [60, 0],
        [60, 30],
        [15, 30],
        [15, 120],
        [-15, 120],
        [-15, 30],
        [-60, 30],
    ],
    dtype=np.float32,
)
LANDMARKS = np.array([[-55, 15], [55, 15], [0, 115]], dtype=np.float32)
OBS_DIM = 36


def wrap(angle: F) -> F:
    """Shortest directed displacement, including across the 2π seam."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def rotate(points: F, angle: F | float) -> F:
    c, s = np.cos(angle), np.sin(angle)
    return np.stack(
        (points[..., 0] * c - points[..., 1] * s, points[..., 0] * s + points[..., 1] * c), axis=-1
    )


def reflect_xy(xy: F) -> F:
    """Mirror about the *goal stem* (x + y = 512), preserving the task."""
    return 512.0 - xy[..., ::-1]


def reflect_state(state: F) -> F:
    result = np.empty_like(state, dtype=np.result_type(state.dtype, np.float32))
    result[..., :2] = reflect_xy(state[..., :2])
    result[..., 2:4] = reflect_xy(state[..., 2:4])
    result[..., 4] = (np.pi / 2 - state[..., 4]) % (2 * np.pi)
    return result


def pose_points(pose: F, marks: F = LANDMARKS) -> F:
    """Convert [..., x/y/theta] to [..., n_landmarks, xy]."""
    return rotate(marks, pose[..., 2, None]) + pose[..., None, :2]


def pose_error(pose: F) -> F:
    """Mean goal error of corresponding landmarks in pixels."""
    return np.linalg.norm(pose_points(pose) - pose_points(GOAL), axis=-1).mean(-1)


def boundary(local: F) -> tuple[F, F]:
    """Per-face displacement to the nearest segment and tool clearance."""
    edges = np.roll(OUTLINE, -1, axis=0) - OUTLINE
    origin = local[..., None, :] - OUTLINE
    unit = (origin * edges).sum(-1) / (edges * edges).sum(-1)
    delta = np.clip(unit, 0, 1)[..., None] * edges - origin
    return delta, np.linalg.norm(delta, axis=-1) - 15.0


def features(prev: F, now: F) -> F:
    """Encode two consecutive observations. No reward, contact flag or future data."""
    if prev.shape != now.shape or now.shape[-1] != 5:
        raise ValueError("consecutive observations must have equal [...,5] shapes")
    if not np.isfinite(now).all() or not np.isfinite(prev).all():
        raise ValueError("non-finite pose")
    angle = now[..., 4]
    dtheta = wrap(GOAL[2] - angle)
    p = now[..., :2]
    b = now[..., 2:4]
    local = rotate(p - b, -angle)
    to_goal = rotate(GOAL[:2] - b, -angle)
    dp = p - prev[..., :2]
    db = b - prev[..., 2:4]
    travel = rotate(dp, -angle)
    spin = wrap(angle - prev[..., 4])
    _, clear = boundary(local)
    # Short range surface features survive when large translations dominate
    # the rest of the state. Avoid a discontinuous nearest-edge index.
    near = np.exp(-np.maximum(clear, 0) / 20)
    key = pose_points(now[..., 2:])
    residual = (pose_points(GOAL) - key).reshape((*angle.shape, 6))
    scalar = np.stack(
        [
            np.cos(dtheta),
            np.sin(dtheta),
            spin / 0.12,
            np.linalg.norm(dp, axis=-1) / 18,
            np.linalg.norm(db, axis=-1) / 10,
            np.clip(clear.min(-1) / 30, -1, 3),
        ],
        axis=-1,
    )
    raw = np.concatenate(
        [
            (p - 256) / 150,
            (b - 256) / 100,
            local / 125,
            to_goal / 90,
            dp / 17,
            db / 10,
            travel / 17,
            rotate(db, -angle) / 10,
            scalar,
            near,
            residual / 115,
        ],
        axis=-1,
    )
    return np.ascontiguousarray(np.clip(raw, -6, 6), dtype=np.float32)


def reach(steps: int) -> F:
    # Relative target variability grows with horizon, then saturates.
    return (20.0 + 8.0 * np.arange(steps, dtype=np.float32) ** 0.85)[:, None]


def encode_actions(state: F, xy: F, local: bool = True) -> F:
    delta = xy - state[..., None, :2]
    if local:
        delta = rotate(delta, -state[..., 4, None])
    return (delta / reach(xy.shape[-2])).astype(np.float32)


def decode_actions(state: F, code: F, local: bool = True) -> F:
    delta = code * reach(code.shape[-2])
    if local:
        delta = rotate(delta, state[..., 4, None])
    return delta + state[..., None, :2]
