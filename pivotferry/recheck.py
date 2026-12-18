"""Replay logged commands from reset without a policy, optimizer or training data."""

from __future__ import annotations

import argparse
import json
import math
from contextlib import closing
from importlib.resources import files
from pathlib import Path

import numpy as np

from .config import bounded_int
from .frames import pose_error
from .rollout import Channel, make_env


def _vector(raw, width: int) -> np.ndarray:
    if (
        not isinstance(raw, list)
        or len(raw) != width
        or any(type(v) not in (int, float) or not math.isfinite(v) for v in raw)
    ):
        raise ValueError(f"expected {width} finite coordinates")
    return np.asarray(raw, dtype=float)


def _match(name: str, expected: float, value: float, tolerance: float = 1e-7) -> None:
    if type(value) not in (int, float) or not math.isclose(
        float(expected), value, abs_tol=tolerance, rel_tol=0
    ):
        raise ValueError(f"{name} differs from replay")


def _run(env, result: dict, frames: list) -> dict:
    seed = result["seed"]
    bounded_int("seed", seed, 0, 2**31 - 1)
    bounded_int("steps", result["steps"], 1, 300)
    if not isinstance(frames, list) or len(frames) != result["steps"]:
        raise ValueError("wrong frame count")
    state, _ = env.reset(seed=seed)
    actuator = Channel(result["regime"], state[:2])
    peak = backslide = drift = 0.0
    for i, frame in enumerate(frames, 1):
        try:
            if type(frame["tick"]) is not int or frame["tick"] != i:
                raise ValueError("broken clock")
            before = _vector(frame["before"], 5)
            action = _vector(frame["action"], 2)
            actual = _vector(frame["applied"], 2)
            recorded = _vector(frame["after"], 5)
            if np.any((action < 0) | (action > 512)):
                raise ValueError("out-of-range command")
            if not np.allclose(state, before, atol=1e-6, rtol=0):
                raise ValueError("pre-action state diverged")
            # Both the lagged target and the next observation are regenerated.
            # Do not feed either logged value into the simulator.
            target = actuator.apply(action)
            if not np.allclose(actual, target, atol=1e-9, rtol=0):
                raise ValueError("applied target disagrees with channel")
            state, reward, terminated, truncated, info = env.step(target)
            success = bool(info["is_success"])
            if frame["success"] is not success or bool(terminated) != success:
                raise ValueError("success flag disagrees with simulator")
            if (terminated or truncated) and i < len(frames):
                raise ValueError("frames after environment termination")
            if not np.allclose(state, recorded, atol=1e-6, rtol=0):
                raise ValueError("post-action state diverged")
            drift = max(drift, float(np.abs(state - recorded).max()))
            _match("reward", reward, frame["reward"])
            peak = max(peak, float(reward))
            backslide = max(backslide, peak - reward)
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            raise ValueError(f"tick {i}: {exc}") from exc
    if result["success"] is not success:
        raise ValueError("incorrect episode success")
    for key, value in (
        ("peak", peak),
        ("final", reward),
        ("backslide", backslide),
        ("terminal_error", pose_error(state[2:])),
    ):
        _match(key, value, result[key], tolerance=1e-6)
    return {
        "steps": len(frames),
        "success": success,
        "max_abs_state_delta": drift,
        "ended_by_env": bool(terminated or truncated),
    }


def recheck(trace: dict) -> dict:
    """Verify one run or a matched pair, identifying the first divergent transition."""
    if not isinstance(trace, dict) or not 1 <= len(trace) <= 2:
        raise ValueError("expected one or two trajectories")
    result = {}
    condition = None
    with closing(make_env()) as env:
        for name, entry in trace.items():
            try:
                summary = entry["result"]
                key = summary["seed"], summary["regime"]
                if condition is not None and key != condition:
                    raise ValueError("different seed or channel across trajectories")
                condition = key
                result[name] = _run(env, summary, entry["frames"])
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{name}: {exc}") from exc
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", nargs="?", type=Path, help="defaults to the packaged replay")
    args = parser.parse_args(argv)
    source = args.trace or files("pivotferry").joinpath("recorded.json")
    try:
        with source.open("rb") as stream:
            payload = stream.read(8_000_001)
        if len(payload) > 8_000_000:
            raise ValueError("trace exceeds size limit")
        print(json.dumps(recheck(json.loads(payload)), indent=2, allow_nan=False))
    except (OSError, ValueError, RecursionError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
