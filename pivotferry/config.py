"""Shape and training contracts, persisted alongside every policy."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Literal


def bounded_int(name: str, n: int, lo: int, hi: int) -> None:
    if type(n) is not int or not lo <= n <= hi:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}]")


@dataclass(frozen=True, slots=True)
class Network:
    mode: Literal["flow", "bc"] = "flow"
    horizon: int = 16
    width: int = 256
    blocks: int = 3
    correlation: float = 0.85
    local_frame: bool = True

    def __post_init__(self) -> None:
        if self.mode not in ("flow", "bc"):
            raise ValueError(f"unknown policy family {self.mode!r}")
        bounded_int("horizon", self.horizon, 2, 64)
        bounded_int("width", self.width, 16, 1024)
        bounded_int("blocks", self.blocks, 1, 12)
        if not 0 <= self.correlation < 1:
            raise ValueError("noise correlation must lie in [0,1)")
        if not isinstance(self.local_frame, bool):
            raise ValueError("local_frame must be boolean")


@dataclass(frozen=True, slots=True)
class Schedule:
    steps: int = 20_000
    batch: int = 256
    lr: float = 0.0004
    mirror: bool = True
    seed: int = 71
    split_seed: int = 914
    validation: int = 26
    save_every: int = 2_000

    def __post_init__(self) -> None:
        bounded_int("steps", self.steps, 1, 10_000_000)
        bounded_int("batch", self.batch, 1, 8192)
        bounded_int("seed", self.seed, 0, 2**31 - 1)
        bounded_int("split_seed", self.split_seed, 0, 2**31 - 1)
        bounded_int("validation", self.validation, 1, 205)
        bounded_int("save_every", self.save_every, 1, 10_000_000)
        if not isfinite(self.lr) or not 0 < self.lr < 0.1:
            raise ValueError("learning rate must be positive and below 0.1")
        if not isinstance(self.mirror, bool):
            raise ValueError("mirror must be boolean")


def manifest(network: Network, schedule: Schedule) -> dict:
    return {"format": 1, "network": asdict(network), "schedule": asdict(schedule)}
