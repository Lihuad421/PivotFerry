"""Bounded, retry-safe simulation sessions with atomic driver state commits."""

from __future__ import annotations

import copy
import math
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from .config import bounded_int
from .control import Decision, Driver
from .frames import F
from .planner import Control
from .policy import Policy


class BadSequence(RuntimeError):
    """A previously committed tick changed or an observation was lost."""


class Backpressure(RuntimeError):
    """There was no free worker or this stream is already in flight."""


class UnknownSession(LookupError):
    """The stream has expired or been explicitly closed."""


@dataclass(frozen=True)
class Command:
    tick: int
    target: tuple[float, float]
    info: Decision


def _fork(driver: Driver) -> Driver:
    # A plan and a previous pose are only ever read and replaced. The observer
    # and random generator are mutable, and must never be shared across attempts.
    candidate = copy.copy(driver)
    candidate.bank = copy.deepcopy(driver.bank)
    candidate.rng = torch.Generator(device=driver.device)
    candidate.rng.set_state(driver.rng.get_state())
    return candidate


@dataclass
class _Session:
    updated: float
    driver: Driver
    busy: bool = False
    tick: int = -1
    observation: F | None = None
    answer: Command | None = None


class Sessions:
    """One writer per stream. Different streams may use independent workers.

    Retry retention is exactly one tick; callers must be in lock-step. No
    session survives a service restart. No world state is written to logs.
    """

    def __init__(
        self,
        policy: Policy,
        control: Control,
        capacity: int = 32,
        workers: int = 1,
        ttl: float = 120.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        bounded_int("capacity", capacity, 1, 1024)
        bounded_int("workers", workers, 1, capacity)
        if not math.isfinite(ttl) or ttl <= 0:
            raise ValueError("invalid TTL")
        self._policy = policy
        self._control = control
        self._capacity = capacity
        self._workers = threading.BoundedSemaphore(workers)
        self._ttl = ttl
        self._clock = clock
        self._lock = threading.Lock()
        self._live: dict[str, _Session] = {}
        self._counts: Counter[str] = Counter()

    def _prune(self) -> None:
        watermark = self._clock() - self._ttl
        expired = [key for key, x in self._live.items() if not x.busy and x.updated <= watermark]
        for key in expired:
            del self._live[key]
        self._counts["expired"] += len(expired)

    def create(self, seed: int) -> str:
        bounded_int("seed", seed, 0, 2**31 - 1)
        with self._lock:
            self._prune()
            if len(self._live) >= self._capacity:
                raise Backpressure("session capacity reached")
            key = uuid.uuid4().hex
            self._live[key] = _Session(self._clock(), Driver(self._policy, self._control, seed))
            self._counts["created"] += 1
            return key

    def close(self, key: str) -> None:
        with self._lock:
            row = self._live.get(key)
            if row and row.busy:
                raise Backpressure("tick in progress")
            if row:
                del self._live[key]
                self._counts["closed"] += 1

    def stats(self) -> dict[str, int]:
        with self._lock:
            self._prune()
            return {
                **self._counts,
                "active": len(self._live),
                "in_flight": sum(s.busy for s in self._live.values()),
            }

    def step(self, key: str, tick: int, observation: F) -> Command:
        bounded_int("tick", tick, 0, 2**31 - 1)
        obs = np.array(observation, dtype=float, copy=True)
        if obs.shape != (5,) or not np.isfinite(obs).all() or np.max(np.abs(obs)) > 4096.0:
            raise ValueError("expected five finite simulator coordinates")
        with self._lock:
            self._prune()
            row = self._live.get(key)
            if row is None:
                raise UnknownSession("no active stream")
            if row.busy:
                raise Backpressure("concurrent tick on the same stream")
            if tick == row.tick and np.array_equal(obs, row.observation):
                self._counts["retries"] += 1
                assert row.answer is not None
                return row.answer
            if tick != row.tick + 1:
                raise BadSequence(f"next tick must be {row.tick + 1}")
            if not self._workers.acquire(blocking=False):
                self._counts["overload"] += 1
                raise Backpressure("all workers busy")
            row.busy = True
        try:
            trial = _fork(row.driver)
            target, info = trial.act(obs)
            reply = Command(tick, (float(target[0]), float(target[1])), info)
            with self._lock:
                row.tick, row.observation, row.driver, row.answer = tick, obs, trial, reply
                row.updated = self._clock()
                self._counts["committed"] += 1
            return reply
        except Exception:
            with self._lock:
                self._counts["aborted"] += 1
            raise
        finally:
            with self._lock:
                row.busy = False
                self._workers.release()
