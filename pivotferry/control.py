"""Per-episode state machine. The model is read-only and shareable across episodes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .actuator import Observer
from .frames import F, decode_actions, features, pose_points
from .planner import Control, Plan, choose
from .policy import Policy


@dataclass(frozen=True, slots=True)
class Decision:
    planned: bool
    reason: str
    divergence_px: float
    command_error_px: float
    retention: float
    chosen: int
    step: int
    cut: int
    predictions: int
    estimate: float
    spread: float
    simulated_ticks: int


def discrepancy(measured: F, expected: F) -> float:
    agent = float(np.linalg.norm(measured[:2] - expected[:2]))
    block = np.linalg.norm(pose_points(measured[2:]) - pose_points(expected[2:]), axis=-1)
    return max(agent, float(block.max()))


class Driver:
    """Call once per observation, including reset. Create one driver per episode."""

    def __init__(self, model: Policy, config: Control, seed: int):
        if config.prefix > model.cfg.horizon:
            raise ValueError("cannot commit more actions than the policy produces")
        self.model = model
        self.device = next(model.parameters()).device
        self.cfg = config
        self.rng = torch.Generator(device=self.device).manual_seed(seed)
        self.previous: F | None = None
        self.bank: Observer | None = None
        self.plan: Plan | None = None
        self.offset = 0

    @torch.inference_mode()
    def _plan(self, now: F) -> Plan:
        assert self.previous is not None and self.bank is not None
        x = features(self.previous, now)
        obs = torch.from_numpy(x[None, :]).to(self.device)
        draws = 1 if self.cfg.mode == "single" else self.cfg.draws
        codes = self.model.sample(obs, draws, self.rng, self.cfg.solver_steps, self.cfg.method)
        actions = decode_actions(now, codes[0].cpu().numpy(), self.model.cfg.local_frame)
        if not np.isfinite(actions).all():
            raise FloatingPointError("policy produced invalid commands")
        actions = np.clip(actions, 0.0, 512.0)
        if self.cfg.inverse != "off" and self.cfg.mode in {"endpoint", "brake"}:
            if self.cfg.inverse == "all":
                actions = self.bank.compensate(actions)
            elif self.plan is not None and self.bank.estimate > 0.12:
                # Keep every other draw untouched. A poorly identified lag must
                # not force the entire shortlist to use an inverse correction.
                actions[1::2] = self.bank.compensate(actions[1::2])
        return choose(self.previous, now, actions, self.bank.hypotheses(), self.cfg)

    def act(self, observation: F) -> tuple[F, Decision]:
        now = np.asarray(observation, dtype=float)
        if now.shape != (5,) or not np.isfinite(now).all():
            raise ValueError("expected a finite 5-vector")
        reason = "continue"
        mismatch = 0.0
        if self.plan is None:
            self.previous = now.copy()
            self.bank = Observer(now[:2]) if self.cfg.identify else Observer(now[:2], (0.0,))
            reason = "reset"
        else:
            assert self.bank is not None
            self.bank.update(self.plan.commands[self.offset - 1], now[:2])
            if self.plan.expected is not None:
                mismatch = discrepancy(now, self.plan.expected[self.offset - 1])
            if self.offset == len(self.plan.commands):
                reason = "boundary"
            elif self.cfg.monitor and mismatch > self.cfg.threshold:
                reason = "innovation"
        assert self.bank is not None
        planned = reason != "continue"
        if planned:
            self.plan = self._plan(now)
            self.offset = 0
        assert self.plan is not None
        self.previous = now.copy()
        command = self.plan.commands[self.offset].copy()
        self.offset += 1
        return command, Decision(
            planned,
            reason,
            mismatch,
            self.bank.innovation,
            self.bank.estimate,
            self.plan.index,
            self.offset,
            self.plan.cut,
            self.plan.trials if planned else 0,
            self.plan.value,
            self.plan.disagreement,
            self.plan.simulated_ticks if planned else 0,
        )
