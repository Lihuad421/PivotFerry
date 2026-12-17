"""Conditional vector field on whole actions, plus an architecture-matched BC control."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .config import Network, bounded_int
from .frames import OBS_DIM


def noise_root(horizon: int, correlation: float) -> Tensor:
    """Square root of AR(1) covariance, unit variance even on step zero."""
    d = torch.arange(horizon)
    lag = d[:, None] - d[None, :]
    root = torch.where(lag >= 0, correlation ** lag.clamp_min(0), 0.0).float()
    root[:, 1:] *= math.sqrt(1 - correlation**2)
    return root


class Residual(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.body = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.modulate = nn.Linear(width, 2 * width)

    def forward(self, x: Tensor, condition: Tensor) -> Tensor:
        shift, gate = self.modulate(condition).chunk(2, dim=-1)
        return x + gate.sigmoid() * self.body(self.norm(x) + shift)


class Policy(nn.Module):
    """Time is zero at the noise end and one at the demonstrated action."""

    def __init__(self, cfg: Network):
        super().__init__()
        self.cfg = cfg
        width = cfg.width
        self.register_buffer("root", noise_root(cfg.horizon, cfg.correlation))
        self.register_buffer("freq", torch.arange(1, 9, dtype=torch.float32) * math.pi)
        self.context = nn.Sequential(
            nn.Linear(OBS_DIM + 17, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.project = nn.Linear(cfg.horizon * 2 + width, width)
        self.trunk = nn.ModuleList(Residual(width) for _ in range(cfg.blocks))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * cfg.horizon))

    def forward(self, state: Tensor, path: Tensor, t: Tensor) -> Tensor:
        angle = t * self.freq
        context = self.context(torch.cat((state, t, angle.cos(), angle.sin()), -1))
        y = self.project(torch.cat((path.flatten(1), context), -1))
        for layer in self.trunk:
            y = layer(y, context)
        return self.head(y).view_as(path)

    def draw(self, batch: int, rng: torch.Generator) -> Tensor:
        z = torch.randn((batch, self.cfg.horizon, 2), device=self.root.device, generator=rng)
        return self.root @ z

    def objective(
        self, state: Tensor, target: Tensor, valid: Tensor, rng: torch.Generator
    ) -> Tensor:
        """Squared flow-matching velocity loss or direct regression control."""
        batch = len(state)
        if self.cfg.mode == "bc":
            t = state.new_zeros((batch, 1))
            source = torch.zeros_like(target)
            path = source
        else:
            t = torch.rand((batch, 1), generator=rng, device=state.device)
            source = self.draw(batch, rng)
            path = torch.lerp(source, target, t[:, :, None])
        error = self(state, path, t) - (target - source)
        return (error.square().mean(-1) * valid).sum() / valid.sum().clamp_min(1)

    @torch.inference_mode()
    def integrate(self, obs: Tensor, z: Tensor, steps: int = 8, method: str = "euler") -> Tensor:
        """Integrate a batch. The caller owns the random stream and initial noise."""
        bounded_int("steps", steps, 1, 128)
        if method not in ("euler", "midpoint"):
            raise ValueError("choose euler or midpoint")
        if obs.shape != (len(z), OBS_DIM) or z.shape != (len(z), self.cfg.horizon, 2):
            raise ValueError("state and noise must agree with the trained dimensions")
        t = z.new_zeros((len(z), 1))
        if self.cfg.mode == "bc":
            return self(obs, torch.zeros_like(z), t)
        x = z
        for i in range(steps):
            slope = self(obs, x, t.fill_(i / steps))
            if method == "midpoint":
                slope = self(obs, x + slope * (0.5 / steps), t.fill_((i + 0.5) / steps))
            x = x + slope / steps
        return x

    @torch.inference_mode()
    def sample(
        self, obs: Tensor, draws: int, rng: torch.Generator, steps: int = 8, method: str = "euler"
    ) -> Tensor:
        bounded_int("draws", draws, 1, 256)
        z = self.draw(len(obs) * draws, rng)
        flat = self.integrate(obs.repeat_interleave(draws, dim=0), z, steps, method)
        return flat.view(len(obs), draws, self.cfg.horizon, 2)
