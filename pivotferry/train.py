"""Deterministic episode split, correlated flow matching and recoverable training."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from torch import Tensor

from .artifacts import export, staging, write_json
from .config import Network, Schedule, manifest
from .data import DIGEST, Replay, Windows, sha256, windows
from .frames import reach
from .policy import Policy


def _batch(x: Windows, device: str) -> tuple[Tensor, ...]:
    return tuple(torch.as_tensor(a, device=device) for a in (x.observations, x.commands, x.valid))


def rate(s: Schedule, step: int) -> float:
    """One-indexed update, linear warmup followed by cosine cooling."""
    warm = max(1, min(400, s.steps // 10))
    if step <= warm:
        return s.lr * step / warm
    fraction = (step - warm) / (s.steps - warm)
    return s.lr * (0.1 + 0.45 * (1 + math.cos(math.pi * fraction)))


@torch.no_grad()
def validate(policy: Policy, data: tuple[Tensor, ...]) -> dict[str, float]:
    """Use the same validation noise every time. Sample error is not a success rate."""
    obs, _actions, mask = data
    rng = torch.Generator(device=obs.device).manual_seed(8271)
    scale = torch.as_tensor(reach(policy.cfg.horizon), device=obs.device)
    total = 0.0
    errors = []
    for start in range(0, len(obs), 256):
        x, y, m = (tensor[start : start + 256] for tensor in data)
        total += float(policy.objective(x, y, m, rng)) * int(m.sum())
        prediction = policy.sample(x, 1, rng, steps=6)[:, 0]
        errors.append(torch.linalg.vector_norm((y - prediction) * scale, dim=-1))
    err = torch.cat(errors)
    return {
        "loss": total / int(mask.sum()),
        "first_px": float(err[:, 0].mean()),
        "mean_px": float(err[mask].mean()),
    }


def fit(
    replay: Replay,
    run: Path,
    net: Network,
    schedule: Schedule,
    device: str = "cpu",
    resume: bool = False,
    stop_at: int | None = None,
) -> Policy:
    """A run directory belongs to one immutable recipe. An interruption is replayable.

    stop_at deliberately interrupts at an update boundary. It never changes the
    learning-rate horizon and is also useful for testing disaster recovery.
    """
    run.mkdir(parents=True, exist_ok=True)
    save = run / "resume.pt"
    if not resume and any(run.iterdir()):
        raise FileExistsError("run directory is not empty. Choose a fresh path or resume")
    if resume and not save.exists():
        raise FileNotFoundError("no resume.pt yet")
    end = schedule.steps if stop_at is None else stop_at
    if not 1 <= end <= schedule.steps:
        raise ValueError("stop_at must fall inside the schedule")
    training, holdout = replay.split(schedule)
    config = manifest(net, schedule)
    digest = hashlib.sha256()
    for array in (replay.state, replay.action, replay.ends):
        digest.update(str((array.shape, array.dtype)).encode("ascii"))
        digest.update(array.tobytes())
    config.update(
        {
            "content": digest.hexdigest(),
            "train_ids": training.tolist(),
            "validation_ids": holdout.tolist(),
            "device": device,
            "threads": torch.get_num_threads(),
            "torch": str(torch.__version__),
        }
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(schedule.seed)
        field = Policy(net).to(device)
    track = copy.deepcopy(field).eval().requires_grad_(False)
    optim = torch.optim.AdamW(field.parameters(), lr=schedule.lr, weight_decay=1e-4, foreach=True)
    rng = torch.Generator(device=device).manual_seed(schedule.seed + 1)
    history = []
    begin = 0
    if resume:
        # Only resume your own local runs. Distributed inference artifacts use SafeTensors.
        prior = torch.load(save, map_location="cpu", weights_only=True)
        if prior["config"] != config:
            raise ValueError("resume requires identical input, recipe and execution environment")
        field.load_state_dict(prior["field"])
        track.load_state_dict(prior["ema"])
        optim.load_state_dict(prior["optim"])
        rng.set_state(prior["rng"])
        begin = prior["step"]
        history = prior["history"]
        if begin >= end:
            raise ValueError(f"checkpoint is already at step {begin}")
    pool = _batch(windows(replay, training, net, schedule.mirror), device)
    val = _batch(windows(replay, holdout, net, False), device)
    write_json(run / "recipe.json", config)
    write_json(run / "curve.json", history)
    started = time.monotonic()
    for step in range(begin + 1, end + 1):
        indices = torch.randint(len(pool[0]), (schedule.batch,), device=device, generator=rng)
        batch = tuple(x.index_select(0, indices) for x in pool)
        lr = rate(schedule, step)
        optim.param_groups[0]["lr"] = lr
        optim.zero_grad(set_to_none=True)
        loss = field.objective(*batch, rng)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(field.parameters(), 5.0, error_if_nonfinite=True)
        optim.step()
        with torch.no_grad():
            alpha = max(0.005, 2 / (step + 1))
            for out, param in zip(track.parameters(), field.parameters(), strict=True):
                out.lerp_(param, alpha)
        if step % 250 == 0 or step == end:
            print(
                f"step {step}/{schedule.steps}  loss {float(loss.detach()):.5f}  "
                f"grad {float(norm):.3f}  {time.monotonic() - started:.1f}s",
                flush=True,
            )
        if step % schedule.save_every == 0 or step == end:
            score = {"step": step, "rate": lr, **validate(track, val)}
            history.append(score)
            print(json.dumps(score), flush=True)
            checkpoint = run / f"policy-{step:06d}.safetensors"
            export(track, checkpoint, step)
            with staging(save) as temp:
                torch.save(
                    {
                        "config": config,
                        "field": field.state_dict(),
                        "ema": track.state_dict(),
                        "step": step,
                        "optim": optim.state_dict(),
                        "rng": rng.get_state(),
                        "history": history,
                    },
                    temp,
                )
            write_json(run / "curve.json", history)
            write_json(
                run / "latest.json",
                {"step": step, "name": checkpoint.name, "sha256": sha256(checkpoint)},
            )
    return track


def train_archive(
    archive: Path,
    run: Path,
    net: Network,
    schedule: Schedule,
    device: str = "cpu",
    resume: bool = False,
) -> Policy:
    replay = Replay.load(archive)
    model = fit(replay, run, net, schedule, device, resume)
    write_json(
        run / "source.json",
        {"sha256": DIGEST, "episodes": len(replay.ends), "frames": len(replay.state)},
    )
    return model
