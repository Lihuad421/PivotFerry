"""Atomic model export. Public policies are tensor-only, never pickled modules."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .config import Network
from .policy import Policy


@contextmanager
def staging(target: Path) -> Iterator[Path]:
    """Put the temporary on the destination filesystem so replace is atomic."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        yield path
        os.replace(path, target)
    finally:
        path.unlink(missing_ok=True)


def write_json(path: Path, obj: object) -> None:
    with staging(path) as working:
        working.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def export(policy: Policy, path: Path, step: int) -> None:
    meta = {
        "contract": "pivotferry/1",
        "network": json.dumps(asdict(policy.cfg)),
        "step": str(step),
    }
    weights = {key: value.detach().cpu().contiguous() for key, value in policy.state_dict().items()}
    if any(not x.isfinite().all().item() for x in weights.values()):
        raise FloatingPointError("refusing to persist non-finite parameters")
    with staging(path) as work:
        save_file(weights, work, metadata=meta)


def load(path: Path, device: str = "cpu") -> Policy:
    if path.stat().st_size > 512 * 1024**2:
        raise ValueError("file exceeds policy size limit")
    with safe_open(path, framework="pt", device="cpu") as handle:
        meta = handle.metadata() or {}
    if meta.get("contract") != "pivotferry/1":
        raise ValueError("unrecognized policy contract")
    cfg = Network(**json.loads(meta["network"]))
    with torch.random.fork_rng(devices=[]):
        policy = Policy(cfg)
    tensors = load_file(path, device="cpu")
    if any(not x.isfinite().all().item() for x in tensors.values()):
        raise ValueError("non-finite model")
    policy.load_state_dict(tensors, strict=True)
    return policy.eval().to(device)
