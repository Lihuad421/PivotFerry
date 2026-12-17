"""Read the published PushT replay without extracting untrusted zip members."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numcodecs
import numpy as np
import requests

from .config import Network, Schedule
from .frames import F, encode_actions, features, reflect_state, reflect_xy

URL = "https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip"
DIGEST = "63d52a114a3f010861f0181309d165b7d69133ccae426ece2fc94caed147bdf9"
SIZE = 30_988_725
ROOT = "pusht/pusht_cchi_v7_replay.zarr/"


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fetch(root: Path) -> Path:
    """Never overwrite a user's corrupt or different archive."""
    root.mkdir(parents=True, exist_ok=True)
    target = root / "pusht.zip"
    if target.is_file():
        if sha256(target) != DIGEST:
            raise ValueError(f"wrong archive at {target}. Move it aside before retrying")
        return target
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as file:
        part = Path(file.name)
    try:
        with requests.get(URL, stream=True, timeout=(15, 90)) as response, part.open("wb") as out:
            response.raise_for_status()
            for block in response.iter_content(1 << 18):
                if out.tell() + len(block) > SIZE:
                    raise ValueError("archive exceeds pinned size")
                out.write(block)
        if sha256(part) != DIGEST:
            raise ValueError("download did not match published experiment")
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)
    return target


def _field(archive: ZipFile, name: str) -> np.ndarray:
    """Only the row-chunked Zarr V2 layout of the pinned archive is supported."""
    path = ROOT + name + "/"
    meta = json.loads(archive.read(path + ".zarray"))
    total, *tail = meta["shape"]
    rows, *columns = meta["chunks"]
    if columns != tail or meta["order"] != "C" or meta["filters"]:
        raise ValueError("unsupported chunk layout")
    codec = numcodecs.get_codec(meta["compressor"])
    suffix = ".0" * len(tail)
    data = np.empty(meta["shape"], dtype=meta["dtype"])
    for i, start in enumerate(range(0, total, rows)):
        raw = codec.decode(archive.read(f"{path}{i}{suffix}"))
        block = np.frombuffer(raw, dtype=data.dtype).reshape(meta["chunks"])
        data[start : start + rows] = block[: min(total - start, rows)]
    return data


@dataclass(frozen=True)
class Replay:
    state: F
    action: F
    ends: np.ndarray

    def __post_init__(self) -> None:
        n = len(self.state)
        if self.state.shape != (n, 5) or self.action.shape != (n, 2):
            raise ValueError("expected matching [N,5] states and [N,2] controls")
        if not np.isfinite(self.state).all() or not np.isfinite(self.action).all():
            raise ValueError("non-finite observation or action")
        if self.ends.ndim != 1 or self.ends.size == 0 or self.ends.dtype.kind not in "iu":
            raise ValueError("episode ends must be a nonempty integer vector")
        if self.ends[-1] != n or np.any(np.diff(self.ends.astype(np.int64), prepend=0) <= 0):
            raise ValueError("episode ends must increase strictly and cover the replay")

    @classmethod
    def load(cls, path: Path) -> Replay:
        if sha256(path) != DIGEST:
            raise ValueError("unrecognized PushT archive")
        with ZipFile(path) as archive:
            return cls(
                *(_field(archive, k) for k in ("data/state", "data/action", "meta/episode_ends"))
            )

    def split(self, schedule: Schedule) -> tuple[np.ndarray, np.ndarray]:
        order = np.random.default_rng(schedule.split_seed).permutation(len(self.ends))
        if len(order) <= schedule.validation:
            raise ValueError("no training episodes")
        return np.sort(order[schedule.validation :]), np.sort(order[: schedule.validation])


@dataclass(frozen=True)
class Windows:
    observations: F
    commands: F
    valid: np.ndarray
    episode: np.ndarray


def windows(replay: Replay, ids: np.ndarray, cfg: Network, mirror: bool) -> Windows:
    """Clamp history at reset and mask (do not train on) last-action padding."""
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids):
        raise ValueError("empty or invalid episode subset")
    if np.any(ids < 0) or np.any(ids >= len(replay.ends)) or len(np.unique(ids)) != len(ids):
        raise ValueError("invalid or overlapping episodes")
    starts = np.r_[0, replay.ends[:-1]]
    ep = np.repeat(ids, replay.ends[ids] - starts[ids])
    index = np.concatenate([np.arange(starts[i], replay.ends[i]) for i in ids])
    prev = replay.state[np.maximum(index - 1, starts[ep])]
    now = replay.state[index]
    steps = index[:, None] + np.arange(cfg.horizon)
    stop = replay.ends[ep, None]
    valid = steps < stop
    commands = replay.action[np.minimum(steps, stop - 1)]
    if mirror:
        prev = np.concatenate((prev, reflect_state(prev)))
        now = np.concatenate((now, reflect_state(now)))
        commands = np.concatenate((commands, reflect_xy(commands)))
        valid = np.tile(valid, (2, 1))
        ep = np.tile(ep, 2)
    return Windows(features(prev, now), encode_actions(now, commands, cfg.local_frame), valid, ep)
