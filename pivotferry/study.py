"""A paired, restartable closed-loop benchmark with explicit experiment identity."""

from __future__ import annotations

import csv
import json
import platform
import random
import sqlite3
from contextlib import closing
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import torch

from .analysis import aggregate, flat, paired
from .artifacts import load, staging, write_json
from .config import bounded_int
from .data import sha256
from .planner import Control
from .rollout import REGIMES, Episode, make_env, rollout

# The endpoint-18 control spends the same 18 world initialisations per plan
# as the full controller. Count simulated ticks too: cut lengths can differ.
ARMS = {
    "bc": ("bc", Control(mode="single")),
    "white": ("white", Control(mode="single")),
    "world": ("world", Control(mode="single")),
    "flow": ("flow", Control(mode="single")),
    "medoid": ("flow", Control(mode="medoid")),
    "endpoint": ("flow", Control(mode="endpoint")),
    "endpoint18": ("flow", Control(mode="endpoint", draws=18)),
    "fixed": ("flow", Control(identify=False)),
    "mixed": ("flow", Control(inverse="mixed")),
    "all_inverse": ("flow", Control(inverse="all")),
    "no_monitor": ("flow", Control(monitor=False)),
    "no_dwell": ("flow", Control(dwell=0)),
    "brake": ("flow", Control()),
}


def plan_grid(
    arms: list[str], regimes: list[str], first: int, count: int
) -> list[tuple[str, str, int]]:
    bounded_int("first", first, 0, 2**31 - 1)
    bounded_int("count", count, 1, 10**6)
    if first + count > 2**31:
        raise ValueError("seed range too large")
    for group, accepted in ((arms, ARMS), (regimes, REGIMES)):
        if not group or len(set(group)) != len(group) or set(group) - set(accepted):
            raise ValueError(f"expected distinct members of {list(accepted)}")
    plan = []
    for seed in range(first, first + count):
        block = [(arm, regime, seed) for regime in regimes for arm in arms]
        random.Random(seed).shuffle(block)
        plan.extend(block)
    return plan


class Journal:
    """One committed row per complete episode. Accidental recipe reuse fails closed."""

    def __init__(self, db: sqlite3.Connection, identity: dict):
        self.db = db
        self.identity = json.dumps(identity, sort_keys=True, allow_nan=False)
        with self.db:
            self.db.execute("CREATE TABLE IF NOT EXISTS recipe (k INTEGER PRIMARY KEY, body TEXT)")
            self.db.execute("""CREATE TABLE IF NOT EXISTS episodes (
                arm TEXT, regime TEXT, seed INTEGER, body TEXT NOT NULL,
                PRIMARY KEY(arm,regime,seed))""")
            self.db.execute("INSERT OR IGNORE INTO recipe VALUES (1,?)", (self.identity,))
            if self.db.execute("SELECT body FROM recipe WHERE k=1").fetchone()[0] != self.identity:
                raise ValueError("result directory belongs to a different experiment")

    def get(self, arm: str, regime: str, seed: int) -> Episode | None:
        row = self.db.execute(
            "SELECT body FROM episodes WHERE arm=? AND regime=? AND seed=?", (arm, regime, seed)
        ).fetchone()
        if not row:
            return None
        ep = Episode(**json.loads(row[0]))
        if (ep.seed, ep.regime) != (seed, regime):
            raise ValueError("corrupt episode key")
        return ep

    def commit(self, arm: str, result: Episode) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO episodes VALUES (?,?,?,?)",
                (arm, result.regime, result.seed, json.dumps(asdict(result), allow_nan=False)),
            )


def _finish(folder: Path, recipe: dict, results: dict[str, dict[str, list[Episode]]]) -> dict:
    stats = {}
    rows = []
    for regime, arms in results.items():
        for arm, episodes in arms.items():
            rows.extend({"arm": arm, **flat(ep)} for ep in episodes)
        summary = {name: aggregate(eps) for name, eps in arms.items()}
        contrasts = {}
        if "brake" in arms:
            contrasts = {
                name: paired(eps, arms["brake"]) for name, eps in arms.items() if name != "brake"
            }
        stats[regime] = {"arms": summary, "brake_minus": contrasts}
    with (
        staging(folder / "episodes.csv") as path,
        path.open("w", newline="", encoding="utf-8") as file,
    ):
        writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    # Preserve one vector per episode. Matching latency percentiles from
    # totals alone would silently change the sampling unit to episodes.
    with (
        staging(folder / "latencies.csv") as path,
        path.open("w", newline="", encoding="utf8") as file,
    ):
        durations = csv.writer(file, lineterminator="\n")
        durations.writerow(["arm", "regime", "seed", "calls_ms"])
        for regime, arms in results.items():
            for name, episodes in arms.items():
                for ep in episodes:
                    durations.writerow((name, regime, ep.seed, " ".join(map(str, ep.calls_ms))))
    report = {"recipe": recipe, "results": stats}
    write_json(folder / "summary.json", report)
    return report


def study(
    files: dict[str, Path],
    folder: Path,
    arms: list[str],
    regimes: list[str],
    first: int,
    count: int,
    limit: int = 300,
) -> dict:
    plan = plan_grid(arms, regimes, first, count)
    bounded_int("limit", limit, 1, 300)
    required = sorted({ARMS[key][0] for key in arms})
    if set(required) - files.keys():
        raise ValueError(f"missing model files. Required: {required}")
    recipe = {
        "format": 1,
        "first": first,
        "count": count,
        "limit": limit,
        "regimes": regimes,
        "arms": {key: {"policy": ARMS[key][0], **asdict(ARMS[key][1])} for key in arms},
        "models": {k: sha256(files[k]) for k in required},
        "python": platform.python_version(),
        "system": platform.system(),
        "threads": torch.get_num_threads(),
        "dependencies": {
            k: version(k) for k in ("torch", "numpy", "pymunk", "gym-pusht", "gymnasium")
        },
    }
    models = {k: load(files[k]) for k in required}
    for name, policy in models.items():
        if policy.cfg.mode != ("bc" if name == "bc" else "flow"):
            raise ValueError(f"{name} policy family mismatch")
        if name == "white" and policy.cfg.correlation != 0:
            raise ValueError("white-noise ablation expects independent noise")
        if name == "world" and policy.cfg.local_frame:
            raise ValueError("world-coordinate ablation expects absolute axes")
    folder.mkdir(exist_ok=True, parents=True)
    results = {regime: {arm: [] for arm in arms} for regime in regimes}
    with closing(sqlite3.connect(folder / "study.sqlite3")) as connection:
        journal = Journal(connection, recipe)
        with closing(make_env()) as env:
            for i, (arm, regime, seed) in enumerate(plan, 1):
                episode = journal.get(arm, regime, seed)
                if episode is None:
                    name, control = ARMS[arm]
                    episode, _ = rollout(env, models[name], control, seed, regime, limit)
                    journal.commit(arm, episode)
                results[regime][arm].append(episode)
                if i % max(1, len(arms) * len(regimes)) == 0:
                    print(f"{i} of {len(plan)} completed, including seed {seed}", flush=True)
    return _finish(folder, recipe, results)
