"""Paired intervals over unseen starts, conditional on three fixed checkpoints.

Each resampled start carries its complete set of methods and training seeds.
Treating all outcomes from a single physical start as independent would
change the sampling unit and overstate how many initial states were tried.
"""

import csv
import json
from pathlib import Path

import numpy as np

TRAINING = (71, 131, 211)
ARMS = ("flow", "endpoint18", "brake", "mixed")
REGIMES = ("clean", "lag", "switch")
STARTS = tuple(range(9100, 9164))


def cube(root: Path) -> np.ndarray:
    """Return [start, regime, training, arm, metric], with no imputation."""
    values = np.full((len(STARTS), len(REGIMES), len(TRAINING), len(ARMS), 2), np.nan)
    for i, seed in enumerate(TRAINING):
        folder = root / f"seed-{seed}"
        policy = "flow" if seed == 71 else f"flow-{seed}"
        digest = json.loads((root / "training" / f"{policy}-latest.json").read_text())["sha256"]
        config = json.loads((folder / "summary.json").read_text())["recipe"]
        if config["models"]["flow"] != digest:
            raise ValueError("evaluation used a different policy")
        with (folder / "episodes.csv").open(encoding="utf8", newline="") as file:
            for row in csv.DictReader(file):
                idx = (
                    STARTS.index(int(row["seed"])),
                    REGIMES.index(row["regime"]),
                    i,
                    ARMS.index(row["arm"]),
                )
                if not np.isnan(values[idx]).all():
                    raise ValueError("repeated observation")
                values[idx] = int(row["success"]), int(row["steps"])
    if not np.isfinite(values).all():
        raise ValueError("incomplete grid")
    return values


def compare(values: np.ndarray, resamples: int = 10000) -> dict:
    indices = np.random.default_rng(219).integers(len(values), size=(resamples, len(values)))
    result = {}
    for r, regime in enumerate(REGIMES):
        table = values[:, r]
        means = table.mean(axis=1)
        deltas = {}
        for arm in ("brake", "mixed"):
            diff = means[:, ARMS.index(arm)] - means[:, ARMS.index("endpoint18")]
            sampled = diff[indices].mean(axis=1)
            deltas[arm] = {
                name: {
                    "estimate": float(diff[:, j].mean()),
                    "ci95": np.quantile(sampled[:, j], [0.025, 0.975]).tolist(),
                }
                for j, name in enumerate(("success", "steps"))
            }
        result[regime] = {
            "successes_by_training_seed": {
                str(seed): dict(
                    zip(ARMS, table[:, i, :, 0].sum(axis=0).astype(int).tolist(), strict=True)
                )
                for i, seed in enumerate(TRAINING)
            },
            "minus_endpoint18": deltas,
        }
    return {"number_of_starts": len(values), "replicates": resamples, "paired_by_start": result}


if __name__ == "__main__":
    evidence = Path(__file__).resolve().parents[1] / "evidence"
    print(json.dumps(compare(cube(evidence)), indent=2, allow_nan=False))
