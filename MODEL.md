# PivotFerry model card

## Artifact and use

The primary [EMA policy](models/flow/layers) is a 953,376-parameter FP32 action flow trained from random initialization. Its SHA-256 is `3879e05988da934950b3b38bf6f0e1d29d9b38767b7d1ffca7f1ff9d852a173d`. The file contains inference tensors, the architecture and a format tag. The physics planner and the actuator estimator run outside the network. A single draw from the network has a different success rate from the complete controller.

## Offline recovery

From the checkout, run `python tools/restore.py` with Python 3.11 or later. This writes `models/flow/policy-020000.safetensors` (3,817,760 bytes) after verifying the digest above. Repeat runs accept the same file and refuse to replace different local weights. Use `--check` for a read-only check or `--out` to specify a path on a filesystem supporting hard links.

The checked-in decimal JSON arrays make individual rows available for inspection with no ML runtime. [header.json](models/flow/layers/header.json) describes the shapes, offsets and exact metadata. [small.json](models/flow/layers/small.json) holds the vectors, smaller matrices and two buffers. The other matrices follow their state-dict names. Each modulation matrix is stored as its shift and gate halves in forward-pass order. [The assembler](tools/restore.py) rounds back to little-endian FP32, reconstructs the aligned header and compares the entire result with the training digest. This trades extra checkout space for readable values. No optimizer, demonstration frames or serialized Python objects are required.

~~~python
from pathlib import Path
import numpy as np
from pivotferry.artifacts import load
from pivotferry.control import Driver
from pivotferry.planner import Control

policy = load(Path("models/flow/policy-020000.safetensors"))
driver = Driver(policy, Control(), seed=1336)
# Replace this example with the initial observation from a PushT simulation.
state = np.array([90.0, 180.0, 215.0, 240.0, 0.2])
command, decision = driver.act(state)
print(command, decision.reason, decision.cut)
~~~

Use a fresh driver for every reset. The input is an ordered sequence of observations at 10 Hz in a 512-unit square. Each observation consists of the tool centre, the T's upper edge centre and its orientation in radians. Commands are 2D position setpoints, expressed in the same units. There is no image encoder, natural language input or cross-task interface.

## How the policy was trained

| Property | Value |
| --- | --- |
| Data | [Official PushT replay](https://diffusion-policy.cs.columbia.edu/data/training/), `pusht.zip`, 206 demonstrations, 25,650 frames |
| Train | 180 episodes, 22,768 frames, plus their mirrored versions |
| Validation | 26 complete episodes, 2,882 frames, no mirroring |
| Partition | NumPy permutation with seed 914, first 26 episodes reserved, [IDs and recipe](evidence/training/flow-recipe.json) |
| Condition | 36 causal features from the last two states, plus time and eight sine/cosine pairs |
| Architecture | Width 256, three gated residual blocks, output 16 × 2 components |
| Source | AR(1) Gaussian, correlation 0.85, unit marginal variance per coordinate |
| Optimization | 20,000 updates, seed 71, 256 windows per update with replacement, AdamW, weight decay 0.0001, global gradient norm clipped to 5 |
| Schedule | 400-update warmup to 0.0004 then cosine decay to 0.00004 |
| Averaging | New-parameter weight `max(0.005, 2 / (step + 1))` |
| Selection | Final averaged parameters at update 20,000, [curve](evidence/training/flow-curve.json) saved every 2,000 updates |

The [pinned archive hash](evidence/training/source.json) is checked before loading. Training examples begin at every decision point in the selected episodes, so longer demonstrations have greater influence. The terminal action pads short windows and the loss masks the padded targets. Reflection about the goal axis preserves this task. It would be wrong for many asymmetric objects.

## Evaluation and cautions

The recorded validation mean command displacement from a single six-step Euler sample is 30.15 pixels across valid targets. The first action's mean error is 7.42 pixels. The closed-loop experiments use **eight** integration steps. Both a reference controller with a single proposal and a physics-ranked controller use exactly the same learned artifact. See [paired experiments](EXPERIMENTS.md) for outcomes, interruptions and inference time.

Model behavior is tied to the training table, goal, state convention and action rate. The perturbations concern the command channel. Camera noise, sensor failures, slippery surfaces, different masses, moving obstacles and real hardware were outside the study. Geometry-assisted selection can exploit accurate simulator assumptions. A small prediction error near a contact transition can change all later actions.

## Rebuilding

~~~bash
pivotferry data
pivotferry --threads 3 train --recipe flow --out runs/models/flow
pivotferry replay --model runs/models/flow/policy-020000.safetensors --seed 441 --regime switch --out replay.html
~~~

Use `--resume` with identical inputs and arguments after an interrupted run. Only restore `resume.pt` from your own trusted training directory. The inference artifact is SafeTensors. Exact file bytes after retraining can vary with serialization order, numerical libraries and hardware. The digest above identifies the evaluated file.

The project uses the [Diffusion Policy](https://arxiv.org/abs/2303.04137) training data under its providers' terms. Only locally trained model parameters, configuration and evaluation results accompany the implementation. The source replay and its images stay with the data provider. Check upstream terms for your intended use.
