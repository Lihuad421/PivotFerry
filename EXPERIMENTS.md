# Closed-loop experiments

## Protocol

The primary comparison fixes the trained flow and changes how its outputs are selected and interrupted. A second study changes training and leaves the single-draw controller fixed. A replication uses new environment starts with three separately trained flow models.

All arms receive the initial state from `gym_pusht/PushT-v0` with `obs_type="state"`. One proposal generator per episode is seeded with the start number plus 895. The random stream consumed subsequently depends on the number of paths and replans. Pairing refers to the same initial state and command-channel schedule. Within a start, the [runner](pivotferry/study.py) shuffles the order of arms and regimes. Success is the environment's terminal success bit, with a maximum of 300 steps. Step averages count timeouts at 300. A high peak reward alone is insufficient.

The [channel](pivotferry/rollout.py) applies $(1-r)u_t + r h_{t-1}$ to the benchmark. The initial filtered target is the starting tool position.

| Regime | True retention by tick |
| --- | --- |
| `clean` | Zero |
| `lag` | 0.55 |
| `switch` | For phase `tick % 90`, 0.08 at 0–23 and 75–89, 0.64 at 24–74 except 46–47 when both issued commands are dropped |

The observer grid excludes 0.55, 0.08, 0.64 and 1. The controller receives measured states and remembers its issued commands. Goal geometry and servo gains are known. Results address a particular two-dimensional simulator with a kinematic tool. These trials offer no estimate of field reliability.

## 1. Does the trajectory model matter?

[Learning study](evidence/learning/summary.json) · [episode outcomes](evidence/learning/episodes.csv) · [curves and splits](evidence/training)

Each model trains for 20,000 updates with the same episode partition. Evaluation uses a single path at each planning boundary and executes up to eight commands. The four models have the same parameter count. Their validation loss functions and inference costs differ.

| Policy | Mean sampled target error, px | Clean successes / 128 | Mean episode steps |
| --- | ---: | ---: | ---: |
| Direct regression `bc` | 31.79 | 53 | 253.67 |
| Uncorrelated source `white` | 31.94 | 25 | 281.27 |
| World-axis residual `world` | **29.67** | 60 | **243.10** |
| Object-axis residual `flow` | 30.15 | **64** | 246.66 |

A lower displacement error on demonstration windows can coexist with fewer successes. This is one training seed per recipe. The validation metric samples a single trajectory using six Euler steps. Rollouts use eight. Comparison of flow and direct regression also changes stochasticity and compute.

## 2. Does stopping survive a stronger comparison?

[Controller study](evidence/contact/summary.json) · [episode outcomes](evidence/contact/episodes.csv) · [all planning times](evidence/contact/latencies.csv)

Each row uses the same seed-71 weights on starts 7300–7427. Values are successes out of 128 per column. The 3,840 episodes include 128 `flow`/`clean` conditions also evaluated in the 512-episode learning study. Do not count those repeats as independent starts.

| Rule | Clean | Lag | Switch | Switch mean steps |
| --- | ---: | ---: | ---: | ---: |
| Single draw | 64 | 59 | 52 | 258.21 |
| Medoid of ten | 89 | 74 | 82 | 229.51 |
| Endpoint of ten | 121 | 101 | 108 | 198.87 |
| Endpoint of eighteen | 119 | 112 | 109 | 182.41 |
| Stop scoring, retention fixed to zero | 119 | 116 | 115 | 180.20 |
| Stop scoring, no interruptions | 122 | 110 | 113 | 173.56 |
| Stop scoring, no extra hold ticks | 120 | 113 | 114 | 175.10 |
| Stop scoring `brake` | 122 | 118 | 113 | 170.68 |
| Invert every draw | 121 | 116 | 118 | 166.43 |
| Invert some draws `mixed` | 123 | 116 | 119 | 165.48 |

Many of the gains over a single proposal are already present with endpoint ranking. Endpoint-18 makes the same number of space initializations per plan as `brake`. Both monitor predicted poses. Compute and interruption rates can differ.

| Paired difference, `brake` minus `endpoint18` | Gained / lost | Success difference, percentage points | Episode step difference |
| --- | ---: | ---: | ---: |
| Clean | 9 / 6 | +2.34 [−3.13, +8.59] | −11.03 [−24.34, +2.21] |
| Lag | 12 / 6 | +4.69 [−1.56, +10.94] | −24.43 [−37.14, −11.59] |
| Switch | 17 / 13 | +3.13 [−5.47, +11.72] | −11.73 [−26.31, +3.09] |

Intervals use [4,000 paired bootstrap resamples](pivotferry/analysis.py) of start numbers, percentile endpoints and seed 313. Each individual success rate also has a Wilson interval in the summary. No multiplicity correction is applied. The strongest evidence in this comparison concerns episode length under constant lag. The intervals for the success differences all include zero. Even the extra hold ticks have a mixed effect across regimes.

## 3. How much work is spent planning?

These are measurements under `lag` from the primary study. Each planning call includes the observer update if present, the neural policy, physics search and command selection. The timer excludes environment stepping, logging and ticks where a queued action is simply issued. Timing percentiles pool calls across episodes.

| Arm | Plans per episode | Interruptions per episode | Simulated ticks per plan | Latency p50 / p95, ms |
| --- | ---: | ---: | ---: | ---: |
| `flow` | 32.12 | 0 | 0 | 5.09 / 11.53 |
| `endpoint18` | 24.94 | 1.56 | 288.0 | 32.32 / 56.20 |
| `fixed` | 51.73 | 39.62 | 214.1 | 26.54 / 47.94 |
| `brake` | 24.02 | 1.53 | 259.3 | 29.90 / 53.46 |

The fixed model retains a reasonable success count but repeatedly loses its forecast and has to replan. The observer reduces the mean interrupt count substantially in this setting. Evaluation sets Torch to one CPU thread. Training used three. [Machine and packages](evidence/environment.json) refer to a shared Windows laptop. Timing includes outliers above 100 ms. The experiment provides no deadline guarantee.

## 4. New starts and new training seeds

Each cell gives successes out of 64 for training seeds 71, 131 and 211, in that order. Starts 9100–9163 are disjoint from the controller and learning studies. Training seeds change initialization, window sampling and flow noise while the episode split, task and controller settings stay fixed. The study adds 2,304 rollouts. See the full tables for [71](evidence/seed-71), [131](evidence/seed-131) and [211](evidence/seed-211).

| Arm | Clean | Lag | Switch |
| --- | --- | --- | --- |
| Single draw | 39 / 34 / 29 | 32 / 37 / 28 | 28 / 24 / 30 |
| Endpoint-18 | 64 / 61 / 61 | 56 / 58 / 58 | 58 / 58 / 56 |
| Stop scoring | 62 / 61 / 62 | 60 / 57 / 55 | 53 / 55 / 59 |
| Mixed compensation | 62 / 61 / 62 | 63 / 60 / 61 | 58 / 55 / 54 |

[Replication analysis](tools/replication.py) averages each paired difference across the three models for each start. It resamples **64 whole starts** 10,000 times with seed 219. All policies and training seeds for a start move together. The intervals describe start variation conditional on these three trained models. Three seeds provide little information on the population of possible training runs.

Under constant lag, the main stop rule ties the endpoint baseline on successes after aggregation. Its mean difference is −7.42 steps [−20.81, +5.90]. The larger reduction in the original study did not clearly replicate. The mixed rule gains 6.25 success percentage points [+1.56, +10.94] and uses 26.17 fewer steps [15.40, 37.05] on these same lag trials. Under changing lag both stop variants finish 2.60 percentage points below endpoint-18 in aggregate. Under clean actuation both use about 17 fewer steps while giving up one success across 192 runs. The effect of compensation merits a separate test with unseen disturbance distributions. No universal ordering follows from these comparisons.

## 5. Inspect a failure

~~~bash
python tools/restore.py
pivotferry replay --model models/flow/policy-020000.safetensors --arms endpoint18 brake --regime switch --seed 7304 --out failure.html --trace failure.json
~~~

On this recorded condition `endpoint18` succeeded in 139 steps. `brake` ran to the 300-step cap with peak reward 0.916 and final reward 0.880. It planned 49 times and interrupted 16 times. Inspect the selected cuts, disagreement and actual poses near the end. The planner ranks relative costs. A short, stable predicted motion can still leave a persistent pose error. This deliberately selected failure and the development example in the README illustrate behavior. Neither establishes frequency on its own.

## 6. Rebuild and audit

Install from a checkout as described in the [README](README.md). The following commands use POSIX shell loops. Run each study in its own destination. The SQLite journal resumes at completed episode boundaries with the same recipe, model digest and software versions.

~~~bash
pivotferry data
for recipe in bc white world flow; do
  pivotferry --threads 3 train --recipe "$recipe" --out "runs/models/$recipe"
done
pivotferry study --models runs/models --out runs/learning --arms bc flow white world --regimes clean
pivotferry study --models runs/models --out runs/contact
pivotferry study --models runs/models --out runs/replication/71 --arms flow endpoint18 brake mixed --first 9100 --count 64
for init in 131 211; do
  pivotferry --threads 3 train --recipe flow --seed "$init" --out "runs/models-$init/flow"
  pivotferry study --models "runs/models-$init" --out "runs/replication/$init" --arms flow endpoint18 brake mixed --first 9100 --count 64
done
~~~

Verify published summaries without training or simulation.

~~~bash
for subset in learning contact seed-71 seed-131 seed-211; do
  pivotferry audit "evidence/$subset"
done
python tools/replication.py
python tools/figure.py
~~~

The audit checks coverage of the episode grid, call counts, timings and ranges and rebuilds summary statistics from the two portable tables. It cannot independently certify the origin of those records. For an independent replay of the primary controller run `python tools/restore.py`, then use `pivotferry study --models models --out runs/recheck` with the published policy. Small changes in physics versions or floating-point kernels can alter a contact and all future decisions.
