# How long should a push last?

A sampled 16-command trajectory can pass through a good contact state, overshoot it and end at a poor pose. Choosing its best observed intermediate pose is also risky. Momentum, the setpoint filter and the contact solver can undo recent progress. The design question here is whether a **short active hold after a proposed cut** gives a useful ranking signal under actuator uncertainty.

The controller consumes two five-number states and the previous issued command. It knows table geometry, task goal and nominal controller gains. The evaluator alone owns the actual command channel, task termination and rewards. The reconstruction still benefits from a shared physics engine and accurate prior knowledge of this particular task.

## One time step

~~~text
previous observation, last command ──────┐
                                        ▼
observation ──► update actuator hypotheses ──► prediction error > 6 px?
                                              │                  │
                                    yes / empty queue           no
                                              ▼                  │
                 action flow ──► 10 candidate paths              │
                                    │                            │
                     10 independent nominal rollouts            │
                                    ▼                            │
                   best cut of each path, retain 3               │
                                    │                            │
                 compare hold-now with cut-and-hold              │
                    under 2 actuator hypotheses                  │
                                    ▼                            │
                              queue ≤8 actions ─────────► issue 1 action
~~~

Each episode owns its own generator, history, current plan and observer. Inputs at reset are duplicated so no false motion is introduced. On every subsequent frame the observer consumes the **issued** target and measured tool position. A new plan starts on queue exhaustion or when the tool or any of three object landmarks disagrees with its prediction by more than six pixels. An early interruption discards the old queue. The vector field is only sampled at planning boundaries.

## 1. Generate the actions in a moving frame

The tool is a disc of radius 15. The object's reference is the top edge centre, with a local mass centre offset of (0, 45). State features include per-edge clearance kernels for all eight edges, residuals at three landmarks, local and world velocities, relative orientation and goal position. Angular differences wrap across ±π. [frames.py](pivotferry/frames.py) documents the coordinate conventions.

For the command at offset $j$ from the current tool position $p$, the training target is

$$
x_j = R(-\theta)(u_j-p)/(20+8j^{0.85}), \quad 0\le j<16.
$$

Sample a unit-marginal Gaussian process $z$ with independent axes and temporal correlation $0.85^{|i-j|}$. Given $t$ uniform on $[0,1]$, regress $x-z$ from $(1-t)z+tx$, the condition and $t$. Only valid target steps contribute to squared error. At inference, the controller integrates each path in eight Euler steps and maps the output back to the table. Midpoint integration is also available. The correlated source, fixed world axes and direct regression choices are isolated in the [learning controls](EXPERIMENTS.md).

## 2. Identify the actuator before scoring a path

Given issued command $u$, each retention hypothesis $r$ forms its own filtered setpoint $h'=rh+(1-r)u$. The inner servo uses semi-implicit Euler with substep $\delta=0.01$, proportional gain 100 and derivative gain 20. Define the matrix over ten substeps using a fixed setpoint.

$$
A=\begin{bmatrix}
1-100\delta^2 & \delta(1-20\delta)\\
-100\delta & 1-20\delta
\end{bmatrix}^{10},\qquad
\begin{bmatrix}p'-h'\\ v'\end{bmatrix}
=A\begin{bmatrix}p-h'\\v\end{bmatrix}.
$$

The [observer](pivotferry/actuator.py) tracks $r\in\{0,0.24,0.48,0.72\}$. It predicts first, scores Euclidean position innovation $e_r$ and then corrects hidden speed. For four candidates its normalized weights are proportional to

$$
(0.95 w_r + 0.05/4)\left(1+\frac{e_r^2}{3(1.5)^2}\right)^{-2}.
$$

Solving row one for the *previous* velocity from the measured next position and then applying row two recovers a speed estimate for the next tick. This order prevents fitting the same measurement before scoring it. Hypotheses keep separate internal targets. With a stationary tool these models can be indistinguishable. The weights are heuristic belief scores, with no calibration guarantee.

The optional `mixed` control converts every other candidate when the estimated retention exceeds 0.12 after the first plan. For nominal point $d$ it adds

$$
\Delta = \frac{\sum_r w_r(1-r)r(d-h_r)}
 {0.03+\sum_r w_r(1-r)^2}.
$$

This is the minimizer in $\Delta$ of expected squared next-setpoint error plus $0.03\|\Delta\|^2$ before clipping. The correction is capped at 28 pixels and targets are clipped to the workspace. All hypotheses propagate the same issued command through their own filters. The other half of the batch remains available if identification is poor.

## 3. Score a cut after a hold

[Shadow](pivotferry/shadow.py) creates a fresh Pymunk space for each rollout. It estimates the block centre velocity from consecutive poses including the change in the rotated mass-centre offset. Contact impulses from the evaluator, other proposals and earlier cycles are unavailable. Reconstructing velocities from two states loses within-tick information.

Let $E$ be the mean error of corresponding object landmarks from the goal. Cost $C$ adds 0.065 times the minimum distance from the tool surface to the object's edges, clipped to [0, 200]. This gives a gradient before first contact. Let $D_i$ be the mean distance of path $i$ to the proposal batch, averaged across all commands, including its own zero distance.

1. Simulate each full path under the most likely hypothesis. Choose the cut $k$ minimizing $C_{ik}+0.018D_i-0.9k/16$ on each path. Keep the three lowest-scoring paths with those cuts.
2. Under the two highest-weight hypotheses, compare commanding the current observed tool location now with running the selected prefix. In both cases issue the tool position at the resulting cut for three more ticks. Compute the per-hypothesis cost drop $g=C_{\rm now}-C_{\rm cut}$ after these holds.
3. With weights renormalized over the selected hypotheses, maximize

$$
0.76\,\mathbb{E}[g]+0.24\min(g)
-0.10|E_{\rm after}-E_{\rm before}|
-0.018 D_i + 0.04k.
$$

The absolute drift term uses the leading model. The first term rewards likely gains, the second penalizes a bad outcome under the other retained model. Coefficients and shortlist sizes are design choices. A reference that is constant across proposals cancels in ranking for the expectation, but its separate per-model values can change which model attains the minimum.

The hold is a **scoring experiment**. Only the first $\min(k,8)$ proposed actions enter the live queue. Even a negative best score selects a proposal. There is no hard stop, convergence proof or safety certificate. This distinction matters when interpreting a failure in which all three choices were poor.

## Cost and operational limits

Under the default configuration each plan creates $10+2+2\cdot3=18$ spaces and simulates $160+8+2\sum_{i=1}^3(k_i+3)$ ticks. At 10 servo substeps per tick, these costs dominate the network on many CPUs. [The study](pivotferry/study.py) records actual simulated ticks, counts and planning-call latency. Comparing the 18-draw endpoint baseline controls space initializations per plan only. A controller can use shorter simulations and replan more often.

The [single-process service](pivotferry/session.py) serializes each session, bounds work in flight and can replay the last committed response. A failed inference restores controller state and its random stream. Sessions are ephemeral. A restart loses them. Use only in local simulation. The service has no authentication, persistent state, real-time scheduling or hardware interlocks.

## References

- Lipman et al., [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747), for vector-field regression along conditional probability paths.
- Chi et al., [Diffusion Policy](https://arxiv.org/abs/2303.04137), for action sequences and receding-horizon control. See the [training data host](https://diffusion-policy.cs.columbia.edu/data/training/) and [gym-pusht](https://pypi.org/project/gym-pusht/).
- Nie et al., [PACE](https://arxiv.org/abs/2606.00537), study online execution boundaries using phase information in action speeds. This implementation evaluates predicted contact and residual drift after a candidate cut.
- Paiola et al., [Task Convergent Flow Matching for Generative Robotics](https://arxiv.org/abs/2611.22609), evaluate proposals with physics and convergence funnels. This implementation holds the learned proposal distribution fixed and scores finite, uncertain setpoint responses.

This repository's independent contribution is the particular observer, two-pass cut ranking with paired holds, interruption rule and associated comparisons. It makes no claim of introducing flow matching, simulation-based ranking or adaptive action horizons. There is no head-to-head evaluation against the cited papers.
