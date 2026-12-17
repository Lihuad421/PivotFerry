from contextlib import closing
from itertools import pairwise

import numpy as np
import pytest

from pivotferry.actuator import Observer, propagate
from pivotferry.control import Driver, discrepancy
from pivotferry.frames import wrap
from pivotferry.planner import Control, choose, support
from pivotferry.rollout import Channel, make_env, rollout
from pivotferry.shadow import Shadow


@pytest.mark.parametrize("retention", [0.0, 0.24, 0.48, 0.72])
def test_identification_recovers_known_servo_without_hidden_velocities(retention):
    rng = np.random.default_rng(313)
    position = np.array([200.0, 300.0])
    velocity = np.zeros(2)
    target = position.copy()
    bank = Observer(position)
    for _ in range(24):
        command = rng.uniform(100.0, 400.0, 2)
        target = retention * target + (1.0 - retention) * command
        position, velocity = propagate(position, velocity, target)
        bank.update(command, position)
    best = bank.hypotheses()[0]
    assert best.retention == retention
    np.testing.assert_allclose(best.speed, velocity, atol=1e-6)
    assert sum(m.mass for m in bank.hypotheses()) == pytest.approx(1.0)


def test_bounded_inverse_solves_scalar_least_squares(observation):
    bank = Observer(observation[:2], (0.5,))
    wants = np.array([[[120.0, 100.0], [123.0, 102.0]]])
    adjusted = bank.compensate(wants, penalty=0.0)
    np.testing.assert_allclose(adjusted, [[[130.0, 100.0], [126.0, 104.0]]])
    before = bank.targets.copy()
    extreme = bank.compensate(wants, penalty=0.0, limit=1.0)
    assert np.max(np.linalg.norm(extreme - wants, axis=-1)) <= 1.000001
    np.testing.assert_array_equal(before, bank.targets)


def test_switch_outage_holds_exactly_two_commands():
    channel = Channel("switch", np.array([1.0, 1.0]))
    out = np.stack([channel.apply(np.array([i, i])) for i in range(52)])
    assert out[44, 0] < out[45, 0] == out[46, 0] == out[47, 0] < out[48, 0]


def test_shadow_follows_nominal_servo_and_isolation():
    with closing(make_env()) as env:
        state, _ = env.reset(seed=460)
        commands = np.linspace(state[:2], state[2:4], 12)
        body = Observer(state[:2], (0.0,)).hypotheses()[0]
        prediction = Shadow(state, state, body).run(commands).states
        actual = np.array([env.step(a)[0] for a in commands])
    np.testing.assert_allclose(actual[:, :2], prediction[:, :2], atol=1e-4)
    assert np.linalg.norm(actual[-1, 2:4] - actual[0, 2:4]) > 1.0
    assert abs(wrap(actual[-1, 4] - prediction[-1, 4])) < 0.05
    other = Shadow(state, state, body).run(commands[::-1], 3)
    assert other.reached == 12 and len(other.states) == 15
    np.testing.assert_allclose(Shadow(state, state, body).run(commands).states, prediction)


def test_shadow_call_budget_depends_on_prefix_cut(observation):
    bank = Observer(observation[:2])
    x = np.random.default_rng(4).uniform(60.0, 340.0, (10, 16, 2))
    plan = choose(observation, observation, x, bank.hypotheses(), Control())
    assert 1 <= len(plan.commands) <= 8
    assert plan.trials == 18
    assert 160 <= plan.simulated_ticks <= 282
    assert plan.expected.shape == (len(plan.commands), 5)
    np.testing.assert_array_equal(plan.commands, x[plan.index, : len(plan.commands)])


def test_medoid_is_from_the_batch_never_a_mode_average(observation):
    x = np.repeat(np.array([[200.0, 100.0], [202.0, 100.0], [0.0, 100.0]])[:, None], 8, axis=1)
    assert support(x).argmin() == 0
    plan = choose(observation, observation, x, [], Control(mode="medoid"))
    np.testing.assert_array_equal(plan.commands, x[0])


def test_pose_alarm_ignores_angle_wrap(observation):
    jump = observation.copy()
    jump[4] += 2 * np.pi
    assert discrepancy(observation, jump) < 1e-5


def test_monitor_replans_before_boundary(policy, observation):
    config = Control(mode="endpoint", draws=2, prefix=4)
    driver = Driver(policy, config, seed=73)
    driver.act(observation)
    shifted = observation.copy()
    shifted[2] += 100
    _, info = driver.act(shifted)
    assert info.planned and info.reason == "innovation" and info.step == 1


def test_episode_replay_is_seeded_and_has_causal_log(policy):
    with closing(make_env()) as env:
        cfg = Control(mode="brake", draws=2, finalists=1, solver_steps=2)
        a, x = rollout(env, policy, cfg, 37, "switch", limit=8, log=True)
        b, y = rollout(env, policy, cfg, 37, "switch", limit=8, log=True)
    assert x == y and a.peak == b.peak
    assert a.steps == len(x)
    assert a.shadows == a.decisions * 6
    assert all(cur["after"] == nxt["before"] for cur, nxt in pairwise(x))
