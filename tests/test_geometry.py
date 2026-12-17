import numpy as np
import pytest

from pivotferry.config import Network, Schedule
from pivotferry.data import Replay, windows
from pivotferry.frames import (
    GOAL,
    OBS_DIM,
    boundary,
    decode_actions,
    encode_actions,
    features,
    pose_error,
    pose_points,
    reflect_state,
    reflect_xy,
    wrap,
)


def test_goal_symmetry_and_involution(demo):
    mirror = reflect_state(demo.state.astype(float))
    np.testing.assert_allclose(reflect_state(mirror), demo.state, atol=1e-6)
    # The stem is fixed, but the crossbar's left and right ends exchange identities.
    expected = reflect_xy(pose_points(demo.state.astype(float)[:, 2:]))[:, [1, 0, 2]]
    np.testing.assert_allclose(pose_points(mirror[:, 2:]), expected, atol=1e-5)
    np.testing.assert_allclose(
        pose_error(mirror[:, 2:]), pose_error(demo.state.astype(float)[:, 2:])
    )
    assert pose_error(GOAL) == 0


def test_angle_seam_does_not_fake_spin(observation):
    past = observation.copy()
    past[4] = 2 * np.pi - 0.001
    observation[4] = 0.001
    reference = past.copy()
    reference[4] = -0.001
    np.testing.assert_allclose(features(past, observation), features(reference, observation))
    assert wrap(observation[4] - past[4]) == pytest.approx(0.002)


@pytest.mark.parametrize("local", [True, False])
def test_commands_are_reversible(local, demo):
    x = np.repeat(demo.action[:, None, :], 16, axis=1)
    code = encode_actions(demo.state, x, local)
    np.testing.assert_allclose(decode_actions(demo.state, code, local), x, atol=3e-5)
    # One observation can be paired with a batch of candidates.
    np.testing.assert_allclose(decode_actions(demo.state[0], code[:1], local), x[:1], atol=1e-5)


def test_face_distance_measures_tool_radius():
    _, d = boundary(np.array([[0, -15], [30, 80], [0, 135]], float))
    np.testing.assert_allclose(d.min(-1), 0.0)
    assert d.shape == (3, 8)


def test_split_uses_whole_episodes(demo):
    recipe = Schedule(validation=1)
    train, test = demo.split(recipe)
    s = windows(demo, train, Network(), True)
    v = windows(demo, test, Network(), False)
    assert not set(s.episode) & set(v.episode)
    assert len(s.observations) // 2 + len(v.commands) == 36
    assert s.observations.shape[1] == OBS_DIM


def test_one_step_episode_masks_padded_targets(demo):
    w = windows(demo, np.array([0, 1]), Network(horizon=3), False)
    assert w.valid[0].tolist() == [True, False, False]
    assert w.valid[1].tolist() == [True] * 3
    np.testing.assert_allclose(features(demo.state[1], demo.state[1]), w.observations[1], atol=1e-6)
    np.testing.assert_allclose(
        decode_actions(demo.state[0], w.commands[0]),
        np.repeat(demo.action[:1], 3, axis=0),
        atol=1e-5,
    )


@pytest.mark.parametrize("ends", [[0, 36], [7, 6, 36], [7, 35], [7.5, 36], []])
def test_corrupt_episode_offsets_are_rejected(ends, demo):
    with pytest.raises(ValueError):
        Replay(demo.state, demo.action, np.array(ends))
