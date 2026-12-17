import numpy as np
import pytest
import torch

from pivotferry.config import Network
from pivotferry.data import Replay
from pivotferry.policy import Policy


@pytest.fixture(scope="session", autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture
def policy():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(91)
        return Policy(Network(width=32, blocks=1, horizon=8)).eval()


@pytest.fixture
def observation():
    return np.array([110.0, 100.0, 187.0, 214.0, 0.37])


@pytest.fixture
def demo():
    r = np.random.default_rng(61)
    poses = r.uniform(60, 412, size=(36, 5)).astype(np.float32)
    poses[:, 4] %= np.float32(2 * np.pi)
    targets = poses[:, :2] + r.normal(size=(36, 2)).astype(np.float32)
    return Replay(poses, targets, np.array([1, 9, 26, 36]))
