from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest

from pivotferry.control import Driver
from pivotferry.planner import Control
from pivotferry.session import Backpressure, BadSequence, Sessions, UnknownSession

SINGLE = Control(mode="single", prefix=2, solver_steps=2)


def test_exactly_one_step_and_lost_reply(policy, observation):
    pool = Sessions(policy, SINGLE)
    key = pool.create(17)
    a = pool.step(key, 0, observation)
    b = pool.step(key, 0, observation.copy())
    assert a is b
    with pytest.raises(BadSequence):
        pool.step(key, 0, observation + 1.0)
    with pytest.raises(BadSequence):
        pool.step(key, 2, observation)
    c = pool.step(key, 1, observation)
    assert c.info.step == 2 and pool.stats()["committed"] == 2
    with pytest.raises(BadSequence):
        pool.step(key, 0, observation)


def test_ttl_reclaims_capacity_without_reviving_old_ids(policy, observation):
    clock = [2.0]
    s = Sessions(policy, SINGLE, capacity=1, ttl=10, clock=lambda: clock[0])
    k = s.create(44)
    with pytest.raises(Backpressure):
        s.create(45)
    clock[0] = 12.0
    k2 = s.create(46)
    assert k2 != k
    with pytest.raises(UnknownSession):
        s.step(k, 0, observation)
    s.close(k2)
    s.close(k2)
    assert s.stats()["expired"] == 1 and s.stats()["active"] == 0


def test_abort_preserves_generator_and_observer(monkeypatch, policy, observation):
    s = Sessions(policy, SINGLE)
    interrupted, reference = s.create(31), s.create(31)
    for tick in range(2):
        assert s.step(interrupted, tick, observation) == s.step(reference, tick, observation)
    original = Driver.act

    def fault(self, obs):
        original(self, obs)
        raise FloatingPointError("after sampling")

    with monkeypatch.context() as patch:
        patch.setattr(Driver, "act", fault)
        with pytest.raises(FloatingPointError):
            s.step(interrupted, 2, observation + 1)
    assert s.step(interrupted, 2, observation + 1) == s.step(reference, 2, observation + 1)
    assert s.stats()["aborted"] == 1 and s.stats()["in_flight"] == 0


def test_inflight_is_not_evicted_or_reentered(monkeypatch, policy, observation):
    started, finish = Event(), Event()
    original = Driver.act

    def blocked(self, obs):
        started.set()
        assert finish.wait(8)
        return original(self, obs)

    monkeypatch.setattr(Driver, "act", blocked)
    clock = [0.0]
    s = Sessions(policy, SINGLE, workers=1, ttl=5, clock=lambda: clock[0])
    a, b = s.create(22), s.create(21)
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(s.step, a, 0, observation)
        try:
            assert started.wait(4)
            with pytest.raises(Backpressure):
                s.step(a, 0, observation)
            with pytest.raises(Backpressure):
                s.step(b, 0, observation)
            with pytest.raises(Backpressure):
                s.close(a)
            clock[0] = 9.0
            assert s.stats()["active"] == 1
        finally:
            finish.set()
        assert future.result().tick == 0
    assert s.stats()["active"] == 1 and s.stats()["overload"] == 1


@pytest.mark.parametrize(
    "bad", [np.ones(4), [1, 2, np.nan, 4, 5], [1, 2, 3, 4, np.inf], [1, 2, 3, 4, 1e10]]
)
def test_do_not_commit_bad_observations(bad, policy):
    s = Sessions(policy, SINGLE)
    key = s.create(48)
    with pytest.raises(ValueError):
        s.step(key, 0, bad)
    assert s.stats().get("committed", 0) == 0


def test_http_contract(policy, observation):
    from fastapi.testclient import TestClient

    from pivotferry.api import app_for

    client = TestClient(app_for(Sessions(policy, SINGLE, capacity=1)))
    answer = client.post("/v1/episodes", json={"seed": 12})
    assert answer.status_code == 201
    assert client.post("/v1/episodes", json={"seed": 12}).status_code == 429
    route = "/v1/episodes/" + answer.json()["id"]
    body = {"tick": 0, "state": observation.tolist()}
    a = client.post(route + "/step", json=body)
    assert a.status_code == 200
    assert a.json() == client.post(route + "/step", json=body).json()
    assert client.post(route + "/step", json={**body, "tick": 2}).status_code == 409
    assert client.post(route + "/step", json={**body, "tick": False}).status_code == 422
    assert client.post(route + "/step", json={**body, "state": [4]}).status_code == 422
    assert client.get("/health").json()["retries"] == 1
    assert client.delete(route).status_code == 204
    assert client.post(route + "/step", json=body).status_code == 404
