import json

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from pivotferry.artifacts import export, load, staging
from pivotferry.config import Network, Schedule
from pivotferry.frames import OBS_DIM
from pivotferry.policy import Policy, noise_root
from pivotferry.train import fit, rate


@pytest.mark.parametrize("rho", [0.0, 0.5, 0.85, 0.99])
def test_gaussian_prior_has_intended_lag_structure(rho):
    factor = noise_root(16, rho)
    delta = np.abs(np.arange(16)[None] - np.arange(16)[:, None])
    np.testing.assert_allclose((factor @ factor.T).numpy(), rho**delta, atol=2e-6)


@pytest.mark.parametrize("method", ["euler", "midpoint"])
def test_integrator_solves_constant_field(policy, method, monkeypatch):
    x = torch.randn((4, OBS_DIM))
    z = torch.ones((4, 8, 2))
    monkeypatch.setattr(policy, "forward", lambda state, y, t: 3 * torch.ones_like(y))
    out = policy.integrate(x, z, 7, method)
    torch.testing.assert_close(out, 4 * z)


def test_masked_targets_do_not_enter_regression_error():
    model = Policy(Network(mode="bc", horizon=3, width=32, blocks=1))
    x = torch.zeros((2, OBS_DIM))
    rng = torch.Generator()
    a = torch.rand((2, 3, 2))
    valid = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
    loss = model.objective(x, a, valid, rng)
    a[:, 2] = 1e5
    assert loss == model.objective(x, a, valid, rng)
    samples = model.sample(x, 3, rng)
    torch.testing.assert_close(samples[:, 0], samples[:, 2])


def test_resume_is_exact_including_validation_and_ema(tmp_path, demo, policy):
    recipe = Schedule(steps=8, batch=7, validation=1, save_every=4)
    one = fit(demo, tmp_path / "one", policy.cfg, recipe)
    fit(demo, tmp_path / "resumed", policy.cfg, recipe, stop_at=4)
    two = fit(demo, tmp_path / "resumed", policy.cfg, recipe, resume=True)
    for key, value in one.state_dict().items():
        assert torch.equal(value, two.state_dict()[key]), key

    def curve(run):
        return json.loads((tmp_path / run / "curve.json").read_text())

    assert curve("one") == curve("resumed")
    original = demo.action[0, 0]
    demo.action[0, 0] = original + 0.2
    with pytest.raises(ValueError, match="identical"):
        fit(demo, tmp_path / "resumed", policy.cfg, recipe, resume=True)


def test_schedule_not_truncated_on_restart():
    recipe = Schedule(steps=5000)
    assert rate(recipe, 400) == pytest.approx(recipe.lr)
    assert rate(recipe, 5000) == pytest.approx(0.1 * recipe.lr)


def test_safetensor_roundtrip_without_global_rng(tmp_path, policy):
    file = tmp_path / "model.safetensors"
    export(policy, file, step=42)
    before = torch.get_rng_state()
    restored = load(file)
    assert torch.equal(before, torch.get_rng_state())
    assert not restored.training
    assert restored.cfg == policy.cfg
    for a, b in zip(policy.parameters(), restored.parameters(), strict=True):
        assert torch.equal(a, b)


def test_invalid_or_partial_artifact_does_not_replace_good_one(tmp_path, policy):
    path = tmp_path / "existing"
    path.write_bytes(b"old")
    with pytest.raises(RuntimeError), staging(path) as staged:
        staged.write_bytes(b"still downloading")
        raise RuntimeError("cancelled")
    assert path.read_bytes() == b"old"
    with torch.no_grad():
        next(policy.parameters()).fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        export(policy, path, 0)
    assert path.read_bytes() == b"old"
    save_file({"not_a_policy": torch.zeros(1)}, path)
    with pytest.raises(ValueError, match="contract"):
        load(path)
