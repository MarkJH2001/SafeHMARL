"""Controller checkpoints, symmetry and the constrained PPO step."""

import hashlib
import json

import jax.numpy as jnp
import numpy as np
import optax
import pytest

from safehmarl.control.learning import TrainingStep, prepare_batch, update
from safehmarl.control.qppo import decode, load_policy, qppo_mean
from safehmarl.paths import resource_root
from safehmarl.simulation.execution import load_execution
from safehmarl.simulation.rollout import _active_lanes


def observations():
    obs = np.random.default_rng(41).normal(size=(8, 3, 44)).astype(np.float32)
    obs[..., 12] = np.linalg.norm(obs[..., 6:9], axis=-1)
    return obs


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("qppo", [0.304622, 0.692267, -0.300033, -0.066686, 0.002139, -0.032347]),
        ("mappo", [-0.004018, -0.063975, -0.268135, -0.135068, 0.029102, -0.160329]),
        ("ippo", [-0.187323, 0.087820, -0.134769, -0.406181, -0.288128, -0.135327]),
    ],
)
def test_deployment_actions(name, expected):
    root = resource_root() / "checkpoints/controller"
    entry = json.loads((root / "index.json").read_text())[name]
    assert hashlib.sha256((root / entry["file"]).read_bytes()).hexdigest() == entry["sha256"]
    policy, weights = load_policy(name)
    obs = jnp.asarray(observations())
    actions = decode(obs, policy(weights, obs))
    # First command from the corresponding archived evaluation actor.
    np.testing.assert_allclose(actions[0, 0], expected, atol=2e-6)
    assert np.max(np.linalg.norm(actions[..., :3], axis=-1)) <= 1.000001
    assert np.max(np.abs(actions[..., 3:])) <= 1.0


def test_qppo_equivariance():
    _, weights = load_policy("qppo")
    obs = observations()
    obs[..., 17:21] = [1, 0, 0, 0]
    rotated = obs.copy()
    # Rotate the station frame by 90 degrees around z and translate the origin.
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], np.float32)
    for start in (0, 3, 6, 35, 38):
        rotated[..., start : start + 3] = obs[..., start : start + 3] @ rotation.T
    rotated[..., :3] += [8.0, -5.0, 1.0]
    rotated[..., 17:21] = np.sqrt(0.5) * np.array([1, 0, 0, 1])
    old = qppo_mean(weights, jnp.asarray(obs))
    new = qppo_mean(weights, jnp.asarray(rotated))
    np.testing.assert_allclose(old, new, atol=3e-6)
    expected = np.asarray(decode(obs, old)[..., :3]) @ rotation.T
    np.testing.assert_allclose(decode(rotated, new)[..., :3], expected, atol=3e-6)


def test_collision_only_keeps_the_joint_filter_and_guidance():
    with load_execution(controller="qppo", pointing_hocbf=False) as execution:
        env = execution.env
        assert env._joint_filter is not None
        assert env.pointing_guidance_enabled
        assert not env.pointing_cbf_enabled


def test_returns_exclude_inactive_samples_and_charge_terminal_costs_once():
    obs = np.zeros((1, 3, 1, 1, 44), dtype=np.float32)
    z = obs[..., :6]
    valid = np.array([True, False, True]).reshape(1, 3, 1, 1)
    task = np.array([1.0, 2.0, 3.0]).reshape(1, 3, 1)
    sample = TrainingStep(obs, z, z, valid, task, np.zeros_like(task))
    metrics = {
        "done": np.array([True]),
        "safe_success": np.array([False]),
        "steps": np.array([3]),
        "duration_s": np.array([0.75]),
        "translation_correction_rms_m_s2": np.array([0.01]),
        "rotation_correction_rms_n_m": np.array([0.02]),
    }
    result = {"option_records": {"lowlevel": sample}, "final_metrics": metrics}
    *_, advantage = prepare_batch(result, 0.25)
    expected = (np.array([6.0, 3.0]) - (960.0 - 0.75) - 0.9 - 1.1) / 100.0
    np.testing.assert_allclose(advantage, expected, rtol=1e-6)


def test_continuation_counts_unfinished_missions_in_lane_order():
    done = jnp.array([False, True, False, False])
    steps = jnp.array([4, 2, 4, 4])
    mask = _active_lanes(done, steps, 16)
    np.testing.assert_array_equal(mask, [True, False, True, False])
    assert not _active_lanes(done, steps + mask, 16).any()
    np.testing.assert_array_equal(_active_lanes(done, steps, None), ~done)


def test_continuation_prefix_has_no_terminal_charge():
    obs = np.zeros((1, 2, 2, 1, 44), dtype=np.float32)
    z = obs[..., :6]
    valid = np.array([True, False, False, False]).reshape(1, 2, 2, 1)
    task = 3.0 * valid[..., 0]
    sample = TrainingStep(obs, z, z, valid, task, np.zeros_like(task))
    metrics = {
        "done": np.array([False, False]),
        "safe_success": np.array([False, False]),
        "steps": np.array([1, 0]),
        "duration_s": np.array([0.25, 0.0]),
        "translation_correction_rms_m_s2": np.ones(2),
        "rotation_correction_rms_n_m": np.ones(2),
    }
    result = {"option_records": {"lowlevel": sample}, "final_metrics": metrics}
    *_, advantage = prepare_batch(result, 0.25)
    np.testing.assert_allclose(advantage, [0.03])


def test_ppo_update_respects_kl_and_reloads(tmp_path):
    obs = jnp.asarray(observations().reshape(-1, 44))
    theta = jnp.zeros(29, jnp.float32)
    old = qppo_mean(theta, obs)
    latent = old.at[:, 0].add(0.1)
    samples = (obs, old, latent, jnp.ones(len(old), jnp.float32))
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(0.003))
    updated, _, accepted, kl = update(theta, optimizer.init(theta), optimizer, samples, 0.22)
    assert accepted > 0
    assert 0.0 < kl <= 0.025
    path = tmp_path / "actor.npz"
    np.savez(path, parameters=updated)
    _, restored = load_policy("qppo", path)
    np.testing.assert_array_equal(updated, restored)
    with pytest.raises(ValueError, match="rollout"):
        update(updated, optimizer.init(updated), optimizer, samples, 0.22)


def test_capture_time_starts_at_first_entry_and_requires_the_assigned_inspector():
    from safehmarl.simulation.rollout import _capture_timing

    target = jnp.zeros((2, 3))
    assigned = jnp.array([[0, 1]])
    # Inspector 0 enters, then leaves the visit radius before returning. Inspector 1
    # enters on the accepting step, with no delay.
    position = jnp.array([[[3.0, 0.0, 0.0], [4.0, 0.0, 0.0]]])
    no_visit = jnp.zeros((1, 2, 2), bool)
    age, _, count = _capture_timing(
        jnp.zeros_like(assigned), assigned, position, target, 4.0, no_visit
    )
    np.testing.assert_array_equal(age, [[1, 0]])
    np.testing.assert_array_equal(count, [0])
    accepted = jnp.eye(2, dtype=bool)[None]
    _, elapsed, count = _capture_timing(age, assigned, position * 2.0, target, 4.0, accepted)
    np.testing.assert_array_equal(elapsed, [2])
    np.testing.assert_array_equal(count, [2])
    _, elapsed, count = _capture_timing(age, assigned, position, target, 4.0, ~accepted)
    np.testing.assert_array_equal(elapsed, [0])
    np.testing.assert_array_equal(count, [0])
