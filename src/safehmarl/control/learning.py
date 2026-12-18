"""SE(3)-QPPO training on inspection rollouts with a fixed allocator."""

from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from safehmarl.simulation.rollout import make_matching_rollout

from .common import _reset_batch
from .qppo import _norm, _rotate, qppo_mean


class TrainingStep(NamedTuple):
    obs: object
    mean: object
    latent: object
    valid: object
    task: object
    cost: object


def empty_training_step(lanes, agents, channels):
    obs = jnp.zeros((lanes, agents, channels), jnp.float32)
    action = jnp.zeros((lanes, agents, 6), jnp.float32)
    valid = jnp.zeros((lanes, agents), bool)
    zero = jnp.zeros(lanes, jnp.float32)
    return TrainingStep(obs, action, action, valid, zero, zero)


def _potential(state, goals, surfaces, env, phase):
    distance = _norm(goals - state.pos)[..., 0]
    sight = surfaces - state.pos
    optical = _rotate(
        state.quat / _norm(state.quat),
        jnp.broadcast_to(jnp.array([0.0, 0.0, 1.0], dtype=sight.dtype), sight.shape),
    )
    alignment = jnp.sum(optical * (sight / _norm(sight)), axis=-1)
    near = jnp.exp(-distance / 3.0)
    speed_sq = jnp.sum(state.vel**2, axis=-1)
    spin_sq = jnp.sum(state.omega**2, axis=-1)
    value = (
        -12.0 * distance + (8.0 + 8.0 * near) * alignment - near * (6.0 * speed_sq + 12.0 * spin_sq)
    )
    if phase == "approach":
        return value, 0.0
    aligned = (0.5 * (1.0 + jnp.clip(alignment, -1.0, 1.0))) ** 2
    stable = jnp.exp(-0.5 * spin_sq / env.visit_max_omega**2)
    close = jnp.exp(-((jnp.maximum(distance - env.visit_radius, 0.0) / 3.0) ** 2))
    value += close * (55.0 * aligned + 30.0 * stable + 35.0 * aligned * stable)
    return value, close * 0.35 * aligned**2 * stable


def training_step(
    phase,
    env,
    state,
    next_state,
    goals,
    surfaces,
    obs,
    mean,
    latent,
    active,
    new_visits,
    reward,
    info,
):
    valid = active[:, None] & (info["control_active_per_agent"] > 0.5)
    visited = (new_visits & state.active_targets).sum(axis=1)
    fraction = visited / jnp.maximum(state.active_targets.sum(axis=1), 1)
    task = 1050.0 * fraction - env.dt + 4.0 * reward.mean(axis=1)
    if phase != "full":
        previous, _ = _potential(state, goals, surfaces, env, phase)
        current, service = _potential(next_state, goals, surfaces, env, phase)
        task += ((current - previous + env.dt * service) * valid).sum(axis=1)
    effort = info["control_integrals"]
    cost = 4.0 * effort[:, 0] + 1.3 * effort[:, 1]
    return TrainingStep(obs, mean, latent, valid, task.astype(jnp.float32) * active, cost * active)


def _value_features(obs, time, mean):
    def length(x):
        return np.linalg.norm(x, axis=-1)

    x = np.column_stack(
        (
            time / 600.0,
            obs[:, 12] / 18.0,
            obs[:, 41] / 0.8,
            obs[:, 42] / 0.8,
            obs[:, 16],
            length(obs[:, 21:24]) / 0.25,
            obs[:, 30] / 12.0,
            obs[:, 31],
            obs[:, 32] / 5.0,
            obs[:, 34] / 4.0,
            obs[:, 43] / 12.0,
            length(mean[:, :3]),
            length(mean[:, 3:]),
        )
    )
    x = np.clip(x, -4.0, 4.0)
    return np.column_stack((np.ones(len(x)), x, x**2, x[:, 3] * x[:, 9], x[:, 1] * x[:, 4]))


def _residual(features, returns, lane):
    """Fit task and cost baselines on other missions, keeping each lane in one fold."""
    folds = lane % 4
    if len(np.unique(folds)) == 1:
        return returns
    residual = np.empty_like(returns)
    for fold in np.unique(folds):
        held_out = folds == fold
        x = features[~held_out]
        penalty = np.eye(x.shape[1]) * (0.0004 * len(x))
        penalty[0, 0] = 0.0
        weights = np.linalg.solve(x.T @ x + penalty, x.T @ returns[~held_out])
        residual[held_out] = returns[held_out] - features[held_out] @ weights
    return residual


def prepare_batch(rollout, dt):
    """Build undiscounted advantages for active spacecraft at each policy step."""
    trace = rollout["option_records"]["lowlevel"]
    data = jax.tree.map(lambda x: np.asarray(x).reshape((-1,) + x.shape[2:]), trace)
    metrics = jax.device_get(rollout["final_metrics"])
    step, lane, _ = np.nonzero(data.valid)
    if not len(step):
        raise ValueError("No active assignments in the training batch")
    task, cost = data.task.astype(np.float64), data.cost.astype(np.float64)
    terminal = np.flatnonzero(metrics["done"] & (metrics["steps"] > 0))
    last = (metrics["steps"][terminal] - 1, terminal)
    task[last] -= ~metrics["safe_success"][terminal] * (960.0 - metrics["duration_s"][terminal])
    cost[last] += (
        90.0 * metrics["translation_correction_rms_m_s2"][terminal]
        + 55.0 * metrics["rotation_correction_rms_n_m"][terminal]
    )
    returns = np.column_stack(
        [np.cumsum(term[::-1], axis=0)[::-1][step, lane] for term in (task, cost)]
    )
    obs, old, latent = (x[data.valid] for x in (data.obs, data.mean, data.latent))
    residual = _residual(_value_features(obs, dt * step, old), returns, lane)
    advantage = (residual[:, 0] - residual[:, 1]) / 100.0
    return tuple(jnp.asarray(x, jnp.float32) for x in (obs, old, latent, advantage))


@jax.jit
def _objective(theta, batch, sigma):
    obs, old, latent, advantage = batch
    mean = qppo_mean(theta, obs)
    difference = ((latent - old) ** 2 - (latent - mean) ** 2) / sigma**2
    ratio = jnp.exp(jnp.clip(0.5 * difference.sum(axis=-1), -16.0, 16.0))
    loss = -jnp.minimum(ratio * advantage, jnp.clip(ratio, 0.8, 1.2) * advantage).mean()
    kl = 0.5 * jnp.sum(((mean - old) / sigma) ** 2, axis=-1).mean()
    return loss, kl


_gradient = jax.jit(jax.grad(lambda theta, batch, sigma: _objective(theta, batch, sigma)[0]))


def update(theta, state, optimizer, batch, sigma):
    """Backtrack each clipped PPO update against the original rollout distribution."""
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Exploration standard deviation must be positive")
    loss, kl = map(float, _objective(theta, batch, sigma))
    if not np.isfinite(loss) or not kl <= 1.0e-7:
        raise ValueError("The rollout does not match the current policy")
    accepted = 0
    for _ in range(8):
        step, moments = optimizer.update(_gradient(theta, batch, sigma), state, theta)
        for factor in (1.0, 0.5, 0.25, 0.125):
            proposed = theta + factor * step
            value, divergence = map(float, _objective(proposed, batch, sigma))
            if np.isfinite(value) and divergence <= 0.025 and value <= loss + 1.0e-5:
                theta, state, loss, kl = proposed, moments, value, divergence
                accepted += 1
                break
        else:
            break
    return theta, state, accepted, kl


def _capture_reset(env, state, key):
    """Draw near-viewpoint starts for half of the capture curriculum missions."""
    lanes = state.pos.shape[0]
    selector, draw = jax.random.split(jax.random.fold_in(key, 8028))
    order = jax.random.permutation(selector, lanes)
    selected = jnp.zeros(lanes, bool).at[order[: round(lanes / 2)]].set(True)
    assignment = jax.vmap(env._sample_geometry_assignment)(
        state.pos, state.visited, state.active_targets
    )
    candidate = jax.vmap(env._apply_terminal_reset_curriculum)(
        jax.random.split(draw, lanes), state.replace(assigned_target=assignment)
    )
    move = selected & jnp.any(jnp.abs(candidate.pos - state.pos) > 1.0e-6, axis=(1, 2))
    return state.replace(
        **{
            field: jnp.where(move[:, None, None], getattr(candidate, field), getattr(state, field))
            for field in ("pos", "vel", "omega")
        }
    )


def train(
    execution,
    policy_apply,
    allocator_params,
    *,
    seed,
    num_envs,
    rounds,
    output,
    resume=False,
    continuation_steps=0,
):
    """Train the actor, optionally followed by a fixed number of full-mission steps."""
    if execution.controller is not qppo_mean:
        raise ValueError("SE(3)-QPPO training requires the qppo controller")
    if num_envs < 1 or rounds < 1:
        raise ValueError("Both num_envs and rounds must be positive")
    if continuation_steps < 0:
        raise ValueError("continuation_steps must be nonnegative")
    env = execution.env
    theta = execution.controller_params if resume else jnp.zeros(29, jnp.float32)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    history = []
    phase = None

    @jax.jit
    def initialize(key, capture):
        reset, rollout = jax.random.split(key)
        _, initial = _reset_batch(env, jax.random.split(reset, num_envs))
        initial = jax.lax.cond(capture, lambda s: _capture_reset(env, s, key), lambda s: s, initial)
        return initial, rollout

    index = 0
    remaining = continuation_steps
    while index < rounds or remaining > 0:
        index += 1
        continuing = index > rounds
        if index == 1 or index == rounds + 1:
            rate = 0.0015 if resume or continuing else 0.003
            optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(rate))
            state = optimizer.init(theta)
        stage = (
            "full"
            if resume or continuing or index > 24
            else ("approach" if index <= 12 else "capture")
        )
        if phase != stage:
            phase = stage
            collect = make_matching_rollout(
                execution,
                policy_apply,
                num_envs=num_envs,
                training_phase=phase,
                rollout_options={"approach": 5, "capture": 12, "full": 38}[phase],
            )
        sigma = (
            0.13 if resume or continuing else 0.22 * (0.12 / 0.22) ** min(1.0, (index - 1) / 79.0)
        )
        master = seed + index
        if continuing:
            batch_index = index - rounds - 1
            master = 6_910_000 + (seed - 6_731_001) + batch_index
        initial, key = initialize(jax.random.PRNGKey(master), phase == "capture")
        with jax.default_matmul_precision("highest"):
            result = collect(
                allocator_params,
                key,
                deterministic=True,
                initial_state=initial,
                controller_params=theta,
                sigma=sigma,
                step_limit=remaining if continuing else None,
            )
            metrics = result["final_metrics"]
            live_steps = int(metrics["steps"].sum())
            if continuing:
                if not 0 < live_steps <= remaining:
                    raise ValueError("Unexpected number of continuation steps")
                remaining -= live_steps
            batch = prepare_batch(result, env.dt)
            theta, state, steps, kl = update(theta, state, optimizer, batch, sigma)
        history.append(
            {
                "round": index,
                "phase": "continuation" if continuing else phase,
                "sigma": sigma,
                "kl": kl,
                "accepted_ppo_updates": steps,
                "active_samples": len(batch[0]),
                "environment_steps": live_steps,
                "coverage": float(metrics["coverage"][metrics["steps"] > 0].mean()),
            }
        )
        with output.open("wb") as stream:
            np.savez(stream, parameters=np.asarray(theta))
    return history
