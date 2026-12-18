"""Shared spacecraft actors and the body-frame action decoder."""

import itertools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from safehmarl.paths import resource_root

OBS_SCALE = (
    [20] * 3
    + [0.8] * 3
    + [18] * 10
    + [1] * 5
    + [0.3] * 3
    + [12] * 3
    + [0.8] * 3
    + [12, 1, 5, 12, 4]
    + [18] * 3
    + [1] * 3
    + [0.8, 0.8, 12]
)
DENSE_SIZES = (44, 128, 128, 6)
DENSE_WIDTH = sum((i + 1) * j for i, j in itertools.pairwise(DENSE_SIZES))


def _norm(x):
    return jnp.sqrt(jnp.maximum(jnp.sum(x * x, axis=-1, keepdims=True), 1e-12))


def _rotate(q, vector):
    u = q[..., 1:]
    return vector + 2 * jnp.cross(u, jnp.cross(u, vector) + q[..., :1] * vector)


def _attitude(obs):
    q = obs[..., 17:21]
    return q / _norm(q)


def _to_body(q, vector):
    return _rotate(q * jnp.array([1, -1, -1, -1], q.dtype), vector)


def qppo_mean(theta, obs):
    """Latent body acceleration and torque for one or more 44-channel observations."""
    q = _attitude(obs)
    distance = obs[..., 12:13]
    direction = _to_body(q, obs[..., 6:9]) / jnp.maximum(distance, 1e-6)
    velocity = _to_body(q, obs[..., 3:6])
    omega = obs[..., 21:24]
    closing = obs[..., 41:42]
    radial = closing * direction

    clearance = obs[..., 34:35]
    obstruction = jnp.clip((0.4 - clearance) / 2, 0, 1)
    offset = obs[..., 38:41] * jnp.clip(1.2 - clearance, 0, 6)
    detour = _to_body(q, obs[..., 35:38] + offset)
    detour = detour / _norm(detour)
    detour -= jnp.sum(detour * direction, axis=-1, keepdims=True) * direction

    near = jnp.clip((12 - distance) / 10, 0, 1)
    one = jnp.ones_like(distance)
    features = jnp.concatenate((one, near, obstruction, jnp.tanh(closing)), axis=-1)
    axes = jnp.stack((direction, radial, velocity - radial, obstruction * detour), axis=-2)
    weights = features @ theta[:16].reshape(4, 4).T
    acceleration = jnp.sum(weights[..., None] * axes, axis=-2)
    # The transport and line-of-sight terms are last in the saved coefficient vector.
    acceleration += (features @ theta[22:26, None]) * (jnp.cross(omega, velocity) / 0.35)

    sight = obs[..., 13:16]
    ray = sight / _norm(sight)
    cross = jnp.cross(jnp.array([0.0, 0.0, 1.0], dtype=obs.dtype), ray)
    tilt = cross / _norm(cross) * jnp.arctan2(_norm(cross), ray[..., 2:3])
    sight_rate = -jnp.cross(ray, velocity) / jnp.maximum(_norm(sight), 1) / 0.3
    features = jnp.concatenate((one, near, 1 - ray[..., 2:3]), axis=-1)
    weights = features @ theta[16:22].reshape(2, 3).T
    torque = weights[..., :1] * tilt + weights[..., 1:] * (omega / 0.3)
    torque += (features @ theta[26:29, None]) * sight_rate
    return jnp.concatenate((acceleration, 0.35 * torque), axis=-1)


def dense_mean(theta, obs):
    """MAPPO and IPPO use the same decentralized actor architecture."""
    x = jnp.clip(obs / jnp.asarray(OBS_SCALE, dtype=obs.dtype), -5, 5)
    start = 0
    for width, out in itertools.pairwise(DENSE_SIZES):
        end = start + width * out
        kernel = theta[start:end].reshape(width, out)
        x = jnp.matmul(x, kernel, precision=jax.lax.Precision.HIGHEST) + theta[end : end + out]
        start = end + out
        if out != 6:
            x = jnp.tanh(x)
    return jnp.concatenate((_to_body(_attitude(obs), x[..., :3]), x[..., 3:]), axis=-1)


def decode(obs, latent):
    """Saturate the acceleration radially and the body torque componentwise."""
    acceleration = latent[..., :3]
    length = _norm(acceleration)
    bounded = acceleration * (jnp.tanh(length) / length)
    return jnp.concatenate((_rotate(_attitude(obs), bounded), jnp.tanh(latent[..., 3:])), axis=-1)


def load_policy(name, checkpoint=None):
    """Load the selected actor. A custom QPPO checkpoint may store just the 29 weights."""
    actors = {"qppo": qppo_mean, "mappo": dense_mean, "ippo": dense_mean}
    if name not in actors:
        raise ValueError(f"Unknown controller {name!r}")
    path = (
        Path(checkpoint)
        if checkpoint
        else resource_root() / "checkpoints/controller" / f"{name}.npz"
    )
    with np.load(path, allow_pickle=False) as archive:
        weights = archive["parameters"]
    if name == "qppo" and weights.shape == (1668,):
        # The training archive packs a method id, prior, actor, then unused padding.
        if np.any(weights[:30]) or np.any(weights[59:]):
            raise ValueError("Invalid QPPO parameter layout")
        weights = weights[30:59]
    expected = 29 if name == "qppo" else DENSE_WIDTH
    if weights.shape != (expected,) or not np.isfinite(weights).all():
        raise ValueError(f"Expected {expected} finite weights for {name}")
    return actors[name], jnp.asarray(weights, jnp.float32)
