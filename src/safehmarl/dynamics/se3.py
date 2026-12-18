"""JAX SE(3) rigid-body dynamics for a free-flying inspection spacecraft.

State conventions:
``pos`` and ``vel`` are world-frame translational state, while ``quat`` is body-to-world
``[w, x, y, z]`` and ``omega`` is body-frame angular velocity. The control input is a body-frame
wrench ``(force_body, torque_body)``.

This is the no-gravity/no-orbital-perturbation specialization of the SE(3) spacecraft dynamics
used in Kang2024: external gravity-gradient, J2, and disturbance terms are intentionally omitted
for close-proximity inspection training.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
from flax import struct


@dataclass(frozen=True)
class SE3RigidBodyParams:
    """Physical parameters for a diagonal-inertia free rigid body."""

    mass: float = 12.0
    diag_inertia: tuple[float, float, float] = (2.6, 11.2, 10.6)


@struct.dataclass
class SE3State:
    """Batched or single spacecraft SE(3) state."""

    pos: jnp.ndarray
    quat: jnp.ndarray
    vel: jnp.ndarray
    omega: jnp.ndarray


def quat_normalize(q: jnp.ndarray) -> jnp.ndarray:
    """Normalize quaternion(s) over the last axis."""
    q = jnp.asarray(q, dtype=jnp.float32)
    norm = jnp.linalg.norm(q, axis=-1, keepdims=True)
    return q / jnp.maximum(norm, 1e-8)


def quat_conjugate(q: jnp.ndarray) -> jnp.ndarray:
    """Quaternion conjugate for ``[w, x, y, z]`` convention."""
    q = jnp.asarray(q, dtype=jnp.float32)
    return q * jnp.asarray([1.0, -1.0, -1.0, -1.0], dtype=q.dtype)


def quat_multiply(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    """Hamilton product ``a ⊗ b`` for ``[w, x, y, z]`` quaternions."""
    a = jnp.asarray(a, dtype=jnp.float32)
    b = jnp.asarray(b, dtype=a.dtype)
    aw, ax, ay, az = jnp.moveaxis(a, -1, 0)
    bw, bx, by, bz = jnp.moveaxis(b, -1, 0)
    return jnp.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def quat_rotate(q: jnp.ndarray, v: jnp.ndarray) -> jnp.ndarray:
    """Rotate vector(s) ``v`` from body to world by quaternion(s) ``q``."""
    q = quat_normalize(q)
    v = jnp.asarray(v, dtype=q.dtype)
    u = q[..., 1:4]
    return v + 2.0 * jnp.cross(u, jnp.cross(u, v) + q[..., :1] * v)


def quat_rotate_inv(q: jnp.ndarray, v: jnp.ndarray) -> jnp.ndarray:
    """Rotate vector(s) ``v`` from world to body by quaternion(s) ``q``."""
    return quat_rotate(quat_conjugate(q), v)


def se3_acceleration(
    state: SE3State,
    force_body: jnp.ndarray,
    torque_body: jnp.ndarray,
    params: SE3RigidBodyParams | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return ``(linear_accel_world, angular_accel_body)`` under a body-frame wrench."""
    params = params or SE3RigidBodyParams()
    inertia = jnp.asarray(params.diag_inertia, dtype=state.pos.dtype)
    force_body = jnp.asarray(force_body, dtype=state.pos.dtype)
    torque_body = jnp.asarray(torque_body, dtype=state.pos.dtype)
    mass = jnp.asarray(params.mass, dtype=state.pos.dtype)
    accel_world = quat_rotate(state.quat, force_body) / mass
    angular_momentum = inertia * state.omega
    alpha_body = (torque_body - jnp.cross(state.omega, angular_momentum)) / inertia
    return accel_world, alpha_body
