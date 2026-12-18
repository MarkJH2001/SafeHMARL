"""Rigid-body integration with world-frame velocities and body-frame angular rates."""

from __future__ import annotations

import jax.numpy as jnp
from flax import struct

from safehmarl.dynamics.se3 import SE3RigidBodyParams, SE3State, quat_normalize


@struct.dataclass
class SE3LieState:
    """Batched or single spacecraft SE(3) state with world-frame translational velocity."""

    pos: jnp.ndarray
    rot: jnp.ndarray
    vel: jnp.ndarray
    omega: jnp.ndarray


def hat(vec: jnp.ndarray) -> jnp.ndarray:
    """Return the ``so(3)`` skew matrix for vector(s) on the last axis."""
    vec = jnp.asarray(vec)
    mat = jnp.zeros(vec.shape[:-1] + (3, 3), dtype=vec.dtype)
    mat = mat.at[..., 0, 1].set(-vec[..., 2])
    mat = mat.at[..., 0, 2].set(vec[..., 1])
    mat = mat.at[..., 1, 0].set(vec[..., 2])
    mat = mat.at[..., 1, 2].set(-vec[..., 0])
    mat = mat.at[..., 2, 0].set(-vec[..., 1])
    mat = mat.at[..., 2, 1].set(vec[..., 0])
    return mat


def so3_exp(phi: jnp.ndarray) -> jnp.ndarray:
    """Exponential map from rotation vector(s) to ``SO(3)`` matrix/matrices."""
    phi = jnp.asarray(phi)
    theta2 = jnp.sum(phi * phi, axis=-1)
    theta = jnp.sqrt(theta2)
    theta_safe = jnp.maximum(theta, 1e-8)
    theta2_safe = jnp.maximum(theta2, 1e-8)

    small = theta2 < 1e-8
    a_taylor = 1.0 - theta2 / 6.0 + theta2 * theta2 / 120.0
    b_taylor = 0.5 - theta2 / 24.0 + theta2 * theta2 / 720.0
    a = jnp.where(small, a_taylor, jnp.sin(theta) / theta_safe)
    b = jnp.where(small, b_taylor, (1.0 - jnp.cos(theta)) / theta2_safe)

    skew = hat(phi)
    eye = jnp.broadcast_to(jnp.eye(3, dtype=phi.dtype), skew.shape)
    skew2 = jnp.einsum("...ij,...jk->...ik", skew, skew)
    return eye + a[..., None, None] * skew + b[..., None, None] * skew2


def quat_to_rot(quat: jnp.ndarray) -> jnp.ndarray:
    """Convert ``[w, x, y, z]`` body-to-world quaternion(s) to rotation matrix."""
    quat = quat_normalize(quat)
    w, x, y, z = jnp.moveaxis(quat, -1, 0)
    row0 = jnp.stack(
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        axis=-1,
    )
    row1 = jnp.stack(
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        axis=-1,
    )
    row2 = jnp.stack(
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
        axis=-1,
    )
    return jnp.stack([row0, row1, row2], axis=-2)


def rot_to_quat(rot: jnp.ndarray) -> jnp.ndarray:
    """Convert body-to-world rotation matrix/matrices to ``[w, x, y, z]`` quaternions."""
    rot = jnp.asarray(rot)
    m00, m01, m02 = rot[..., 0, 0], rot[..., 0, 1], rot[..., 0, 2]
    m10, m11, m12 = rot[..., 1, 0], rot[..., 1, 1], rot[..., 1, 2]
    m20, m21, m22 = rot[..., 2, 0], rot[..., 2, 1], rot[..., 2, 2]
    eps = jnp.asarray(1e-8, dtype=rot.dtype)

    trace = m00 + m11 + m22
    s_trace = 2.0 * jnp.sqrt(jnp.maximum(trace + 1.0, eps))
    q_trace = jnp.stack(
        [
            0.25 * s_trace,
            (m21 - m12) / s_trace,
            (m02 - m20) / s_trace,
            (m10 - m01) / s_trace,
        ],
        axis=-1,
    )

    s_x = 2.0 * jnp.sqrt(jnp.maximum(1.0 + m00 - m11 - m22, eps))
    q_x = jnp.stack(
        [
            (m21 - m12) / s_x,
            0.25 * s_x,
            (m01 + m10) / s_x,
            (m02 + m20) / s_x,
        ],
        axis=-1,
    )

    s_y = 2.0 * jnp.sqrt(jnp.maximum(1.0 + m11 - m00 - m22, eps))
    q_y = jnp.stack(
        [
            (m02 - m20) / s_y,
            (m01 + m10) / s_y,
            0.25 * s_y,
            (m12 + m21) / s_y,
        ],
        axis=-1,
    )

    s_z = 2.0 * jnp.sqrt(jnp.maximum(1.0 + m22 - m00 - m11, eps))
    q_z = jnp.stack(
        [
            (m10 - m01) / s_z,
            (m02 + m20) / s_z,
            (m12 + m21) / s_z,
            0.25 * s_z,
        ],
        axis=-1,
    )

    quat = jnp.where(
        (trace > 0.0)[..., None],
        q_trace,
        jnp.where(
            ((m00 > m11) & (m00 > m22))[..., None],
            q_x,
            jnp.where((m11 > m22)[..., None], q_y, q_z),
        ),
    )
    quat = quat_normalize(quat)
    return jnp.where(quat[..., :1] < 0.0, -quat, quat)


def se3_lie_acceleration(
    state: SE3LieState,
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
    accel_world = jnp.einsum("...ij,...j->...i", state.rot, force_body) / mass
    angular_momentum = inertia * state.omega
    alpha_body = (torque_body - jnp.cross(state.omega, angular_momentum)) / inertia
    return accel_world, alpha_body


def integrate_se3_lie_euler(
    state: SE3LieState,
    force_body: jnp.ndarray,
    torque_body: jnp.ndarray,
    dt: float,
    params: SE3RigidBodyParams | None = None,
    max_omega: float | None = None,
) -> SE3LieState:
    """Semi-implicit Euler step with exact ``SO(3)`` exponential-map attitude update."""
    accel_world, alpha_body = se3_lie_acceleration(state, force_body, torque_body, params)
    dt = jnp.asarray(dt, dtype=state.pos.dtype)
    vel = state.vel + accel_world * dt
    pos = state.pos + vel * dt
    omega = state.omega + alpha_body * dt
    if max_omega is not None:
        omega_norm = jnp.linalg.norm(omega, axis=-1, keepdims=True)
        omega_scale = jnp.minimum(
            1.0,
            jnp.asarray(max_omega, dtype=omega.dtype)
            / jnp.maximum(omega_norm, jnp.asarray(1e-8, dtype=omega.dtype)),
        )
        omega = omega * omega_scale
    rot_delta = so3_exp(omega * dt)
    rot = jnp.einsum("...ij,...jk->...ik", state.rot, rot_delta)
    return SE3LieState(pos=pos, rot=rot, vel=vel, omega=omega)


def se3_state_to_lie(state: SE3State) -> SE3LieState:
    """Convert the existing quaternion state container to a Lie-state container."""
    return SE3LieState(pos=state.pos, rot=quat_to_rot(state.quat), vel=state.vel, omega=state.omega)


def se3_lie_state_to_quat(state: SE3LieState) -> SE3State:
    """Convert a Lie-state container back to the existing quaternion state container."""
    return SE3State(pos=state.pos, quat=rot_to_quat(state.rot), vel=state.vel, omega=state.omega)
