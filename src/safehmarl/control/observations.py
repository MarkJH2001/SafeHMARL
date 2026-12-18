"""Goal conditioning for the decentralized controller observations."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from safehmarl.dynamics import quat_rotate, quat_rotate_inv
from safehmarl.safety.geometry import safe_norm


def _override_viewpoint_obs(
    env,
    obs,
    state,
    assigned_viewpoints,
    assigned_surface_points,
):
    """Replace SE(3) observation viewpoint and pointing fields with high-level goals."""
    viewpoint_rel_world = assigned_viewpoints - state.pos
    viewpoint_rel_body = quat_rotate_inv(state.quat, viewpoint_rel_world)
    viewpoint_dist = safe_norm(viewpoint_rel_world, axis=-1, keepdims=True)
    surface_rel_world = assigned_surface_points - state.pos
    surface_rel_body = quat_rotate_inv(state.quat, surface_rel_world)
    surface_dir = surface_rel_world / safe_norm(surface_rel_world, axis=-1, keepdims=True)
    sensor_axis = quat_rotate(
        state.quat,
        jnp.broadcast_to(jnp.array([0.0, 0.0, 1.0], dtype=state.pos.dtype), state.pos.shape),
    )
    surface_alignment = jnp.sum(sensor_axis * surface_dir, axis=-1, keepdims=True)
    obs = obs.at[:, :, 6:9].set(viewpoint_rel_world)
    obs = obs.at[:, :, 9:12].set(viewpoint_rel_body)
    obs = obs.at[:, :, 12:13].set(viewpoint_dist)
    obs = obs.at[:, :, 13:16].set(surface_rel_body)
    obs = obs.at[:, :, 16:17].set(surface_alignment)
    path_clearance, bottleneck_rel_world, path_normal_world = jax.vmap(
        env._station_path_features
    )(state.pos, assigned_viewpoints)
    constraint_features = jnp.concatenate(
        [
            path_clearance[..., None],
            bottleneck_rel_world,
            path_normal_world,
        ],
        axis=-1,
    )
    obs = obs.at[:, :, 34:41].set(constraint_features)
    goal_direction = viewpoint_rel_world / viewpoint_dist
    closing_speed = jnp.sum(state.vel * goal_direction, axis=-1, keepdims=True)
    speed_squared = jnp.sum(state.vel * state.vel, axis=-1, keepdims=True)
    tangential_speed = jnp.sqrt(jnp.maximum(speed_squared - closing_speed * closing_speed, 0.0))
    positive_closing_speed = jnp.maximum(closing_speed, 0.0)
    stopping_margin = (
        viewpoint_dist
        - env.visit_radius
        - positive_closing_speed * positive_closing_speed / (2.0 * env.max_accel)
    )
    goal_valid = (viewpoint_dist > 1.0e-6).astype(state.pos.dtype)
    braking_features = goal_valid * jnp.concatenate(
        [closing_speed, tangential_speed, stopping_margin],
        axis=-1,
    )
    return obs.at[:, :, -3:].set(braking_features)
