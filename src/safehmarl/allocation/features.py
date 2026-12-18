"""Assignment observations and progress residual for inspection options."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from safehmarl.dynamics import quat_rotate, quat_rotate_inv
from safehmarl.safety.geometry import safe_norm
from safehmarl.safety.shield import station_clearance

EPS = 1e-6


def resolve_execution_goals(
    state,
    assignment,
    viewpoints,
    surface_points,
):
    """Retain valid assigned goals and hold pose for invalid assignments."""
    clipped = jnp.clip(assignment, 0, viewpoints.shape[0] - 1)
    assigned_active = jnp.take_along_axis(state.active_targets, clipped, axis=-1)
    track_target = (assignment >= 0) & assigned_active
    sensor_axis = quat_rotate(
        state.quat,
        jnp.broadcast_to(
            jnp.array([0.0, 0.0, 1.0], dtype=state.pos.dtype),
            state.pos.shape,
        ),
    )
    assigned_viewpoints = jnp.where(
        track_target[..., None],
        viewpoints[clipped],
        state.pos,
    )
    assigned_surface_points = jnp.where(
        track_target[..., None],
        surface_points[clipped],
        state.pos + sensor_axis,
    )
    return assigned_viewpoints, assigned_surface_points


def inspection_skill_residual(
    state,
    assignment,
    viewpoints,
    surface_points,
    *,
    visit_radius: float,
    visit_alignment: float,
    visit_max_speed: float,
    visit_max_omega: float,
):
    """Return a dimensionless residual for the complete inspection skill predicate.

    Outside the viewpoint ball, the residual is a normalized distance larger than one. Inside
    the ball, it is the largest normalized violation of pointing, speed, and angular-rate visit
    conditions. This ordering lets one scalar track progress before and after viewpoint arrival.
    """
    clipped = jnp.clip(assignment, 0, viewpoints.shape[0] - 1)
    valid = assignment >= 0
    assigned_viewpoints = viewpoints[clipped]
    assigned_surfaces = surface_points[clipped]
    viewpoint_distance = safe_norm(state.pos - assigned_viewpoints, axis=-1)

    sensor_axis = quat_rotate(
        state.quat,
        jnp.broadcast_to(
            jnp.array([0.0, 0.0, 1.0], dtype=state.pos.dtype),
            state.pos.shape,
        ),
    )
    surface_direction = (assigned_surfaces - state.pos) / safe_norm(
        assigned_surfaces - state.pos,
        axis=-1,
        keepdims=True,
    )
    alignment = jnp.sum(sensor_axis * surface_direction, axis=-1)
    pointing_violation = jnp.clip(
        (float(visit_alignment) - alignment) / max(1.0 + float(visit_alignment), 1.0e-6),
        0.0,
        1.0,
    )
    speed_violation = jnp.clip(
        safe_norm(state.vel, axis=-1) / max(float(visit_max_speed), 1.0e-6) - 1.0,
        0.0,
        1.0,
    )
    omega_violation = jnp.clip(
        safe_norm(state.omega, axis=-1) / max(float(visit_max_omega), 1.0e-6) - 1.0,
        0.0,
        1.0,
    )
    inspection_quality = jnp.maximum(
        pointing_violation,
        jnp.maximum(speed_violation, omega_violation),
    )
    distance_residual = 1.0 + jnp.maximum(
        viewpoint_distance - float(visit_radius),
        0.0,
    ) / max(float(visit_radius), 1.0e-6)
    residual = jnp.where(
        viewpoint_distance > float(visit_radius), distance_residual, inspection_quality
    )
    return jnp.where(valid, residual, 0.0)


def se3_allocator_features(
    pos,
    quat,
    vel,
    omega,
    visited,
    viewpoints,
    targets,
    surface_points,
    station_shield,
    *,
    current_assignment,
    current_assignment_age,
    max_speed: float,
    max_omega: float,
    path_samples: int = 9,
    clearance_scale: float = 10.0,
):
    """Build the 22 geometric and assignment channels of each inspector–target edge."""
    rel_view = viewpoints[None, None, :, :] - pos[:, :, None, :]
    rel_target = targets[None, None, :, :] - pos[:, :, None, :]
    view_dist = safe_norm(rel_view, axis=-1, keepdims=True)
    target_dist = safe_norm(rel_target, axis=-1, keepdims=True)
    coverage = jnp.mean(visited.astype(pos.dtype), axis=-1)

    surface_rel_world = surface_points[None, None, :, :] - pos[:, :, None, :]
    quat_edges = jnp.broadcast_to(quat[:, :, None, :], surface_rel_world.shape[:-1] + (4,))
    surface_rel_body = quat_rotate_inv(quat_edges, surface_rel_world)
    surface_directions_body = surface_rel_body / safe_norm(surface_rel_body, axis=-1, keepdims=True)

    fractions = jnp.linspace(0.0, 1.0, path_samples, dtype=pos.dtype)
    path = pos[:, :, None, None, :] + fractions[None, None, None, :, None] * rel_view[..., None, :]
    clearance = station_clearance(path.reshape((-1, 3)), station_shield).reshape(path.shape[:-1])
    min_clearance = jnp.min(clearance, axis=-1)
    normalized_clearance = jnp.clip(min_clearance / max(clearance_scale, EPS), -1.0, 1.0)

    target_count = viewpoints.shape[0]
    assignment = jax.nn.one_hot(
        jnp.clip(current_assignment, 0, target_count - 1), target_count, dtype=pos.dtype
    )
    assignment *= (current_assignment >= 0)[..., None].astype(pos.dtype)
    velocity = vel / max(max_speed, EPS)
    angular_rate = omega / max(max_omega, EPS)

    return jnp.concatenate(
        [
            rel_view,
            rel_target,
            view_dist,
            target_dist,
            jnp.broadcast_to(visited[:, None, :, None].astype(pos.dtype), view_dist.shape),
            jnp.broadcast_to(coverage[:, None, None, None], view_dist.shape),
            jnp.broadcast_to(velocity[:, :, None, :], rel_view.shape),
            jnp.broadcast_to(angular_rate[:, :, None, :], rel_view.shape),
            surface_directions_body,
            normalized_clearance[..., None],
            assignment[..., None],
            jnp.broadcast_to(current_assignment_age[:, :, None, None], view_dist.shape),
        ],
        axis=-1,
    )
