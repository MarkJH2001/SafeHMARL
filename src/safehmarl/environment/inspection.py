"""JAX environment for cooperative six degree of freedom spacecraft inspection."""

from __future__ import annotations

from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from safehmarl.dynamics import (
    SE3LieState,
    SE3RigidBodyParams,
    SE3State,
    integrate_se3_lie_euler,
    quat_normalize,
    quat_rotate,
    quat_rotate_inv,
    se3_acceleration,
    se3_lie_state_to_quat,
    se3_state_to_lie,
)
from safehmarl.environment.geometry import load_geometry
from safehmarl.environment.spaces import Box
from safehmarl.safety.attitude import SENSOR_AXIS_BODY, AttitudeShieldConfig
from safehmarl.safety.diagnostics import QPDiagnostics, empty_qp_diagnostics
from safehmarl.safety.geometry import min_pairwise_distance, safe_norm
from safehmarl.safety.shield import (
    INSPECTOR_SAT_BOUNDING_RADIUS,
    ShieldConfig,
    gateway_keepout_shield,
    inflate_shield_for_rigid_body,
    inflate_shield_for_sample_hold,
    raw_station_geometry_shield,
    station_clearance,
)
from safehmarl.safety.wrench import (
    build_wrench_cbf_filter,
    empty_wrench_barrier_costs,
)

GATEWAY_CENTER = jnp.array([2.0, 0.0, 0.0], dtype=jnp.float32)


def _default_se3_starts(n_agents: int) -> np.ndarray:
    """Distributed starts that remain outside the rigid-body inflated Gateway keepout."""
    anchors = np.array(
        [
            [-8.0, -16.0, 0.5],
            [3.5, 20.0, 1.0],
            [20.0, -10.0, 0.0],
            [-21.0, 7.0, -1.0],
            [8.0, 20.0, -1.0],
            [-6.5, -16.0, 2.5],
        ],
        dtype=np.float32,
    )
    if n_agents <= len(anchors):
        return anchors[:n_agents]
    extra_n = n_agents - len(anchors)
    angles = np.linspace(0.0, 2.0 * np.pi, extra_n, endpoint=False)
    extra = np.stack(
        [
            24.0 * np.cos(angles),
            24.0 * np.sin(angles),
            3.0 * np.sin(2.0 * angles),
        ],
        axis=-1,
    ).astype(np.float32)
    return np.concatenate([anchors, extra], axis=0)


def _closest_points_on_obbs_np(points: np.ndarray, cfg: ShieldConfig) -> np.ndarray:
    centers = np.asarray(cfg.station_obb_centers, dtype=np.float32)
    half_extents = np.asarray(cfg.station_obb_half_extents, dtype=np.float32)
    rotations = np.asarray(cfg.station_obb_rotations, dtype=np.float32)
    local = np.einsum("nbi,bij->nbj", points[:, None, :] - centers[None, :, :], rotations)
    clamped = np.clip(local, -half_extents[None, :, :], half_extents[None, :, :])

    q_inside = half_extents[None, :, :] - np.abs(local)
    inside = np.all(q_inside >= 0.0, axis=-1)
    nearest_face = np.argmin(q_inside, axis=-1)
    face_points = clamped.copy()
    for axis in range(3):
        mask = inside & (nearest_face == axis)
        face_points[..., axis] = np.where(
            mask,
            np.where(
                local[..., axis] >= 0.0,
                half_extents[None, :, axis],
                -half_extents[None, :, axis],
            ),
            face_points[..., axis],
        )
    clamped = np.where(inside[..., None], face_points, clamped)
    return centers[None, :, :] + np.einsum("nbj,bkj->nbk", clamped, rotations)


def derive_gateway_surface_points(targets, cfg: ShieldConfig) -> np.ndarray:
    """Map inspection viewpoints to the nearest raw Gateway keep-out surface points.

    ``targets`` in the default scene are observer viewpoints around the Gateway, not the surface
    points to inspect. The returned points are used only for attitude pointing and visit tests; the
    translational CBF keeps using the inflated rigid-body shield.
    """
    target_arr = np.asarray(targets, dtype=np.float32)
    if not cfg.station_obb_enabled or not cfg.station_obb_centers:
        return target_arr
    surfaces = _closest_points_on_obbs_np(target_arr, cfg)
    d = np.linalg.norm(target_arr[:, None, :] - surfaces, axis=-1)
    return surfaces[np.arange(target_arr.shape[0]), np.argmin(d, axis=1)].astype(np.float32)


def _broadcast_surface_points(
    targets: jnp.ndarray,
    surface_points,
    station_surface: ShieldConfig | None = None,
) -> np.ndarray:
    if surface_points is not None:
        points = np.asarray(surface_points, dtype=np.float32)
    elif station_surface is not None:
        points = derive_gateway_surface_points(targets, station_surface)
    else:
        points = np.asarray(targets, dtype=np.float32)
    if points.shape != tuple(targets.shape):
        raise ValueError(
            f"surface_points must have shape {tuple(targets.shape)}, got {points.shape}"
        )
    return points


def _project_viewpoints(
    targets: jnp.ndarray,
    cfg: ShieldConfig,
    *,
    clearance: float = 0.25,
    max_offset: float = 3.0,
    step_size: float = 0.12,
    iterations: int = 50,
) -> np.ndarray:
    """Move inspection waypoints to nearby safe COM viewpoints for position constraints.

    The original waypoint remains the inspection coverage point. The projected point is only the
    collision-safe center-of-mass location that lets the rigid spacecraft observe the Gateway.
    """
    target_arr = np.asarray(targets, dtype=np.float32)
    if not cfg.station_obb_enabled or not cfg.station_obb_centers:
        return target_arr

    def clear(point):
        return station_clearance(point[None, :], cfg)[0]

    clear_grad = jax.grad(clear)
    center = GATEWAY_CENTER
    projected = []
    for point_np in target_arr:
        point0 = jnp.asarray(point_np, dtype=jnp.float32)
        point = point0
        best = point
        best_clearance = float(clear(point))
        for _ in range(iterations):
            current_clearance = float(clear(point))
            if current_clearance > clearance:
                best = point
                break

            grad = clear_grad(point)
            direction = grad / jnp.maximum(jnp.linalg.norm(grad), 1e-6)
            candidate = point + step_size * direction
            offset = candidate - point0
            offset_norm = jnp.linalg.norm(offset)
            candidate = point0 + offset * jnp.minimum(
                1.0,
                max_offset / jnp.maximum(offset_norm, 1e-6),
            )
            candidate_clearance = float(clear(candidate))
            if candidate_clearance <= current_clearance + 1e-5:
                fallback = point - center
                direction = fallback / jnp.maximum(jnp.linalg.norm(fallback), 1e-6)
                candidate = point + step_size * direction
                offset = candidate - point0
                offset_norm = jnp.linalg.norm(offset)
                candidate = point0 + offset * jnp.minimum(
                    1.0,
                    max_offset / jnp.maximum(offset_norm, 1e-6),
                )
                candidate_clearance = float(clear(candidate))
            if candidate_clearance > best_clearance:
                best = candidate
                best_clearance = candidate_clearance
            point = candidate
        projected.append(np.asarray(best, dtype=np.float32))
    return np.asarray(projected, dtype=np.float32)


@struct.dataclass
class InspectionState:
    """Pure JAX SE(3) state for the cooperative inspection task."""

    pos: jnp.ndarray
    quat: jnp.ndarray
    vel: jnp.ndarray
    omega: jnp.ndarray
    visited: jnp.ndarray
    step: jnp.ndarray
    assigned_target: jnp.ndarray
    active_targets: jnp.ndarray | None = None
    pointing_engaged: jnp.ndarray | None = None
    pointing_assignment: jnp.ndarray | None = None
    cbf_action_delta: jnp.ndarray | None = None


class InspectionEnv:
    """Cooperative inspection environment with 6-DoF rigid-body spacecraft."""

    def __init__(
        self,
        num_agents: int = 3,
        targets=None,
        viewpoints=None,
        surface_points=None,
        starts=None,
        viewpoint_clearance: float = 0.25,
        active_target_count: int | None = None,
        start_noise_std: float = 0.15,
        reset_min_station_clearance: float = 0.25,
        max_steps: int = 512,
        dt: float = 0.25,
        mass: float = 12.0,
        diag_inertia: tuple[float, float, float] = (2.6, 11.2, 10.6),
        max_accel: float = 0.35,
        max_torque: float = 0.45,
        actuator_max_accel: float | None = None,
        actuator_max_torque: float | None = None,
        max_speed: float = 1.2,
        max_omega: float = 0.25,
        safety_substeps: int = 1,
        body_radius: float = INSPECTOR_SAT_BOUNDING_RADIUS,
        visit_radius: float = 4.0,
        visit_alignment: float = 0.85,
        visit_max_speed: float = 0.4,
        visit_max_omega: float = 0.1,
        near_goal_radius_scale: float = 2.0,
        near_goal_speed_coef: float = 0.35,
        near_goal_tangential_speed_coef: float = 0.75,
        near_goal_omega_coef: float = 0.75,
        near_goal_pointing_error_coef: float = 1.5,
        path_obstruction_coef: float = 4.0,
        collision_cbf: bool = True,
        collision_cbf_k1: float | None = None,
        collision_cbf_k2: float | None = None,
        pointing_cbf: bool = True,
        pointing_guidance: bool | None = None,
        pointing_cbf_radius: float | None = None,
        pointing_cbf_k1: float = 0.3,
        pointing_cbf_k2: float = 0.3,
        pointing_kp: float = 0.9,
        pointing_kd: float = 1.2,
        station_cbf_margin: float = 0.0,
        sample_hold_station_margin: float = 0.0,
        sample_hold_pair_margin: float = 0.0,
        pair_risk_horizon: float = 2.0,
        shield: ShieldConfig | None = None,
        safety_diagnostics: bool = False,
        record_substeps: bool = False,
    ) -> None:
        self.num_agents = num_agents
        self.agents = [f"agent_{i}" for i in range(num_agents)]
        self.a_to_i = {agent: i for i, agent in enumerate(self.agents)}
        self.max_steps = max_steps
        self.dt = dt
        self.params = SE3RigidBodyParams(mass=mass, diag_inertia=diag_inertia)
        self.max_accel = float(max_accel)
        self.max_torque = float(max_torque)
        self.actuator_max_accel = float(
            self.max_accel if actuator_max_accel is None else actuator_max_accel
        )
        self.actuator_max_torque = float(
            self.max_torque if actuator_max_torque is None else actuator_max_torque
        )
        if self.actuator_max_accel < self.max_accel:
            raise ValueError("actuator_max_accel must not be smaller than max_accel")
        if self.actuator_max_torque < self.max_torque:
            raise ValueError("actuator_max_torque must not be smaller than max_torque")
        self.max_speed = max_speed
        self.max_omega = max_omega
        if int(safety_substeps) < 1:
            raise ValueError("safety_substeps must be positive")
        self.safety_substeps = int(safety_substeps)
        self.body_radius = body_radius
        self.visit_radius = visit_radius
        self.visit_alignment = visit_alignment
        self.visit_max_speed = float(visit_max_speed)
        self.visit_max_omega = float(visit_max_omega)
        if self.visit_max_speed <= 0.0:
            raise ValueError("visit_max_speed must be positive")
        if self.visit_max_omega <= 0.0:
            raise ValueError("visit_max_omega must be positive")
        if near_goal_radius_scale <= 1.0:
            raise ValueError("near_goal_radius_scale must be greater than one")
        if (
            min(
                near_goal_speed_coef,
                near_goal_tangential_speed_coef,
                near_goal_omega_coef,
                near_goal_pointing_error_coef,
            )
            < 0.0
        ):
            raise ValueError("near-goal reward coefficients must be nonnegative")
        self.near_goal_radius_scale = float(near_goal_radius_scale)
        self.near_goal_speed_coef = float(near_goal_speed_coef)
        self.near_goal_tangential_speed_coef = float(near_goal_tangential_speed_coef)
        self.near_goal_omega_coef = float(near_goal_omega_coef)
        self.near_goal_pointing_error_coef = float(near_goal_pointing_error_coef)
        self.path_obstruction_coef = float(path_obstruction_coef)
        if self.path_obstruction_coef < 0.0:
            raise ValueError("path_obstruction_coef must be nonnegative")
        self.sample_hold_station_margin = max(float(sample_hold_station_margin), 0.0)
        self.sample_hold_pair_margin = max(float(sample_hold_pair_margin), 0.0)
        if pair_risk_horizon <= 0.0:
            raise ValueError("pair_risk_horizon must be positive")
        self.pair_risk_horizon = float(pair_risk_horizon)
        self.pointing_kp = float(pointing_kp)
        self.pointing_kd = float(pointing_kd)
        self.collision_cbf_enabled = bool(collision_cbf)
        self.pointing_cbf_enabled = bool(pointing_cbf)
        self.pointing_guidance_enabled = bool(
            pointing_cbf if pointing_guidance is None else pointing_guidance
        )
        self.safety_diagnostics_enabled = bool(safety_diagnostics)
        self.record_substeps = bool(record_substeps)

        waypoints = targets if targets is not None else load_geometry()["waypoints"]
        self.targets = jnp.asarray(waypoints, dtype=jnp.float32)
        base_shield = shield or gateway_keepout_shield(max_accel=self.actuator_max_accel)
        base_shield = replace(
            base_shield,
            max_accel=self.actuator_max_accel,
            k1=base_shield.k1 if collision_cbf_k1 is None else float(collision_cbf_k1),
            k2=base_shield.k2 if collision_cbf_k2 is None else float(collision_cbf_k2),
        )
        self.nominal_shield = inflate_shield_for_rigid_body(
            base_shield,
            body_radius,
            station_clearance=station_cbf_margin,
        )
        self.shield = inflate_shield_for_sample_hold(
            self.nominal_shield,
            pair_margin=self.sample_hold_pair_margin,
            station_margin=self.sample_hold_station_margin,
        )
        self.station_raw_shield = raw_station_geometry_shield(base_shield)
        self.surface_points = jnp.asarray(
            _broadcast_surface_points(
                self.targets,
                surface_points,
                base_shield,
            ),
            dtype=jnp.float32,
        )
        self.num_targets = int(self.targets.shape[0])
        self.viewpoint_clearance = float(viewpoint_clearance)
        if active_target_count is not None and not 1 <= active_target_count <= self.num_targets:
            raise ValueError(
                "active_target_count must lie in [1, num_targets], "
                f"got {active_target_count} for {self.num_targets} targets"
            )
        self.active_target_count = (
            self.num_targets if active_target_count is None else int(active_target_count)
        )
        self.start_noise_std = float(start_noise_std)
        self.reset_min_station_clearance = float(reset_min_station_clearance)
        self.starts = jnp.asarray(
            starts if starts is not None else _default_se3_starts(num_agents),
            dtype=jnp.float32,
        )
        if self.starts.shape != (num_agents, 3):
            raise ValueError(f"starts must have shape {(num_agents, 3)}, got {self.starts.shape}")

        self.pointing_cbf_radius = (
            float(pointing_cbf_radius)
            if pointing_cbf_radius is not None
            else self.near_goal_radius_scale * self.visit_radius
        )
        viewpoint_points = (
            viewpoints
            if viewpoints is not None
            else _project_viewpoints(
                self.targets,
                self.shield,
                clearance=self.viewpoint_clearance,
                max_offset=max(0.1, self.visit_radius - 0.2),
            )
        )
        self.viewpoints = jnp.asarray(viewpoint_points, dtype=jnp.float32)
        if self.viewpoints.shape != self.targets.shape:
            raise ValueError(
                f"viewpoints must have shape {self.targets.shape}, got {self.viewpoints.shape}"
            )
        self.attitude_shield = (
            AttitudeShieldConfig(
                max_torque=self.actuator_max_torque,
                diag_inertia=diag_inertia,
                min_alignment=self.visit_alignment,
                k1=float(pointing_cbf_k1),
                k2=float(pointing_cbf_k2),
            )
            if collision_cbf or pointing_cbf
            else None
        )
        self.wrench_shield_filter = (
            build_wrench_cbf_filter(
                self.shield,
                self.attitude_shield,
                num_agents,
                collision_enabled=self.collision_cbf_enabled,
                objective_accel_scale=self.max_accel,
                objective_torque_scale=self.max_torque,
                sample_dt=self.dt / self.safety_substeps,
                max_speed=self.max_speed,
                max_omega=self.max_omega,
            )
            if self.attitude_shield is not None
            else None
        )

        from safehmarl.safety.working_set_filter import make_custom_vmap_working_set_wrench_filter
        self._joint_filter = (
            make_custom_vmap_working_set_wrench_filter(
                self.shield, self.attitude_shield, self.wrench_shield_filter,
                collision_enabled=self.collision_cbf_enabled,
            ) if self.wrench_shield_filter is not None else None
        )

        self.action_dim = 6
        self.obs_dim = 44
        self.action_spaces = {
            agent: Box(-1.0, 1.0, (self.action_dim,)) for agent in self.agents
        }
        self.observation_spaces = {
            agent: Box(-jnp.inf, jnp.inf, (self.obs_dim,)) for agent in self.agents
        }

    def action_space(self, agent):
        return self.action_spaces[agent]

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def _empty_assignment(self):
        return jnp.full((self.num_agents,), -1, dtype=jnp.int32)

    def _active_target_mask(self, state: InspectionState):
        if state.active_targets is None:
            return jnp.ones((self.num_targets,), dtype=jnp.bool_)
        return state.active_targets

    def _sample_active_targets(self, key):
        if self.active_target_count == self.num_targets:
            return jnp.ones((self.num_targets,), dtype=jnp.bool_)
        ranking = jnp.argsort(jax.random.uniform(key, (self.num_targets,)))
        return (
            jnp.zeros((self.num_targets,), dtype=jnp.bool_)
            .at[ranking[: self.active_target_count]]
            .set(True)
        )

    def _geometry_assignment_cost(self, positions):
        distance = safe_norm(
            positions[:, None, :] - self.viewpoints[None, :, :],
            axis=-1,
        )
        path_clearance = []
        for agent_id in range(self.num_agents):
            repeated_position = jnp.broadcast_to(
                positions[agent_id],
                self.viewpoints.shape,
            )
            path_clearance.append(
                self._station_path_clearance(
                    repeated_position,
                    self.viewpoints,
                )
            )
        path_clearance = jnp.stack(path_clearance, axis=0)
        return distance + self.path_obstruction_coef * jnp.maximum(
            -path_clearance,
            0.0,
        )

    def _sample_geometry_assignment(self, positions, visited, active_targets):
        target_open = active_targets & (~visited)
        agent_open = jnp.ones((self.num_agents,), dtype=jnp.bool_)
        assignment = self._empty_assignment()
        cost = self._geometry_assignment_cost(positions)
        for _ in range(self.num_agents):
            valid = agent_open[:, None] & target_open[None, :]
            has_pair = jnp.any(valid)
            flat_idx = jnp.argmin(jnp.where(valid, cost, 1.0e6).reshape(-1))
            agent_id = (flat_idx // self.num_targets).astype(jnp.int32)
            target_id = (flat_idx % self.num_targets).astype(jnp.int32)
            assignment = assignment.at[agent_id].set(
                jnp.where(has_pair, target_id, assignment[agent_id])
            )
            agent_open = agent_open & ~(
                has_pair
                & jax.nn.one_hot(
                    agent_id,
                    self.num_agents,
                    dtype=jnp.bool_,
                )
            )
            target_open = target_open & ~(
                has_pair
                & jax.nn.one_hot(
                    target_id,
                    self.num_targets,
                    dtype=jnp.bool_,
                )
            )
        return assignment

    def _apply_terminal_reset_curriculum(self, key, state):
        key_distance, key_speed, key_omega_direction, key_omega_magnitude = jax.random.split(key, 4)
        assignment = state.assigned_target
        active = assignment >= 0
        target_id = jnp.clip(assignment, 0, self.num_targets - 1)
        viewpoint = self.viewpoints[target_id]
        surface_point = self.surface_points[target_id]
        outward = (viewpoint - surface_point) / safe_norm(
            viewpoint - surface_point,
            axis=-1,
            keepdims=True,
        )
        candidate_count = 4
        shell_distance = jax.random.uniform(
            key_distance,
            (candidate_count, self.num_agents),
            dtype=jnp.float32,
            minval=self.visit_radius,
            maxval=self.near_goal_radius_scale * self.visit_radius,
        )
        approach_speed = jax.random.uniform(
            key_speed,
            (candidate_count, self.num_agents),
            dtype=jnp.float32,
            minval=self.visit_max_speed,
            maxval=self.max_speed,
        )
        omega_direction = jax.random.normal(
            key_omega_direction,
            (candidate_count, self.num_agents, 3),
            dtype=jnp.float32,
        )
        omega_direction = omega_direction / safe_norm(
            omega_direction,
            axis=-1,
            keepdims=True,
        )
        omega_magnitude = jax.random.uniform(
            key_omega_magnitude,
            (candidate_count, self.num_agents),
            dtype=jnp.float32,
            minval=self.visit_max_omega,
            maxval=self.max_omega,
        )

        candidate_pos = jnp.where(
            active[None, :, None],
            viewpoint[None, :, :] + shell_distance[:, :, None] * outward[None, :, :],
            state.pos[None, :, :],
        )
        candidate_vel = jnp.where(
            active[None, :, None],
            -approach_speed[:, :, None] * outward[None, :, :],
            state.vel[None, :, :],
        )
        candidate_omega = jnp.where(
            active[None, :, None],
            omega_magnitude[:, :, None] * omega_direction,
            state.omega[None, :, :],
        )
        station_clearances = jax.vmap(lambda positions: station_clearance(positions, self.shield))(
            candidate_pos
        )
        station_safe = jnp.all(
            jnp.where(
                active[None, :],
                station_clearances >= self.reset_min_station_clearance,
                True,
            ),
            axis=-1,
        )
        pair_safe = jax.vmap(min_pairwise_distance)(candidate_pos) >= self.shield.min_separation
        valid_candidate = station_safe & pair_safe
        candidate_id = jnp.argmax(valid_candidate.astype(jnp.int32))
        curriculum_safe = jnp.any(valid_candidate)
        selected_pos = candidate_pos[candidate_id]
        selected_vel = candidate_vel[candidate_id]
        selected_omega = candidate_omega[candidate_id]
        return state.replace(
            pos=jnp.where(curriculum_safe, selected_pos, state.pos),
            vel=jnp.where(curriculum_safe, selected_vel, state.vel),
            omega=jnp.where(curriculum_safe, selected_omega, state.omega),
        )

    def _collision_hocbf_margins(self, state: InspectionState):
        if self.wrench_shield_filter is None or not self.collision_cbf_enabled:
            empty = jnp.zeros((0,), dtype=state.pos.dtype)
            return empty, empty
        wrench_state = jnp.concatenate(
            [
                state.pos.reshape(-1),
                state.vel.reshape(-1),
                state.quat.reshape(-1),
                state.omega.reshape(-1),
            ],
            axis=0,
        )
        inactive = jnp.zeros((self.num_agents,), dtype=state.pos.dtype)
        h = self.wrench_shield_filter.h_2(wrench_state, state.pos, inactive)
        psi1 = self.wrench_shield_filter.h(wrench_state, state.pos, inactive)
        return h[: -self.num_agents], psi1[: -self.num_agents]

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key):
        # Preserve the random streams used to generate the evaluation missions.
        key_pos, key_vel, key_att, key_omega, key_targets = jax.random.split(key, 7)[:5]
        sampled_pos = self.starts + self.start_noise_std * jax.random.normal(
            key_pos,
            self.starts.shape,
            dtype=jnp.float32,
        )
        sampled_clearance = station_clearance(sampled_pos, self.shield)
        pos = jnp.where(
            (sampled_clearance >= self.reset_min_station_clearance)[:, None],
            sampled_pos,
            self.starts,
        )
        pair_safe = min_pairwise_distance(pos) >= self.shield.min_separation
        pos = jnp.where(pair_safe, pos, self.starts)
        vel = 0.02 * jax.random.normal(key_vel, self.starts.shape, dtype=jnp.float32)
        attitude_noise = 0.02 * jax.random.normal(key_att, (self.num_agents, 3), dtype=jnp.float32)
        quat = quat_normalize(
            jnp.concatenate(
                [jnp.ones((self.num_agents, 1), dtype=jnp.float32), attitude_noise],
                axis=-1,
            )
        )
        omega = 0.01 * jax.random.normal(key_omega, (self.num_agents, 3), dtype=jnp.float32)
        visited = jnp.zeros((self.num_targets,), dtype=jnp.bool_)
        active_targets = self._sample_active_targets(key_targets)
        state = InspectionState(
            pos=pos,
            quat=quat,
            vel=vel,
            omega=omega,
            visited=visited,
            step=jnp.asarray(0, dtype=jnp.int32),
            assigned_target=self._empty_assignment(),
            active_targets=active_targets,
            pointing_engaged=jnp.zeros((self.num_agents,), dtype=jnp.bool_),
            pointing_assignment=self._empty_assignment(),
            cbf_action_delta=jnp.zeros((self.num_agents, 6), dtype=jnp.float32),
        )
        collision_h, _ = self._collision_hocbf_margins(state)
        position_valid = jnp.all(collision_h >= 0.0)
        state = state.replace(
            pos=jnp.where(position_valid, state.pos, self.starts),
            vel=jnp.where(position_valid, state.vel, jnp.zeros_like(state.vel)),
        )
        _, collision_psi1 = self._collision_hocbf_margins(state)
        velocity_valid = jnp.all(collision_psi1 >= 0.0)
        state = state.replace(
            vel=jnp.where(velocity_valid, state.vel, jnp.zeros_like(state.vel)),
        )
        return self.get_obs(state), state

    def _assigned_geometry(self, state: InspectionState, positions):
        assigned = jnp.clip(state.assigned_target, 0, self.num_targets - 1)
        active_targets = self._active_target_mask(state)
        valid = (state.assigned_target >= 0) & active_targets[assigned]
        external_viewpoints = self.viewpoints[assigned]
        external_surface_points = self.surface_points[assigned]
        external_distances = safe_norm(positions - external_viewpoints, axis=-1)
        hold_surface_points = positions + self._sensor_axis_world(state.quat)
        return (
            jnp.where(valid[:, None], external_viewpoints, positions),
            jnp.where(valid[:, None], external_surface_points, hold_surface_points),
            jnp.where(valid, external_distances, 0.0),
        )

    def _assigned_viewpoint(self, state: InspectionState, positions):
        viewpoints, _, distances = self._assigned_geometry(state, positions)
        return viewpoints, distances

    def _nearest_other(self, state: InspectionState):
        if self.num_agents < 2:
            zeros = jnp.zeros_like(state.pos)
            return zeros, zeros, jnp.full((self.num_agents,), 100.0, dtype=state.pos.dtype)
        diff = state.pos[:, None, :] - state.pos[None, :, :]
        rel_vel = state.vel[:, None, :] - state.vel[None, :, :]
        dist = safe_norm(diff, axis=-1)
        dist = dist + jnp.eye(self.num_agents, dtype=dist.dtype) * 1e6
        idx = jnp.argmin(dist, axis=-1)
        rows = jnp.arange(self.num_agents)
        return diff[rows, idx], rel_vel[rows, idx], dist[rows, idx]

    def _station_path_clearance(self, positions, goals):
        fractions = jnp.linspace(0.1, 0.9, 7, dtype=positions.dtype)
        samples = positions[:, None, :] + fractions[None, :, None] * (goals - positions)[:, None, :]
        clearance = station_clearance(
            samples.reshape((-1, 3)),
            self.nominal_shield,
        ).reshape((positions.shape[0], -1))
        return jnp.min(clearance, axis=-1)

    def _station_path_features(self, positions, goals):
        fractions = jnp.linspace(0.1, 0.9, 7, dtype=positions.dtype)
        samples = positions[:, None, :] + fractions[None, :, None] * (goals - positions)[:, None, :]
        clearance = station_clearance(
            samples.reshape((-1, 3)),
            self.nominal_shield,
        ).reshape((positions.shape[0], -1))
        clearance = jnp.where(jnp.isfinite(clearance), clearance, 100.0)
        bottleneck_index = jnp.argmin(clearance, axis=-1)
        rows = jnp.arange(positions.shape[0])
        bottleneck = samples[rows, bottleneck_index]
        path_clearance = clearance[rows, bottleneck_index]
        if (
            not self.nominal_shield.station_obb_enabled
            or not self.nominal_shield.station_obb_centers
        ):
            return (
                path_clearance,
                jnp.zeros_like(positions),
                jnp.zeros_like(positions),
            )

        def clearance_at(point):
            return station_clearance(point[None, :], self.nominal_shield)[0]

        normal_world = jax.vmap(jax.grad(clearance_at))(bottleneck)
        normal_world = normal_world / safe_norm(
            normal_world,
            axis=-1,
            keepdims=True,
        )
        return path_clearance, bottleneck - positions, normal_world

    def _open_target_distance_score(self, state: InspectionState, positions):
        d = safe_norm(positions[:, None, :] - self.viewpoints[None, :, :], axis=-1)
        nearest_agent_dist = jnp.min(d, axis=0)
        active_targets = self._active_target_mask(state)
        target_open = active_targets & (~state.visited)
        open_dist = jnp.where(target_open, nearest_agent_dist, 0.0)
        return jnp.sum(open_dist) / jnp.maximum(jnp.sum(active_targets), 1)

    def _sensor_axis_world(self, quat):
        axis = jnp.broadcast_to(SENSOR_AXIS_BODY, quat.shape[:-1] + (3,))
        return quat_rotate(quat, axis)

    def _surface_alignment(self, pos, quat, surface_points):
        rel = surface_points - pos
        dist = safe_norm(rel, axis=-1, keepdims=True)
        target_dir = rel / dist
        return jnp.sum(self._sensor_axis_world(quat) * target_dir, axis=-1)

    def _pointing_nominal_torque(self, quat, omega, surface_dirs_world, active, nominal_torque):
        target_dir = surface_dirs_world / safe_norm(surface_dirs_world, axis=-1, keepdims=True)
        sensor_axis = self._sensor_axis_world(quat)
        error_world = jnp.cross(sensor_axis, target_dir)
        error_body = quat_rotate_inv(quat, error_world)
        guided = nominal_torque + self.pointing_kp * error_body - self.pointing_kd * omega
        guided = jnp.clip(guided, -self.max_torque, self.max_torque)
        return jnp.where(active[:, None], guided, nominal_torque)

    def _target_visit_mask(self, state: InspectionState):
        rel = self.targets[None, :, :] - state.pos[:, None, :]
        dist = safe_norm(rel, axis=-1)
        sensor_axis = self._sensor_axis_world(state.quat)
        surface_rel = self.surface_points[None, :, :] - state.pos[:, None, :]
        surface_dir = surface_rel / safe_norm(surface_rel, axis=-1, keepdims=True)
        alignment = jnp.sum(sensor_axis[:, None, :] * surface_dir, axis=-1)
        stable_motion = (safe_norm(state.vel, axis=-1) <= self.visit_max_speed) & (
            safe_norm(state.omega, axis=-1) <= self.visit_max_omega
        )
        reached = jnp.any(
            (dist < self.visit_radius)
            & (alignment > self.visit_alignment)
            & stable_motion[:, None],
            axis=0,
        )
        return reached & self._active_target_mask(state)

    @partial(jax.jit, static_argnums=(0,))
    def get_obs(self, state: InspectionState) -> dict[str, jnp.ndarray]:
        viewpoint, surface_point, viewpoint_dist = self._assigned_geometry(state, state.pos)
        other_rel, other_vel, other_dist = self._nearest_other(state)
        active_targets = self._active_target_mask(state)
        coverage = jnp.sum(
            state.visited.astype(jnp.float32) * active_targets.astype(jnp.float32)
        ) / jnp.maximum(jnp.sum(active_targets), 1)
        st_clear = station_clearance(state.pos, self.shield)
        st_obs = jnp.where(jnp.isfinite(st_clear), st_clear, 100.0)
        pair_dist = min_pairwise_distance(state.pos)
        pair_obs = jnp.where(jnp.isfinite(pair_dist), pair_dist, 100.0)
        viewpoint_rel_world = viewpoint - state.pos
        viewpoint_rel_body = quat_rotate_inv(state.quat, viewpoint_rel_world)
        surface_rel_world = surface_point - state.pos
        surface_rel_body = quat_rotate_inv(state.quat, surface_rel_world)
        surface_alignment = self._surface_alignment(state.pos, state.quat, surface_point)
        quat = jnp.where(state.quat[:, :1] < 0.0, -state.quat, state.quat)
        path_clearance, bottleneck_rel_world, path_normal_world = self._station_path_features(
            state.pos, viewpoint
        )
        constraint_features = jnp.concatenate(
            [
                path_clearance[:, None],
                bottleneck_rel_world,
                path_normal_world,
            ],
            axis=-1,
        )
        goal_direction = viewpoint_rel_world / safe_norm(
            viewpoint_rel_world,
            axis=-1,
            keepdims=True,
        )
        closing_speed = jnp.sum(state.vel * goal_direction, axis=-1)
        speed_squared = jnp.sum(state.vel * state.vel, axis=-1)
        tangential_speed = jnp.sqrt(jnp.maximum(speed_squared - closing_speed * closing_speed, 0.0))
        positive_closing_speed = jnp.maximum(closing_speed, 0.0)
        stopping_margin = (
            viewpoint_dist
            - self.visit_radius
            - positive_closing_speed * positive_closing_speed / (2.0 * self.max_accel)
        )
        goal_valid = (viewpoint_dist > 1.0e-6).astype(state.pos.dtype)
        braking_features = goal_valid[:, None] * jnp.stack(
            [closing_speed, tangential_speed, stopping_margin],
            axis=-1,
        )
        features = jnp.concatenate(
            [
                state.pos,
                state.vel,
                viewpoint_rel_world,
                viewpoint_rel_body,
                viewpoint_dist[:, None],
                surface_rel_body,
                surface_alignment[:, None],
                quat,
                state.omega,
                other_rel,
                other_vel,
                other_dist[:, None],
                jnp.full((self.num_agents, 1), coverage, dtype=state.pos.dtype),
                st_obs[:, None],
                jnp.full((self.num_agents, 1), pair_obs, dtype=state.pos.dtype),
                constraint_features,
                braking_features,
            ],
            axis=-1,
        )
        return {agent: features[i] for i, agent in enumerate(self.agents)}

    def _stack_actions(self, actions: dict[str, jnp.ndarray]):
        return jnp.stack(
            [jnp.asarray(actions[agent], dtype=jnp.float32) for agent in self.agents],
            axis=0,
        )

    def _nominal_pair_barrier_risk_matrix(
        self,
        pos,
        vel,
        nominal_accel,
        sample_dt,
    ):
        rel_pos = pos[:, None, :] - pos[None, :, :]
        rel_vel = vel[:, None, :] - vel[None, :, :]
        rel_accel = nominal_accel[:, None, :] - nominal_accel[None, :, :]
        post_hold_vel = rel_vel + sample_dt * rel_accel
        post_hold_pos = rel_pos + sample_dt * post_hold_vel
        lookahead = jnp.maximum(self.pair_risk_horizon - sample_dt, 0.0)
        time_to_closest = jnp.clip(
            -jnp.sum(post_hold_pos * post_hold_vel, axis=-1)
            / jnp.maximum(jnp.sum(post_hold_vel * post_hold_vel, axis=-1), 1e-8),
            0.0,
            lookahead,
        )
        closest_rel_pos = post_hold_pos + time_to_closest[..., None] * post_hold_vel
        predicted_clearance = safe_norm(closest_rel_pos, axis=-1) - self.shield.min_separation
        off_diagonal = ~jnp.eye(self.num_agents, dtype=jnp.bool_)
        reference_buffer = max(
            self.sample_hold_pair_margin,
            sample_dt * self.max_speed,
        )
        predictive_cost = jnp.where(
            off_diagonal,
            jnp.clip(
                (reference_buffer - predicted_clearance) / jnp.maximum(reference_buffer, 1e-6),
                0.0,
                1.0,
            ),
            0.0,
        )
        return predictive_cost

    def _nominal_pair_barrier_risk(
        self,
        pos,
        vel,
        nominal_accel,
        sample_dt,
    ):
        predictive_cost = self._nominal_pair_barrier_risk_matrix(
            pos,
            vel,
            nominal_accel,
            sample_dt,
        )
        return jnp.max(predictive_cost, axis=-1)

    def _nominal_pair_conflict_cost(
        self,
        pos,
        vel,
        nominal_accel,
        sample_dt,
    ):
        """Measure simultaneous incident pair risks beyond the worst pair."""
        predictive_cost = self._nominal_pair_barrier_risk_matrix(
            pos,
            vel,
            nominal_accel,
            sample_dt,
        )
        active_count = jnp.sum(predictive_cost > 0.0, axis=-1)
        additional_risk = jnp.sum(predictive_cost, axis=-1) - jnp.max(
            predictive_cost,
            axis=-1,
        )
        normalizer = max(self.num_agents - 2, 1)
        conflict_cost = jnp.where(
            active_count >= 2,
            jnp.clip(additional_risk / normalizer, 0.0, 1.0),
            0.0,
        )
        return conflict_cost, active_count

    def _pair_constraint_violation(
        self,
        pos,
        vel,
        nominal_accel,
        sample_dt,
    ):
        rel_pos = pos[:, None, :] - pos[None, :, :]
        rel_vel = vel[:, None, :] - vel[None, :, :]
        rel_accel = nominal_accel[:, None, :] - nominal_accel[None, :, :]
        pair_h = jnp.sum(rel_pos * rel_pos, axis=-1) - self.shield.min_separation**2
        coefficient = 2.0 * (1.0 + self.shield.k1 * sample_dt)
        lower_bound = self.shield.k1 * pair_h + coefficient * jnp.sum(
            rel_pos * (rel_vel + sample_dt * rel_accel),
            axis=-1,
        )
        reference_buffer = max(
            self.sample_hold_pair_margin,
            sample_dt * self.max_speed,
        )
        scale = jnp.maximum(
            2.0 * self.shield.k1 * self.shield.min_separation * reference_buffer,
            1e-6,
        )
        off_diagonal = ~jnp.eye(self.num_agents, dtype=jnp.bool_)
        violation = jnp.where(
            off_diagonal,
            jnp.maximum(-lower_bound, 0.0) / scale,
            0.0,
        )
        return jnp.max(violation, axis=-1)

    def _clip_speed(self, vel):
        speed = safe_norm(vel, axis=-1, keepdims=True)
        scale = jnp.minimum(1.0, self.max_speed / speed)
        return vel * scale

    def _clip_omega(self, omega):
        speed = safe_norm(omega, axis=-1, keepdims=True)
        scale = jnp.minimum(1.0, self.max_omega / speed)
        return omega * scale

    def _integrate_body(
        self,
        body_state: SE3State,
        safe_force_body: jnp.ndarray,
        torque_body: jnp.ndarray,
        dt: float | None = None,
    ) -> SE3State:
        integration_dt = self.dt if dt is None else dt
        lie_state: SE3LieState = se3_state_to_lie(body_state)
        next_lie = integrate_se3_lie_euler(
            lie_state,
            safe_force_body,
            torque_body,
            integration_dt,
            self.params,
            max_omega=self.max_omega,
        )
        return se3_lie_state_to_quat(next_lie)

    def _control_substep(
        self,
        body_state: SE3State,
        nominal_accel_world: jnp.ndarray,
        policy_torque_body: jnp.ndarray,
        assigned_viewpoint: jnp.ndarray,
        assigned_surface: jnp.ndarray,
        pointing_target_valid: jnp.ndarray,
        pointing_engaged: jnp.ndarray,
        dt: float,
    ):
        viewpoint_distance = safe_norm(body_state.pos - assigned_viewpoint, axis=-1)
        guidance_active = pointing_target_valid & (viewpoint_distance < self.pointing_cbf_radius)
        capture_region = pointing_target_valid & (viewpoint_distance <= self.visit_radius)
        stable_capture = (safe_norm(body_state.vel, axis=-1) <= self.visit_max_speed) & (
            safe_norm(body_state.omega, axis=-1) <= self.visit_max_omega
        )
        nominal_torque_body = policy_torque_body
        if self.pointing_guidance_enabled:
            nominal_torque_body = self._pointing_nominal_torque(
                body_state.quat,
                body_state.omega,
                assigned_surface - body_state.pos,
                guidance_active,
                nominal_torque_body,
            )

        next_pointing_engaged = jnp.zeros_like(guidance_active)
        pointing_h = jnp.ones((self.num_agents,), dtype=body_state.pos.dtype)
        pointing_psi1 = jnp.ones((self.num_agents,), dtype=body_state.pos.dtype)
        if self.attitude_shield is not None:
            pointing_state = jnp.concatenate(
                [
                    body_state.pos.reshape(-1),
                    body_state.vel.reshape(-1),
                    body_state.quat.reshape(-1),
                    body_state.omega.reshape(-1),
                ],
                axis=0,
            )
            candidate_active = guidance_active.astype(body_state.pos.dtype)
            h2 = self.wrench_shield_filter.h_2(
                pointing_state,
                assigned_surface,
                candidate_active,
            )
            psi1 = self.wrench_shield_filter.h(
                pointing_state,
                assigned_surface,
                candidate_active,
            )
            pointing_h = h2[-self.num_agents :]
            pointing_psi1 = psi1[-self.num_agents :]
            captured = (
                capture_region & stable_capture & (pointing_h >= 0.0) & (pointing_psi1 >= 0.0)
            )
            next_pointing_engaged = guidance_active & (pointing_engaged | captured)
            # Keep the observer and PD guidance even when the QP omits pointing rows.
            filter_active = next_pointing_engaged & self.pointing_cbf_enabled
            (
                safe_accel_world,
                torque_body,
                solved_joint_qp,
                prefilter_barrier_costs,
            ) = self._joint_filter(
                body_state.pos,
                body_state.vel,
                body_state.quat,
                body_state.omega,
                assigned_surface,
                filter_active,
                nominal_accel_world,
                nominal_torque_body,
            )
            joint_qp = (
                solved_joint_qp
                if self.safety_diagnostics_enabled
                else empty_qp_diagnostics(body_state.pos.dtype)
            )
            translation_qp = (
                joint_qp
                if self.collision_cbf_enabled
                else empty_qp_diagnostics(body_state.pos.dtype)
            )
            attitude_qp = joint_qp
        else:
            safe_accel_world = jnp.clip(
                nominal_accel_world,
                -self.actuator_max_accel,
                self.actuator_max_accel,
            )
            translation_qp = empty_qp_diagnostics(body_state.pos.dtype)
            torque_body = jnp.clip(
                nominal_torque_body,
                -self.actuator_max_torque,
                self.actuator_max_torque,
            )
            attitude_qp = empty_qp_diagnostics(body_state.pos.dtype)
            prefilter_barrier_costs = empty_wrench_barrier_costs(
                self.num_agents,
                body_state.pos.dtype,
            )

        pair_cbf_violation_per_agent = self._pair_constraint_violation(
            body_state.pos,
            body_state.vel,
            safe_accel_world,
            dt,
        )
        safe_force_body = quat_rotate_inv(
            body_state.quat,
            safe_accel_world * self.params.mass,
        )
        _, angular_accel_body = se3_acceleration(
            body_state,
            safe_force_body,
            torque_body,
            self.params,
        )
        pre_saturation_vel = body_state.vel + dt * safe_accel_world
        pre_saturation_omega = body_state.omega + dt * angular_accel_body
        pre_saturation_speed = safe_norm(pre_saturation_vel, axis=-1)
        pre_saturation_omega_norm = safe_norm(pre_saturation_omega, axis=-1)
        speed_saturation_triggered = pre_saturation_speed > self.max_speed + 1.0e-6
        omega_saturation_triggered = pre_saturation_omega_norm > self.max_omega + 1.0e-6
        next_body = self._integrate_body(
            body_state,
            safe_force_body,
            torque_body,
            dt,
        )
        vel = self._clip_speed(next_body.vel)
        omega = self._clip_omega(next_body.omega)
        next_body = next_body.replace(
            pos=body_state.pos + vel * dt,
            vel=vel,
            omega=omega,
        )
        outputs = (
            safe_accel_world,
            nominal_torque_body,
            torque_body,
            translation_qp,
            attitude_qp,
            pair_cbf_violation_per_agent,
            prefilter_barrier_costs.pair,
            prefilter_barrier_costs.station,
            prefilter_barrier_costs.pointing,
            prefilter_barrier_costs.state_limit,
            prefilter_barrier_costs.total,
            speed_saturation_triggered,
            omega_saturation_triggered,
            pre_saturation_speed,
            pre_saturation_omega_norm,
            next_body.pos,
        )
        if self.record_substeps:
            outputs = (
                *outputs,
                next_body.quat,
                next_body.vel,
                next_body.omega,
                next_pointing_engaged,
                pointing_h,
                pointing_psi1,
            )
        return (next_body, next_pointing_engaged), outputs

    @staticmethod
    def _aggregate_qp_diagnostics(diagnostics: QPDiagnostics) -> QPDiagnostics:
        return QPDiagnostics(
            solver_converged=jnp.all(diagnostics.solver_converged, axis=0),
            finite=jnp.all(diagnostics.finite, axis=0),
            feasible=jnp.all(diagnostics.feasible, axis=0),
            iterations=jnp.max(diagnostics.iterations, axis=0),
            max_inequality_residual=jnp.max(
                diagnostics.max_inequality_residual,
                axis=0,
            ),
            max_dual_residual=jnp.max(diagnostics.max_dual_residual, axis=0),
            duality_gap=jnp.max(diagnostics.duality_gap, axis=0),
            max_nominal_violation=jnp.max(
                diagnostics.max_nominal_violation,
                axis=0,
            ),
            mean_nominal_violation=jnp.mean(
                diagnostics.mean_nominal_violation,
                axis=0,
            ),
            collision_priority_used=jnp.any(diagnostics.collision_priority_used, axis=0),
            numerical_fallback_used=jnp.any(diagnostics.numerical_fallback_used, axis=0),
        )

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key, state: InspectionState, actions: dict[str, jnp.ndarray]):
        action = jnp.clip(self._stack_actions(actions), -1.0, 1.0)
        assigned_viewpoint, assigned_surface, old_dist = self._assigned_geometry(
            state,
            state.pos,
        )
        old_path_clearance = self._station_path_clearance(
            state.pos,
            assigned_viewpoint,
        )
        assigned_index = jnp.clip(state.assigned_target, 0, self.num_targets - 1)
        pointing_target_valid = (
            (state.assigned_target >= 0)
            & self._active_target_mask(state)[assigned_index]
            & (~state.visited[assigned_index])
        )
        action = action * pointing_target_valid[:, None].astype(action.dtype)
        nominal_accel_world = action[:, :3] * self.max_accel
        saved_pointing_engaged = (
            jnp.zeros((self.num_agents,), dtype=jnp.bool_)
            if state.pointing_engaged is None
            else state.pointing_engaged
        )
        saved_pointing_assignment = (
            self._empty_assignment()
            if state.pointing_assignment is None
            else state.pointing_assignment
        )
        pointing_engaged = (
            saved_pointing_engaged
            & pointing_target_valid
            & (saved_pointing_assignment == state.assigned_target)
        )
        policy_torque_body = action[:, 3:] * self.max_torque
        old_open_target_distance_score = self._open_target_distance_score(state, state.pos)
        body_state = SE3State(
            pos=state.pos,
            quat=state.quat,
            vel=state.vel,
            omega=state.omega,
        )
        substep_dt = self.dt / self.safety_substeps
        pair_barrier_risk_per_agent = self._nominal_pair_barrier_risk(
            state.pos,
            state.vel,
            nominal_accel_world,
            substep_dt,
        )
        (
            pair_conflict_cost_per_agent,
            pair_conflict_count_per_agent,
        ) = self._nominal_pair_conflict_cost(state.pos, state.vel, nominal_accel_world, substep_dt)
        pair_nominal_violation_per_agent = self._pair_constraint_violation(
            state.pos,
            state.vel,
            nominal_accel_world,
            substep_dt,
        )

        def advance_substep(carry, _):
            current_body, current_pointing_engaged = carry
            return self._control_substep(
                current_body,
                nominal_accel_world,
                policy_torque_body,
                assigned_viewpoint,
                assigned_surface,
                pointing_target_valid,
                current_pointing_engaged,
                substep_dt,
            )

        (next_body, pointing_engaged), substep_outputs = jax.lax.scan(
            advance_substep,
            (body_state, pointing_engaged),
            xs=None,
            length=self.safety_substeps,
        )
        if self.record_substeps:
            (
                substep_accel,
                substep_nominal_torque,
                substep_torque,
                substep_translation_qp,
                substep_attitude_qp,
                substep_pair_cbf_violation,
                substep_prefilter_pair_barrier_cost,
                substep_prefilter_station_barrier_cost,
                substep_prefilter_pointing_barrier_cost,
                substep_prefilter_state_limit_cost,
                substep_prefilter_barrier_cost,
                substep_speed_saturation_triggered,
                substep_omega_saturation_triggered,
                substep_pre_saturation_speed,
                substep_pre_saturation_omega_norm,
                substep_pos,
                substep_quat,
                substep_vel,
                substep_omega,
                substep_pointing_engaged,
                substep_pointing_h,
                substep_pointing_psi1,
            ) = substep_outputs
        else:
            (
                substep_accel,
                substep_nominal_torque,
                substep_torque,
                substep_translation_qp,
                substep_attitude_qp,
                substep_pair_cbf_violation,
                substep_prefilter_pair_barrier_cost,
                substep_prefilter_station_barrier_cost,
                substep_prefilter_pointing_barrier_cost,
                substep_prefilter_state_limit_cost,
                substep_prefilter_barrier_cost,
                substep_speed_saturation_triggered,
                substep_omega_saturation_triggered,
                substep_pre_saturation_speed,
                substep_pre_saturation_omega_norm,
                substep_pos,
            ) = substep_outputs
        safe_accel_world = jnp.mean(substep_accel, axis=0)
        nominal_torque_body = jnp.mean(substep_nominal_torque, axis=0)
        torque_body = jnp.mean(substep_torque, axis=0)
        translation_qp = self._aggregate_qp_diagnostics(substep_translation_qp)
        attitude_qp = self._aggregate_qp_diagnostics(substep_attitude_qp)
        pair_cbf_violation_per_agent = jnp.max(
            substep_pair_cbf_violation,
            axis=0,
        )
        prefilter_pair_barrier_cost_per_agent = jnp.max(
            substep_prefilter_pair_barrier_cost,
            axis=0,
        )
        prefilter_station_barrier_cost_per_agent = jnp.max(
            substep_prefilter_station_barrier_cost,
            axis=0,
        )
        prefilter_pointing_barrier_cost_per_agent = jnp.max(
            substep_prefilter_pointing_barrier_cost,
            axis=0,
        )
        prefilter_state_limit_cost_per_agent = jnp.max(
            substep_prefilter_state_limit_cost,
            axis=0,
        )
        prefilter_barrier_cost_per_agent = jnp.max(
            substep_prefilter_barrier_cost,
            axis=0,
        )
        speed_saturation_rate_per_agent = jnp.mean(
            substep_speed_saturation_triggered.astype(jnp.float32),
            axis=0,
        )
        omega_saturation_rate_per_agent = jnp.mean(
            substep_omega_saturation_triggered.astype(jnp.float32),
            axis=0,
        )
        pos = next_body.pos
        vel = next_body.vel
        omega = next_body.omega
        quat = next_body.quat

        reached = self._target_visit_mask(
            InspectionState(
                pos=pos,
                quat=quat,
                vel=vel,
                omega=omega,
                visited=state.visited,
                step=state.step,
                assigned_target=state.assigned_target,
                active_targets=state.active_targets,
                pointing_engaged=pointing_engaged,
                pointing_assignment=state.assigned_target,
                cbf_action_delta=state.cbf_action_delta,
            )
        )
        new_visits = reached & (~state.visited)
        visited = state.visited | reached
        next_step = state.step + 1
        reward_state = InspectionState(
            pos=pos,
            quat=quat,
            vel=vel,
            omega=omega,
            visited=visited,
            step=next_step,
            assigned_target=state.assigned_target,
            active_targets=state.active_targets,
            pointing_engaged=pointing_engaged,
            pointing_assignment=state.assigned_target,
            cbf_action_delta=state.cbf_action_delta,
        )

        reward_viewpoint, new_dist = self._assigned_viewpoint(reward_state, pos)
        new_open_target_distance_score = self._open_target_distance_score(reward_state, pos)
        new_path_clearance = self._station_path_clearance(pos, reward_viewpoint)
        old_navigation_cost = old_dist + self.path_obstruction_coef * jnp.maximum(
            -old_path_clearance,
            0.0,
        )
        new_navigation_cost = new_dist + self.path_obstruction_coef * jnp.maximum(
            -new_path_clearance,
            0.0,
        )
        progress = pointing_target_valid.astype(pos.dtype) * (
            old_navigation_cost - new_navigation_cost
        )
        coverage_progress = old_open_target_distance_score - new_open_target_distance_score
        active_targets = self._active_target_mask(state)
        coverage = jnp.sum(
            visited.astype(jnp.float32) * active_targets.astype(jnp.float32)
        ) / jnp.maximum(jnp.sum(active_targets), 1)
        new_visit_count = jnp.sum(new_visits.astype(jnp.float32))
        assigned = jnp.clip(state.assigned_target, 0, self.num_targets - 1)
        assigned_valid = (
            (state.assigned_target >= 0) & active_targets[assigned] & (~state.visited[assigned])
        )
        assigned_new_visit = (assigned_valid & jnp.take(new_visits, assigned, axis=0)).astype(
            pos.dtype
        )
        min_pair = min_pairwise_distance(pos)
        station_control_clearance_per_agent = station_clearance(pos, self.shield)
        station_clearance_per_agent = station_clearance(pos, self.nominal_shield)
        if self.num_agents < 2:
            nearest_pair_distance_per_agent = jnp.full(
                (self.num_agents,),
                100.0,
                dtype=pos.dtype,
            )
            pair_hocbf_margin_per_agent = jnp.full(
                (self.num_agents,),
                100.0,
                dtype=pos.dtype,
            )
            pair_viability_cost_per_agent = jnp.zeros(
                (self.num_agents,),
                dtype=pos.dtype,
            )
        else:
            pair_rel_pos = pos[:, None, :] - pos[None, :, :]
            pair_rel_vel = vel[:, None, :] - vel[None, :, :]
            pair_distance_matrix = safe_norm(pair_rel_pos, axis=-1)
            pair_distance_matrix = (
                pair_distance_matrix
                + jnp.eye(
                    self.num_agents,
                    dtype=pos.dtype,
                )
                * 1e6
            )
            nearest_pair_index = jnp.argmin(pair_distance_matrix, axis=-1)
            pair_rows = jnp.arange(self.num_agents)
            nearest_pair_distance_per_agent = pair_distance_matrix[
                pair_rows,
                nearest_pair_index,
            ]
            nearest_pair_rel_pos = pair_rel_pos[pair_rows, nearest_pair_index]
            nearest_pair_rel_vel = pair_rel_vel[pair_rows, nearest_pair_index]
            pair_h2 = (
                jnp.sum(nearest_pair_rel_pos * nearest_pair_rel_pos, axis=-1)
                - self.shield.min_separation**2
            )
            pair_hocbf_margin_per_agent = (
                2.0 * jnp.sum(nearest_pair_rel_pos * nearest_pair_rel_vel, axis=-1)
                + self.shield.k1 * pair_h2
            )
            pair_viability_scale = (
                4.0 * self.shield.min_separation * self.max_speed
                + self.shield.k1 * self.shield.min_separation**2
            )
            pair_viability_cost_per_agent = jnp.maximum(
                -pair_hocbf_margin_per_agent,
                0.0,
            ) / jnp.maximum(pair_viability_scale, 1e-6)
        if self.shield.station_obb_enabled and self.shield.station_obb_centers:

            def control_clearance_at(point):
                return station_clearance(point[None, :], self.shield)[0]

            station_normal = jax.vmap(jax.grad(control_clearance_at))(pos)
            station_hocbf_margin_per_agent = (
                jnp.sum(station_normal * vel, axis=-1)
                + self.shield.k1 * station_control_clearance_per_agent
            )
            station_viability_scale = self.max_speed + self.shield.k1 * max(self.body_radius, 1.0)
            station_viability_cost_per_agent = jnp.maximum(
                -station_hocbf_margin_per_agent,
                0.0,
            ) / jnp.maximum(station_viability_scale, 1e-6)
        else:
            station_hocbf_margin_per_agent = jnp.full(
                (self.num_agents,),
                100.0,
                dtype=pos.dtype,
            )
            station_viability_cost_per_agent = jnp.zeros(
                (self.num_agents,),
                dtype=pos.dtype,
            )
        min_station_control = jnp.min(station_control_clearance_per_agent)
        min_station = jnp.min(station_clearance_per_agent)
        min_station_raw = jnp.min(station_clearance(pos, self.station_raw_shield))
        force_action_cost = jnp.sum(action[:, :3] * action[:, :3], axis=-1)
        torque_action_cost = jnp.sum(action[:, 3:] * action[:, 3:], axis=-1)
        speed_cost = jnp.sum(vel * vel, axis=-1)
        omega_cost = jnp.sum(omega * omega, axis=-1)
        shield_delta = jnp.maximum(
            safe_norm(safe_accel_world - nominal_accel_world, axis=-1) - 1e-4,
            0.0,
        )
        attitude_shield_delta = jnp.maximum(
            safe_norm(torque_body - policy_torque_body, axis=-1) - 1e-4,
            0.0,
        )
        attitude_cbf_delta = jnp.maximum(
            safe_norm(torque_body - nominal_torque_body, axis=-1) - 1e-4,
            0.0,
        )
        nominal_action_target = jnp.clip(
            jnp.concatenate(
                [
                    nominal_accel_world / self.max_accel,
                    nominal_torque_body / self.max_torque,
                ],
                axis=-1,
            ),
            -1.0,
            1.0,
        )
        safe_action_target = jnp.clip(
            jnp.concatenate(
                [
                    safe_accel_world / self.max_accel,
                    torque_body / self.max_torque,
                ],
                axis=-1,
            ),
            -1.0,
            1.0,
        )
        cbf_action_delta = jnp.concatenate(
            [
                (safe_accel_world - nominal_accel_world) / self.max_accel,
                (torque_body - nominal_torque_body) / self.max_torque,
            ],
            axis=-1,
        )
        policy_safe_action_target = jnp.clip(
            action + cbf_action_delta,
            -1.0,
            1.0,
        )
        guidance_action_delta = nominal_action_target - action
        cbf_projection_cost_per_agent = jnp.mean(
            jnp.square(cbf_action_delta),
            axis=-1,
        )
        cbf_nominal_violation = jnp.maximum(
            translation_qp.max_nominal_violation,
            attitude_qp.max_nominal_violation,
        )
        cbf_nominal_mean_violation = 0.5 * (
            translation_qp.mean_nominal_violation + attitude_qp.mean_nominal_violation
        )
        cbf_nominal_violation_per_agent = jnp.full(
            (self.num_agents,),
            cbf_nominal_violation,
            dtype=pos.dtype,
        )
        guidance_cost_per_agent = jnp.mean(
            jnp.square(guidance_action_delta),
            axis=-1,
        )
        filter_intervention_per_agent = jnp.clip(
            shield_delta / self.actuator_max_accel
            + attitude_shield_delta / self.actuator_max_torque,
            0.0,
            2.0,
        )
        cbf_filter_intervention_per_agent = jnp.clip(
            shield_delta / self.actuator_max_accel + attitude_cbf_delta / self.actuator_max_torque,
            0.0,
            2.0,
        )
        pointing = self._surface_alignment(pos, quat, assigned_surface)
        pointing_error = jnp.arccos(jnp.clip(pointing, -1.0, 1.0))
        pointing_satisfied = (pointing >= self.visit_alignment).astype(pos.dtype)
        assigned_valid_f = assigned_valid.astype(pos.dtype)
        near_viewpoint = assigned_valid_f * (new_dist < self.visit_radius).astype(pos.dtype)
        local_pointing_error = near_viewpoint * jnp.maximum(
            self.visit_alignment - pointing,
            0.0,
        )
        near_goal_span = (self.near_goal_radius_scale - 1.0) * self.visit_radius
        near_goal_weight = assigned_valid_f * jnp.clip(
            (self.near_goal_radius_scale * self.visit_radius - new_dist) / near_goal_span,
            0.0,
            1.0,
        )
        goal_direction = (reward_viewpoint - pos) / safe_norm(
            reward_viewpoint - pos,
            axis=-1,
            keepdims=True,
        )
        radial_speed = jnp.sum(vel * goal_direction, axis=-1)
        tangential_speed_sq = jnp.maximum(speed_cost - radial_speed * radial_speed, 0.0)
        positive_radial_speed = jnp.maximum(radial_speed, 0.0)
        remaining_braking_distance = jnp.maximum(
            new_dist - self.visit_radius,
            0.0,
        )
        admissible_closing_speed_sq = 2.0 * self.max_accel * remaining_braking_distance
        braking_violation = (
            assigned_valid_f
            * jnp.maximum(
                positive_radial_speed * positive_radial_speed - admissible_closing_speed_sq,
                0.0,
            )
            / (self.max_speed * self.max_speed)
        )
        near_goal_motion_penalty = near_goal_weight * (
            self.near_goal_speed_coef * speed_cost
            + self.near_goal_tangential_speed_coef * tangential_speed_sq
            + self.near_goal_omega_coef * omega_cost
        )
        near_goal_pointing_penalty = (
            near_goal_weight * self.near_goal_pointing_error_coef * jnp.maximum(1.0 - pointing, 0.0)
        )
        old_speed_cost = jnp.sum(state.vel * state.vel, axis=-1)
        old_omega_cost = jnp.sum(state.omega * state.omega, axis=-1)
        old_goal_direction = (assigned_viewpoint - state.pos) / safe_norm(
            assigned_viewpoint - state.pos,
            axis=-1,
            keepdims=True,
        )
        old_radial_speed = jnp.sum(state.vel * old_goal_direction, axis=-1)
        old_tangential_speed_sq = jnp.maximum(
            old_speed_cost - old_radial_speed * old_radial_speed,
            0.0,
        )
        old_pointing = self._surface_alignment(
            state.pos,
            state.quat,
            assigned_surface,
        )
        visit_speed_sq = self.visit_max_speed**2
        visit_omega_sq = self.visit_max_omega**2
        old_capture_residual = assigned_valid_f * (
            self.near_goal_speed_coef * old_speed_cost / visit_speed_sq
            + self.near_goal_tangential_speed_coef * old_tangential_speed_sq / visit_speed_sq
            + self.near_goal_omega_coef * old_omega_cost / visit_omega_sq
            + self.near_goal_pointing_error_coef * jnp.maximum(1.0 - old_pointing, 0.0)
        )
        new_capture_residual = assigned_valid_f * (
            self.near_goal_speed_coef * speed_cost / visit_speed_sq
            + self.near_goal_tangential_speed_coef * tangential_speed_sq / visit_speed_sq
            + self.near_goal_omega_coef * omega_cost / visit_omega_sq
            + self.near_goal_pointing_error_coef * jnp.maximum(1.0 - pointing, 0.0)
        )
        capture_residual_progress = old_capture_residual - new_capture_residual

        task_reward = (
            2.0 * progress
            + 4.0 * capture_residual_progress
            + 4.0 * coverage_progress
            + 50.0 * new_visit_count
            + 20.0 * assigned_new_visit
            - 0.008 * force_action_cost
            - 0.004 * torque_action_cost
            - 0.05 * speed_cost
            - 0.05 * omega_cost
            - 0.50 * local_pointing_error
            - near_goal_motion_penalty
            - near_goal_pointing_penalty
            - braking_violation
            - 0.05
        )
        rewards = {agent: task_reward[i] for i, agent in enumerate(self.agents)}

        next_state = reward_state.replace(cbf_action_delta=cbf_action_delta)
        done_all = jnp.all(visited | (~active_targets)) | (next_state.step >= self.max_steps)
        dones = {agent: done_all for agent in self.agents}
        dones["__all__"] = done_all
        info = {
            "coverage": coverage,
            "control_active_per_agent": pointing_target_valid.astype(pos.dtype),
            "sampled_min_pair_distance": jnp.min(jax.vmap(min_pairwise_distance)(substep_pos)),
            "sampled_min_station_clearance": jnp.min(
                station_clearance(substep_pos.reshape(-1, 3), self.nominal_shield)
            ),
            "control_integrals": substep_dt * jnp.stack((
                jnp.linalg.norm(substep_accel, axis=-1).sum(),
                jnp.linalg.norm(substep_torque, axis=-1).sum(),
                jnp.square(substep_accel - nominal_accel_world).sum(),
                jnp.square(substep_torque - substep_nominal_torque).sum(),
            )),
            "new_visits": new_visit_count,
            "min_pair_distance": min_pair,
            "min_station_clearance": min_station,
            "min_station_keepout_clearance": min_station,
            "min_station_control_clearance": min_station_control,
            "min_station_raw_clearance": min_station_raw,
            "mean_shield_delta": jnp.mean(shield_delta),
            "shield_delta_per_agent": shield_delta,
            "mean_attitude_shield_delta": jnp.mean(attitude_shield_delta),
            "attitude_shield_delta_per_agent": attitude_shield_delta,
            "filter_intervention_per_agent": filter_intervention_per_agent,
            "cbf_filter_intervention_per_agent": (cbf_filter_intervention_per_agent),
            "nominal_action_target": nominal_action_target,
            "safe_action_target": safe_action_target,
            "policy_safe_action_target": policy_safe_action_target,
            "cbf_action_delta": cbf_action_delta,
            "cbf_projection_cost_per_agent": cbf_projection_cost_per_agent,
            "cbf_nominal_violation": cbf_nominal_violation,
            "cbf_nominal_mean_violation": cbf_nominal_mean_violation,
            "cbf_nominal_violation_per_agent": (cbf_nominal_violation_per_agent),
            "prefilter_pair_barrier_cost_per_agent": (prefilter_pair_barrier_cost_per_agent),
            "prefilter_station_barrier_cost_per_agent": (prefilter_station_barrier_cost_per_agent),
            "prefilter_pointing_barrier_cost_per_agent": (
                prefilter_pointing_barrier_cost_per_agent
            ),
            "prefilter_state_limit_cost_per_agent": (prefilter_state_limit_cost_per_agent),
            "prefilter_barrier_cost_per_agent": prefilter_barrier_cost_per_agent,
            "guidance_action_delta": guidance_action_delta,
            "guidance_cost_per_agent": guidance_cost_per_agent,
            "pair_hocbf_margin_per_agent": pair_hocbf_margin_per_agent,
            "pair_viability_cost_per_agent": pair_viability_cost_per_agent,
            "pair_barrier_risk_per_agent": pair_barrier_risk_per_agent,
            "pair_conflict_cost_per_agent": pair_conflict_cost_per_agent,
            "pair_conflict_count_per_agent": pair_conflict_count_per_agent,
            "pair_nominal_violation_per_agent": pair_nominal_violation_per_agent,
            "pair_cbf_violation_per_agent": pair_cbf_violation_per_agent,
            "station_hocbf_margin_per_agent": station_hocbf_margin_per_agent,
            "station_viability_cost_per_agent": (station_viability_cost_per_agent),
            "nearest_pair_distance_per_agent": nearest_pair_distance_per_agent,
            "station_clearance_per_agent": station_clearance_per_agent,
            "station_control_clearance_per_agent": (station_control_clearance_per_agent),
            "mean_attitude_cbf_delta": jnp.mean(attitude_cbf_delta),
            "pointing_hocbf_engagement_rate": jnp.mean(pointing_engaged.astype(pos.dtype)),
            "mean_pointing_alignment": jnp.mean(pointing),
            "mean_pointing_error": jnp.mean(pointing_error),
            "pointing_satisfaction_rate": jnp.mean(pointing_satisfied),
            "mean_near_goal_weight": jnp.mean(near_goal_weight),
            "mean_near_goal_speed": jnp.sum(near_goal_weight * jnp.sqrt(speed_cost))
            / jnp.maximum(jnp.sum(near_goal_weight), 1e-6),
            "mean_near_goal_tangential_speed": jnp.sum(
                near_goal_weight * jnp.sqrt(tangential_speed_sq)
            )
            / jnp.maximum(jnp.sum(near_goal_weight), 1e-6),
            "mean_braking_violation": jnp.mean(braking_violation),
            "translation_qp_solver_converged": translation_qp.solver_converged,
            "translation_qp_finite": translation_qp.finite,
            "translation_qp_feasible": translation_qp.feasible,
            "translation_qp_iterations": translation_qp.iterations,
            "translation_qp_max_inequality_residual": (translation_qp.max_inequality_residual),
            "translation_qp_collision_priority_used": translation_qp.collision_priority_used,
            "translation_qp_numerical_fallback_used": translation_qp.numerical_fallback_used,
            "translation_qp_max_dual_residual": translation_qp.max_dual_residual,
            "translation_qp_duality_gap": translation_qp.duality_gap,
            "attitude_qp_solver_converged": attitude_qp.solver_converged,
            "attitude_qp_finite": attitude_qp.finite,
            "attitude_qp_feasible": attitude_qp.feasible,
            "attitude_qp_iterations": attitude_qp.iterations,
            "attitude_qp_max_inequality_residual": (attitude_qp.max_inequality_residual),
            "attitude_qp_collision_priority_used": attitude_qp.collision_priority_used,
            "attitude_qp_numerical_fallback_used": attitude_qp.numerical_fallback_used,
            "attitude_qp_max_dual_residual": attitude_qp.max_dual_residual,
            "attitude_qp_duality_gap": attitude_qp.duality_gap,
            "max_executed_accel": jnp.max(jnp.abs(substep_accel)),
            "max_executed_torque": jnp.max(jnp.abs(substep_torque)),
            "speed_saturation_rate_per_agent": speed_saturation_rate_per_agent,
            "omega_saturation_rate_per_agent": omega_saturation_rate_per_agent,
            "max_pre_saturation_speed": jnp.max(substep_pre_saturation_speed),
            "max_pre_saturation_omega": jnp.max(substep_pre_saturation_omega_norm),
        }
        if self.record_substeps:
            info["substep_pos"] = substep_pos
            info["substep_quat"] = substep_quat
            info["substep_vel"] = substep_vel
            info["substep_omega"] = substep_omega
            info["substep_accel"] = substep_accel
            info["substep_nominal_torque"] = substep_nominal_torque
            info["substep_torque"] = substep_torque
            info["substep_pointing_engaged"] = substep_pointing_engaged
            info["substep_pointing_h"] = substep_pointing_h
            info["substep_pointing_psi1"] = substep_pointing_psi1
            info["substep_translation_qp_solver_converged"] = (
                substep_translation_qp.solver_converged
            )
            info["substep_translation_qp_feasible"] = substep_translation_qp.feasible
            info["substep_translation_qp_residual"] = substep_translation_qp.max_inequality_residual
            info["substep_translation_qp_collision_priority_used"] = (
                substep_translation_qp.collision_priority_used
            )
            info["substep_translation_qp_numerical_fallback_used"] = (
                substep_translation_qp.numerical_fallback_used
            )
            info["substep_translation_qp_dual_residual"] = substep_translation_qp.max_dual_residual
            info["substep_translation_qp_duality_gap"] = substep_translation_qp.duality_gap
            info["substep_translation_nominal_violation"] = (
                substep_translation_qp.max_nominal_violation
            )
            info["substep_attitude_qp_solver_converged"] = substep_attitude_qp.solver_converged
            info["substep_attitude_qp_feasible"] = substep_attitude_qp.feasible
            info["substep_attitude_qp_residual"] = substep_attitude_qp.max_inequality_residual
            info["substep_attitude_qp_collision_priority_used"] = (
                substep_attitude_qp.collision_priority_used
            )
            info["substep_attitude_qp_numerical_fallback_used"] = (
                substep_attitude_qp.numerical_fallback_used
            )
            info["substep_attitude_qp_dual_residual"] = substep_attitude_qp.max_dual_residual
            info["substep_attitude_qp_duality_gap"] = substep_attitude_qp.duality_gap
            info["substep_attitude_nominal_violation"] = substep_attitude_qp.max_nominal_violation
            info["substep_pair_cbf_violation"] = substep_pair_cbf_violation
            info["substep_prefilter_pair_barrier_cost"] = substep_prefilter_pair_barrier_cost
            info["substep_prefilter_station_barrier_cost"] = substep_prefilter_station_barrier_cost
            info["substep_prefilter_pointing_barrier_cost"] = (
                substep_prefilter_pointing_barrier_cost
            )
            info["substep_prefilter_state_limit_cost"] = substep_prefilter_state_limit_cost
            info["substep_prefilter_barrier_cost"] = substep_prefilter_barrier_cost
            info["substep_speed_saturation_triggered"] = substep_speed_saturation_triggered
            info["substep_omega_saturation_triggered"] = substep_omega_saturation_triggered
            info["substep_pre_saturation_speed"] = substep_pre_saturation_speed
            info["substep_pre_saturation_omega"] = substep_pre_saturation_omega_norm
        return self.get_obs(next_state), next_state, rewards, dones, info

    @partial(jax.jit, static_argnums=(0,))
    def get_avail_actions(self, state: InspectionState):
        del state
        return {agent: jnp.ones((self.action_dim,), dtype=jnp.float32) for agent in self.agents}

    @property
    def agent_classes(self) -> dict:
        return {"spacecraft": self.agents}


def make_inspection_env(**kwargs) -> InspectionEnv:
    """Factory for the SE(3) rigid-body inspection task."""
    return InspectionEnv(**kwargs)
