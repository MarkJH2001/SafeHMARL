"""Joint hard CBF/HOCBF filter for fully actuated SE(3) spacecraft."""

from __future__ import annotations

import warnings
from functools import lru_cache
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from cbfpy import CBF, CBFConfig

from safehmarl.dynamics.se3 import quat_multiply, quat_normalize, quat_rotate
from safehmarl.safety.attitude import SENSOR_AXIS_BODY, AttitudeShieldConfig
from safehmarl.safety.geometry import safe_norm
from safehmarl.safety.shield import ShieldConfig, _pairwise_h2, _station_h2


def _quat_derivative(q: jnp.ndarray, omega: jnp.ndarray) -> jnp.ndarray:
    zeros = jnp.zeros(omega.shape[:-1] + (1,), dtype=omega.dtype)
    omega_quat = jnp.concatenate([zeros, omega], axis=-1)
    return 0.5 * quat_multiply(q, omega_quat)


class WrenchBarrierCosts(NamedTuple):
    """Per-agent normalized violations of nominal wrench constraints."""

    pair: jnp.ndarray
    station: jnp.ndarray
    pointing: jnp.ndarray
    state_limit: jnp.ndarray
    total: jnp.ndarray


def empty_wrench_barrier_costs(n_agents: int, dtype=jnp.float32) -> WrenchBarrierCosts:
    """Return zero pre-filter barrier costs for a disabled joint filter."""
    zeros = jnp.zeros((n_agents,), dtype=dtype)
    return WrenchBarrierCosts(zeros, zeros, zeros, zeros, zeros)


class SE3WrenchCBFConfig(CBFConfig):
    """Rigid-body CBF/HOCBF problem with acceleration and torque controls."""

    def __init__(
        self,
        collision_cfg: ShieldConfig,
        attitude_cfg: AttitudeShieldConfig,
        n_agents: int,
        collision_enabled: bool,
        objective_accel_scale: float | None = None,
        objective_torque_scale: float | None = None,
    ):
        self.collision_cfg = collision_cfg
        self.attitude_cfg = attitude_cfg
        self.n_agents = n_agents
        self.collision_enabled = collision_enabled
        self.objective_accel_scale = float(
            collision_cfg.max_accel if objective_accel_scale is None else objective_accel_scale
        )
        self.objective_torque_scale = float(
            attitude_cfg.max_torque if objective_torque_scale is None else objective_torque_scale
        )
        if min(self.objective_accel_scale, self.objective_torque_scale) <= 0.0:
            raise ValueError("joint QP objective scales must be positive")
        self.num_collision_barriers = self._count_collision_barriers()
        accel_limit = np.full((3 * n_agents,), collision_cfg.max_accel, dtype=float)
        torque_limit = np.full((3 * n_agents,), attitude_cfg.max_torque, dtype=float)
        limits = np.concatenate([accel_limit, torque_limit])
        target_seed = np.tile(np.array([[10.0, 0.0, 0.0]], dtype=float), (n_agents, 1))
        active_seed = np.ones((n_agents,), dtype=float)
        super().__init__(
            n=13 * n_agents,
            m=6 * n_agents,
            u_min=-limits,
            u_max=limits,
            relax_qp=False,
            cbf_relaxation_penalty=0.0,
            control_relaxation_penalty=0.0,
            solver_tol=min(collision_cfg.solver_tol, attitude_cfg.solver_tol),
            init_args=(target_seed, active_seed),
        )

    def _count_collision_barriers(self) -> int:
        if not self.collision_enabled:
            return 0
        pair_count = self.n_agents * (self.n_agents - 1) // 2
        station_count = (
            self.n_agents * len(self.collision_cfg.station_obb_centers)
            if self.collision_cfg.station_obb_enabled
            else 0
        )
        return pair_count + station_count

    def _split_state(self, z):
        z = jnp.asarray(z)
        p_end = 3 * self.n_agents
        v_end = 6 * self.n_agents
        q_end = 10 * self.n_agents
        positions = z[:p_end].reshape((self.n_agents, 3))
        velocities = z[p_end:v_end].reshape((self.n_agents, 3))
        quat = quat_normalize(z[v_end:q_end].reshape((self.n_agents, 4)))
        omega = z[q_end:].reshape((self.n_agents, 3))
        return positions, velocities, quat, omega

    def f(self, z, target_points_world, active_mask, *args, **kwargs):
        del target_points_world, active_mask, args, kwargs
        _, velocities, quat, omega = self._split_state(z)
        inertia = jnp.asarray(self.attitude_cfg.diag_inertia, dtype=z.dtype)
        angular_momentum = inertia * omega
        omega_dot = -jnp.cross(omega, angular_momentum) / inertia
        return jnp.concatenate(
            [
                velocities.reshape(-1),
                jnp.zeros((3 * self.n_agents,), dtype=z.dtype),
                _quat_derivative(quat, omega).reshape(-1),
                omega_dot.reshape(-1),
            ],
            axis=0,
        )

    def g(self, z, *args, **kwargs):
        del args, kwargs
        dtype = jnp.asarray(z).dtype
        n3 = 3 * self.n_agents
        n6 = 6 * self.n_agents
        position_rows = jnp.zeros((n3, n6), dtype=dtype)
        velocity_rows = jnp.concatenate(
            [jnp.eye(n3, dtype=dtype), jnp.zeros((n3, n3), dtype=dtype)],
            axis=1,
        )
        quaternion_rows = jnp.zeros((4 * self.n_agents, n6), dtype=dtype)
        inertia_inv = 1.0 / jnp.asarray(self.attitude_cfg.diag_inertia, dtype=dtype)
        torque_map = jnp.zeros((n3, n3), dtype=dtype)
        for i in range(self.n_agents):
            torque_map = torque_map.at[
                3 * i : 3 * (i + 1),
                3 * i : 3 * (i + 1),
            ].set(jnp.diag(inertia_inv))
        omega_rows = jnp.concatenate(
            [jnp.zeros((n3, n3), dtype=dtype), torque_map],
            axis=1,
        )
        return jnp.concatenate(
            [position_rows, velocity_rows, quaternion_rows, omega_rows],
            axis=0,
        )

    def h_2(self, z, target_points_world, active_mask, *args, **kwargs):
        del args, kwargs
        positions, _, quat, _ = self._split_state(z)
        barriers = []
        if self.collision_enabled:
            barriers.extend(
                [
                    _pairwise_h2(positions, self.collision_cfg.min_separation),
                    _station_h2(positions, self.collision_cfg),
                ]
            )
        target_points = jnp.asarray(target_points_world, dtype=positions.dtype)
        target_dirs = target_points - positions
        target_dirs = target_dirs / safe_norm(target_dirs, axis=-1, keepdims=True)
        sensor_axis = quat_rotate(
            quat,
            jnp.broadcast_to(SENSOR_AXIS_BODY, (self.n_agents, 3)),
        )
        alignment = jnp.sum(sensor_axis * target_dirs, axis=-1)
        pointing_h = alignment - jnp.asarray(
            self.attitude_cfg.min_alignment,
            dtype=positions.dtype,
        )
        active = jnp.asarray(active_mask, dtype=positions.dtype)
        pointing_h = jnp.where(
            active > 0.5,
            pointing_h,
            jnp.full_like(pointing_h, self.attitude_cfg.inactive_margin),
        )
        barriers.append(pointing_h)
        return jnp.concatenate(barriers, axis=0)

    def _gain_vector(self, collision_gain: float, pointing_gain: float, dtype):
        return jnp.concatenate(
            [
                jnp.full(
                    (self.num_collision_barriers,),
                    collision_gain,
                    dtype=dtype,
                ),
                jnp.full((self.n_agents,), pointing_gain, dtype=dtype),
            ]
        )

    def alpha(self, h, *args, **kwargs):
        del args, kwargs
        gains = self._gain_vector(
            self.collision_cfg.k2,
            self.attitude_cfg.k2,
            jnp.asarray(h).dtype,
        )
        return gains * h

    def alpha_2(self, h_2, *args, **kwargs):
        del args, kwargs
        gains = self._gain_vector(
            self.collision_cfg.k1,
            self.attitude_cfg.k1,
            jnp.asarray(h_2).dtype,
        )
        return gains * h_2

    def _objective_weights(self, dtype):
        accel_weight = 1.0 / max(self.objective_accel_scale**2, 1e-8)
        torque_weight = 1.0 / max(self.objective_torque_scale**2, 1e-8)
        return jnp.concatenate(
            [
                jnp.full((3 * self.n_agents,), accel_weight, dtype=dtype),
                jnp.full((3 * self.n_agents,), torque_weight, dtype=dtype),
            ]
        )

    def P(self, z, u_des, *args, **kwargs):
        del z, args, kwargs
        weights = self._objective_weights(jnp.asarray(u_des).dtype)
        return 2.0 * jnp.diag(weights)

    def q(self, z, u_des, *args, **kwargs):
        del z, args, kwargs
        weights = self._objective_weights(jnp.asarray(u_des).dtype)
        return -2.0 * weights * u_des


class _SampledDataWrenchCBF:
    """Augment a CBFpy QP with sampled-data state-limit constraints."""

    def __init__(
        self,
        base_cbf,
        collision_cfg: ShieldConfig,
        attitude_cfg: AttitudeShieldConfig,
        n_agents: int,
        sample_dt: float,
        max_speed: float | None,
        max_omega: float | None,
        collision_enabled: bool,
    ) -> None:
        self._base_cbf = base_cbf
        self._collision_cfg = collision_cfg
        self._attitude_cfg = attitude_cfg
        self._n_agents = n_agents
        self._sample_dt = sample_dt
        self._max_speed = max_speed
        self._max_omega = max_omega
        self._collision_enabled = collision_enabled

    def __getattr__(self, name):
        return getattr(self._base_cbf, name)

    def _sampled_data_constraints(self, z):
        dtype = jnp.asarray(z).dtype
        n3 = 3 * self._n_agents
        positions = z[:n3].reshape((self._n_agents, 3))
        velocities = z[n3 : 2 * n3].reshape((self._n_agents, 3))
        omega = z[10 * self._n_agents :].reshape((self._n_agents, 3))
        control_dim = 6 * self._n_agents
        dt = jnp.asarray(self._sample_dt, dtype=dtype)
        k1 = jnp.asarray(self._collision_cfg.k1, dtype=dtype)
        min_separation = jnp.asarray(
            self._collision_cfg.min_separation,
            dtype=dtype,
        )
        pair_coefficient = 2.0 * (1.0 + k1 * dt)
        rows = []
        bounds = []

        if self._collision_enabled:
            for i in range(self._n_agents):
                for j in range(i + 1, self._n_agents):
                    rel_pos = positions[i] - positions[j]
                    rel_vel = velocities[i] - velocities[j]
                    h_pair = jnp.dot(rel_pos, rel_pos) - min_separation**2
                    row = jnp.zeros((control_dim,), dtype=dtype)
                    row = row.at[3 * i : 3 * (i + 1)].set(-pair_coefficient * dt * rel_pos)
                    row = row.at[3 * j : 3 * (j + 1)].set(pair_coefficient * dt * rel_pos)
                    rows.append(row)
                    bounds.append(k1 * h_pair + pair_coefficient * jnp.dot(rel_pos, rel_vel))

        if self._max_speed is not None:
            acceleration_norm_bound = jnp.asarray(
                3.0 * self._collision_cfg.max_accel**2,
                dtype=dtype,
            )
            max_speed_sq = jnp.asarray(self._max_speed**2, dtype=dtype)
            for i in range(self._n_agents):
                velocity = velocities[i]
                row = jnp.zeros((control_dim,), dtype=dtype)
                row = row.at[3 * i : 3 * (i + 1)].set(2.0 * dt * velocity)
                rows.append(row)
                bounds.append(
                    max_speed_sq - jnp.dot(velocity, velocity) - dt**2 * acceleration_norm_bound
                )

        if self._max_omega is not None:
            inertia = jnp.asarray(self._attitude_cfg.diag_inertia, dtype=dtype)
            torque_limit = jnp.asarray(self._attitude_cfg.max_torque, dtype=dtype)
            torque_signs = jnp.asarray(
                [
                    [-1.0, -1.0, -1.0],
                    [-1.0, -1.0, 1.0],
                    [-1.0, 1.0, -1.0],
                    [-1.0, 1.0, 1.0],
                    [1.0, -1.0, -1.0],
                    [1.0, -1.0, 1.0],
                    [1.0, 1.0, -1.0],
                    [1.0, 1.0, 1.0],
                ],
                dtype=dtype,
            )
            torque_vertices = torque_limit * torque_signs
            max_omega_sq = jnp.asarray(self._max_omega**2, dtype=dtype)
            for i in range(self._n_agents):
                angular_velocity = omega[i]
                angular_momentum = inertia * angular_velocity
                drift = -jnp.cross(angular_velocity, angular_momentum) / inertia
                vertex_acceleration = drift[None, :] + torque_vertices / inertia[None, :]
                acceleration_norm_bound = jnp.max(
                    jnp.sum(vertex_acceleration * vertex_acceleration, axis=-1)
                )
                row = jnp.zeros((control_dim,), dtype=dtype)
                row = row.at[n3 + 3 * i : n3 + 3 * (i + 1)].set(
                    2.0 * dt * angular_velocity / inertia
                )
                rows.append(row)
                bounds.append(
                    max_omega_sq
                    - jnp.dot(angular_velocity, angular_velocity)
                    - 2.0 * dt * jnp.dot(angular_velocity, drift)
                    - dt**2 * acceleration_norm_bound
                )

        return jnp.stack(rows, axis=0), jnp.stack(bounds, axis=0)

    def qp_data(self, z, u_des, *args):
        P, q, A, b, G, h = self._base_cbf.qp_data(z, u_des, *args)
        sampled_G, sampled_h = self._sampled_data_constraints(z)
        return (
            P,
            q,
            A,
            b,
            jnp.concatenate([G, sampled_G], axis=0),
            jnp.concatenate([h, sampled_h], axis=0),
        )


@lru_cache(maxsize=64)
def _wrench_cbf_for(
    collision_cfg: ShieldConfig,
    attitude_cfg: AttitudeShieldConfig,
    n_agents: int,
    collision_enabled: bool,
    objective_accel_scale: float,
    objective_torque_scale: float,
    sample_dt: float | None,
    max_speed: float | None,
    max_omega: float | None,
):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*Lgh is zero.*", module="cbfpy.*")
        cbf = CBF.from_config(
            SE3WrenchCBFConfig(
                collision_cfg,
                attitude_cfg,
                n_agents,
                collision_enabled,
                objective_accel_scale,
                objective_torque_scale,
            )
        )
    if sample_dt is not None and (
        (collision_enabled and n_agents >= 2) or max_speed is not None or max_omega is not None
    ):
        return _SampledDataWrenchCBF(
            cbf,
            collision_cfg,
            attitude_cfg,
            n_agents,
            sample_dt,
            max_speed,
            max_omega,
            collision_enabled,
        )
    return cbf


def build_wrench_cbf_filter(
    collision_cfg: ShieldConfig,
    attitude_cfg: AttitudeShieldConfig | None,
    n_agents: int,
    *,
    collision_enabled: bool = True,
    objective_accel_scale: float | None = None,
    objective_torque_scale: float | None = None,
    sample_dt: float | None = None,
    max_speed: float | None = None,
    max_omega: float | None = None,
):
    """Build the joint SE(3) hard-QP filter outside JIT-traced control loops."""
    if attitude_cfg is None:
        return None
    if sample_dt is None and (max_speed is not None or max_omega is not None):
        raise ValueError("sample_dt is required for sampled-data state limits")
    if sample_dt is not None and sample_dt <= 0.0:
        raise ValueError("sample_dt must be positive")
    if max_speed is not None and max_speed <= 0.0:
        raise ValueError("max_speed must be positive")
    if max_omega is not None and max_omega <= 0.0:
        raise ValueError("max_omega must be positive")
    return _wrench_cbf_for(
        collision_cfg,
        attitude_cfg,
        n_agents,
        collision_enabled,
        float(collision_cfg.max_accel if objective_accel_scale is None else objective_accel_scale),
        float(
            attitude_cfg.max_torque if objective_torque_scale is None else objective_torque_scale
        ),
        None if sample_dt is None else float(sample_dt),
        None if max_speed is None else float(max_speed),
        None if max_omega is None else float(max_omega),
    )


def _wrench_state(positions, velocities, quat, omega):
    return jnp.concatenate(
        [
            positions.reshape(-1),
            velocities.reshape(-1),
            quat.reshape(-1),
            omega.reshape(-1),
        ],
        axis=0,
    )


def _wrench_barrier_costs(
    normalized_residual: jnp.ndarray,
    cbf,
    collision_cfg: ShieldConfig,
    n_agents: int,
    collision_enabled: bool,
) -> WrenchBarrierCosts:
    dtype = normalized_residual.dtype
    pair = jnp.zeros((n_agents,), dtype=dtype)
    station = jnp.zeros((n_agents,), dtype=dtype)
    state_limit = jnp.zeros((n_agents,), dtype=dtype)
    cursor = 0

    if collision_enabled:
        for i in range(n_agents):
            for j in range(i + 1, n_agents):
                value = normalized_residual[cursor]
                pair = pair.at[i].max(value)
                pair = pair.at[j].max(value)
                cursor += 1
        obb_count = (
            len(collision_cfg.station_obb_centers) if collision_cfg.station_obb_enabled else 0
        )
        if obb_count:
            obb_residual = normalized_residual[cursor : cursor + n_agents * obb_count].reshape(
                (n_agents, obb_count)
            )
            station = jnp.maximum(station, jnp.max(obb_residual, axis=-1))
            cursor += n_agents * obb_count

    pointing = normalized_residual[cursor : cursor + n_agents]
    cursor += n_agents
    base_row_count = cursor + 2 * (6 * n_agents)
    if isinstance(cbf, _SampledDataWrenchCBF):
        cursor = base_row_count
        if collision_enabled:
            for i in range(n_agents):
                for j in range(i + 1, n_agents):
                    value = normalized_residual[cursor]
                    pair = pair.at[i].max(value)
                    pair = pair.at[j].max(value)
                    cursor += 1
        if cbf._max_speed is not None:
            state_limit = jnp.maximum(
                state_limit,
                normalized_residual[cursor : cursor + n_agents],
            )
            cursor += n_agents
        if cbf._max_omega is not None:
            state_limit = jnp.maximum(
                state_limit,
                normalized_residual[cursor : cursor + n_agents],
            )

    total = pair + station + pointing + state_limit
    return WrenchBarrierCosts(pair, station, pointing, state_limit, total)


def _bounded_braking_wrench(
    velocities,
    omega,
    collision_cfg: ShieldConfig,
    attitude_cfg: AttitudeShieldConfig,
    sample_dt: float,
):
    """Return a finite command-bounded braking input after a numerical QP fault."""
    dt = jnp.maximum(
        jnp.asarray(sample_dt, dtype=velocities.dtype),
        jnp.asarray(1.0e-6, dtype=velocities.dtype),
    )
    acceleration = jnp.clip(
        -velocities / dt,
        -collision_cfg.max_accel,
        collision_cfg.max_accel,
    )

    inertia = jnp.asarray(attitude_cfg.diag_inertia, dtype=omega.dtype)
    angular_momentum = inertia * omega
    torque = jnp.cross(omega, angular_momentum) - inertia * omega / dt
    torque = jnp.clip(
        torque,
        -attitude_cfg.max_torque,
        attitude_cfg.max_torque,
    )
    return acceleration, torque
