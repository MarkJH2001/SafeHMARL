"""Batched spacecraft wrench filtering with collision priority."""

from __future__ import annotations

ROUTE_NAME = "working_set_qpax"
INPUT_ORDER = ("positions", "velocities", "quat", "omega", "surface_points_world",
               "active_mask", "nominal_accel", "nominal_torque")


def make_batched_working_set_wrench_filter(collision_cfg, attitude_cfg, cbf_filter,
                                          *, collision_enabled=True, solver_factory=None):
    """Bind static barrier configurations and return an eight-array batch filter.

    Working sets use at most eight active rows and twelve rounds. QPax solves
    the complete batch whenever a candidate fails its KKT checks."""
    if cbf_filter is None:
        raise ValueError("Bind the environment's actual CBF before tracing")
    import jax
    import jax.numpy as jnp

    from safehmarl.dynamics import quat_normalize
    from safehmarl.safety.batched import _conditional_priority_retry
    from safehmarl.safety.wrench import (
        _bounded_braking_wrench,
        _SampledDataWrenchCBF,
        _wrench_barrier_costs,
        _wrench_state,
    )
    if solver_factory is None:
        from safehmarl.safety.solver import make_working_set_solver
        solver_factory = make_working_set_solver
    solver = solver_factory(cbf_filter, max_iter=240)
    if not callable(getattr(solver, "batch", None)):
        raise TypeError("The explicitly bound solver must provide its four-array batch route")
    cbf = cbf_filter

    def prepare(positions, velocities, quat, omega, surfaces, active_mask, nominal_accel, nominal_torque):
        positions = jnp.asarray(positions, dtype=jnp.float32)
        velocities = jnp.asarray(velocities, dtype=positions.dtype)
        quat = quat_normalize(jnp.asarray(quat, dtype=positions.dtype))
        omega = jnp.asarray(omega, dtype=positions.dtype)
        target_points = jnp.asarray(surfaces, dtype=positions.dtype)
        active = jnp.asarray(active_mask, dtype=positions.dtype)
        accel0 = jnp.clip(jnp.asarray(nominal_accel, dtype=positions.dtype),
                          -collision_cfg.max_accel, collision_cfg.max_accel)
        torque0 = jnp.clip(jnp.asarray(nominal_torque, dtype=positions.dtype),
                           -attitude_cfg.max_torque, attitude_cfg.max_torque)
        state = _wrench_state(positions, velocities, quat, omega)
        nominal = jnp.concatenate([accel0.reshape(-1), torque0.reshape(-1)])
        return state, nominal, target_points, active, velocities, omega, accel0, torque0

    def batch_filter(positions, velocities, quat, omega, surface_points_world,
                     active_mask, nominal_accel, nominal_torque):
        inputs = tuple(jnp.asarray(value) for value in
                       (positions, velocities, quat, omega, surface_points_world,
                        active_mask, nominal_accel, nominal_torque))
        if inputs[0].ndim != 3 or inputs[0].shape[2] != 3 or inputs[0].shape[0] == 0:
            raise ValueError("positions must have shape (B,A,3), B>0")
        batch_size, n_agents = inputs[0].shape[:2]
        expected = [(batch_size, n_agents, 3)] * 8
        expected[2] = (batch_size, n_agents, 4)
        expected[5] = (batch_size, n_agents)
        if any(value.shape != shape for value, shape in zip(inputs, expected)):
            raise ValueError("Eight arrays must retain the native body dimensions and one mission axis")
        state, nominal, targets, active, velocities, omega, accel0, torque0 = jax.vmap(prepare)(*inputs)
        # Direct batched route keeps its complete-batch certificate gate scalar.
        main_safe, main_diagnostics, nominal_residual = solver.batch(state, nominal, targets, active)
        use_priority = (~main_diagnostics.feasible) & jnp.any(active > 0.5, axis=1)

        def retry():
            safe, diagnostics, _ = solver.batch(state, nominal, targets, jnp.zeros_like(active))
            return safe, diagnostics

        safe, diagnostics = _conditional_priority_retry(use_priority, main_safe, main_diagnostics, retry)

        def finish(velocity, angular_velocity, lane_safe, lane_diagnostics, main_residual, lane_accel0, lane_torque0):
            braking_accel, braking_torque = _bounded_braking_wrench(
                velocity, angular_velocity, collision_cfg, attitude_cfg,
                cbf._sample_dt if isinstance(cbf, _SampledDataWrenchCBF) else 1.0,
            )
            braking = jnp.concatenate([braking_accel.reshape(-1), braking_torque.reshape(-1)])
            use_numerical_fallback = ~lane_diagnostics.feasible
            lane_safe = jnp.where(use_numerical_fallback, braking, lane_safe)
            lane_diagnostics = lane_diagnostics._replace(numerical_fallback_used=use_numerical_fallback)
            # Costs remain tied to the original MAIN nominal residual, never retry.
            costs = _wrench_barrier_costs(main_residual, cbf, collision_cfg, n_agents, collision_enabled)
            split = 3 * n_agents
            accel = jnp.clip(lane_safe[:split].reshape(lane_accel0.shape),
                             -collision_cfg.max_accel, collision_cfg.max_accel)
            torque = jnp.clip(lane_safe[split:].reshape(lane_torque0.shape),
                              -attitude_cfg.max_torque, attitude_cfg.max_torque)
            return accel.astype(lane_accel0.dtype), torque.astype(lane_torque0.dtype), lane_diagnostics, costs

        return jax.vmap(finish)(velocities, omega, safe, diagnostics, nominal_residual, accel0, torque0)

    batch_filter.solver = solver
    batch_filter.route_name = ROUTE_NAME
    return batch_filter


def make_custom_vmap_working_set_wrench_filter(collision_cfg, attitude_cfg, cbf_filter,
                                              *, collision_enabled=True, solver_factory=None):
    """Return scalar and mission-batched interfaces to the same wrench filter."""
    import jax
    import jax.numpy as jnp

    from safehmarl.safety.batching import make_array_custom_vmap_bridge

    batch = make_batched_working_set_wrench_filter(
        collision_cfg, attitude_cfg, cbf_filter, collision_enabled=collision_enabled,
        solver_factory=solver_factory,
    )

    def scalar(*arrays):
        result = batch(*(jnp.asarray(value)[None] for value in arrays))
        return jax.tree.map(lambda value: value[0], result)

    bridge = make_array_custom_vmap_bridge(scalar, batch)
    bridge.batch = batch
    bridge.solver = batch.solver
    bridge.route_name = ROUTE_NAME
    return bridge
