"""Batched inspection missions with a fixed low level controller and configurable matching policy."""

from __future__ import annotations

from typing import NamedTuple


class CollectorCarry(NamedTuple):
    obs: object
    state: object
    done: object
    assignment: object
    age: object
    stall: object
    best: object
    rng: object
    steps: object
    path: object
    effort: object
    control: object
    pair_bad: object
    station_bad: object
    pair_physical_bad: object
    station_raw_bad: object
    min_pair: object
    min_station: object
    min_station_raw: object
    min_station_control: object
    visit_step: object
    visit_agents: object
    entry_age: object
    capture_steps: object
    capture_count: object
    switches: object
    qp_bad: object
    qp_fallback: object
    qp_priority: object
    qp_max_residual: object
    qp_max_iterations: object


def _active_lanes(done, steps, step_limit):
    """Split the last training step across unfinished missions in lane order."""
    import jax.numpy as jnp

    active = ~done
    if step_limit is None:
        return active
    return active & (jnp.cumsum(active) <= step_limit - steps.sum())


def _capture_timing(age, assignment, positions, targets, radius, acceptors):
    """Count steps since first entry during the current uninterrupted assignment."""
    import jax.numpy as jnp

    distance = jnp.linalg.norm(positions - targets[jnp.maximum(assignment, 0)], axis=-1)
    entered = (assignment >= 0) & ((age > 0) | (distance < radius))
    # Positions precede this step, acceptances follow it. Entry at acceptance has zero delay.
    age = jnp.where(entered, age + 1, 0)
    assigned = assignment[:, None, :] == jnp.arange(len(targets))[None, :, None]
    observed = assigned & acceptors
    unique = observed.sum(axis=2) == 1
    elapsed = jnp.where(observed & unique[..., None], age[:, None, :], 0)
    return age, elapsed.sum(axis=(1, 2), dtype=jnp.int32), unique.sum(axis=1, dtype=jnp.int32)


def make_matching_rollout(
    execution,
    policy_apply,
    *,
    num_envs=32,
    option_steps=64,
    max_steps=2400,
    rollout_options=None,
    record_lowlevel=False,
    training_phase=None,
    jit=True,
):
    """Build a JAX collector for independent inspection missions.

    policy_apply(variables, inputs, key, deterministic) returns a trace with
    assignment, decision_mask and consistent fields, plus log_prob, entropy
    and value arrays. Inputs contain 38-channel edge observations and matching
    constraints. Results include option records, mission metrics and states.
    rollout_options selects a mission prefix. Pass a batch of initial state
    fields to the returned collector to replay a fixed set of missions.
    training_phase adds on-policy samples for the low-level PPO update.
    """
    import jax
    import jax.numpy as jnp

    from safehmarl.allocation.exact_assignment import exact_assignment
    from safehmarl.allocation.features import (
        inspection_skill_residual,
        resolve_execution_goals,
        se3_allocator_features,
    )
    from safehmarl.control.common import _reset_batch, _select_reset, _step_batch, obs_dict_to_array
    from safehmarl.control.observations import _override_viewpoint_obs
    from safehmarl.control.qppo import decode
    from safehmarl.dynamics import quat_rotate
    from safehmarl.environment.inspection import InspectionState
    from safehmarl.safety.geometry import safe_norm

    env = execution.env
    if max_steps != 2400 or env.max_steps != max_steps or option_steps != 64:
        raise ValueError("The paper task uses a 2400-step horizon and 64-step option period")
    if num_envs < 1:
        raise ValueError("num_envs must be positive")
    full_options = (max_steps + option_steps - 1) // option_steps
    options = full_options if rollout_options is None else int(rollout_options)
    if options < 1 or options > full_options:
        raise ValueError("rollout_options must be between 1 and 38")
    if training_phase is not None:
        from safehmarl.control.learning import training_step

        if training_phase not in ("approach", "capture", "full"):
            raise ValueError("Unknown training phase")
    progress_epsilon = float(execution.protocol["progress"]["residual_decrease"])
    stall_limit = int(execution.protocol["progress"]["stall_options"])

    def field(value, name):
        return value[name] if isinstance(value, dict) else getattr(value, name)

    def residual(state, assignment):
        return inspection_skill_residual(
            state,
            assignment,
            env.targets,
            env.surface_points,
            visit_radius=env.visit_radius,
            visit_alignment=env.visit_alignment,
            visit_max_speed=env.visit_max_speed,
            visit_max_omega=env.visit_max_omega,
        )

    def context(carry):
        unavailable = carry.state.visited | ~carry.state.active_targets
        clipped = jnp.clip(carry.assignment, 0, env.num_targets - 1)
        current_open = (carry.assignment >= 0) & ~jnp.take_along_axis(unavailable, clipped, axis=1)
        current_residual = residual(carry.state, carry.assignment)
        progress = current_residual <= carry.best - progress_epsilon
        best = jnp.where(progress, current_residual, carry.best)
        stall = jnp.where(progress, 0, carry.stall + 1)
        keep = current_open & (stall < stall_limit)
        current_edges = (
            jax.nn.one_hot(clipped, env.num_targets, dtype=jnp.bool_)
            & (carry.assignment >= 0)[..., None]
        )
        fixed, blocked = (
            current_edges & keep[..., None],
            current_edges & (current_open & ~keep)[..., None],
        )
        return {
            "unavailable": unavailable,
            "current_open": current_open,
            "current_residual": current_residual,
            "best": best,
            "stall": stall,
            "keep": keep,
            "fixed": fixed,
            "blocked": blocked,
            "current_edges": current_edges,
        }

    def make_inputs(carry, ctx):
        raw = se3_allocator_features(
            carry.state.pos,
            carry.state.quat,
            carry.state.vel,
            carry.state.omega,
            ctx["unavailable"],
            env.viewpoints,
            env.targets,
            env.surface_points,
            env.shield,
            current_assignment=carry.assignment,
            current_assignment_age=jnp.minimum(carry.age.astype(jnp.float32) / 3.0, 1.0),
            max_speed=env.max_speed,
            max_omega=env.max_omega,
        )
        normalized = raw.astype(jnp.float32).at[..., :8].divide(20.0)
        finite_best = jnp.where(jnp.isfinite(ctx["best"]), ctx["best"], 0.0)
        r = ctx["current_residual"]
        agent = jnp.stack(
            (
                jnp.minimum(carry.age / float(full_options), 1.0),
                jnp.clip(ctx["stall"] / 3.0, 0.0, 4.0),
                finite_best / (1.0 + finite_best),
                r / (1.0 + r),
                ctx["keep"].astype(jnp.float32),
                ctx["current_open"].astype(jnp.float32),
                jnp.broadcast_to(1.0 - carry.steps[:, None] / float(max_steps), carry.age.shape),
            ),
            axis=-1,
        ).astype(jnp.float32)
        quaternion = carry.state.quat.astype(jnp.float32)
        quaternion = quaternion / jnp.maximum(
            jnp.linalg.norm(quaternion, axis=-1, keepdims=True), 1.0e-8
        )
        quaternion = jnp.where(quaternion[..., :1] < 0, -quaternion, quaternion)
        agent = jnp.concatenate((agent, quaternion), axis=-1)
        edge = jnp.stack(
            (
                ctx["fixed"],
                ctx["blocked"],
                ctx["current_edges"],
                jnp.broadcast_to(carry.state.active_targets[:, None, :], ctx["fixed"].shape),
                jnp.broadcast_to(carry.state.visited[:, None, :], ctx["fixed"].shape),
            ),
            axis=-1,
        ).astype(jnp.float32)
        features = jnp.concatenate(
            (normalized, jnp.broadcast_to(agent[:, :, None, :], raw.shape[:-1] + (11,)), edge),
            axis=-1,
        )
        inputs = {
            "features": features,
            "geometric_cost": jax.vmap(env._geometry_assignment_cost)(carry.state.pos).astype(
                jnp.float32
            ),
            "unavailable": ctx["unavailable"],
            "fixed_edges": ctx["fixed"],
            "blocked_edges": ctx["blocked"],
            "fallback_assignment": carry.assignment,
        }
        return inputs

    def coordinator(carry):
        return {
            "assignment": carry.assignment,
            "assignment_age": carry.age,
            "stall_age": carry.stall,
            "best_residual": jnp.where(jnp.isfinite(carry.best), carry.best, 0.0),
            "best_residual_initialized": jnp.isfinite(carry.best),
            "elapsed_steps": carry.steps,
            "done": carry.done,
        }

    def strict_action_valid(inputs, assignment):
        clipped = jnp.clip(assignment, 0, env.num_targets - 1)
        in_range = (assignment >= 0) & (assignment < env.num_targets)
        unavailable = jnp.take_along_axis(inputs["unavailable"], clipped, axis=1)
        blocked = jnp.take_along_axis(inputs["blocked_edges"], clipped[..., None], axis=2)[..., 0]
        live = in_range & ~unavailable
        matching = jax.nn.one_hot(clipped, env.num_targets, dtype=jnp.bool_) & live[..., None]
        fallback = in_range & unavailable & (assignment == inputs["fallback_assignment"])
        valid = jnp.all((assignment == -1) | live | fallback, axis=1)
        valid &= jnp.all(~live | ~blocked, axis=1)
        valid &= jnp.all(jnp.sum(matching, axis=1) <= 1, axis=1)
        valid &= jnp.all(~inputs["fixed_edges"] | matching, axis=(1, 2))
        # Zero edge weights give the maximum feasible number of assignments.
        zero_logits = jnp.where(inputs["blocked_edges"], -jnp.inf, 0.0)
        maximum, _ = exact_assignment(
            zero_logits, inputs["unavailable"], inputs["fixed_edges"], inputs["fallback_assignment"]
        )
        maximum_live = (maximum >= 0) & ~jnp.take_along_axis(
            inputs["unavailable"], jnp.maximum(maximum, 0), axis=1
        )
        valid &= jnp.sum(live, axis=1) == jnp.sum(maximum_live, axis=1)
        return valid

    def accepting_agents(state):
        dist = safe_norm(env.targets[None, None, :, :] - state.pos[:, :, None, :], axis=-1)
        axis = quat_rotate(
            state.quat,
            jnp.broadcast_to(jnp.array([0.0, 0.0, 1.0], dtype=state.pos.dtype), state.pos.shape),
        )
        rel = env.surface_points[None, None, :, :] - state.pos[:, :, None, :]
        alignment = jnp.sum(
            axis[:, :, None, :] * rel / safe_norm(rel, axis=-1, keepdims=True), axis=-1
        )
        stable = (safe_norm(state.vel, axis=-1) <= env.visit_max_speed) & (
            safe_norm(state.omega, axis=-1) <= env.visit_max_omega
        )
        return (
            (dist < env.visit_radius)
            & (alignment > env.visit_alignment)
            & stable[..., None]
            & state.active_targets[:, None, :]
        ).transpose((0, 2, 1))

    def advance_batch(keys, states, actions):
        if num_envs != 32 or training_phase is not None:
            return _step_batch(env, keys, states, actions)
        # The controller comparison solves 32 missions in four groups of eight.
        grouped = jax.tree.map(lambda x: x.reshape((4, 8, *x.shape[1:])), (keys, states, actions))
        result = jax.lax.map(lambda batch: _step_batch(env, *batch), grouped)
        return jax.tree.map(lambda x: x.reshape((32, *x.shape[2:])), result)

    def physical_step(carry, global_step, params, sigma, step_limit):
        active = _active_lanes(carry.done, carry.steps, step_limit)

        def advance(carry):
            rng, step_key = jax.random.split(carry.rng)
            goals, surfaces = resolve_execution_goals(
                carry.state, carry.assignment, env.viewpoints, env.surface_points
            )
            step_state = carry.state.replace(assigned_target=carry.assignment)
            obs = _override_viewpoint_obs(env, carry.obs, step_state, goals, surfaces)
            mean = execution.controller(params, obs)
            latent = mean
            if training_phase is not None:
                noise = jax.random.normal(
                    jax.random.fold_in(step_key, 5223), mean.shape, dtype=mean.dtype
                )
                latent = mean + sigma * noise
            action = decode(obs, latent)
            action = jnp.where(active[:, None, None], action, 0.0)
            next_obs, next_state, reward, done, info = advance_batch(
                jax.random.split(step_key, num_envs), step_state, action
            )
            next_obs = _select_reset(~active, next_obs, carry.obs)
            next_state = jax.tree.map(
                lambda new, old: _select_reset(~active, new, old), next_state, carry.state
            )
            new_visits = active[:, None] & next_state.visited & ~carry.state.visited
            actual_agents = accepting_agents(next_state) & new_visits[..., None]
            entry_age, delay, count = _capture_timing(
                carry.entry_age,
                carry.assignment,
                carry.state.pos,
                env.targets,
                env.visit_radius,
                actual_agents,
            )
            min_pair = info["sampled_min_pair_distance"]
            station, raw = info["sampled_min_station_clearance"], info["min_station_raw_clearance"]
            path = jnp.sum(safe_norm(next_state.pos - carry.state.pos, axis=-1), axis=1)
            effort = jnp.mean(jnp.sum(action * action, axis=-1), axis=1)
            qp_bad = ~(
                info["translation_qp_feasible"]
                & info["attitude_qp_feasible"]
                & info["translation_qp_finite"]
                & info["attitude_qp_finite"]
            )
            qp_fallback = (
                info["translation_qp_numerical_fallback_used"]
                | info["attitude_qp_numerical_fallback_used"]
            )
            qp_priority = (
                info["translation_qp_collision_priority_used"]
                | info["attitude_qp_collision_priority_used"]
            )
            qp_residual = jnp.maximum(
                info["translation_qp_max_inequality_residual"],
                info["attitude_qp_max_inequality_residual"],
            )
            qp_iterations = jnp.maximum(
                info["translation_qp_iterations"], info["attitude_qp_iterations"]
            )
            out = carry._replace(
                obs=next_obs,
                state=next_state,
                done=carry.done | (active & done[:, 0]),
                rng=rng,
                steps=carry.steps + active.astype(jnp.int32),
                path=carry.path + (path * active).astype(jnp.float32),
                effort=carry.effort + (effort * active).astype(jnp.float32),
                control=carry.control + info["control_integrals"] * active[:, None],
                pair_bad=carry.pair_bad
                + (active & (min_pair < env.nominal_shield.min_separation)).astype(jnp.int32),
                station_bad=carry.station_bad + (active & (station < 0)).astype(jnp.int32),
                pair_physical_bad=carry.pair_physical_bad
                + (active & (min_pair < 2.0 * env.body_radius)).astype(jnp.int32),
                station_raw_bad=carry.station_raw_bad + (active & (raw < 0)).astype(jnp.int32),
                min_pair=jnp.minimum(carry.min_pair, jnp.where(active, min_pair, jnp.inf)).astype(
                    jnp.float32
                ),
                min_station=jnp.minimum(
                    carry.min_station, jnp.where(active, station, jnp.inf)
                ).astype(jnp.float32),
                min_station_raw=jnp.minimum(
                    carry.min_station_raw, jnp.where(active, raw, jnp.inf)
                ).astype(jnp.float32),
                min_station_control=jnp.minimum(
                    carry.min_station_control,
                    jnp.where(active, info["min_station_control_clearance"], jnp.inf),
                ).astype(jnp.float32),
                visit_step=jnp.where(new_visits, carry.steps[:, None] + 1, carry.visit_step),
                visit_agents=carry.visit_agents | actual_agents,
                entry_age=entry_age,
                capture_steps=carry.capture_steps + delay,
                capture_count=carry.capture_count + count,
                qp_bad=carry.qp_bad + (active & qp_bad).astype(jnp.int32),
                qp_fallback=carry.qp_fallback + (active & qp_fallback).astype(jnp.int32),
                qp_priority=carry.qp_priority + (active & qp_priority).astype(jnp.int32),
                qp_max_residual=jnp.maximum(
                    carry.qp_max_residual, jnp.where(active, qp_residual, 0)
                ).astype(jnp.float32),
                qp_max_iterations=jnp.maximum(
                    carry.qp_max_iterations, jnp.where(active, qp_iterations, 0)
                ).astype(jnp.int32),
            )
            if training_phase is not None:
                sample = training_step(
                    training_phase,
                    env,
                    step_state,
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
                )
                return out, sample
            return out

        running = (global_step < max_steps) & jnp.any(active)
        if training_phase is not None:
            return jax.lax.cond(running, advance, lambda c: (c, empty_sample), carry)
        out = jax.lax.cond(running, advance, lambda value: value, carry)
        trace = (
            {
                "pos": out.state.pos,
                "quat": out.state.quat,
                "vel": out.state.vel,
                "omega": out.state.omega,
                "assignment": out.assignment,
                "visited": out.state.visited,
                "done": out.done,
                "valid_mask": (~carry.done) & (global_step < max_steps),
            }
            if record_lowlevel
            else None
        )
        return out, trace

    if training_phase is not None:
        from safehmarl.control.learning import empty_training_step

        empty_sample = empty_training_step(num_envs, env.num_agents, env.obs_dim)

    def collect(
        actor_variables,
        key,
        deterministic=False,
        initial_state=None,
        controller_params=None,
        sigma=None,
        step_limit=None,
    ):
        if step_limit is not None and training_phase is None:
            raise ValueError("A step limit applies only to controller training")
        reset_key, physics_key = jax.random.split(key)
        if initial_state is None:
            obs, state = _reset_batch(env, jax.random.split(reset_key, num_envs))
        else:
            state = (
                initial_state
                if isinstance(initial_state, InspectionState)
                else InspectionState(**initial_state)
            )
            if state.pos.shape != (num_envs, env.num_agents, 3):
                raise ValueError("Initial state dimensions do not match the rollout")
            obs = obs_dict_to_array(env, jax.vmap(env.get_obs)(state))
        initial_state = state
        if training_phase is not None and sigma is None:
            raise ValueError("Training requires a policy standard deviation")
        params = execution.controller_params if controller_params is None else controller_params
        zero = jnp.zeros((num_envs,), dtype=jnp.float32)
        integer = jnp.zeros((num_envs,), dtype=jnp.int32)
        agent_integer = jnp.zeros((num_envs, 3), dtype=jnp.int32)
        carry = CollectorCarry(
            obs,
            state,
            jnp.zeros((num_envs,), jnp.bool_),
            jnp.full((num_envs, 3), -1, jnp.int32),
            agent_integer,
            agent_integer,
            jnp.full((num_envs, 3), jnp.inf, jnp.float32),
            physics_key,
            integer,
            zero,
            zero,
            jnp.zeros((num_envs, 4), dtype=jnp.float32),
            integer,
            integer,
            integer,
            integer,
            jnp.full_like(zero, jnp.inf),
            jnp.full_like(zero, jnp.inf),
            jnp.full_like(zero, jnp.inf),
            jnp.full_like(zero, jnp.inf),
            jnp.full((num_envs, 16), max_steps + 1, jnp.int32),
            jnp.zeros((num_envs, 16, 3), jnp.bool_),
            agent_integer,
            integer,
            integer,
            integer,
            integer,
            integer,
            integer,
            zero,
            integer,
        )
        policy_key = jax.random.fold_in(physics_key, 61110202)

        def option(carry, index):
            ctx = context(carry)
            inputs = make_inputs(carry, ctx)
            output = policy_apply(
                actor_variables, inputs, jax.random.fold_in(policy_key, index), deterministic
            )
            trace = output["trace"]
            proposed = field(trace, "assignment").astype(jnp.int32)
            valid = _active_lanes(carry.done, carry.steps, step_limit)
            strict_valid = strict_action_valid(inputs, proposed) & field(trace, "consistent")
            assignment = jnp.where(valid[:, None], proposed, carry.assignment)
            changed = (carry.assignment < 0) | (assignment != carry.assignment)
            switches = jnp.sum(ctx["current_open"] & changed & valid[:, None], axis=1).astype(
                jnp.int32
            )
            committed = carry._replace(
                assignment=assignment,
                entry_age=jnp.where(changed, 0, carry.entry_age),
                age=jnp.where(valid[:, None], jnp.where(changed, 1, carry.age + 1), carry.age),
                stall=jnp.where(valid[:, None], jnp.where(changed, 0, ctx["stall"]), carry.stall),
                best=jnp.where(
                    valid[:, None],
                    jnp.where(changed, residual(carry.state, assignment), ctx["best"]),
                    carry.best,
                ).astype(jnp.float32),
                switches=carry.switches + switches,
            )
            after, low_trace = jax.lax.scan(
                lambda c, step: physical_step(c, step, params, sigma, step_limit),
                committed,
                index * option_steps + jnp.arange(option_steps),
            )
            elapsed = after.steps - carry.steps
            complete = jnp.all(after.state.visited | ~after.state.active_targets, axis=1)
            unsafe = (after.pair_bad > 0) | (after.station_bad > 0)
            terminal_unsafe = valid & after.done & complete & unsafe
            reward = -elapsed.astype(jnp.float32) / float(max_steps)
            reward -= jnp.where(
                terminal_unsafe, (max_steps - after.steps) / float(max_steps), 0.0
            ).astype(jnp.float32)
            records = {
                **inputs,
                "trace": trace,
                "log_prob": output["log_prob"],
                "entropy": output["entropy"],
                "value": output["value"],
                "action": assignment,
                "reward": reward,
                "reward_elapsed": -elapsed.astype(jnp.float32) / float(max_steps),
                "elapsed_steps": elapsed,
                "elapsed_seconds": elapsed.astype(jnp.float32) * float(env.dt),
                "done": after.done,
                "valid_mask": valid,
                "decision_mask": valid & (field(trace, "decision_mask") > 0),
                "strict_valid": strict_valid,
                "new_visits": after.state.visited & ~carry.state.visited,
                "complete": complete,
                "safe_complete": complete & ~unsafe,
                "coordinator_before": coordinator(carry),
                "coordinator_after": coordinator(after),
                "state_snapshot": carry.state,
                "obs_snapshot": carry.obs,
                "physics_rng_snapshot": jnp.broadcast_to(carry.rng, (num_envs,) + carry.rng.shape),
                "lowlevel": low_trace,
            }
            return after, records

        final, records = jax.lax.scan(option, carry, jnp.arange(options, dtype=jnp.int32))
        complete = jnp.all(final.state.visited | ~final.state.active_targets, axis=1)
        safe = complete & (final.pair_bad == 0) & (final.station_bad == 0)
        restricted = jnp.where(safe, final.steps, max_steps)
        exposure = jnp.maximum(final.steps, 1) * (env.num_agents * env.dt)
        rms = jnp.sqrt(final.control[:, 2:] / exposure[:, None])
        duration = final.steps.astype(jnp.float32) * float(env.dt)
        coverage = jnp.sum(final.state.visited & final.state.active_targets, axis=1) / jnp.maximum(
            jnp.sum(final.state.active_targets, axis=1), 1
        )
        mission_return = (
            1050.0 * coverage
            - jnp.where(safe, duration, 960.0)
            - 4.0 * final.control[:, 0]
            - 1.3 * final.control[:, 1]
            - 90.0 * rms[:, 0]
            - 55.0 * rms[:, 1]
        )
        metrics = {
            "steps": final.steps,
            "duration_s": duration,
            "restricted_steps": restricted,
            "restricted_duration_s": restricted.astype(jnp.float32) * float(env.dt),
            "success": complete,
            "safe_success": safe,
            "done": final.done,
            "coverage": coverage,
            "mission_return": mission_return,
            "near_field_s": final.capture_steps * env.dt / jnp.maximum(final.capture_count, 1),
            "near_field_samples": final.capture_count,
            "applied_delta_v_m_s": final.control[:, 0],
            "applied_torque_impulse_n_m_s": final.control[:, 1],
            "translation_correction_rms_m_s2": rms[:, 0],
            "rotation_correction_rms_n_m": rms[:, 1],
            "path_m": final.path,
            "nominal_effort": final.effort,
            "unfinished_switches": final.switches,
            "pair_bad": final.pair_bad,
            "station_bad": final.station_bad,
            "pair_physical_violation_steps": final.pair_physical_bad,
            "station_raw_center_violation_steps": final.station_raw_bad,
            "min_pair_distance_m": final.min_pair,
            "min_pair_design_clearance_m": final.min_pair - env.nominal_shield.min_separation,
            "min_pair_physical_clearance_m": final.min_pair - 2.0 * env.body_radius,
            "min_station_physical_clearance_m": final.min_station,
            "min_station_raw_clearance_m": final.min_station_raw,
            "min_station_control_clearance_m": final.min_station_control,
            "first_visit_step": final.visit_step,
            "first_visit_accepting_agents": final.visit_agents,
            "active_targets": final.state.active_targets,
            "visited_targets": final.state.visited,
            "qp_nonfeasible_or_nonfinite_policy_steps": final.qp_bad,
            "qp_numerical_fallback_policy_steps": final.qp_fallback,
            "qp_collision_priority_policy_steps": final.qp_priority,
            "qp_max_inequality_residual": final.qp_max_residual,
            "qp_max_selected_solver_iterations": final.qp_max_iterations,
            "valid_options": jnp.sum(records["valid_mask"], axis=0),
            "effective_decisions": jnp.sum(records["decision_mask"], axis=0),
            "all_actions_strict_valid": jnp.all(
                records["strict_valid"] | ~records["valid_mask"], axis=0
            ),
            "return": jnp.sum(records["reward"], axis=0),
            "return_endpoint_error": jnp.sum(records["reward"], axis=0)
            + restricted.astype(jnp.float32) / float(max_steps),
        }
        return {
            "option_records": records,
            "final_metrics": metrics,
            "initial_state": initial_state,
            "final_state": final.state,
            "final_coordinator": coordinator(final),
        }

    return jax.jit(collect, static_argnames=("deterministic",)) if jit else collect
