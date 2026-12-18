"""Working set QP solve with complete constraint checks and QPax fallback."""

from __future__ import annotations

import operator

ROUTE_NAME = "working_set_qpax"
INPUT_ORDER = ("z", "u_des", "target_points", "active_points")
MAX_ACTIVE = 8
MAX_ROUNDS = 12
NATIVE_MAX_ITER = 240


def _route_complete_batch(accepted, candidate_result, fallback):
    """Select the candidate batch when every mission passes the KKT checks."""
    import jax
    import jax.numpy as jnp

    return jax.lax.cond(jnp.all(accepted), lambda _: candidate_result,
                        lambda _: fallback(), operand=None)


def _candidate_result(cbf, z, u_des, P, q, A, b, G, h, candidate, lower, upper):
    """Compute complete-problem residuals and diagnostics for a candidate."""
    import jax.numpy as jnp

    from safehmarl.safety.diagnostics import QPDiagnostics
    from safehmarl.safety.projection import verify_projection_candidate

    # Match the original solver's problem result precision; matrices are untouched.
    problem_dtype = jnp.result_type(P, q, A, b, G, h)
    x = jnp.asarray(candidate.u, dtype=problem_dtype)
    dual = jnp.asarray(candidate.dual, dtype=problem_dtype)
    Pdiag = jnp.diag(P)
    diagonal = jnp.all(P == jnp.diag(Pdiag))
    no_equalities = A.shape[0] == 0
    zero_bounds = jnp.zeros_like(x)
    tol = cbf.solver_tol
    certified, _ = verify_projection_candidate(
        Pdiag, q, G, h, lower, upper, x, dual, zero_bounds, zero_bounds,
        feasibility_tol=tol, stationarity_tol=tol,
        complementarity_tol=tol, dual_tol=tol, no_equalities=no_equalities,
    )
    full_stationarity = P @ x + q + G.T @ dual
    max_dual_residual = jnp.max(jnp.abs(full_stationarity))
    actual_slack = h - G @ x
    duality_gap = jnp.abs(jnp.dot(actual_slack, dual))
    accepted = (candidate.certified & certified & diagonal & jnp.asarray(no_equalities)
                & jnp.all(jnp.isfinite(P)) & jnp.all(jnp.isfinite(A)) & jnp.all(jnp.isfinite(b))
                & jnp.all(jnp.isfinite(full_stationarity)) & jnp.isfinite(duality_gap)
                & (max_dual_residual <= tol))

    # Same selected-command and nominal-residual formulas as the native helper.
    safe = x[:cbf.m]
    bounded_des = u_des
    if cbf.control_constrained:
        u_min = jnp.asarray(cbf.u_min, dtype=z.dtype)
        u_max = jnp.asarray(cbf.u_max, dtype=z.dtype)
        safe = jnp.clip(safe, u_min, u_max)
        bounded_des = jnp.clip(u_des, u_min, u_max)
        control_scale = jnp.maximum(jnp.abs(u_min), jnp.abs(u_max))
    else:
        control_scale = jnp.maximum(jnp.abs(bounded_des), jnp.ones_like(bounded_des))
    finite = jnp.all(jnp.isfinite(safe))
    safe = jnp.where(finite, safe, bounded_des)
    max_residual = jnp.max(jnp.maximum(G @ safe - h, 0.0))
    nominal_residual = jnp.maximum(G @ bounded_des - h, 0.0)
    row_scale = (jnp.sum(jnp.abs(G) * control_scale[None, :], axis=-1)
                 + jnp.abs(h) + jnp.asarray(1.0e-6, dtype=z.dtype))
    normalized = (nominal_residual / row_scale).astype(z.dtype)
    feasible = finite & (max_residual <= jnp.asarray(cbf.solver_tol, dtype=z.dtype))
    accepted = accepted & feasible & jnp.all(jnp.isfinite(normalized))
    diagnostics = QPDiagnostics(
        solver_converged=jnp.asarray(accepted, dtype=jnp.bool_),
        finite=finite, feasible=feasible,
        iterations=jnp.asarray(candidate.iterations, dtype=jnp.int32),
        max_inequality_residual=max_residual, max_dual_residual=max_dual_residual,
        duality_gap=duality_gap, max_nominal_violation=jnp.max(normalized),
        mean_nominal_violation=jnp.mean(normalized),
        collision_priority_used=jnp.asarray(False), numerical_fallback_used=jnp.asarray(False),
    )
    return accepted, (safe, diagnostics, normalized)


def make_working_set_solver(cbf, max_iter=NATIVE_MAX_ITER):
    """Bind a diagonal-QP working set solver with a QPax fallback.

    The returned callable takes state, nominal input, surface points and active
    pointing masks. Its .batch method evaluates one leading mission axis."""
    max_iter = operator.index(max_iter)
    if max_iter != NATIVE_MAX_ITER:
        raise ValueError("Keep the native max_iter=240")
    if cbf.relax_qp or not cbf.control_constrained:
        raise ValueError("This optional route requires the native bounded hard QP")
    import jax
    import jax.numpy as jnp
    from jax.custom_batching import custom_vmap

    from safehmarl.safety.diagnostics import _solve_qp_data_with_diagnostics
    from safehmarl.safety.working_set import generate_working_set_candidate

    # Preserve the actual bound values for the certificate, independent of z dtype.
    lower, upper = jnp.asarray(cbf.u_min), jnp.asarray(cbf.u_max)

    def assemble(z, u_des, target_points, active_points):
        z = jnp.asarray(z)
        u_des = jnp.asarray(u_des, dtype=z.dtype)
        return z, u_des, cbf.qp_data(z, u_des, target_points, active_points)

    def batch(z, u_des, target_points, active_points):
        arrays = tuple(jnp.asarray(value) for value in (z, u_des, target_points, active_points))
        if arrays[0].ndim != 2 or arrays[0].shape[0] == 0:
            raise ValueError("Batched z must have shape (B,Nstate), B>0")
        count = arrays[0].shape[0]
        if any(value.ndim == 0 or value.shape[0] != count for value in arrays):
            raise ValueError("All four arrays must have the same leading mission axis")
        z0, nominal, matrices = jax.vmap(assemble)(*arrays)

        def generate(z_lane, nominal_lane, P, q, A, b, G, h):
            candidate = generate_working_set_candidate(
                jnp.diag(P), q, G, h, lower, upper,
                max_active=MAX_ACTIVE, max_iterations=MAX_ROUNDS, warm_u=None,
                feasibility_tol=cbf.solver_tol, stationarity_tol=cbf.solver_tol,
                complementarity_tol=cbf.solver_tol, dual_tol=cbf.solver_tol,
                no_equalities=(A.shape[0] == 0),
            )
            return _candidate_result(cbf, z_lane, nominal_lane, P, q, A, b, G, h,
                                      candidate, lower, upper)

        accepted, candidate_result = jax.vmap(generate)(z0, nominal, *matrices)

        def fallback():
            return jax.vmap(lambda state, command, P, q, A, b, G, h:
                _solve_qp_data_with_diagnostics(cbf, state, command, P, q, A, b, G, h,
                                                max_iter=max_iter))(z0, nominal, *matrices)

        return _route_complete_batch(accepted, candidate_result, fallback)

    @custom_vmap
    def single(z, u_des, target_points, active_points):
        result = batch(*(jnp.asarray(value)[None] for value in (z, u_des, target_points, active_points)))
        return jax.tree.map(lambda value: value[0], result)

    @single.def_vmap
    def mission_rule(axis_size, in_batched, z, u_des, target_points, active_points):
        if axis_size < 1 or len(in_batched) != 4 or any(not isinstance(flag, bool) for flag in in_batched):
            raise ValueError("Use one nonempty mission vmap over four array leaves")
        values = (z, u_des, target_points, active_points)
        arrays = tuple(jnp.asarray(value) if mapped else
                       jnp.broadcast_to(jnp.asarray(value), (axis_size,) + jnp.asarray(value).shape)
                       for value, mapped in zip(values, in_batched))
        result = batch(*arrays)
        return result, jax.tree.map(lambda _: True, result)

    single.batch = batch
    single.route_name = ROUTE_NAME
    return single
