"""Bounded working set solver for diagonal strictly convex quadratic programs."""

from __future__ import annotations

import operator
from typing import Any, NamedTuple

REASON_CERTIFIED = 0
REASON_ITERATION_LIMIT = 1
REASON_INVALID_INPUT = 2
REASON_RANK_FAILURE = 3
REASON_NONFINITE = 4
REASON_CAPACITY = 5
REASON_REPEATED_ROW = 6
REASON_UNREPRESENTED_BOUND = 7
REASON_KKT_REJECTED = 8
DEFAULT_TOL = 1e-4
PARALLEL_DIRECTION_TOL = 1e-7


class WorkingSetCandidate(NamedTuple):
    u: Any
    dual: Any
    certified: Any
    iterations: Any
    active_count: Any
    active_indices: Any
    residuals: Any
    reason: Any
    warm_seed_used: Any


class _State(NamedTuple):
    indices: Any
    count: Any
    u: Any
    dual: Any
    solution_indices: Any
    solution_count: Any
    iterations: Any
    stopped: Any
    reason: Any


def _parallel_dominance_replacement(C, d, active, new_row, new_rhs, Pdiag, lower, upper):
    """Find a near-parallel working row dominated by the incoming inequality.

    The implication is checked over the actuator box with a floating point margin."""
    import jax.numpy as jnp

    old_white = C / jnp.sqrt(Pdiag)
    new_white = new_row / jnp.sqrt(Pdiag)
    old_norm = jnp.linalg.norm(old_white, axis=1)
    new_norm = jnp.linalg.norm(new_white)
    old_unit = old_white / jnp.where(old_norm > 0, old_norm, 1)[:, None]
    new_unit = new_white / jnp.where(new_norm > 0, new_norm, 1)
    direction_error2 = jnp.sum((old_unit - new_unit) ** 2, axis=1)
    new_norm2 = jnp.dot(new_row, new_row)
    gamma = (C @ new_row) / jnp.where(new_norm2 > 0, new_norm2, 1)
    delta = C - gamma[:, None] * new_row
    support = jnp.sum(jnp.where(delta >= 0, delta * upper, delta * lower), axis=1)
    box_magnitude = jnp.maximum(jnp.abs(lower), jnp.abs(upper))
    scale = (1 + jnp.abs(d) + jnp.abs(gamma * new_rhs)
        + jnp.sum(jnp.abs(C) * box_magnitude, axis=1)
        + jnp.abs(gamma) * jnp.sum(jnp.abs(new_row) * box_magnitude))
    roundoff = 64 * C.shape[1] * jnp.finfo(C.dtype).eps * scale
    domination_upper = gamma * new_rhs + support + roundoff
    eligible = (active & (old_norm > 0) & (new_norm > 0) & (new_norm2 > 0)
        & (gamma > 0) & (direction_error2 <= PARALLEL_DIRECTION_TOL ** 2)
        & jnp.isfinite(direction_error2) & jnp.isfinite(gamma)
        & jnp.isfinite(domination_upper) & jnp.isfinite(roundoff)
        & (domination_upper <= d))
    replacement = jnp.argmax(jnp.where(eligible, d - domination_upper, -jnp.inf)).astype(jnp.int32)
    return jnp.any(eligible), replacement


def generate_working_set_candidate(
    Pdiag, q, G, h, lower, upper,
    *, max_active=8, max_iterations=12, warm_u=None,
    feasibility_tol=DEFAULT_TOL, stationarity_tol=DEFAULT_TOL,
    complementarity_tol=DEFAULT_TOL, dual_tol=DEFAULT_TOL,
    rank_tol=1e-10, no_equalities=True,
):
    """Solve a bounded sequence of equality projections for G u <= h.

    The objective is 0.5 u.T diag(Pdiag) u + q.T u. Omitted row multipliers
    are zero. Candidate acceptance checks all inequalities and actuator bounds."""
    import jax
    import jax.numpy as jnp
    import jax.scipy.linalg as jsp

    from safehmarl.safety.projection import verify_projection_candidate

    capacity, rounds = operator.index(max_active), operator.index(max_iterations)
    if capacity < 1 or rounds < 1:
        raise ValueError("max_active and max_iterations must be positive static integers")
    incoming = (Pdiag,q,G,h,lower,upper)
    arrays = tuple(jnp.asarray(x) for x in incoming)
    precision_preserved = all(getattr(source,"dtype",None) is None
        or str(jnp.dtype(source.dtype)) == str(effective.dtype)
        for source,effective in zip(incoming,arrays))
    dtype = jnp.result_type(*arrays,jnp.float32)
    Pdiag,q,G,h,lower,upper = (jnp.asarray(x,dtype=dtype) for x in arrays)
    if Pdiag.ndim != 1 or Pdiag.shape[0] == 0:
        raise ValueError("Pdiag must be a nonempty vector")
    n = Pdiag.shape[0]
    if any(x.shape != (n,) for x in (q,lower,upper)):
        raise ValueError("q/lower/upper must match Pdiag")
    if G.ndim != 2 or G.shape[1] != n or h.shape != (G.shape[0],):
        raise ValueError("G must have shape (M,N), h shape (M,)")
    m, capacity = G.shape[0], min(capacity,n)
    positions = jnp.arange(capacity,dtype=jnp.int32)
    blank_indices = jnp.full((capacity,),-1,dtype=jnp.int32)
    zero_dual, zero_bound_dual = jnp.zeros((m,),dtype=dtype),jnp.zeros((n,),dtype=dtype)
    tolerances = jnp.asarray([feasibility_tol,stationarity_tol,complementarity_tol,dual_tol],dtype=dtype)
    valid = (
        jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in (Pdiag,q,G,h,lower,upper)]))
        & jnp.all(Pdiag > 0) & jnp.all(lower <= upper)
        & jnp.all(jnp.isfinite(tolerances) & (tolerances >= 0) & (tolerances <= DEFAULT_TOL))
        & jnp.isfinite(jnp.asarray(rank_tol)) & (rank_tol > 0)
        & jnp.asarray(precision_preserved)
        & jnp.asarray(no_equalities,dtype=bool)
    )
    safe_Pdiag = jnp.where(jnp.isfinite(Pdiag) & (Pdiag > 0),Pdiag,jnp.ones_like(Pdiag))
    center = -q/safe_Pdiag
    valid = valid & jnp.all(jnp.isfinite(center))
    warm_seed_used = jnp.asarray(False)
    indices, count = blank_indices,jnp.asarray(0,dtype=jnp.int32)
    if warm_u is not None:
        warm = jnp.asarray(warm_u,dtype=dtype)
        if warm.shape != (n,):
            raise ValueError("warm_u must have shape (N,)")
    if m:
        center_violation = G@center-h
        seed = jnp.argmax(center_violation).astype(jnp.int32)
        if warm_u is not None:
            eligible = jnp.all(jnp.isfinite(warm)) & (jnp.abs(G@warm-h) <= feasibility_tol) \
                & (center_violation > feasibility_tol)
            warm_seed_used = jnp.any(eligible)
            seed = jnp.where(warm_seed_used,
                jnp.argmax(jnp.where(eligible,center_violation,-jnp.inf)).astype(jnp.int32),seed)
        use_seed = valid & (center_violation[seed] > feasibility_tol)
        indices = indices.at[0].set(jnp.where(use_seed,seed,-1))
        count = use_seed.astype(jnp.int32)
        warm_seed_used = warm_seed_used & use_seed

    center_feasible = jnp.all(G@center-h <= feasibility_tol) \
        & jnp.all(lower-center <= feasibility_tol) & jnp.all(center-upper <= feasibility_tol)
    initial = _State(indices,count,center,zero_dual,blank_indices,jnp.asarray(0,dtype=jnp.int32),
        jnp.asarray(0,dtype=jnp.int32),~valid | center_feasible,
        jnp.where(valid,REASON_ITERATION_LIMIT,REASON_INVALID_INPUT).astype(jnp.int32))

    def stop(state,reason):
        return state._replace(stopped=jnp.asarray(True),reason=jnp.asarray(reason,dtype=jnp.int32))

    def solve_round(state):
        active = positions < state.count
        safe_indices = jnp.maximum(state.indices,0)
        C = jnp.where(active[:,None],G[safe_indices],0)
        d = jnp.where(active,h[safe_indices],0)
        # No ridge, diagonal shift or objective perturbation of the real block.
        gram = (C/safe_Pdiag)@C.T + jnp.diag((~active).astype(dtype))
        factor = jnp.linalg.cholesky(gram)
        scale = jnp.max(jnp.where(active,jnp.diag(gram),0),initial=0)
        rank_ok = jnp.all(jnp.isfinite(factor)) \
            & jnp.all(jnp.where(active,jnp.diag(factor)**2 > rank_tol*scale,True))
        state = state._replace(iterations=state.iterations+1)

        def project(_):
            multiplier = jsp.cho_solve((factor,True),jnp.where(active,C@center-d,0))
            u = center-(C.T@multiplier)/safe_Pdiag
            dual = zero_dual.at[safe_indices].add(jnp.where(active,multiplier,0))
            solved = state._replace(u=u,dual=dual,solution_indices=state.indices,solution_count=state.count)
            finite = jnp.all(jnp.isfinite(u)) & jnp.all(jnp.isfinite(multiplier)) & jnp.all(jnp.isfinite(dual))

            def pivot(_):
                negative_position = jnp.argmin(jnp.where(active,multiplier,jnp.inf)).astype(jnp.int32)
                has_negative = jnp.any(active & (multiplier < -dual_tol))

                def remove(_):
                    shifted = jnp.where(positions >= negative_position,
                        state.indices[jnp.minimum(positions+1,capacity-1)],state.indices)
                    shifted = shifted.at[capacity-1].set(-1)
                    return solved._replace(indices=shifted,count=state.count-1)

                def add_or_finish(_):
                    violation = G@u-h
                    row = jnp.argmax(violation).astype(jnp.int32)
                    row_violated = violation[row] > feasibility_tol
                    bounds_violated = jnp.any(lower-u > feasibility_tol) | jnp.any(u-upper > feasibility_tol)

                    def add(_):
                        repeated = jnp.any(active & (state.indices == row))
                        replace, replacement = _parallel_dominance_replacement(
                            C, d, active, G[row], h[row], safe_Pdiag, lower, upper)

                        def append(_):
                            reason = jnp.where(repeated,REASON_REPEATED_ROW,REASON_CAPACITY)
                            return jax.lax.cond(repeated | (state.count >= capacity),
                                lambda _:stop(solved,reason),
                                lambda _:solved._replace(indices=state.indices.at[state.count].set(row),count=state.count+1),
                                operand=None)

                        return jax.lax.cond(replace & ~repeated,
                            lambda _:solved._replace(indices=state.indices.at[replacement].set(row)),
                            append,operand=None)

                    return jax.lax.cond(row_violated,add,
                        lambda _:stop(solved,jnp.where(bounds_violated,REASON_UNREPRESENTED_BOUND,REASON_KKT_REJECTED)),
                        operand=None)

                return jax.lax.cond(has_negative,remove,add_or_finish,operand=None)

            return jax.lax.cond(finite,pivot,lambda _:stop(solved,REASON_NONFINITE),operand=None)

        return jax.lax.cond(rank_ok,project,lambda _:stop(state,REASON_RANK_FAILURE),operand=None)

    if m:
        state = jax.lax.while_loop(
            lambda current:(~current.stopped) & (current.iterations < rounds),
            solve_round,initial)
    else:
        state = initial
    certified,residuals = verify_projection_candidate(Pdiag,q,G,h,lower,upper,state.u,state.dual,
        zero_bound_dual,zero_bound_dual,feasibility_tol=feasibility_tol,stationarity_tol=stationarity_tol,
        complementarity_tol=complementarity_tol,dual_tol=dual_tol,no_equalities=no_equalities)
    failed = (state.reason != REASON_ITERATION_LIMIT) & (state.reason != REASON_KKT_REJECTED)
    certified = certified & valid & ~failed
    residuals = residuals._replace(input_valid=residuals.input_valid & valid)
    reason = jnp.where(certified,REASON_CERTIFIED,state.reason)
    return WorkingSetCandidate(state.u,state.dual,certified,state.iterations,state.solution_count,
        state.solution_indices,residuals,reason,warm_seed_used)
