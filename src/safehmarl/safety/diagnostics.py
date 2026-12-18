"""Diagnostic access to the hard QP solved by a CBFpy safety filter."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import qpax


class QPDiagnostics(NamedTuple):
    """Scalar numerical diagnostics for one hard-constrained CBFpy QP."""

    solver_converged: jnp.ndarray
    finite: jnp.ndarray
    feasible: jnp.ndarray
    iterations: jnp.ndarray
    max_inequality_residual: jnp.ndarray
    max_dual_residual: jnp.ndarray
    duality_gap: jnp.ndarray
    max_nominal_violation: jnp.ndarray
    mean_nominal_violation: jnp.ndarray
    collision_priority_used: jnp.ndarray
    numerical_fallback_used: jnp.ndarray


def empty_qp_diagnostics(dtype=jnp.float32) -> QPDiagnostics:
    """Return neutral diagnostics for a disabled safety filter."""
    return QPDiagnostics(
        solver_converged=jnp.asarray(True),
        finite=jnp.asarray(True),
        feasible=jnp.asarray(True),
        iterations=jnp.asarray(0, dtype=jnp.int32),
        max_inequality_residual=jnp.asarray(0.0, dtype=dtype),
        max_dual_residual=jnp.asarray(0.0, dtype=dtype),
        duality_gap=jnp.asarray(0.0, dtype=dtype),
        max_nominal_violation=jnp.asarray(0.0, dtype=dtype),
        mean_nominal_violation=jnp.asarray(0.0, dtype=dtype),
        collision_priority_used=jnp.asarray(False),
        numerical_fallback_used=jnp.asarray(False),
    )


def _solve_qp_data_with_diagnostics(
    cbf,
    z,
    u_des,
    P,
    q,
    A,
    b,
    G,
    h,
    *,
    max_iter: int,
):
    x, slack, inequality_dual, equality_dual, converged, iterations = qpax.solve_qp(
        P,
        q,
        A,
        b,
        G,
        h,
        solver_tol=cbf.solver_tol,
        max_iter=max_iter,
    )

    safe = x[: cbf.m]
    bounded_des = u_des
    if cbf.control_constrained:
        u_min = jnp.asarray(cbf.u_min, dtype=z.dtype)
        u_max = jnp.asarray(cbf.u_max, dtype=z.dtype)
        safe = jnp.clip(safe, u_min, u_max)
        bounded_des = jnp.clip(u_des, u_min, u_max)
        control_scale = jnp.maximum(jnp.abs(u_min), jnp.abs(u_max))
    else:
        control_scale = jnp.maximum(
            jnp.abs(bounded_des),
            jnp.ones_like(bounded_des),
        )
    finite = jnp.all(jnp.isfinite(safe))
    safe = jnp.where(finite, safe, bounded_des)
    max_residual = jnp.max(jnp.maximum(G @ safe - h, 0.0))
    dual_residual = P @ x + q + G.T @ inequality_dual
    if A.shape[0] > 0:
        dual_residual = dual_residual + A.T @ equality_dual
    max_dual_residual = jnp.max(jnp.abs(dual_residual))
    duality_gap = jnp.abs(jnp.dot(slack, inequality_dual))
    nominal_residual = jnp.maximum(G @ bounded_des - h, 0.0)
    row_scale = (
        jnp.sum(jnp.abs(G) * control_scale[None, :], axis=-1)
        + jnp.abs(h)
        + jnp.asarray(1.0e-6, dtype=z.dtype)
    )
    normalized_nominal_violation = (nominal_residual / row_scale).astype(z.dtype)
    feasible = finite & (max_residual <= jnp.asarray(cbf.solver_tol, dtype=z.dtype))
    diagnostics = QPDiagnostics(
        solver_converged=jnp.asarray(converged, dtype=jnp.bool_),
        finite=finite,
        feasible=feasible,
        iterations=jnp.asarray(iterations, dtype=jnp.int32),
        max_inequality_residual=max_residual,
        max_dual_residual=max_dual_residual,
        duality_gap=duality_gap,
        max_nominal_violation=jnp.max(normalized_nominal_violation),
        mean_nominal_violation=jnp.mean(normalized_nominal_violation),
        collision_priority_used=jnp.asarray(False),
        numerical_fallback_used=jnp.asarray(False),
    )
    return safe, diagnostics, normalized_nominal_violation
