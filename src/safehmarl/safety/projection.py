"""Residual checks for a diagonal quadratic projection."""

from __future__ import annotations

from typing import Any, NamedTuple

DEFAULT_TOL = 1e-4

class KKTResiduals(NamedTuple):
    """Absolute infinity-norm residuals and validity flags (scalar per QP)."""

    primal: Any
    stationarity: Any
    complementarity: Any
    dual: Any
    finite: Any
    input_valid: Any


def _maximum_abs(value):
    import jax.numpy as jnp

    return jnp.max(jnp.abs(value), initial=jnp.asarray(0, dtype=value.dtype))


def _maximum_negative(value):
    import jax.numpy as jnp

    return jnp.maximum(jnp.asarray(0, dtype=value.dtype), jnp.max(-value, initial=0))


def verify_projection_candidate(
    Pdiag, q, G, h, lower, upper, u, dual, lower_dual, upper_dual,
    *, feasibility_tol=1e-4, stationarity_tol=1e-4,
    complementarity_tol=1e-4, dual_tol=1e-4, no_equalities=True,
):
    """Check primal feasibility, stationarity, complementarity and dual signs.

    For G u <= h and actuator bounds, stationarity is
    Pdiag * u + q + G.T @ dual - lower_dual + upper_dual = 0.
    This verifier accepts diagonal positive-definite objectives without equalities."""
    import jax.numpy as jnp

    margins = h - G @ u
    lower_margins = u - lower
    upper_margins = upper - u
    stationarity_vector = Pdiag * u + q + G.T @ dual - lower_dual + upper_dual
    primal = jnp.maximum(
        _maximum_negative(margins),
        jnp.maximum(_maximum_negative(lower_margins), _maximum_negative(upper_margins)),
    )
    stationarity = _maximum_abs(stationarity_vector)
    complementarity = jnp.maximum(
        _maximum_abs(dual * margins),
        jnp.maximum(_maximum_abs(lower_dual * lower_margins),
                    _maximum_abs(upper_dual * upper_margins)),
    )
    dual_residual = jnp.maximum(
        _maximum_negative(dual),
        jnp.maximum(_maximum_negative(lower_dual), _maximum_negative(upper_dual)),
    )
    tolerances = jnp.asarray(
        [feasibility_tol, stationarity_tol, complementarity_tol, dual_tol],
        dtype=u.dtype,
    )
    input_finite = (
        jnp.all(jnp.isfinite(Pdiag)) & jnp.all(jnp.isfinite(q))
        & jnp.all(jnp.isfinite(G)) & jnp.all(jnp.isfinite(h))
        & jnp.all(jnp.isfinite(lower)) & jnp.all(jnp.isfinite(upper))
        & jnp.all(jnp.isfinite(tolerances))
    )
    input_valid = (
        input_finite & jnp.all(Pdiag > 0) & jnp.all(lower <= upper)
        & jnp.all(tolerances >= 0) & jnp.asarray(no_equalities, dtype=bool)
    )
    finite = (
        input_finite & jnp.all(jnp.isfinite(u)) & jnp.all(jnp.isfinite(dual))
        & jnp.all(jnp.isfinite(lower_dual)) & jnp.all(jnp.isfinite(upper_dual))
        & jnp.all(jnp.isfinite(margins)) & jnp.all(jnp.isfinite(lower_margins))
        & jnp.all(jnp.isfinite(upper_margins))
        & jnp.all(jnp.isfinite(stationarity_vector))
        & jnp.all(jnp.isfinite(jnp.stack((primal, stationarity, complementarity, dual_residual))))
    )
    residuals = KKTResiduals(primal, stationarity, complementarity, dual_residual, finite, input_valid)
    certified = (
        input_valid & finite & (primal <= tolerances[0])
        & (stationarity <= tolerances[1]) & (complementarity <= tolerances[2])
        & (dual_residual <= tolerances[3])
    )
    return certified, residuals
