"""Conditional collision priority retry over a batch of missions."""

from __future__ import annotations


def _select_lanes(mask, selected, original):
    """Choose complete batched pytrees, preserving the original lane otherwise."""
    import jax
    import jax.numpy as jnp

    def choose(new, old):
        lane_mask = mask.reshape(mask.shape + (1,) * (new.ndim - mask.ndim))
        return jnp.where(lane_mask, new, old)

    return jax.tree.map(choose, selected, original)


def _conditional_priority_retry(use_priority, main_safe, main_diagnostics, retry):
    """Keep the retry's scalar condition outside its batched solve.

    ``retry`` is a zero-argument function returning (batched_safe, batched_diag).
    The true branch selects retry outputs only in lanes that originally need
    it. It deliberately retries the complete batch when any lane needs retry.
    """
    import jax
    import jax.numpy as jnp

    def restore(_):
        retry_safe, retry_diagnostics = retry()
        retry_diagnostics = retry_diagnostics._replace(
            collision_priority_used=jnp.ones_like(use_priority, dtype=bool),
        )
        return _select_lanes(use_priority, (retry_safe, retry_diagnostics),
                             (main_safe, main_diagnostics))

    return jax.lax.cond(jnp.any(use_priority), restore,
                        lambda _: (main_safe, main_diagnostics), operand=None)
