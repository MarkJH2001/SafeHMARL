"""Exact batched three-inspector assignment with optional idle actions.

Among currently assignable agents it first maximizes the number assigned to
distinct open targets, then maximizes the sum of their edge logits.  A logit of
``-1e9`` or lower is an unavailable edge, as used by the evaluator's failed-edge
mask.  Fixed edges are retained regardless of that score mask.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

INVALID_EDGE_LOGIT = -1.0e9


def exact_assignment(logits, visited, fixed_edges=None, fallback_assignment=None):
    """Return ``(assignment, selected_logit_sum)`` for a batch of three agents.

    Only new edges contribute to the score. The third inspector's three best
    feasible targets suffice because the first two can block at most two.
    """
    logits = jnp.asarray(logits)
    visited = jnp.asarray(visited, dtype=jnp.bool_)
    if logits.ndim != 3 or logits.shape[1] != 3 or logits.shape[2] < 1:
        raise ValueError("logits must have shape (batch, 3, positive target_count)")
    batch_size, _, target_count = logits.shape
    if visited.shape != (batch_size, target_count):
        raise ValueError("visited must have shape (batch, target_count)")

    if fixed_edges is None:
        fixed = jnp.zeros_like(logits, dtype=jnp.bool_)
    else:
        fixed = jnp.asarray(fixed_edges) > 0
        if fixed.shape != logits.shape:
            raise ValueError("fixed_edges must have the same shape as logits")
    fixed_agent = jnp.any(fixed, axis=-1)
    fixed_target = jnp.argmax(fixed, axis=-1).astype(jnp.int32)
    if fallback_assignment is None:
        fallback = jnp.full((batch_size, 3), -1, dtype=jnp.int32)
    else:
        fallback = jnp.asarray(fallback_assignment, dtype=jnp.int32)
        if fallback.shape != (batch_size, 3):
            raise ValueError("fallback_assignment must have shape (batch, 3)")
        fallback_valid = (fallback >= 0) & (fallback < target_count)
        fallback = jnp.where(fallback_valid, fallback, -1)
    assignment = jnp.where(fixed_agent, fixed_target, fallback)
    agent_open = ~fixed_agent
    target_open = (~visited) & (~jnp.any(fixed, axis=1))

    # Enumerate the first two agents' target or idle choices.  For each pair,
    # the third agent takes its best unblocked edge.  Its top three edges suffice.
    choices = jnp.arange(target_count + 1, dtype=jnp.int32)
    first_choice = jnp.repeat(choices, target_count + 1)
    second_choice = jnp.tile(choices, target_count + 1)
    pair_count = (target_count + 1) ** 2
    first_selected = first_choice < target_count
    second_selected = second_choice < target_count
    first_index = jnp.minimum(first_choice, target_count - 1)
    second_index = jnp.minimum(second_choice, target_count - 1)

    first_score = logits[:, 0, first_index]
    second_score = logits[:, 1, second_index]
    first_valid = (~first_selected[None, :]) | (
        agent_open[:, 0, None]
        & target_open[:, first_index]
        & jnp.isfinite(first_score)
        & (first_score > INVALID_EDGE_LOGIT)
    )
    second_valid = (~second_selected[None, :]) | (
        agent_open[:, 1, None]
        & target_open[:, second_index]
        & jnp.isfinite(second_score)
        & (second_score > INVALID_EDGE_LOGIT)
    )
    distinct = (~first_selected) | (~second_selected) | (first_choice != second_choice)
    pair_valid = first_valid & second_valid & distinct[None, :]

    third_valid = (
        agent_open[:, 2, None]
        & target_open
        & jnp.isfinite(logits[:, 2, :])
        & (logits[:, 2, :] > INVALID_EDGE_LOGIT)
    )
    third_logits = jnp.where(third_valid, logits[:, 2, :], -jnp.inf)
    top_scores, top_targets = jax.lax.top_k(third_logits, min(3, target_count))
    top_scores = jnp.broadcast_to(
        top_scores[:, None, :], (batch_size, pair_count, top_scores.shape[-1])
    )
    top_targets = jnp.broadcast_to(top_targets[:, None, :], top_scores.shape)
    third_eligible = (
        jnp.isfinite(top_scores)
        & (top_targets != first_choice[None, :, None])
        & (top_targets != second_choice[None, :, None])
    )
    third_selected = jnp.any(third_eligible, axis=-1)
    third_rank = jnp.argmax(jnp.where(third_eligible, top_scores, -jnp.inf), axis=-1)
    third_target = jnp.take_along_axis(top_targets, third_rank[..., None], axis=-1)[..., 0]
    third_score = jnp.take_along_axis(top_scores, third_rank[..., None], axis=-1)[..., 0]

    cardinality = (
        first_selected[None, :].astype(jnp.int32)
        + second_selected[None, :].astype(jnp.int32)
        + third_selected.astype(jnp.int32)
    )
    total_score = (
        jnp.where(first_selected[None, :], first_score, 0.0)
        + jnp.where(second_selected[None, :], second_score, 0.0)
        + jnp.where(third_selected, third_score, 0.0)
    )
    maximum_cardinality = jnp.max(jnp.where(pair_valid, cardinality, -1), axis=-1)
    candidate_score = jnp.where(
        pair_valid & (cardinality == maximum_cardinality[:, None]),
        total_score,
        -jnp.inf,
    )
    best_pair = jnp.argmax(candidate_score, axis=-1)
    rows = jnp.arange(batch_size)
    chosen_first = first_choice[best_pair]
    chosen_second = second_choice[best_pair]
    chosen_third = jnp.where(
        third_selected[rows, best_pair],
        third_target[rows, best_pair],
        target_count,
    )
    chosen = jnp.stack((chosen_first, chosen_second, chosen_third), axis=-1)
    selected = chosen < target_count
    assignment = jnp.where(selected, chosen, assignment)

    # An unselected agent keeps a fallback only when that target is already
    # completed.
    clipped = jnp.clip(assignment, 0, target_count - 1)
    fallback_open = (assignment >= 0) & ~jnp.take_along_axis(visited, clipped, axis=1)
    assignment = jnp.where(agent_open & ~selected & fallback_open, -1, assignment)
    return assignment.astype(jnp.int32), total_score[rows, best_pair]
