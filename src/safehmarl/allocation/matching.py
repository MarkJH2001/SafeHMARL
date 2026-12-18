"""Exact feasible matching and assignment composition."""
from __future__ import annotations

import itertools
import math
from functools import lru_cache
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class MatchingDistribution(NamedTuple):
    choices: jax.Array
    maximum_cardinality_support: jax.Array
    logits: jax.Array
    log_probs: jax.Array
    probabilities: jax.Array
    entropy: jax.Array
    cardinality: jax.Array
    decision_mask: jax.Array
    consistent: jax.Array

class PolicyActionTrace(NamedTuple):
    assignment: jax.Array
    new_assignment: jax.Array
    action_index: jax.Array
    selected_agents: jax.Array
    selected_targets: jax.Array
    selected_valid: jax.Array
    log_prob: jax.Array
    entropy: jax.Array
    decision_mask: jax.Array
    consistent: jax.Array
    cardinality: jax.Array

@lru_cache(maxsize=48)
def enumerate_matchings(num_agents: int = 3, num_targets: int = 16) -> np.ndarray:
    """Unique row-ordered partial matchings, with -1 meaning no new edge."""
    if not 1 <= num_agents <= 3 or not 1 <= num_targets <= 16:
        raise ValueError("supported dimensions are 1..3 agents and 1..16 targets")
    choices = []
    for row in itertools.product((*range(num_targets), -1), repeat=num_agents):
        selected = [target for target in row if target >= 0]
        if len(selected) == len(set(selected)):
            choices.append(row)
    result = np.asarray(choices, dtype=np.int32)
    result.setflags(write=False)
    return result

def _prepare(scores, unavailable, fixed_edges, blocked_edges):
    scores = jnp.asarray(scores, dtype=jnp.float32)
    if scores.ndim != 3:
        raise ValueError("scores must have shape [batch, agents, targets]")
    batch, agents, targets = scores.shape
    choices = jnp.asarray(enumerate_matchings(agents, targets))
    unavailable = jnp.asarray(unavailable, dtype=jnp.bool_)
    fixed = jnp.asarray(fixed_edges, dtype=jnp.bool_)
    blocked = jnp.asarray(blocked_edges, dtype=jnp.bool_)
    if unavailable.shape != (batch, targets) or fixed.shape != scores.shape or blocked.shape != scores.shape:
        raise ValueError("inconsistent score and feasibility shapes")
    fixed_agent = jnp.any(fixed, axis=-1)
    fixed_target = jnp.any(fixed, axis=1)
    consistent = (
        jnp.all(jnp.sum(fixed, axis=-1) <= 1, axis=-1)
        & jnp.all(jnp.sum(fixed, axis=1) <= 1, axis=-1)
        & ~jnp.any(fixed & unavailable[:, None, :], axis=(1, 2))
        & jnp.all(jnp.isfinite(scores), axis=(1, 2))
    )
    # A blocked edge restricts NEW choices. A retained endpoint stays reserved.
    eligible = (~fixed_agent[:, :, None] & ~fixed_target[:, None, :]
                & ~unavailable[:, None, :] & ~blocked)
    selected = choices >= 0
    clipped = jnp.maximum(choices, 0)
    chosen_eligible = eligible[:, jnp.arange(agents)[None, :], clipped]
    feasible = jnp.all(~selected[None, :, :] | chosen_eligible, axis=-1)
    cardinalities = jnp.sum(selected, axis=-1, dtype=jnp.int32)
    maximum = jnp.max(jnp.where(feasible, cardinalities[None, :], -1), axis=-1)
    support = feasible & (cardinalities[None, :] == maximum[:, None])
    return scores, choices, selected, clipped, support, maximum, consistent

def _temperature(value):
    if isinstance(value, (float, int)) and (not math.isfinite(value) or value <= 0):
        raise ValueError("temperature must be finite and positive")
    return jnp.asarray(value, dtype=jnp.float32)

def matching_distribution(scores, unavailable, fixed_edges, blocked_edges, *, temperature=0.5):
    """Exact distribution on feasible maximum-cardinality new matchings."""
    scores, choices, selected, clipped, support, maximum, consistent = _prepare(
        scores, unavailable, fixed_edges, blocked_edges)
    agents = scores.shape[1]
    safe_scores = jnp.where(jnp.isfinite(scores), scores, 0.0)
    gathered = safe_scores[:, jnp.arange(agents)[None, :], clipped]
    energy = jnp.sum(jnp.where(selected[None, :, :], gathered, 0.0), axis=-1)
    logits = jnp.where(support, energy / _temperature(temperature), -jnp.inf)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    probabilities = jnp.exp(log_probs)
    finite_log = jnp.where(support, log_probs, 0.0)
    entropy = -jnp.sum(probabilities * finite_log, axis=-1)
    return MatchingDistribution(choices, support, logits, log_probs, probabilities,
                                entropy.astype(jnp.float32), maximum,
                                ((maximum > 0) & consistent).astype(jnp.float32), consistent)

def _compose(new_assignment, unavailable, fixed_edges, fallback_assignment):
    batch, agents = new_assignment.shape
    targets = unavailable.shape[-1]
    fixed = jnp.asarray(fixed_edges, dtype=jnp.bool_)
    retained = jnp.any(fixed, axis=-1)
    if fallback_assignment is None:
        fallback = jnp.full((batch, agents), -1, dtype=jnp.int32)
    else:
        fallback = jnp.asarray(fallback_assignment, dtype=jnp.int32)
        if fallback.shape != (batch, agents):
            raise ValueError("fallback_assignment must have shape [batch, agents]")
        fallback = jnp.where((fallback >= 0) & (fallback < targets), fallback, -1)
    # Only completed/unavailable fallback goals may be retained without owning
    # a new target. An unselected open fallback is replaced by idle.
    fallback_unavailable = jnp.take_along_axis(
        jnp.asarray(unavailable, dtype=jnp.bool_), jnp.maximum(fallback, 0), axis=1)
    fallback = jnp.where((fallback >= 0) & fallback_unavailable, fallback, -1)
    result = jnp.where(new_assignment >= 0, new_assignment, fallback)
    return jnp.where(retained, jnp.argmax(fixed, axis=-1), result).astype(jnp.int32)

def joint_matching_policy(scores, unavailable, fixed_edges, blocked_edges, *, key=None,
                          fallback_assignment=None, replay=None, temperature=0.5):
    """Sample, MAP, or replay a whole matching; key=None selects exact MAP."""
    distribution = matching_distribution(scores, unavailable, fixed_edges, blocked_edges,
                                         temperature=temperature)
    batch, agents, _ = scores.shape
    count = distribution.choices.shape[0]
    if replay is not None:
        index = jnp.asarray(getattr(replay, "action_index", replay), dtype=jnp.int32)
    elif key is None:
        index = jnp.argmax(distribution.logits, axis=-1).astype(jnp.int32)
    else:
        index = jax.random.categorical(key, distribution.logits, axis=-1).astype(jnp.int32)
    if index.shape != (batch,):
        raise ValueError("whole-matching action_index must have shape [batch]")
    in_range = (index >= 0) & (index < count)
    safe_index = jnp.clip(index, 0, count - 1)
    rows = jnp.arange(batch)
    consistent = (distribution.consistent & in_range
                  & distribution.maximum_cardinality_support[rows, safe_index])
    new_assignment = distribution.choices[safe_index]
    assignment = _compose(new_assignment, unavailable, fixed_edges, fallback_assignment)
    log_prob = jnp.where(consistent, distribution.log_probs[rows, safe_index], -jnp.inf)
    empty = jnp.full((batch, agents), -1, dtype=jnp.int32)
    return PolicyActionTrace(assignment, new_assignment, index, empty, empty,
                             jnp.zeros((batch, agents), dtype=jnp.bool_),
                             log_prob.astype(jnp.float32), distribution.entropy,
                             distribution.decision_mask, consistent, distribution.cardinality)
