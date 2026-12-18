"""Geometry-regularized selection of complete candidate matchings."""
from __future__ import annotations

import math
from collections.abc import Mapping

import jax
import jax.numpy as jnp

from .joint_value import JointExecutionInputs
from .matching import MatchingDistribution, PolicyActionTrace, _compose, matching_distribution

REMAINING_HORIZON_FEATURE = 28

def _field(inputs, name):
    return inputs[name] if isinstance(inputs, Mapping) else getattr(inputs, name)

def _settings(geometry_scale, coefficient, temperature):
    for name, value in (("geometry_scale", geometry_scale), ("temperature", temperature)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError("coefficient must be finite and nonnegative")

def joint_value_distribution(model, variables, inputs, *, geometry_scale=10.0,
                             coefficient=10.0, temperature=0.5):
    """Joint energies on exactly the feasible new matching support."""
    _settings(geometry_scale, coefficient, temperature)
    features = jnp.asarray(_field(inputs, "features"), jnp.float32)
    if features.ndim != 4 or features.shape[-1] <= REMAINING_HORIZON_FEATURE:
        raise ValueError("features must contain the F38 remaining-horizon channel")
    geometric_cost = jnp.asarray(_field(inputs, "geometric_cost"), jnp.float32)
    unavailable = jnp.asarray(_field(inputs, "unavailable"), jnp.bool_)
    fixed = jnp.asarray(_field(inputs, "fixed_edges"), jnp.bool_)
    blocked = jnp.asarray(_field(inputs, "blocked_edges"), jnp.bool_)
    fallback = jnp.asarray(_field(inputs, "fallback_assignment"), jnp.int32)
    remaining = features[:, 0, 0, REMAINING_HORIZON_FEATURE]
    joint_inputs = JointExecutionInputs(features, geometric_cost, unavailable, fixed,
                                        blocked, fallback, remaining)

    base = matching_distribution(-geometric_cost / geometry_scale, unavailable,
                                 fixed, blocked, temperature=temperature)
    groups = features.shape[0]
    candidates = jnp.broadcast_to(base.choices[None], (groups,) + base.choices.shape)
    encoded = model.apply(variables, joint_inputs, method=model.encode_state)
    prediction = model.apply(variables, encoded, candidates, method=model.score_candidates)
    cost = jnp.asarray(prediction.cost, jnp.float32)
    if cost.shape != base.logits.shape:
        raise ValueError("joint model cost must have shape [batch, enumerated matchings]")
    finite = jnp.isfinite(cost)
    safe_cost = jnp.where(finite, cost, 0.0)
    anchor = jnp.argmax(base.maximum_cardinality_support, axis=-1)
    reference = jnp.take_along_axis(safe_cost, anchor[:, None], axis=1)
    logits = jnp.where(base.maximum_cardinality_support,
        base.logits - (coefficient / temperature) * (safe_cost - reference), -jnp.inf)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    probabilities = jnp.exp(log_probs)
    entropy = -jnp.sum(probabilities * jnp.where(base.maximum_cardinality_support,
                                                log_probs, 0.0), axis=-1)
    horizon_consistent = (jnp.isfinite(remaining) & (remaining >= 0.0) & (remaining <= 1.0)
        & jnp.all(features[..., REMAINING_HORIZON_FEATURE] == remaining[:, None, None], axis=(1, 2)))
    consistent = (base.consistent & horizon_consistent
        & jnp.all(jnp.isfinite(features), axis=(1, 2, 3))
        & jnp.all(~base.maximum_cardinality_support | finite, axis=-1))
    return MatchingDistribution(base.choices, base.maximum_cardinality_support, logits,
        log_probs, probabilities, entropy.astype(jnp.float32), base.cardinality,
        ((base.cardinality > 0) & consistent).astype(jnp.float32), consistent)

def joint_value_matching_policy(model, variables, inputs, *, key=None, deterministic=False,
                                 replay=None, geometry_scale=10.0, coefficient=10.0,
                                 temperature=0.5):
    """MAP, sample, or replay one joint matching with a common likelihood."""
    distribution = joint_value_distribution(model, variables, inputs,
        geometry_scale=geometry_scale, coefficient=coefficient, temperature=temperature)
    groups, agents, _ = _field(inputs, "geometric_cost").shape
    if replay is not None:
        index = jnp.asarray(getattr(replay, "action_index", replay), jnp.int32)
    elif key is None:
        index = jnp.argmax(distribution.logits, axis=-1).astype(jnp.int32)
    else:
        index = jax.lax.cond(jnp.asarray(deterministic, jnp.bool_),
            lambda _: jnp.argmax(distribution.logits, axis=-1).astype(jnp.int32),
            lambda _: jax.random.categorical(key, distribution.logits, axis=-1).astype(jnp.int32),
            operand=None)
    if index.shape != (groups,):
        raise ValueError("whole-matching action_index must have shape [batch]")
    in_range = (index >= 0) & (index < distribution.choices.shape[0])
    safe_index = jnp.clip(index, 0, distribution.choices.shape[0] - 1)
    rows = jnp.arange(groups)
    consistent = (distribution.consistent & in_range
        & distribution.maximum_cardinality_support[rows, safe_index])
    new = distribution.choices[safe_index]
    assignment = _compose(new, _field(inputs, "unavailable"), _field(inputs, "fixed_edges"),
                          _field(inputs, "fallback_assignment"))
    empty = jnp.full((groups, agents), -1, jnp.int32)
    return PolicyActionTrace(assignment, new, index, empty, empty,
        jnp.zeros((groups, agents), jnp.bool_),
        jnp.where(consistent, distribution.log_probs[rows, safe_index], -jnp.inf).astype(jnp.float32),
        distribution.entropy, distribution.decision_mask, consistent, distribution.cardinality)

def make_joint_value_policy(model, geometry_scale=10.0, coefficient=10.0, temperature=0.5):
    """Return the full-mission collector's policy callback."""
    _settings(geometry_scale, coefficient, temperature)

    def apply(variables, inputs, key, deterministic, *, replay=None):
        trace = joint_value_matching_policy(model, variables, inputs, key=key,
            deterministic=deterministic, replay=replay, geometry_scale=geometry_scale,
            coefficient=coefficient, temperature=temperature)
        return {"trace": trace, "log_prob": trace.log_prob, "entropy": trace.entropy,
                "value": jnp.zeros_like(trace.log_prob)}

    return apply
