"""Rolling VRP and centralized HAAL for the Gateway inspection task.

The two allocators share a travel time estimate and dispatch one viewpoint
per inspector at each decision. VRP minimizes the longest open route
(Hibbard et al., doi:10.2514/1.G007127). HAAL maximizes interval benefits
with a switching penalty (Holder et al., doi:10.2514/1.G008363).
"""

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from .matching import enumerate_matchings

SERVICE_SECONDS = 4.0
OPTION_SECONDS = 16.0
BENEFIT_SCALE_SECONDS = 32.0


@lru_cache
def _routing_tables(inspectors, targets):
    """Enumerate static waypoint subsets and disjoint team route partitions."""
    layers = tuple(
        np.array(
            [mask for mask in range(1, 1 << targets) if mask.bit_count() == size], dtype=np.int32
        )
        for size in range(2, targets + 1)
    )
    owners = np.indices((inspectors,) * targets, dtype=np.int32).reshape(targets, -1).T
    bits = np.left_shift(1, np.arange(targets, dtype=np.int32))
    partitions = np.sum(
        np.where(
            owners[:, None, :] == np.arange(inspectors, dtype=np.int32)[None, :, None], bits, 0
        ),
        axis=-1,
        dtype=np.int32,
    )
    return bits, layers, partitions


def rolling_route_assignment(first_cost, transfer_cost, remaining, fixed, first_allowed):
    """Dispatch as many inspectors as possible, then minimize makespan and total cost.

    A retained viewpoint must head its route. A blocked edge excludes only
    the first leg, leaving that viewpoint available later in the route.
    """
    inspectors, targets = first_cost.shape
    if not 1 <= targets <= 8:
        raise ValueError("Rolling routing supports one to eight compact targets")
    bits, layers, partitions = _routing_tables(inspectors, targets)
    bits = jnp.asarray(bits)
    dtype = jnp.result_type(first_cost, jnp.float32)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    first_cost = jnp.asarray(first_cost, dtype=dtype)
    transfer_cost = jnp.asarray(transfer_cost, dtype=dtype)

    # suffix[mask, start] excludes the cost of arriving at start. Held--Karp
    # needs only this shared table because transfer costs are inspector-independent.
    target_ids = jnp.arange(targets)
    suffix = jnp.full((1 << targets, targets), inf)
    suffix = suffix.at[bits, target_ids].set(0)
    for layer in layers:
        layer = jnp.asarray(layer)
        contains_start = (layer[:, None] & bits[None, :]) != 0
        rest = jnp.where(contains_start, layer[:, None] ^ bits[None, :], 0)
        edge_and_tail = transfer_cost[None, :, :] + suffix[rest]
        best_suffix = jnp.min(edge_and_tail, axis=-1)
        suffix = suffix.at[layer].set(jnp.where(contains_start, best_suffix, inf))

    fixed_edges = fixed[:, None] == target_ids[None, :]
    allowed = jnp.where(fixed[:, None] >= 0, fixed_edges, first_allowed)
    first_cost = jnp.where(allowed, first_cost, inf)
    route_options = first_cost[:, None, :] + suffix[None, :, :]
    route_cost = jnp.min(route_options, axis=-1).at[:, 0].set(0)
    route_head = jnp.argmin(route_options, axis=-1)

    live_bits = jnp.sum(jnp.where(remaining, bits, 0), dtype=jnp.int32)
    fixed_bits = jnp.sum(jnp.where(fixed_edges, bits[None, :], 0), axis=-1, dtype=jnp.int32)
    partitions = jnp.asarray(partitions)
    route_masks = partitions & live_bits
    inspector_ids = jnp.arange(inspectors)
    costs = route_cost[inspector_ids, route_masks]
    feasible = jnp.all(jnp.isfinite(costs) & ((route_masks & fixed_bits) == fixed_bits), axis=-1)
    cardinality = jnp.sum(route_masks != 0, axis=-1)
    most_dispatched = jnp.max(jnp.where(feasible, cardinality, -1))
    eligible = feasible & (cardinality == most_dispatched)
    makespan = jnp.where(eligible, jnp.max(costs, axis=-1), inf)
    total = jnp.where(eligible & (makespan == jnp.min(makespan)), jnp.sum(costs, axis=-1), inf)
    best_masks = route_masks[jnp.argmin(total)]
    best_heads = route_head[inspector_ids, best_masks].astype(jnp.int32)
    return jnp.where(jnp.any(feasible) & (best_masks != 0), best_heads, -1)


@lru_cache(maxsize=8)
def _partitions(horizon):
    def enumerate_from(start):
        if start == horizon:
            yield ()
        for stop in range(start + 1, horizon + 1):
            for suffix in enumerate_from(stop):
                yield ((start, stop), *suffix)

    return np.asarray(
        [
            sequence + ((horizon, horizon),) * (horizon - len(sequence))
            for sequence in enumerate_from(0)
        ],
        dtype=np.int32,
    )


def _first_matching(benefits, feasible, previous, switch_penalty):
    """Choose the best partition by the centralized HAAL interval rule."""
    horizon, agent_count, slot_count = benefits.shape
    candidates = jnp.asarray(enumerate_matchings(agent_count, slot_count - 1))
    slots = jnp.where(candidates >= 0, candidates, slot_count - 1)
    agents = jnp.arange(agent_count)[None, :]
    cardinality = jnp.sum(candidates >= 0, axis=-1)
    legal = jnp.all(feasible[:, agents, slots], axis=-1)
    first_cardinality = jnp.max(jnp.where(legal[0], cardinality, -1))
    edge_value = jnp.sum(benefits[:, agents, slots], axis=-1)
    cumulative_value = jnp.pad(jnp.cumsum(edge_value, axis=0), ((1, 0), (0, 0)))
    cumulative_invalid = jnp.pad(jnp.cumsum(~legal, axis=0), ((1, 0), (0, 0)))

    def evaluate(partition):
        def visit(carry, interval):
            prior, first, total = carry
            start, stop = interval
            valid = cumulative_invalid[start] == cumulative_invalid[stop]
            valid &= (start > 0) | (cardinality == first_cardinality)
            handover = switch_penalty * jnp.sum(candidates != prior[None, :], axis=-1)
            score = cumulative_value[stop] - cumulative_value[start] - handover
            score = jnp.where(valid, score, -jnp.inf)
            best = jnp.argmax(score)
            live = start < stop
            choice = jnp.where(live, candidates[best], prior)
            first = jnp.where(start == 0, choice, first)
            total += jnp.where(live, score[best], 0)
            return (choice, first, total), None

        initial = (previous, previous, jnp.zeros((), benefits.dtype))
        (_, first, value), _ = jax.lax.scan(visit, initial, partition)
        return first, value

    matches, values = jax.vmap(evaluate)(jnp.asarray(_partitions(horizon)))
    return matches[jnp.argmax(values)]


def allocate_haal(
    first_cost,
    transfer_cost,
    remaining,
    fixed,
    first_allowed,
    previous,
    *,
    horizon=2,
    switch_penalty=0.1,
):
    """Return compact heads, using -1 for an idle inspector.

    Costs are ETAs in seconds. The transfer matrix stores the ETA from its
    row viewpoint to its column viewpoint, including the same capture
    allowance as first_cost. A layer benefit is 32 / (32 + ETA). The switch
    penalty shares those dimensionless benefit units.
    """
    first_cost = jnp.asarray(first_cost)
    agent_count, target_count = first_cost.shape
    if (
        transfer_cost.shape != (target_count, target_count)
        or remaining.shape != (target_count,)
        or fixed.shape != (agent_count,)
        or first_allowed.shape != (agent_count, target_count)
        or previous.shape != (agent_count,)
    ):
        raise ValueError("HAAL ETA, mask and assignment dimensions must agree")
    if horizon < 1:
        raise ValueError("HAAL horizon must be positive")

    layers = jnp.arange(horizon)
    offsets = layers.astype(first_cost.dtype) * OPTION_SECONDS
    targets = jnp.arange(target_count)
    heads = fixed[:, None] == targets[None, :]
    held = jnp.any(heads, axis=1)
    index = jnp.maximum(fixed, 0)
    eta = jnp.maximum(first_cost[jnp.arange(agent_count), index], 1.0e-6)
    held_at_layer = held[None, :] & ((offsets[:, None] < eta[None, :]) | (layers[:, None] == 0))
    predicted_finished = jnp.any(
        (held[None, :] & ~held_at_layer)[..., None] & heads[None, ...], axis=1
    )
    live_targets = remaining[None, :] & ~predicted_finished
    elapsed_ratio = jnp.minimum(offsets[:, None] / eta[None, :], 1.0) * held[None, :]
    times = (1 - elapsed_ratio[..., None]) * first_cost[None, ...] + elapsed_ratio[
        ..., None
    ] * transfer_cost[index][None, ...]
    admissible = live_targets[:, None, :] & (~held_at_layer[..., None] | heads[None, ...])
    admissible = admissible.at[0].set(admissible[0] & (first_allowed | heads))
    benefit = BENEFIT_SCALE_SECONDS / (BENEFIT_SCALE_SECONDS + jnp.maximum(times, 0))
    return _first_matching(
        jnp.pad(benefit, ((0, 0), (0, 0), (0, 1))),
        jnp.concatenate((admissible, ~held_at_layer[..., None]), axis=-1),
        previous,
        switch_penalty,
    )


def make_route_policy(method, env):
    """Map the full catalog to the mission's eight viewpoints and back."""
    count = env.active_target_count
    if not 1 <= count <= 8:
        raise ValueError("Route policies require one to eight active viewpoints")

    def distances(point):
        starts = jnp.broadcast_to(point, (env.num_agents, 3))
        return env._geometry_assignment_cost(starts)[0]

    travel = jax.vmap(distances)(env.viewpoints) / env.max_speed + SERVICE_SECONDS
    travel = travel.at[jnp.diag_indices(len(env.viewpoints))].set(0.0)

    def dispatch(inputs):
        active = jnp.nonzero(inputs["features"][0, :, -2] > 0.5, size=count)[0]
        remaining = ~inputs["unavailable"][active]
        retained = inputs["fixed_edges"][:, active]
        fixed = jnp.where(retained.any(axis=1), retained.argmax(axis=1), -1)
        allowed = remaining[None, :] & ~inputs["blocked_edges"][:, active]
        previous = inputs["fallback_assignment"]
        first = inputs["geometric_cost"][:, active] / env.max_speed + SERVICE_SECONDS
        transfers = travel[active[:, None], active[None, :]]
        if method == "vrp":
            heads = rolling_route_assignment(first, transfers, remaining, fixed, allowed)
        else:
            old = previous[:, None] == active[None, :]
            prior = jnp.where(old.any(axis=1), old.argmax(axis=1), -1)
            heads = allocate_haal(first, transfers, remaining, fixed, allowed, prior)

        idle = (previous >= 0) & inputs["unavailable"][jnp.maximum(previous, 0)]
        fallback = jnp.where(idle, previous, -1)
        return jnp.where(heads >= 0, active[jnp.maximum(heads, 0)], fallback).astype(jnp.int32)

    def apply(variables, inputs, key, deterministic):
        heads = jax.vmap(dispatch)(inputs)
        live = (heads >= 0) & ~jnp.take_along_axis(
            inputs["unavailable"], jnp.maximum(heads, 0), axis=1
        )
        decision = jnp.any(live & ~inputs["fixed_edges"].any(axis=-1), axis=-1)
        trace = {
            "assignment": heads,
            "decision_mask": decision,
            "consistent": jnp.ones_like(decision),
        }
        zero = jnp.zeros(heads.shape[0], jnp.float32)
        return {"trace": trace, "log_prob": zero, "entropy": zero, "value": zero}

    return apply
