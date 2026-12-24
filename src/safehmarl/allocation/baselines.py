"""One-step assignment rules for the three-spacecraft Gateway inspection."""

from collections import deque
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from .matching import enumerate_matchings, joint_matching_policy


@lru_cache
def _catalog(agents, targets):
    choices = enumerate_matchings(agents, targets)
    return choices, {tuple(row): i for i, row in enumerate(choices.tolist())}


def _maximal_choices(eligible):
    """All maximum-cardinality matchings in the same order as the GNN decoder."""
    choices, _ = _catalog(*eligible.shape)
    used = choices >= 0
    allowed = eligible[np.arange(len(eligible)), choices]
    valid = np.all(~used | allowed, axis=1)
    sizes = used.sum(axis=1)
    return choices[valid & (sizes == sizes[valid].max())]


def _totals(cost, choices):
    values = cost[np.arange(len(cost)), choices]
    return np.where(choices >= 0, values, 0.0).sum(axis=1)


def _hungarian(cost):
    """Rectangular Hungarian algorithm with one assigned column per row."""
    n, m = cost.shape
    # Column zero is the root of the current augmenting path.
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    owner = np.zeros(m + 1, dtype=int)
    previous = np.zeros(m + 1, dtype=int)
    for i in range(1, n + 1):
        owner[0] = i
        slack = np.full(m + 1, np.inf)
        seen = np.zeros(m + 1, dtype=bool)
        col = 0
        while owner[col]:
            seen[col] = True
            row = owner[col]
            pending = np.flatnonzero(~seen)
            reduced = cost[row - 1, pending - 1] - u[row] - v[pending]
            improve = reduced < slack[pending]
            slack[pending[improve]] = reduced[improve]
            previous[pending[improve]] = col
            col = pending[np.argmin(slack[pending])]
            delta = slack[col]
            u[owner[seen]] += delta
            v[seen] -= delta
            slack[pending] -= delta
        while col:
            parent = previous[col]
            owner[col] = owner[parent]
            col = parent
    columns = np.empty(n, dtype=int)
    for col, row in enumerate(owner[1:]):
        if row:
            columns[row - 1] = col
    return columns


def hungarian(distance, eligible):
    """Minimize total distance after the spacecraft exchange their distance rows."""
    n, m = distance.shape
    # One idle assignment costs more than any feasible sum of real distances.
    idle = np.full((n, n), 1.0 + n * distance.max())
    rows = np.where(eligible, distance, np.inf)
    columns = _hungarian(np.column_stack((rows, idle)))
    return np.where(columns < m, columns, -1)


def compatibility(distance, geometry, eligible):
    """Minimize obstructed approaches, then total geometric cost."""
    choices = _maximal_choices(eligible)
    # The geometric cost adds a penalty for negative sampled clearance.
    # Distances are recovered from normalized single-precision observations.
    obstructed = geometry - distance > 2e-5
    penalties = _totals(obstructed, choices)
    tied = choices[penalties == penalties.min()]
    return tied[_totals(geometry, tied).argmin()]


def _proposals(transit, review, eligible):
    """A rejected target proposes to its next spacecraft in transit-time order."""
    preferences = {}
    for target in np.flatnonzero(eligible.any(axis=0)):
        agents = np.flatnonzero(eligible[:, target])
        preferences[target] = deque(sorted(agents, key=lambda i: (transit[i, target], i)))
    queue = deque(preferences)
    held = np.full(len(eligible), -1, dtype=int)
    while queue:
        target = queue.popleft()
        if not preferences[target]:
            continue
        agent = preferences[target].popleft()
        old = held[agent]
        if old < 0 or (review[agent, target], target) < (review[agent, old], old):
            held[agent] = target
            if old >= 0:
                queue.append(old)
        else:
            queue.append(target)
    return held


def deferred_acceptance(transit, review, eligible):
    """Retain as many provisional pairs as possible when filling open slots."""
    held = _proposals(transit, review, eligible)
    if (held >= 0).sum() == min(eligible.any(0).sum(), eligible.any(1).sum()):
        return held
    choices = _maximal_choices(eligible)
    retained = ((choices >= 0) & (choices == held)).sum(axis=1)
    tied = choices[retained == retained.max()]
    return tied[_totals(review, tied).argmin()]


def _sensor_axes(quaternions):
    """Rotate each body z axis into the station frame (scalar-first quaternions)."""
    q = np.asarray(quaternions, dtype=float)
    w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.column_stack((2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)))


def make_baseline(method, env, geometry_scale):
    """Select a matching on the host, then apply the shared retention and fallback rules."""
    if method == "da":
        if env is None:
            raise ValueError("DA requires the inspection geometry and motion limits")
        sight = np.asarray(env.surface_points, float) - np.asarray(env.viewpoints, float)
        directions = sight / np.linalg.norm(sight, axis=1, keepdims=True)
        speed, rate = float(env.max_speed), float(env.max_omega)

    def choose(features, geometry, eligible):
        # Feature 6 is distance to the guidance point in units of 20 m.
        if method == "hungarian":
            return hungarian(features[..., 6].astype(float) * 20, eligible)
        if method == "compatibility":
            distance = (features[..., 6] * np.float32(20)).astype(float)
            return compatibility(distance, geometry, eligible)
        axes = _sensor_axes(features[:, 0, 29:33])
        rotation = np.arccos(np.clip(axes @ directions.T, -1.0, 1.0)) / rate
        transit = geometry / speed
        return deferred_acceptance(transit, np.maximum(transit, rotation), eligible)

    def batch(features, geometry, unavailable, fixed, blocked):
        fixed = np.asarray(fixed, bool)
        eligible = ~(
            np.asarray(unavailable, bool)[:, None, :]
            | np.asarray(blocked, bool)
            | fixed.any(axis=1, keepdims=True)
            | fixed.any(axis=2, keepdims=True)
        )
        _, index = _catalog(*eligible.shape[1:])
        rows = zip(np.asarray(features), np.asarray(geometry, float), eligible, strict=True)
        return np.array([index[tuple(choose(*row))] for row in rows], dtype=np.int32)

    def apply(variables, inputs, key, deterministic):
        cost = inputs["geometric_cost"]
        constraints = inputs["unavailable"], inputs["fixed_edges"], inputs["blocked_edges"]
        indices = jax.pure_callback(
            batch,
            jax.ShapeDtypeStruct((cost.shape[0],), jnp.int32),
            inputs["features"],
            cost,
            *constraints,
        )
        trace = joint_matching_policy(
            -cost / geometry_scale,
            *constraints,
            fallback_assignment=inputs["fallback_assignment"],
            replay=indices,
        )
        return {
            "trace": trace,
            "log_prob": trace.log_prob,
            "entropy": trace.entropy,
            "value": jnp.zeros_like(trace.log_prob),
        }

    return apply
