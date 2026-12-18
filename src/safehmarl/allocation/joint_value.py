"""Candidate-conditioned remaining inspection time model."""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from .matching import enumerate_matchings


class JointExecutionInputs(NamedTuple):
    features: jax.Array               # [G,N,M,F], normalized externally
    geometric_cost: jax.Array          # [G,N,M], numerical navigation proxy
    unavailable: jax.Array             # [G,M]
    fixed_edges: jax.Array             # [G,N,M], reserved retained endpoints
    blocked_edges: jax.Array           # [G,N,M], disallow NEW edges
    fallback_assignment: jax.Array     # [G,N], previous assignment
    remaining_horizon: jax.Array       # [G], remaining seconds / target time scale

class JointStateEncoding(NamedTuple):
    edge_embeddings: jax.Array         # [G,N,M,D], never replicated over K
    agent_context: jax.Array           # [G,N,D]
    unavailable: jax.Array
    fixed_edges: jax.Array
    fallback_assignment: jax.Array
    remaining_horizon: jax.Array

class JointValueOutput(NamedTuple):
    inspector_times: jax.Array         # [G,K,N], normalized remaining times
    cost: jax.Array                    # [G,K] = max over inspectors
    execution_assignment: jax.Array    # [G,K,N], composed NEW/fixed/fallback

class JointExecutionValueBatch(NamedTuple):
    inputs: JointExecutionInputs
    candidates: jax.Array              # [G,K,N], NEW target indices (-1 idle)
    target_times: jax.Array             # [G,K,N], measured inspector last events
    target_cost: jax.Array              # [G,K], measured fixed-reference C_ref
    valid: jax.Array                    # [G,K]
    mission_ids: jax.Array              # [G], initial-mission identity
    snapshot_ids: jax.Array             # [G], real option index within mission

def compose_execution_assignment(new_assignment, unavailable, fixed_edges, fallback_assignment):
    """Compose each new candidate with exactly the retained/fallback rule."""
    new = jnp.asarray(new_assignment, jnp.int32)
    if new.ndim != 3:
        raise ValueError("NEW candidates must have shape [groups, candidates, agents]")
    targets = unavailable.shape[-1]
    fallback = jnp.asarray(fallback_assignment, jnp.int32)
    fallback = jnp.where((fallback >= 0) & (fallback < targets), fallback, -1)
    complete = jnp.take_along_axis(unavailable, jnp.maximum(fallback, 0), axis=1)
    fallback = jnp.where((fallback >= 0) & complete, fallback, -1)
    execution = jnp.where(new >= 0, new, fallback[:, None, :])
    retained = jnp.any(fixed_edges, axis=-1)
    return jnp.where(retained[:, None, :], jnp.argmax(fixed_edges, axis=-1)[:, None, :], execution)

class ActiveTaskJointValueNetwork(nn.Module):
    """Encode the open targets once, then estimate inspection times for each matching."""

    embedding_size: int = 64
    decoder_hidden_size: int = 64
    message_steps: int = 2
    num_agents: int = 3
    num_targets: int = 16
    feature_dim: int = 38
    geometry_proxy_divisor: float = 600.0

    def setup(self):
        if (not 1 <= self.num_agents <= 3 or not 1 <= self.num_targets <= 16
                or min(self.embedding_size, self.decoder_hidden_size,
                       self.feature_dim) < 1 or self.message_steps < 0):
            raise ValueError("Invalid model dimensions")
        if not math.isfinite(self.geometry_proxy_divisor) or self.geometry_proxy_divisor <= 0:
            raise ValueError("geometry_proxy_divisor must be finite and positive")
        self.edge_in = nn.Dense(self.embedding_size)
        self.messages = tuple(
            nn.Dense(self.embedding_size, name=f"message_{i}") for i in range(self.message_steps)
        )
        self.agent_context = nn.Dense(self.embedding_size)
        self.candidate_0 = nn.Dense(self.decoder_hidden_size)
        self.candidate_1 = nn.Dense(self.decoder_hidden_size)
        self.time_head = nn.Dense(1, kernel_init=nn.initializers.zeros,
                                  bias_init=nn.initializers.constant(-2.0))

    def encode_state(self, inputs: JointExecutionInputs):
        """Pool over unfinished targets, keeping all inspector features for the readout."""
        features = jnp.asarray(inputs.features, jnp.float32)
        cost = jnp.asarray(inputs.geometric_cost, jnp.float32)
        groups = features.shape[0]
        expected = (groups, self.num_agents, self.num_targets, self.feature_dim)
        if features.shape != expected or cost.shape != expected[:3]:
            raise ValueError("Wrong complete feature/geometric-cost shape")
        if (inputs.unavailable.shape != (groups, self.num_targets)
                or inputs.fixed_edges.shape != cost.shape or inputs.blocked_edges.shape != cost.shape
                or inputs.fallback_assignment.shape != (groups, self.num_agents)
                or inputs.remaining_horizon.shape != (groups,)):
            raise ValueError("Wrong feasibility/coordination input shape")

        unavailable = jnp.asarray(inputs.unavailable, jnp.bool_)
        open_mask = ~unavailable[:, None, :, None]
        open_count = jnp.sum(open_mask, axis=2, keepdims=True)
        denominator = jnp.maximum(open_count, 1).astype(jnp.float32)

        def open_mean(edge):
            return jnp.sum(jnp.where(open_mask, edge, 0.0), axis=2, keepdims=True) / denominator

        edge_input = jnp.concatenate(
            [features, (cost / self.geometry_proxy_divisor)[..., None]], axis=-1)
        edge = nn.silu(self.edge_in(edge_input))
        for message in self.messages:
            agent = jnp.broadcast_to(open_mean(edge), edge.shape)
            target = jnp.broadcast_to(jnp.mean(edge, axis=1, keepdims=True), edge.shape)
            edge = nn.silu(message(jnp.concatenate([edge, agent, target], axis=-1)))

        mean = open_mean(edge)[:, :, 0, :]
        maximum = jnp.max(jnp.where(open_mask, edge, -jnp.inf), axis=2)
        maximum = jnp.where(open_count[:, :, 0, :] > 0, maximum, 0.0)
        state = nn.silu(self.agent_context(jnp.concatenate([mean, maximum], axis=-1)))
        return JointStateEncoding(
            edge.astype(jnp.float32), state.astype(jnp.float32), unavailable,
            jnp.asarray(inputs.fixed_edges, jnp.bool_),
            jnp.asarray(inputs.fallback_assignment, jnp.int32),
            jnp.asarray(inputs.remaining_horizon, jnp.float32))

    def score_candidates(self, encoded: JointStateEncoding, candidates):
        """Gather candidate edge embeddings and predict inspector times with a shared decoder."""
        candidates = jnp.asarray(candidates, jnp.int32)
        groups, agents, targets, _ = encoded.edge_embeddings.shape
        if candidates.ndim != 3 or candidates.shape[0] != groups or candidates.shape[2] != agents:
            raise ValueError("candidates must have shape [groups, candidates, agents]")
        assignment = compose_execution_assignment(candidates, encoded.unavailable, encoded.fixed_edges,
                                                  encoded.fallback_assignment)
        present = assignment >= 0
        selected = encoded.edge_embeddings[jnp.arange(groups)[:, None, None],
            jnp.arange(agents)[None, None, :], jnp.clip(assignment, 0, targets - 1)]
        selected = jnp.where(present[..., None], selected, 0.0)
        fixed = jnp.broadcast_to(jnp.any(encoded.fixed_edges, axis=-1)[:, None, :], present.shape)
        new = candidates >= 0
        fallback = present & ~fixed & ~new
        flags = jnp.stack([present, new, fixed, fallback], axis=-1).astype(jnp.float32)
        chosen = jnp.concatenate([selected, flags], axis=-1)
        state = jnp.broadcast_to(encoded.agent_context[:, None, :, :],
                                chosen.shape[:3] + (self.embedding_size,))
        mean = jnp.broadcast_to(jnp.mean(chosen, axis=2, keepdims=True), chosen.shape)
        maximum = jnp.broadcast_to(jnp.max(chosen, axis=2, keepdims=True), chosen.shape)
        remaining = jnp.broadcast_to(encoded.remaining_horizon[:, None, None, None], chosen.shape[:3] + (1,))
        hidden = nn.silu(self.candidate_0(jnp.concatenate([chosen, state, mean, maximum, remaining], axis=-1)))
        hidden = nn.silu(self.candidate_1(hidden))
        times = (jax.nn.sigmoid(self.time_head(hidden)[..., 0])
                 * encoded.remaining_horizon[:, None, None]).astype(jnp.float32)
        return JointValueOutput(times, jnp.max(times, axis=-1), assignment.astype(jnp.int32))

    def __call__(self, inputs: JointExecutionInputs, candidates):
        return self.score_candidates(self.encode_state(inputs), candidates)

def derive_time_targets(branch_metrics: Mapping[str, Any], *, valid=None, horizon_steps=2400,
                        target_tolerance=1e-6):
    """Host derivation of [..,N] inspector last-accepted-observation labels."""
    if not isinstance(horizon_steps, int) or horizon_steps < 1:
        raise ValueError("horizon_steps must be a positive integer")
    steps = np.asarray(branch_metrics["future_first_visit_absolute_step"])
    agents = np.asarray(branch_metrics["future_first_visit_accepting_agents"], dtype=bool)
    initial = np.asarray(branch_metrics["initial_visited_targets"], dtype=bool)
    active = np.asarray(branch_metrics["active_targets"], dtype=bool)
    start_key = "start_step" if "start_step" in branch_metrics else "initial_step"
    start = np.asarray(branch_metrics[start_key])
    safe = np.asarray(branch_metrics["safe_success"], dtype=bool)
    cost = np.asarray(branch_metrics["cost_ref"], dtype=np.float32)
    valid = np.asarray(branch_metrics.get("label_valid", np.ones(start.shape, bool)) if valid is None else valid,
                       dtype=bool)
    if (steps.ndim < 1 or agents.shape[:-1] != steps.shape or initial.shape != steps.shape
            or active.shape != steps.shape or start.shape != steps.shape[:-1]
            or safe.shape != start.shape or cost.shape != start.shape or valid.shape != start.shape):
        raise ValueError("Measured event/start/cost shapes are inconsistent")
    if ("initial_step" in branch_metrics and "start_step" in branch_metrics
            and not np.array_equal(np.asarray(branch_metrics["initial_step"]), start)):
        raise ValueError("initial_step and start_step differ")
    if (np.any(~np.isfinite(start[valid])) or np.any(start[valid] < 0)
            or np.any(start[valid] > horizon_steps) or np.any(start[valid] != np.floor(start[valid]))):
        raise ValueError("Invalid absolute start steps")
    if np.any(~np.isfinite(cost[valid])):
        raise ValueError("A measured C_ref is nonfinite")
    event = (active & ~initial & (steps > start[..., None]) & (steps <= horizon_steps))
    if np.any(valid[..., None, None] & agents & ~event[..., None]):
        raise ValueError("An accepting-agent flag lacks a valid future first-acceptance event")
    delta = np.maximum(steps - start[..., None], 0).astype(np.float32) / float(horizon_steps)
    times = np.max(np.where(agents & event[..., None], delta[..., None], 0.0), axis=-2)
    remaining = (horizon_steps - start).astype(np.float32) / float(horizon_steps)
    times = np.where(safe[..., None], times, remaining[..., None])
    times = np.where(valid[..., None], times, 0.0).astype(np.float32)
    reconstructed = np.max(times, axis=-1)
    if not np.allclose(reconstructed[valid], cost[valid], rtol=0.0, atol=target_tolerance):
        error = np.max(np.abs(reconstructed[valid] - cost[valid]))
        raise ValueError(f"Inspector event makespan does not equal measured C_ref (max error {error})")
    return times

def unique_candidate_mask(candidates, valid):
    candidates = jnp.asarray(candidates, jnp.int32)
    valid = jnp.asarray(valid, jnp.bool_)
    if candidates.ndim != 3 or valid.shape != candidates.shape[:2]:
        raise ValueError("candidates/valid must be [G,K,N]/[G,K]")
    count = candidates.shape[1]
    equal = jnp.all(candidates[:, :, None, :] == candidates[:, None, :, :], axis=-1)
    earlier = jnp.arange(count)[None, :] < jnp.arange(count)[:, None]
    return valid & ~jnp.any(equal & earlier[None] & valid[:, None, :], axis=-1)

def _group_average(values, mask):
    axes = tuple(range(1, mask.ndim))
    counts = jnp.sum(mask, axis=axes)
    group = jnp.sum(jnp.where(mask, values, 0.0), axis=axes) / jnp.maximum(counts, 1)
    live = counts > 0
    return jnp.sum(jnp.where(live, group, 0.0)) / jnp.maximum(jnp.sum(live), 1)

def _pair_mask(unique):
    count = unique.shape[1]
    upper = jnp.arange(count)[:, None] < jnp.arange(count)[None, :]
    return unique[:, :, None] & unique[:, None, :] & upper[None]

def validate_mission_split(train_mission_ids, validation_mission_ids):
    train = set(np.asarray(train_mission_ids).reshape(-1).tolist()) - {-1}
    validation = set(np.asarray(validation_mission_ids).reshape(-1).tolist()) - {-1}
    overlap = train & validation
    if not train or not validation or overlap:
        raise ValueError(f"Require nonempty mission-disjoint split; overlap={sorted(overlap)}")
    return {"training_missions": len(train), "validation_missions": len(validation), "overlap_missions": 0}

def validate_batch(batch: JointExecutionValueBatch, *, label_tolerance=1e-6, check_support=True):
    """Validate shapes, measured labels, snapshot identities, and feasible candidates."""
    inputs = JointExecutionInputs(*(np.asarray(x) for x in batch.inputs))
    candidates, times, cost, valid, missions, snapshots = (
        np.asarray(x) for x in (batch.candidates, batch.target_times, batch.target_cost,
                                batch.valid, batch.mission_ids, batch.snapshot_ids))
    if inputs.features.ndim != 4 or min(inputs.features.shape) < 1:
        raise ValueError("features must be nonempty [G,N,M,F]")
    groups, agents, targets, _ = inputs.features.shape
    if not 1 <= agents <= 3 or not 1 <= targets <= 16:
        raise ValueError("Supported dimensions are 1..3 inspectors and 1..16 targets")
    if (inputs.geometric_cost.shape != (groups, agents, targets)
            or inputs.unavailable.shape != (groups, targets)
            or inputs.fixed_edges.shape != inputs.geometric_cost.shape
            or inputs.blocked_edges.shape != inputs.geometric_cost.shape
            or inputs.fallback_assignment.shape != (groups, agents)
            or inputs.remaining_horizon.shape != (groups,)):
        raise ValueError("Inconsistent state/mask/coordination shapes")
    if (candidates.ndim != 3 or candidates.shape[0] != groups or candidates.shape[2] != agents
            or candidates.shape[1] < 1 or times.shape != candidates.shape
            or cost.shape != candidates.shape[:2] or valid.shape != cost.shape
            or missions.shape != (groups,) or snapshots.shape != (groups,)):
        raise ValueError("Inconsistent candidate/time/label/identity shapes")
    if valid.dtype != np.bool_ or any(x.dtype != np.bool_ for x in
            (inputs.unavailable, inputs.fixed_edges, inputs.blocked_edges)):
        raise ValueError("valid and all support masks must be boolean")
    if any(not np.issubdtype(x.dtype, np.integer) for x in
           (candidates, inputs.fallback_assignment, missions, snapshots)):
        raise ValueError("Assignments and mission/snapshot identities must be integer")
    if any(not np.all(np.isfinite(x)) for x in (inputs.features, inputs.geometric_cost, inputs.remaining_horizon)):
        raise ValueError("Nonfinite model inputs")
    if np.any((inputs.remaining_horizon < 0) | (inputs.remaining_horizon > 1 + label_tolerance)):
        raise ValueError("remaining_horizon must be normalized to [0,1]")
    if np.any((inputs.fallback_assignment < -1) | (inputs.fallback_assignment >= targets)):
        raise ValueError("fallback_assignment index out of range")
    time_valid = np.broadcast_to(valid[..., None], times.shape)
    if (np.any(~np.isfinite(times[time_valid])) or np.any(~np.isfinite(cost[valid]))
            or np.any(times[time_valid] < 0) or np.any(cost[valid] < 0)):
        raise ValueError("Nonfinite or negative measured labels")
    if np.any((times > inputs.remaining_horizon[:, None, None] + label_tolerance) & time_valid):
        raise ValueError("Measured inspector time exceeds the remaining horizon")
    if not np.allclose(np.max(np.where(time_valid, times, 0.0), axis=-1)[valid],
                       cost[valid], rtol=0.0, atol=label_tolerance):
        raise ValueError("max inspector time does not equal measured C_ref")
    live = np.any(valid, axis=-1)
    identities = list(zip(missions[live].tolist(), snapshots[live].tolist()))
    if (np.any(missions[live] < 0) or np.any(snapshots[live] < 0)
            or len(identities) != len(set(identities))):
        raise ValueError("Measured snapshot identities must be nonnegative and unique per group")
    choices = enumerate_matchings(agents, targets) if check_support else None
    duplicates = 0
    for group in range(groups):
        support = None
        if check_support and live[group]:
            fixed = inputs.fixed_edges[group]
            if (np.any(fixed.sum(axis=0) > 1) or np.any(fixed.sum(axis=1) > 1)
                    or np.any(fixed & inputs.unavailable[group][None])):
                raise ValueError("Inconsistent retained endpoints")
            eligible = (~fixed.any(axis=1)[:, None] & ~fixed.any(axis=0)[None]
                        & ~inputs.unavailable[group][None] & ~inputs.blocked_edges[group])
            selected = choices >= 0
            feasible = np.all(~selected | eligible[np.arange(agents)[None], np.maximum(choices, 0)], axis=-1)
            cardinality = selected.sum(axis=-1)
            maximum = np.max(np.where(feasible, cardinality, -1))
            support = {tuple(row) for row in choices[feasible & (cardinality == maximum)].tolist()}
        seen = {}
        for candidate in np.flatnonzero(valid[group]):
            row = candidates[group, candidate]
            values = row[row >= 0].tolist()
            if (np.any(row < -1) or np.any(row >= targets) or len(values) != len(set(values))
                    or (support is not None and tuple(row.tolist()) not in support)):
                raise ValueError("Candidate outside exact maximum-cardinality NEW support")
            key = tuple(row.tolist())
            if key in seen:
                duplicates += 1
                old = seen[key]
                if (not np.allclose(times[group, candidate], times[group, old], rtol=0, atol=label_tolerance)
                        or abs(cost[group, candidate] - cost[group, old]) > label_tolerance):
                    raise ValueError("Duplicate matching has inconsistent measured labels")
            else:
                seen[key] = candidate
    return {"groups": groups, "measured_groups": int(live.sum()),
        "missions": len(set(missions[live].tolist())), "valid_candidates_including_duplicates": int(valid.sum()),
        "unique_candidates": int(valid.sum()) - duplicates, "duplicate_candidates": duplicates,
        "support_checked": bool(check_support)}
