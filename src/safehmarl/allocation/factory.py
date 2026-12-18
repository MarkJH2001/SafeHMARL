"""Models, checkpoints, and allocation policies used in the paper."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from safehmarl.paths import resource_root

from .joint_value import ActiveTaskJointValueNetwork
from .matching import joint_matching_policy
from .policy import make_joint_value_policy
from .routing import make_route_policy

METHODS = ("execution-aware", "vrp", "haal", "reda", "minimum-sum")


def make_model(method="execution-aware", model_config=None):
    """Build the inspection-time GNN for execution-aware assignment."""
    if method == "execution-aware":
        return ActiveTaskJointValueNetwork(**(model_config or {}))
    if method in METHODS:
        return None
    raise ValueError(f"Unknown method {method!r}; choose from {METHODS}")


def load_checkpoint(path):
    """Load Flax variables from a parameter file or complete training state."""
    saved = serialization.msgpack_restore(Path(path).read_bytes())
    variables = saved["params"] if "opt_state" in saved else saved
    leaves = jax.tree.leaves(variables)
    if not leaves or not all(np.isfinite(np.asarray(value)).all() for value in leaves):
        raise ValueError("Checkpoint has empty or nonfinite parameters")
    return jax.tree.map(jnp.asarray, variables)


def reda_scores(params, features):
    """Subtract each inspector's learned idle value from its viewpoint values."""
    layer1, layer2, edge, idle = params
    hidden = jnp.tanh(features @ layer1[0] + layer1[1])
    hidden = jnp.tanh(hidden @ layer2[0] + layer2[1])
    active = features[..., -2:-1] > 0.5
    pooled = jnp.sum(jnp.where(active, hidden, 0), axis=-2) / jnp.maximum(
        jnp.sum(active, axis=-2), 1
    )
    edge_value = (hidden @ edge[0] + edge[1])[..., 0]
    idle_value = (pooled @ idle[0] + idle[1])[..., 0]
    return edge_value - idle_value[..., None]


def make_policy(
    method="execution-aware",
    *,
    geometry_scale=10.0,
    coefficient=10.0,
    temperature=0.5,
    model_config=None,
    env=None,
):
    """Return a rollout callback ``(variables, inputs, key, deterministic)``."""
    if method in ("vrp", "haal"):
        if env is None:
            raise ValueError(f"{method} requires the inspection environment for transfer costs")
        return make_route_policy(method, env)
    if method == "reda":
        with np.load(resource_root() / "checkpoints/allocation/reda.npz") as data:
            reda = tuple(
                (jnp.asarray(data[f"{i}_w"]), jnp.asarray(data[f"{i}_b"])) for i in range(4)
            )
    elif method == "execution-aware":
        model = make_model(method, model_config)
        return make_joint_value_policy(
            model, geometry_scale=geometry_scale, coefficient=coefficient, temperature=temperature
        )
    elif method != "minimum-sum":
        raise ValueError(f"Unknown method {method!r}; choose from {METHODS}")

    def apply(variables, inputs, key, deterministic):
        if method == "reda":
            scores = reda_scores(reda, inputs["features"])
        else:
            cost = inputs["geometric_cost"].astype(jnp.float32)
            scores = -cost / geometry_scale
        trace = joint_matching_policy(
            scores,
            inputs["unavailable"],
            inputs["fixed_edges"],
            inputs["blocked_edges"],
            fallback_assignment=inputs["fallback_assignment"],
            key=None,
            temperature=temperature,
        )
        return {
            "trace": trace,
            "log_prob": trace.log_prob,
            "entropy": trace.entropy,
            "value": jnp.zeros_like(trace.log_prob),
        }

    return apply
