"""Models, checkpoints, and allocation policies used in the paper."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from . import BASELINES, METHODS
from .baselines import make_baseline
from .joint_value import ActiveTaskJointValueNetwork
from .policy import make_joint_value_policy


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
    if method in BASELINES:
        return make_baseline(method, env, geometry_scale)
    return make_joint_value_policy(
        make_model(method, model_config),
        geometry_scale=geometry_scale,
        coefficient=coefficient,
        temperature=temperature,
    )
