"""Dispatch and retention rules in the allocator comparison."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from safehmarl.allocation.factory import make_policy
from safehmarl.allocation.routing import allocate_haal, rolling_route_assignment
from safehmarl.paths import resource_root


def test_vrp_keeps_restricted_first_legs_available_for_later_visits():
    first = jnp.array([[1.0, 5.0, 7.0], [12.0, 4.0, 3.0]])
    transfer = jnp.array([[0.0, 2.0, 20.0], [2.0, 0.0, 30.0], [20.0, 30.0, 0.0]])
    allowed = jnp.array([[True, False, True], [True, True, True]])
    # The optimal open routes are 0 -> 1 and 2, both with cost 3.
    heads = rolling_route_assignment(
        first, transfer, jnp.ones(3, bool), jnp.array([-1, -1]), allowed
    )
    np.testing.assert_array_equal(heads, [0, 2])


def test_haal_switch_cost_changes_dispatch():
    first = jnp.array([[10.0, 11.0], [11.0, 10.0]])
    args = (
        first,
        jnp.zeros((2, 2)),
        jnp.ones(2, bool),
        jnp.array([-1, -1]),
        jnp.ones((2, 2), bool),
        jnp.array([1, 0]),
    )
    np.testing.assert_array_equal(allocate_haal(*args), [1, 0])
    np.testing.assert_array_equal(allocate_haal(*args, switch_penalty=0.0), [0, 1])


@pytest.mark.parametrize("method", ["vrp", "haal", "reda"])
def test_dispatch_respects_catalog_and_retained_assignments(method):
    class Scene:
        active_target_count = 3
        num_agents = 3
        max_speed = 1.2
        viewpoints = jnp.arange(18, dtype=jnp.float32).reshape(6, 3)

        def _geometry_assignment_cost(self, starts):
            return jnp.linalg.norm(starts[:, None, :] - self.viewpoints, axis=-1)

    # View 4 is held, view 1 was released by inspector 2 and view 3 is complete.
    inputs = {
        "features": jnp.zeros((1, 3, 6, 38)).at[:, :, [1, 3, 4], -2].set(1),
        "geometric_cost": jnp.ones((1, 3, 6)),
        "unavailable": jnp.array([[True, False, True, True, False, True]]),
        "fixed_edges": jnp.zeros((1, 3, 6), bool).at[0, 1, 4].set(True),
        "blocked_edges": jnp.zeros((1, 3, 6), bool).at[0, 2, 1].set(True),
        "fallback_assignment": jnp.array([[3, 4, 1]]),
    }
    policy = make_policy(method, env=Scene())
    trace = jax.jit(policy)({}, inputs, None, True)["trace"]
    assignment = trace["assignment"] if isinstance(trace, dict) else trace.assignment
    np.testing.assert_array_equal(assignment, [[1, 4, -1]])


def test_reda_checkpoint_on_initial_assignments():
    with np.load(resource_root() / "data/allocation/training.npz") as data:
        inputs = {
            key: jnp.asarray(data[key][:3])
            for key in (
                "features",
                "unavailable",
                "fixed_edges",
                "blocked_edges",
                "fallback_assignment",
            )
        }
    trace = make_policy("reda")({}, inputs, None, True)["trace"]
    np.testing.assert_array_equal(trace.assignment, [[5, 6, 4], [5, 6, 3], [10, 6, 4]])
