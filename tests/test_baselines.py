"""Allocation criteria and their interaction with the progress coordinator."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from safehmarl.allocation import BASELINES
from safehmarl.allocation.baselines import compatibility, deferred_acceptance, hungarian
from safehmarl.allocation.factory import make_policy


def test_hungarian_matches_exhaustive_search():
    rng = np.random.default_rng(42)
    for _ in range(30):
        cost = rng.uniform(0, 50, size=(3, 4))
        allowed = rng.random(cost.shape) < 0.5
        candidates = []
        for choice in itertools.product(range(-1, 4), repeat=3):
            tasks = [t for t in choice if t >= 0]
            if len(set(tasks)) != len(tasks):
                continue
            if all(t < 0 or allowed[i, t] for i, t in enumerate(choice)):
                distance = sum(cost[i, t] for i, t in enumerate(choice) if t >= 0)
                candidates.append((-len(tasks), distance, choice))
        np.testing.assert_array_equal(hungarian(cost, allowed), min(candidates)[2])


def test_compatibility_prioritizes_unobstructed_segments():
    distance = np.array([[1.0, 8.0], [9.0, 2.0]])
    allowed = np.ones((2, 2), dtype=bool)
    geometry = distance + np.array([[1.0, 0.0], [0.0, 0.0]])
    np.testing.assert_array_equal(hungarian(distance, allowed), [0, 1])
    np.testing.assert_array_equal(compatibility(distance, geometry, allowed), [1, 0])
    np.testing.assert_array_equal(compatibility(distance, distance, allowed), [0, 1])


def test_rejected_target_proposes_to_next_spacecraft():
    transit = np.array([[1.0, 2.0], [4.0, 5.0]])
    review = np.array([[6.0, 2.0], [4.0, 5.0]])
    allowed = np.ones((2, 2), dtype=bool)
    np.testing.assert_array_equal(deferred_acceptance(transit, review, allowed), [1, 0])


def test_da_fills_remaining_slots_with_blocked_edges():
    # Target 1 has only one eligible spacecraft. Its first proposal is rejected.
    transit = np.array([[1.0, 2.0], [4.0, 5.0]])
    allowed = np.array([[True, True], [True, False]])
    np.testing.assert_array_equal(deferred_acceptance(transit, transit, allowed), [1, 0])


class Scene:
    max_speed = 1.2
    max_omega = 0.25
    viewpoints = np.zeros((6, 3))
    surface_points = np.tile([0.0, 0.0, 1.0], (6, 1))


@pytest.mark.parametrize("method", BASELINES)
def test_dispatch_respects_retained_released_and_visited_targets(method):
    # View 4 is held, 1 was released by inspector 2 and 3 is complete.
    inputs = {
        "features": jnp.zeros((2, 3, 6, 38)).at[..., 29].set(1),
        "geometric_cost": jnp.ones((2, 3, 6)),
        "unavailable": jnp.ones((2, 6), bool).at[0, [1, 4]].set(False),
        "fixed_edges": jnp.zeros((2, 3, 6), bool).at[0, 1, 4].set(True),
        "blocked_edges": jnp.zeros((2, 3, 6), bool).at[0, 2, 1].set(True),
        "fallback_assignment": jnp.array([[3, 4, 1], [-1, -1, -1]]),
    }
    policy = make_policy(method, env=Scene())
    trace = jax.jit(policy)({}, inputs, None, True)["trace"]
    np.testing.assert_array_equal(trace.assignment, [[1, 4, -1], [-1, -1, -1]])
    np.testing.assert_array_equal(trace.cardinality, [1, 0])
    assert trace.consistent.all()


def test_da_uses_the_sensor_axis_for_review():
    class OppositeTargets(Scene):
        viewpoints = np.zeros((2, 3))
        surface_points = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]])

    # Both targets prefer the closer inspector, whose sensor faces target 1.
    inputs = {
        "features": jnp.zeros((1, 2, 2, 38)).at[..., 29].set(1),
        "geometric_cost": jnp.array([[[1.0, 2.0], [4.0, 5.0]]]),
        "unavailable": jnp.zeros((1, 2), bool),
        "fixed_edges": jnp.zeros((1, 2, 2), bool),
        "blocked_edges": jnp.zeros((1, 2, 2), bool),
        "fallback_assignment": jnp.full((1, 2), -1),
    }
    policy = make_policy("da", env=OppositeTargets())
    trace = policy({}, inputs, None, True)["trace"]
    np.testing.assert_array_equal(trace.assignment, [[1, 0]])
    inputs["features"] = inputs["features"].at[0, 0, :, 29:33].set(jnp.array([0, 1, 0, 0]))
    turned = policy({}, inputs, None, True)["trace"]
    np.testing.assert_array_equal(turned.assignment, [[0, 1]])
