"""Assignment feasibility and graph context semantics."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from safehmarl.allocation.factory import load_checkpoint, make_model
from safehmarl.allocation.joint_value import JointExecutionInputs
from safehmarl.allocation.matching import joint_matching_policy


def test_matching_preserves_reservations_and_maximum_cardinality():
    scores = jnp.asarray([[[0., 100., 100., 100.],
                           [100., 100., 4., 100.],
                           [100., 5., 0., 100.]]])
    fixed = jnp.zeros((1, 3, 4), bool).at[0, 0, 0].set(True)
    blocked = jnp.zeros_like(fixed).at[0, 1, 1].set(True)
    unavailable = jnp.asarray([[False, False, False, True]])
    trace = joint_matching_policy(scores, unavailable, fixed, blocked)
    np.testing.assert_array_equal(trace.assignment, [[0, 2, 1]])
    np.testing.assert_array_equal(trace.new_assignment, [[-1, 2, 1]])
    assert bool(trace.consistent[0])
    assert int(trace.cardinality[0]) == 2


def test_idle_fallback_uses_only_completed_targets():
    unavailable = jnp.asarray([[False, False, True, True]])
    fixed = jnp.zeros((1, 3, 4), bool)
    trace = joint_matching_policy(jnp.zeros((1, 3, 4)), unavailable, fixed,
        jnp.ones_like(fixed), fallback_assignment=jnp.asarray([[1, 2, -1]]))
    np.testing.assert_array_equal(trace.assignment, [[-1, 2, -1]])
    np.testing.assert_array_equal(trace.new_assignment, [[-1, -1, -1]])
    assert int(trace.cardinality[0]) == 0
    assert float(trace.log_prob[0]) == 0.
    assert float(trace.entropy[0]) == 0.


def example_inputs():
    rng = np.random.default_rng(42)
    features = jnp.asarray(rng.normal(size=(1, 3, 16, 38)), jnp.float32)
    return JointExecutionInputs(features, jnp.ones((1, 3, 16)),
        jnp.asarray([np.arange(16) >= 8]), jnp.zeros((1, 3, 16), bool),
        jnp.zeros((1, 3, 16), bool), jnp.asarray([[-1, -1, 15]]), jnp.ones(1))


def test_open_pool_ignores_unused_closed_targets_and_reads_fallback():
    model = make_model()
    inputs = example_inputs()
    candidates = jnp.asarray([[[0, 1, -1], [0, 1, 2]]])
    variables = model.init(jax.random.PRNGKey(42), inputs, candidates)
    # A nonzero readout exposes whether candidate embeddings reach the output.
    variables["params"]["time_head"]["kernel"] = jnp.linspace(-.5, .5, 64)[:, None]
    encoded = model.apply(variables, inputs, method=model.encode_state)
    output = model.apply(variables, inputs, candidates)
    unused = inputs._replace(features=inputs.features.at[:, :, 14, :].add(10.))
    unused_encoded = model.apply(variables, unused, method=model.encode_state)
    unused_output = model.apply(variables, unused, candidates)
    np.testing.assert_array_equal(encoded.agent_context, unused_encoded.agent_context)
    np.testing.assert_array_equal(output.inspector_times, unused_output.inspector_times)

    fallback = inputs._replace(features=inputs.features.at[:, :, 15, :].add(10.))
    fallback_encoded = model.apply(variables, fallback, method=model.encode_state)
    fallback_output = model.apply(variables, fallback, candidates)
    np.testing.assert_array_equal(encoded.agent_context, fallback_encoded.agent_context)
    np.testing.assert_array_equal(output.execution_assignment[0, 0], [0, 1, 15])
    assert not np.allclose(output.inspector_times[:, 0], fallback_output.inspector_times[:, 0])
    np.testing.assert_array_equal(output.inspector_times[:, 1], fallback_output.inspector_times[:, 1])


def test_paper_checkpoint_predicts_finite_inspector_times():
    root = Path(__file__).resolve().parents[1]
    variables = load_checkpoint(root / "checkpoints/allocation/execution_aware_seed61140301.msgpack")
    output = make_model().apply(variables, example_inputs(), jnp.asarray([[[0, 1, 2]]]))
    assert output.inspector_times.shape == (1, 1, 3)
    assert output.cost.shape == (1, 1)
    assert np.isfinite(output.inspector_times).all()
    assert np.isfinite(output.cost).all()
    np.testing.assert_array_equal(output.cost, output.inspector_times.max(axis=-1))
