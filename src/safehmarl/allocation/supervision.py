"""Reference-paired regression for candidate execution costs."""
from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState

from .joint_value import JointExecutionValueBatch, _group_average, _pair_mask, unique_candidate_mask
from .joint_value import validate_batch as validate_joint_batch


@dataclass(frozen=True)
class PairedExecutionValueConfig:
    geometry_proxy_divisor: float = 600.0
    target_time_scale_seconds: float = 600.0
    reference_delta_weight: float = 1.0
    pair_difference_weight: float = 1.0
    absolute_cost_weight: float = 0.05
    time_weight: float = 0.05
    huber_delta: float = 0.05
    learning_rate: float = 3e-4
    max_grad_norm: float = 0.5
    adam_eps: float = 1e-5
    epochs: int = 1
    num_minibatches: int = 1
    ranking_tie_tolerance: float = 1e-6

    def __post_init__(self):
        for name in ("geometry_proxy_divisor", "target_time_scale_seconds", "huber_delta",
                     "learning_rate", "max_grad_norm", "adam_eps"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("reference_delta_weight", "pair_difference_weight", "absolute_cost_weight", "time_weight", "ranking_tie_tolerance"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.reference_delta_weight + self.pair_difference_weight + self.absolute_cost_weight + self.time_weight <= 0:
            raise ValueError("At least one objective weight must be positive")
        if any(not isinstance(getattr(self, key), int) or getattr(self, key) < 1 for key in ("epochs", "num_minibatches")):
            raise ValueError("epochs and num_minibatches must be positive integers")

def pairwise_ranking_metrics(predictions, targets, valid, *, candidates=None,
                             target_time_scale_seconds=600.0, tie_tolerance=1e-6):
    """Compute prediction error, ordering accuracy, and regret within candidate groups."""
    predictions = jnp.asarray(predictions, dtype=jnp.float32)
    targets = jax.lax.stop_gradient(jnp.asarray(targets, dtype=jnp.float32))
    valid = jnp.asarray(valid, dtype=jnp.bool_)
    if predictions.ndim != 2 or predictions.shape != targets.shape or valid.shape != targets.shape:
        raise ValueError("predictions, targets and valid must have shape [groups, candidates]")
    unique = valid if candidates is None else unique_candidate_mask(candidates, valid)
    safe_target = jnp.where(unique, targets, 0.0)
    safe_prediction = jnp.where(unique, predictions, 0.0)
    error = safe_prediction - safe_target
    mae = _group_average(jnp.abs(error), unique)
    rmse = jnp.sqrt(_group_average(jnp.square(error), unique))
    pairs = _pair_mask(unique)
    true_delta = safe_target[:, :, None] - safe_target[:, None, :]
    pred_delta = safe_prediction[:, :, None] - safe_prediction[:, None, :]
    ordered = pairs & (jnp.abs(true_delta) > tie_tolerance)
    correct = ((true_delta > 0) & (pred_delta > 0)) | ((true_delta < 0) & (pred_delta < 0))
    accuracy = _group_average(correct.astype(jnp.float32), ordered)
    live = jnp.any(unique, axis=-1)
    choice = jnp.argmin(jnp.where(unique, predictions, jnp.inf), axis=-1)
    selected_true = jnp.take_along_axis(safe_target, choice[:, None], axis=-1)[:, 0]
    best_true = jnp.min(jnp.where(unique, targets, jnp.inf), axis=-1)
    regret = jnp.where(live, selected_true - best_true, 0.0)
    mean_regret = jnp.sum(regret) / jnp.maximum(jnp.sum(live), 1)
    scale = jnp.float32(target_time_scale_seconds)
    return {
        "mae_normalized": mae,
        "rmse_normalized": rmse,
        "mae_seconds": mae * scale,
        "rmse_seconds": rmse * scale,
        "pairwise_order_accuracy": accuracy,
        "candidate_set_top1_regret_seconds": mean_regret * scale,
        "valid_groups": jnp.sum(live),
        "valid_candidates_including_duplicates": jnp.sum(valid),
        "unique_candidates": jnp.sum(unique),
        "duplicate_candidates": jnp.sum(valid) - jnp.sum(unique),
        "candidate_pairs": jnp.sum(pairs),
        "ordered_pairs": jnp.sum(ordered),
        "true_tie_pairs": jnp.sum(pairs & ~ordered),
        "groups_with_ordered_pairs": jnp.sum(jnp.any(ordered, axis=(1, 2))),
    }

def grouped_loss(params, batch: JointExecutionValueBatch, model, config: PairedExecutionValueConfig):
    """Equal-snapshot paired differences with normalization/Huber."""
    output = model.apply(params, batch.inputs, batch.candidates)
    unique = unique_candidate_mask(batch.candidates, batch.valid)
    live = jnp.any(batch.valid, axis=-1)
    reference_valid = jnp.asarray(batch.valid[:, 0], jnp.bool_)
    reference_contract = jnp.all(~live | reference_valid)
    mask = unique & reference_valid[:, None]
    p = jnp.where(mask, output.cost, 0.0)
    target = jax.lax.stop_gradient(jnp.where(mask, batch.target_cost, 0.0).astype(jnp.float32))
    predicted_delta = p - p[:, :1]
    target_delta = target - target[:, :1]
    delta_loss = _group_average(optax.huber_loss(predicted_delta, target_delta, delta=config.huber_delta), mask)
    absolute_loss = _group_average(optax.huber_loss(p, target, delta=config.huber_delta), mask)
    pairs = _pair_mask(mask)
    predicted_pair = p[:, :, None] - p[:, None, :]
    target_pair = target[:, :, None] - target[:, None, :]
    pair_loss = _group_average(optax.huber_loss(predicted_pair, target_pair, delta=config.huber_delta), pairs)
    time_mask = jnp.broadcast_to(mask[..., None], batch.target_times.shape)
    times = jnp.where(time_mask, output.inspector_times, 0.0)
    target_times = jax.lax.stop_gradient(jnp.where(time_mask, batch.target_times, 0.0).astype(jnp.float32))
    time_loss = _group_average(optax.huber_loss(times, target_times, delta=config.huber_delta), time_mask)
    time_mae = _group_average(jnp.abs(times - target_times), time_mask) * config.target_time_scale_seconds
    loss = (config.reference_delta_weight * delta_loss + config.pair_difference_weight * pair_loss
            + config.absolute_cost_weight * absolute_loss + config.time_weight * time_loss)
    metrics = pairwise_ranking_metrics(output.cost, batch.target_cost, batch.valid,
        candidates=batch.candidates, target_time_scale_seconds=config.target_time_scale_seconds,
        tie_tolerance=config.ranking_tie_tolerance)
    metrics.update(loss=loss, reference_delta_loss=delta_loss, pair_difference_loss=pair_loss,
        cost_loss=absolute_loss, absolute_cost_loss=absolute_loss, time_loss=time_loss, time_mae_seconds=time_mae,
        reference_delta_mae_seconds=_group_average(jnp.abs(predicted_delta - target_delta), mask) * config.target_time_scale_seconds,
        reference_contract_valid=reference_contract, invalid_reference_groups=jnp.sum(live & ~reference_valid),
        delta_live_groups=jnp.sum(jnp.any(mask, axis=-1)), pair_live_groups=jnp.sum(jnp.any(pairs, axis=(1, 2))))
    return loss, metrics

def create_train_state(model, key, example_batch: JointExecutionValueBatch,
                       config: PairedExecutionValueConfig, *, initial_variables=None):
    """Initialize Adam and model variables."""
    if model.geometry_proxy_divisor != config.geometry_proxy_divisor:
        raise ValueError("Model and loss use different geometric proxy scales")
    if initial_variables is None:
        variables = model.init(key, example_batch.inputs, example_batch.candidates)
    else:
        variables = initial_variables
    optimizer = optax.chain(optax.clip_by_global_norm(config.max_grad_norm),
                           optax.adam(config.learning_rate, eps=config.adam_eps))
    return TrainState.create(apply_fn=model.apply, params=variables, tx=optimizer)

def _all_finite(tree):
    leaves = jax.tree_util.tree_leaves(tree)
    return jnp.all(jnp.stack([jnp.all(jnp.isfinite(value)) for value in leaves])) if leaves else jnp.array(True)

def make_train_step(model, config: PairedExecutionValueConfig):
    """Build a compiled Adam update over complete candidate groups."""
    if model.geometry_proxy_divisor != config.geometry_proxy_divisor:
        raise ValueError("Model and loss use different geometric proxy scales")

    @jax.jit
    def update(state, batch, key):
        groups = batch.inputs.features.shape[0]
        if groups < 1:
            raise ValueError("At least one group, possibly invalid padding, is required")
        width = (groups + config.num_minibatches - 1) // config.num_minibatches
        padding = width * config.num_minibatches - groups

        def minibatch_step(current, mini):
            def fit(current):
                (loss, auxiliary), grads = jax.value_and_grad(
                    lambda p: grouped_loss(p, mini, model, config), has_aux=True)(current.params)
                norm = optax.global_norm(grads)
                finite = jnp.isfinite(loss) & _all_finite(grads) & auxiliary["reference_contract_valid"]
                def apply(current):
                    proposal = current.apply_gradients(grads=grads)
                    okay = _all_finite(proposal.params) & _all_finite(proposal.opt_state)
                    return jax.lax.cond(okay, lambda _: proposal, lambda _: current, None), okay
                current, accepted = jax.lax.cond(finite, apply, lambda value: (value, jnp.array(False)), current)
                return current, {"accepted": accepted.astype(jnp.int32), "rejected": (~accepted).astype(jnp.int32),
                    "empty": jnp.int32(0), "grad_norm": jnp.where(jnp.isfinite(norm), norm, 0.0)}
            def skip(current):
                return current, {"accepted": jnp.int32(0), "rejected": jnp.int32(0),
                    "empty": jnp.int32(1), "grad_norm": jnp.float32(0)}
            return jax.lax.cond(jnp.any(mini.valid), fit, skip, current)

        def epoch(carry, _):
            current, rng = carry
            rng, permutation_key = jax.random.split(rng)
            order = jax.random.permutation(permutation_key, groups)
            shuffled = jax.tree.map(lambda value: value[order], batch)
            padded = jax.tree.map(lambda value: jnp.pad(value, [(0, padding)] + [(0, 0)] * (value.ndim - 1)), shuffled)
            minis = jax.tree.map(lambda value: value.reshape((config.num_minibatches, width) + value.shape[1:]), padded)
            current, diagnostics = jax.lax.scan(minibatch_step, current, minis)
            return (current, rng), diagnostics

        (state, key), fits = jax.lax.scan(epoch, (state, key), None, length=config.epochs)
        _, metrics = grouped_loss(state.params, batch, model, config)
        attempted = jnp.sum(fits["accepted"] + fits["rejected"])
        metrics.update(accepted_updates=jnp.sum(fits["accepted"]), rejected_updates=jnp.sum(fits["rejected"]),
            empty_minibatches=jnp.sum(fits["empty"]),
            grad_norm_mean=jnp.sum(fits["grad_norm"]) / jnp.maximum(attempted, 1), grad_norm_max=jnp.max(fits["grad_norm"]),
            all_updates_finite=(jnp.sum(fits["rejected"]) == 0) & metrics["reference_contract_valid"] & _all_finite(metrics))
        return state, key, metrics
    return update

def validate_batch(batch: JointExecutionValueBatch, **kwargs):
    """Validate measured time labels, feasibility, and the reference candidate."""
    result = validate_joint_batch(batch, **kwargs)
    valid = np.asarray(batch.valid, bool)
    if np.any(np.any(valid, axis=-1) & ~valid[:, 0]):
        raise ValueError("Every nonempty candidate group requires valid geometric reference slot0")
    result["all_nonempty_groups_have_reference_slot0"] = True
    return result
