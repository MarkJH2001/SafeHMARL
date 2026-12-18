"""Train graph execution-cost models from paired candidate rollouts."""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from safehmarl.allocation.factory import make_model
from safehmarl.allocation.joint_value import (
    JointExecutionInputs,
    JointExecutionValueBatch,
    derive_time_targets,
    validate_mission_split,
)
from safehmarl.allocation.supervision import (
    PairedExecutionValueConfig,
    create_train_state,
    grouped_loss,
    make_train_step,
    validate_batch,
)

INPUT_FIELDS = ("features", "geometric_cost", "unavailable", "fixed_edges", "blocked_edges", "fallback_assignment")
HISTORY_FIELDS = tuple("history__" + name for name in ("pair_bad", "station_bad", "pair_physical_bad", "station_raw_bad"))
CHECKPOINTS = (0, 500, 1000, 2500, 5000, 10000)

def merge_snapshot_groups(raw, *, capacity=8):
    """Merge repeated snapshot groups and their measured candidate outcomes."""
    count = len(raw["mission_ids"])
    keys = [(int(m), int(s)) for m, s in zip(raw["mission_ids"], raw["snapshot_ids"])]
    groups = {}
    for row, key in enumerate(keys):
        groups.setdefault(key, []).append(row)
    branch_keys = tuple(k for k in raw if k.startswith("branch_metric__"))
    if not branch_keys:
        raise ValueError("Actual measured branch events are required")
    context = INPUT_FIELDS + HISTORY_FIELDS + tuple(k for k in (
        "step", "split_train", "source_batch_ids", "source_lane_ids", "source_decision_option_count",
        "maximum_new_cardinality", "feasible_maximum_cardinality_support") if k in raw)
    for key in context + ("target_cost", "valid", "candidates") + branch_keys:
        if key not in raw or raw[key].shape[0] != count:
            raise ValueError("Missing or misaligned group field: " + key)
    merged = {k: [] for k in context + ("mission_ids", "snapshot_ids")}
    candidate_fields = ("candidates", "target_cost", "valid") + branch_keys
    merged.update({k: [] for k in candidate_fields})
    origins, primary, role_counts, raw_indices, roles_present = [], [], [], [], []
    for rows in groups.values():
        if len(rows) > 3:
            raise ValueError("More than three roles refer to the same snapshot")
        rich = min(rows, key=lambda r: (-int(np.count_nonzero(raw["valid"][r])), r))
        for row in rows:
            for key in context:
                if not np.array_equal(raw[key][row], raw[key][rich]):
                    raise ValueError("Same physical snapshot has different input/history/context: " + key)
            if not raw["valid"][row, 0] or not np.array_equal(raw["candidates"][row, 0], raw["candidates"][rich, 0]):
                raise ValueError("Repeated snapshot has a different or invalid geometric reference")
        union, unique = [], {}
        for row in [rich] + [r for r in rows if r != rich]:
            for slot in np.flatnonzero(raw["valid"][row]):
                action = tuple(map(int, raw["candidates"][row, slot]))
                if action in unique:
                    previous_row, previous_slot = unique[action]
                    for key in ("target_cost",) + branch_keys:
                        if not np.array_equal(raw[key][row, slot], raw[key][previous_row, previous_slot]):
                            raise ValueError("Same snapshot/matching has conflicting measured label/event: " + key)
                else:
                    unique[action] = (row, int(slot))
                    union.append((row, int(slot)))
        if not union or len(union) > capacity:
            raise ValueError("Candidate union is empty or exceeds its capacity")
        for key in context:
            merged[key].append(raw[key][rich].copy())
        merged["mission_ids"].append(raw["mission_ids"][rich])
        merged["snapshot_ids"].append(raw["snapshot_ids"][rich])
        for key in candidate_fields:
            shape = (capacity,) + raw[key].shape[2:]
            output = np.full(shape, -1 if key == "candidates" else 0, dtype=raw[key].dtype)
            for slot, (row, old_slot) in enumerate(union):
                output[slot] = raw[key][row, old_slot]
            merged[key].append(output)
        padded = np.full((capacity, 2), -1, np.int32)
        padded[:len(union)] = union
        origins.append(padded)
        primary.append(rich)
        role_counts.append(len(rows))
        raw_indices.append(rows + [-1] * (3 - len(rows)))
        present = np.zeros(3, bool)
        if "snapshot_roles" in raw:
            present[raw["snapshot_roles"][rows]] = True
        roles_present.append(present)
    merged = {k: np.asarray(v, dtype=raw[k].dtype) for k, v in merged.items()}
    lineage = {"primary_raw_group_indices": np.asarray(primary, np.int32),
        "raw_group_counts": np.asarray(role_counts, np.int32), "raw_group_indices_padded": np.asarray(raw_indices, np.int32),
        "candidate_origin_raw_group_and_slot": np.asarray(origins, np.int32), "raw_roles_present": np.asarray(roles_present, bool)}
    return merged, lineage


def prepare_dataset(raw, *, source_missions=512, training_missions=384):
    """Assemble measured targets and a split by mission."""
    expected_groups = source_missions * 3
    required = INPUT_FIELDS + HISTORY_FIELDS + ("candidates", "target_cost", "valid", "mission_ids", "snapshot_ids", "snapshot_roles", "split_train")
    if any(k not in raw for k in required):
        raise ValueError("Measured data is missing full model inputs, roles or actual safety history")
    if (raw["features"].shape != (expected_groups, 3, 16, 38)
            or raw["candidates"].shape != (expected_groups, 8, 3) or raw["valid"].shape != (expected_groups, 8)
            or raw["valid"].dtype != np.bool_):
        raise ValueError("Expected three snapshots per mission, 38 edge features and eight candidate slots")
    if set(map(int, raw["mission_ids"])) != set(range(source_missions)):
        raise ValueError("The complete source mission set is required")
    for mission in range(source_missions):
        rows = np.flatnonzero(raw["mission_ids"] == mission)
        if len(rows) != 3 or sorted(raw["snapshot_roles"][rows].tolist()) != [0, 1, 2]:
            raise ValueError("Each mission must retain exactly its first/middle/last raw roles")
    if (not np.all(raw["valid"][:, :4]) or not np.array_equal(raw["valid"][:, 4:],
            np.broadcast_to((raw["snapshot_roles"] == 0)[:, None], (expected_groups, 4)))):
        raise ValueError("Expected eight candidates at the initial snapshot and four at each later snapshot")
    if not np.all(raw["snapshot_ids"][raw["snapshot_roles"] == 0] == 0):
        raise ValueError("The first snapshot must start at option zero")
    if not np.array_equal(raw["split_train"], raw["mission_ids"] < training_missions):
        raise ValueError("Stored split differs from the whole-mission split")
    for key in HISTORY_FIELDS:
        if raw[key].shape != (expected_groups,) or raw[key].dtype.kind not in "iu" or np.any(raw[key] < 0):
            raise ValueError("Actual cumulative source safety history must be nonnegative integers: " + key)
        if np.any(raw[key][raw["snapshot_roles"] == 0] != 0):
            raise ValueError("Initial snapshot safety history must be zero")
    for key, expected in (("source_batch_ids", raw["mission_ids"] // 32), ("source_lane_ids", raw["mission_ids"] % 32)):
        if key in raw and not np.array_equal(raw[key], expected):
            raise ValueError("Mission to source lane mapping differs: " + key)
    data, lineage = merge_snapshot_groups(raw)
    valid = data["valid"]
    branch = {k[len("branch_metric__"):]: v for k, v in data.items() if k.startswith("branch_metric__")}
    if not np.array_equal(branch["label_valid"], valid):
        raise ValueError("Merged measured label-valid mask differs")
    if not np.allclose(branch["cost_ref"][valid], data["target_cost"][valid], rtol=0, atol=1e-7):
        raise ValueError("Stored target is not the measured fixed-continuation cost")
    times = derive_time_targets(branch, valid=valid)
    starts, start = branch["start_step"], branch["start_step"][:, 0]
    if np.any((starts != start[:, None]) & valid) or np.any(start != data["snapshot_ids"] * 64):
        raise ValueError("Candidate start steps must match the snapshot option")
    if "step" in data and not np.array_equal(data["step"], start):
        raise ValueError("Stored group step differs from actual fork start")
    remaining = ((2400 - start) / 2400.).astype(np.float32)
    if not np.allclose(data["features"][..., 28], remaining[:, None, None], rtol=0, atol=1e-6):
        raise ValueError("Remaining time in channel 28 differs from the rollout horizon")
    inputs = JointExecutionInputs(*(data[k] for k in INPUT_FIELDS), remaining)
    batch = JointExecutionValueBatch(inputs, data["candidates"], times, data["target_cost"], valid,
        data["mission_ids"], data["snapshot_ids"])
    checked = validate_batch(batch)
    train = batch.mission_ids < training_missions
    split = validate_mission_split(batch.mission_ids[train], batch.mission_ids[~train])
    if split["training_missions"] != training_missions or split["validation_missions"] != source_missions - training_missions or train.sum() < 64:
        raise ValueError("Expected the configured mission split and at least 64 training groups")
    error = np.abs(times.max(axis=-1) - data["target_cost"])
    statistics = {"raw_groups": expected_groups, "snapshot_groups": len(data["mission_ids"]),
        "duplicate_snapshot_roles": expected_groups - len(data["mission_ids"]),
        "raw_candidates": int(raw["valid"].sum()), "unique_candidates": int(valid.sum()),
        "candidate_validation": checked, "split": split,
        "training_groups": int(train.sum()), "validation_groups": int((~train).sum()),
        "time_target_max_error": float(error[valid].max())}
    return batch, statistics, lineage


def known_candidate_decision_regret(predicted_cost, batch):
    """Geometry-regularized choice among measured unique candidates, in seconds."""
    predicted = np.asarray(predicted_cost)
    candidates, valid = np.asarray(batch.candidates), np.asarray(batch.valid, bool).copy()
    if predicted.shape != valid.shape or not np.isfinite(predicted).all():
        raise ValueError("Nonfinite or misaligned candidate predictions")
    for group in range(len(valid)):
        seen = set()
        for slot in np.flatnonzero(valid[group]):
            action = tuple(map(int, candidates[group, slot]))
            if action in seen:
                valid[group, slot] = False
            seen.add(action)
    if not np.all(np.any(valid, axis=-1)) or not np.all(valid[:, 0]):
        raise ValueError("Each decision-regret group needs a measured geometric reference")
    geometry = np.asarray(batch.inputs.geometric_cost)
    chosen_edges = np.take_along_axis(geometry[:, None, :, :], np.maximum(candidates, 0)[..., None], axis=-1)[..., 0]
    geometric_sum = np.sum(np.where(candidates >= 0, chosen_edges, 0.), axis=-1, dtype=np.float32)
    energy = geometric_sum / np.float32(10.) + np.float32(10.) * predicted.astype(np.float32)
    choice = np.argmin(np.where(valid, energy, np.inf), axis=-1)
    target = np.asarray(batch.target_cost)
    best = np.min(np.where(valid, target, np.inf), axis=-1)
    selected = np.take_along_axis(target, choice[:, None], axis=-1)[:, 0]
    regret = (selected.astype(np.float64) - best.astype(np.float64)) * 600.
    if np.any(regret < -1e-6) or not np.isfinite(regret).all():
        raise ValueError("Known-candidate decision regret must be finite and nonnegative")
    result = {"mean_seconds": float(regret.mean()), "median_seconds": float(np.median(regret)),
        "equal_unique_snapshot_groups": len(regret), "unique_known_choices": int(valid.sum()),
        "selected_geometric_reference_fraction": float(np.mean(choice == 0))}
    arrays = {"mission_ids": np.asarray(batch.mission_ids), "snapshot_ids": np.asarray(batch.snapshot_ids),
        "predicted_normalized_cost": predicted, "geometry_sum_NEW_m": geometric_sum, "energy": energy,
        "unique_candidate_mask": valid, "chosen_candidate_slots": choice, "regret_seconds": regret,
        "chosen_measured_normalized_cost": selected, "best_measured_normalized_cost": best}
    return result, arrays


def load_dataset(path, *, source_missions=512, training_missions=384):
    """Load the paired rollout data and derive inspector acceptance-time labels."""
    with np.load(path, allow_pickle=False) as archive:
        raw = {name: archive[name].copy() for name in archive.files}
    return prepare_dataset(raw, source_missions=source_missions,
                           training_missions=training_missions)[0]


def _host(value):
    if isinstance(value, dict):
        return {str(key): _host(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_host(item) for item in value]
    array = np.asarray(jax.device_get(value))
    return array.item() if not array.shape else array.tolist()


def fit(dataset, output, *, method="execution-aware", seed=61140301,
        minibatch_seed=61140302, updates=10000, batch_size=64,
        checkpoints=CHECKPOINTS, training_missions=384, model_config=None, loss_config=None):
    """Fit one model using complete snapshot groups and the paper's optimizer.

    ``dataset`` is a path or ``JointExecutionValueBatch``. Checkpoints contain
    Flax variables; the final training state also includes Adam moments. The
    checkpoint grid can be selected jointly across seeds with ``select_checkpoint``.
    """
    if updates < 0 or batch_size < 1:
        raise ValueError("updates must be nonnegative and batch_size positive")
    batch = load_dataset(dataset, training_missions=training_missions) if isinstance(dataset, (str, Path)) else dataset
    train_ids = np.flatnonzero(np.asarray(batch.mission_ids) < training_missions)
    val_ids = np.flatnonzero(np.asarray(batch.mission_ids) >= training_missions)
    if len(train_ids) < batch_size or not len(val_ids):
        raise ValueError("Dataset needs enough training groups and a validation partition")
    train, validation = (jax.tree.map(lambda value, ids=ids: jnp.asarray(value[ids]), batch)
                         for ids in (train_ids, val_ids))
    numpy_train, numpy_val = (jax.tree.map(np.asarray, part) for part in (train, validation))
    model = make_model(method, model_config)
    if model is None:
        raise ValueError("A geometric baseline has no trainable model")
    config = PairedExecutionValueConfig(**(loss_config or {}))
    example = jax.tree.map(lambda value: value[:1], train)
    state = create_train_state(model, jax.random.PRNGKey(seed), example, config)
    update = make_train_step(model, config)

    @jax.jit
    def evaluate(variables, part):
        metrics = grouped_loss(variables, part, model, config)[1]
        costs = model.apply(variables, part.inputs, part.candidates).cost
        return metrics, costs

    @jax.jit
    def sample(step):
        return jax.random.permutation(jax.random.fold_in(
            jax.random.PRNGKey(minibatch_seed), step), len(train_ids))[:batch_size]

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    grid = sorted(set([0, updates] + [int(step) for step in checkpoints if 0 <= step <= updates]))
    run = {"method": method, "initialization_seed": seed, "minibatch_seed": minibatch_seed,
           "batch_size": batch_size, "updates": updates, "loss_config": asdict(config),
           "model_config": dict(model_config or {}),
           "training_groups": len(train_ids), "validation_groups": len(val_ids), "checkpoints": {}}

    def save(step):
        (tm, tp), (vm, vp) = evaluate(state.params, train), evaluate(state.params, validation)
        jax.block_until_ready(vm)
        train_regret, _ = known_candidate_decision_regret(np.asarray(tp), numpy_train)
        val_regret, _ = known_candidate_decision_regret(np.asarray(vp), numpy_val)
        path = output / f"parameters_{step:05d}.msgpack"
        path.write_bytes(serialization.to_bytes(state.params))
        record = {"update": step, "checkpoint": path.name,
                  "train": _host(tm), "validation": _host(vm),
                  "train_decision_regret_seconds": train_regret["mean_seconds"],
                  "validation_decision_regret_seconds": val_regret["mean_seconds"]}
        run["checkpoints"][str(step)] = record
        (output / "training.json").write_text(json.dumps(run, indent=2) + "\n")

    started = time.perf_counter()
    save(0)
    for step in range(1, updates + 1):
        indices = sample(jnp.uint32(step))
        mini = jax.tree.map(lambda value, indices=indices: value[indices], train)
        rng = jax.random.fold_in(jax.random.PRNGKey(minibatch_seed), step)
        state, _, metrics = update(state, mini, jax.random.fold_in(rng, 9001))
        jax.block_until_ready(metrics)
        if (not bool(metrics["all_updates_finite"]) or int(state.step) != step):
            raise FloatingPointError(f"Training update {step} was not finite")
        if step in grid:
            save(step)
    (output / "training_state.msgpack").write_bytes(serialization.to_bytes(state))
    run["elapsed_seconds"] = time.perf_counter() - started
    (output / "training.json").write_text(json.dumps(run, indent=2) + "\n")
    return run


def select_checkpoint(runs):
    """Minimize validation decision regret averaged over all fitting seeds."""
    if not runs:
        raise ValueError("At least one fitting run is required")
    steps = sorted(set.intersection(*(set(map(int, run["checkpoints"])) for run in runs)))
    if not steps:
        raise ValueError("Fitting runs have no common checkpoint")
    regret = {step: float(np.mean([run["checkpoints"][str(step)][
        "validation_decision_regret_seconds"] for run in runs], dtype=np.float64)) for step in steps}
    best = min(steps, key=lambda step: (regret[step], step))
    return {"selected_update": best, "validation_regret_seconds": regret}
