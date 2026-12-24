"""Check the reported comparisons and the output of a new evaluation."""

import csv
import hashlib
import json

import numpy as np
import pytest

from safehmarl.cli import CONTROLLERS, METHODS
from safehmarl.paths import resource_root
from safehmarl.results import (
    allocation,
    controller_seeds,
    controllers,
    evaluation,
    learning_curves,
    persistence,
    safety,
    substeps,
)

DATA = resource_root() / "data"


def test_data_checksums():
    manifest = json.loads((DATA / "manifest.json").read_text())
    for name, digest in manifest["sha256"].items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest


def test_paper_initial_states():
    from safehmarl.environment.inspection import InspectionState

    with np.load(DATA / "allocation/initial_states.npz", allow_pickle=False) as initial:
        state = InspectionState(**initial)
    assert state.pos.shape == (256, 3, 3)
    assert state.cbf_action_delta.shape == (256, 3, 6)


def test_allocation():
    table, report = allocation(DATA)
    expected = {
        "GNN": (256, 174.19, 178.42, 9.79, 0.365),
        "Hungarian": (255, 222.40, 223.87, 16.78, 1.270),
        "Compatibility": (256, 198.44, 203.85, 12.32, 0.656),
        "DA": (256, 192.98, 193.23, 12.21, 0.730),
    }
    assert [row["method"] for row in table] == list(expected)
    assert not any(report["mesh_contact_states"].values())
    for row in table:
        assert (
            row["safe_completions"],
            round(row["restricted_time_s"], 2),
            round(row["total_path_m"], 2),
            round(row["nominal_effort"], 2),
            round(row["unfinished_switches"], 3),
        ) == expected[row["method"]]
        assert row["restricted_time_s"] == report["acceptance_s"][row["method"]][-1]
    da = report["gnn_savings_s"]["DA"]
    np.testing.assert_allclose(np.round(da["mean"][5:], 2), [8.07, 13.09, 18.78])
    np.testing.assert_allclose(np.round(np.asarray(da["ci95"])[:, -1], 2), [11.50, 26.20])
    ablation = report["geometry_only"]
    assert round(ablation["restricted_time_s"], 2) == 194.04
    assert round(ablation["unfinished_switches"], 3) == 0.738
    assert round(ablation["gnn_savings_s"], 2) == 19.85
    np.testing.assert_allclose(np.round(ablation["ci95_s"], 2), [12.67, 27.38])


def test_target_unobserved_at_timeout():
    with np.load(DATA / "allocation/evaluation.npz") as arrays:
        (lane,) = np.flatnonzero(~arrays["hungarian__safe_success"][0])
        assert lane == 192
        assert arrays["hungarian__restricted_duration_s"][0, lane] == 600
        assert (arrays["hungarian__first_visit_step"][0, lane] <= 2400).sum() == 7


def test_representative_assignment():
    cohort = json.loads((DATA / "manifest.json").read_text())["allocation"]
    example = cohort["figure_6"]
    batch = cohort["mission_seeds"].index(example["mission_seed"])
    lane = batch * cohort["missions_per_seed"] + example["mission"]
    fit = cohort["fit_seeds"].index(example["fit_seed"])
    example_dir = DATA / "allocation/mission"
    with (example_dir / "events.csv").open() as stream:
        events = list(csv.DictReader(stream))
    with (example_dir / "positions.csv").open() as stream:
        positions = list(csv.DictReader(stream))
    labels = ("GNN", "Hungarian", "Compatibility", "DA")
    durations = (110.0, 308.75, 336.5, 179.5)
    with np.load(DATA / "allocation/evaluation.npz") as arrays:
        gnn = arrays["execution_aware__first_visit_step"][fit, lane]
        da = arrays["da__first_visit_step"][0, lane]
        np.testing.assert_array_equal(np.sort(gnn)[:5], np.sort(da)[:5])
        assert np.sort(gnn)[4] * 0.25 == 59.75
        assert gnn[7] * 0.25 == 110 and gnn[13] * 0.25 == 109.50
        assert arrays["execution_aware__unfinished_switches"][fit, lane] == 0
        for method, label, finish in zip(METHODS, labels, durations, strict=True):
            name = method.replace("-", "_")
            row = fit if label == "GNN" else 0
            assert arrays[f"{name}__duration_s"][row, lane] == finish
            observed = [e for e in events if e["method"] == label]
            assert len(observed) == 8
            for event in observed:
                target, agent = int(event["j"]) - 1, int(event["observer"]) - 1
                assert arrays[f"{name}__first_visit_step"][row, lane, target] * 0.25 == float(
                    event["time_s"]
                )
                assert arrays[f"{name}__first_visit_accepting_agents"][row, lane, target, agent]
            for agent in ("1", "2", "3"):
                times = [
                    float(r["time_s"])
                    for r in positions
                    if r["method"] == label and r["inspector"] == agent
                ]
                np.testing.assert_array_equal(times, np.arange(0, finish + 0.25, 0.25))


def test_controller():
    expected = {
        "SE(3)-QPPO": (179.6, 12.16, 0.44, 100, 100),
        "MAPPO": (266.4, 17.23, 1.81, 92.19, 99.02),
        "IPPO": (239.0, 16.84, 2.11, 96.09, 99.51),
    }
    for r in controllers(DATA):
        assert (
            round(r["restricted_time_s"], 1),
            round(r["total_delta_v_m_s"], 2),
            round(r["near_field_s"], 2),
            round(r["safe_completion_pct"], 2),
            round(r["coverage_pct"], 2),
        ) == expected[r["policy"]]
    rates = controller_seeds(DATA)
    assert [round(r["safe_success_pct"], 1) for r in rates.values()] == [99.1, 90.2, 91.8]
    curves = learning_curves(DATA)
    for curve, coverage in zip(curves.values(), (98.2, 24.7, 18.1), strict=True):
        assert np.all(curve["joint_steps"][1] == 20480)
        assert round(100 * curve["coverage"][1].mean(), 1) == coverage


def test_coordination():
    records = persistence(DATA)
    assert [r["safe_completions"] for r in records.values()] == [164, 137, 192]
    assert [round(r["restricted_duration_s"]) for r in records.values()] == [350, 324, 234]


def test_safety():
    filters = safety(DATA)
    off, on = filters["clipping"], filters["cbf"]
    assert (off["pair_violations"], off["gateway_violations"], off["mesh_contact_missions"]) == (
        64,
        128,
        125,
    )
    assert on["safe_completions"] == 128
    assert on["pair_violations"] == on["gateway_violations"] == on["mesh_contact_missions"] == 0
    assert round(100 * (on["mean_applied_effort"] / off["mean_applied_effort"] - 1)) == 12
    history = np.genfromtxt(
        DATA / "components/safety_history.csv",
        delimiter=",",
        dtype=None,
        names=True,
        encoding="utf-8",
    )
    effort = [history["applied_effort"][history["filter"] == v][-1] for v in ("clipping", "cbf")]
    assert round(100 * (effort[1] / effort[0] - 1)) == -10
    sweep = substeps(DATA)
    assert sweep["missions"] == 64
    assert sweep["min_pair_margin_m"] >= 0.120
    assert sweep["min_gateway_clearance_m"] >= 0.033


def test_evaluation_directory(tmp_path):
    with np.load(DATA / "allocation/evaluation.npz") as arrays:
        metrics = {
            key.split("__")[1]: arrays[key][0, :2].tolist()
            for key in arrays.files
            if key.startswith("execution_aware__")
        }
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    run = {
        "mission_seeds": [6925101],
        "missions_per_seed": 2,
        "profiles": {
            "first": {
                "method": "execution-aware",
                "fit_seed": 61140301,
                "batches": [{"seed": 6925101, "metrics": "metrics.json"}],
            }
        },
    }
    path = tmp_path / "evaluation.json"
    path.write_text(json.dumps(run))
    assert evaluation(tmp_path)[0]["restricted_time_s"] == np.mean(metrics["restricted_duration_s"])
    run["mission_seeds"] = [6925102]
    path.write_text(json.dumps(run))
    with pytest.raises(ValueError, match="mission seeds"):
        evaluation(path)


def test_controller_evaluation(tmp_path):
    rows = np.genfromtxt(
        DATA / "components/controller.csv", delimiter=",", dtype=None, names=True, encoding="utf-8"
    )
    profiles = {}
    for key, name in (("qppo", "SE(3)-QPPO"), ("mappo", "MAPPO"), ("ippo", "IPPO")):
        subset = rows[rows["policy"] == name][:32]
        metrics = {
            k: subset[k].tolist()
            for k in (
                "safe_success",
                "restricted_duration_s",
                "coverage",
                "near_field_s",
                "near_field_samples",
            )
        }
        metrics["applied_delta_v_m_s"] = subset["total_delta_v_m_s"].tolist()
        metrics["translation_correction_rms_m_s2"] = subset["correction_rms_m_s2"].tolist()
        (tmp_path / f"{key}.json").write_text(json.dumps(metrics))
        profiles[key] = {
            "method": "execution-aware",
            "controller": key,
            "batches": [{"seed": 6925101, "metrics": f"{key}.json"}],
        }
    run = {
        "study": "controller",
        "mission_seeds": [6925101],
        "missions_per_seed": 32,
        "profiles": profiles,
    }
    (tmp_path / "evaluation.json").write_text(json.dumps(run))
    table = evaluation(tmp_path)
    assert [r["policy"] for r in table] == ["SE(3)-QPPO", "MAPPO", "IPPO"]
    for r in table:
        batch = rows[rows["policy"] == r["policy"]][:32]
        assert r["near_field_s"] == batch["near_field_s"][batch["near_field_samples"] > 0].mean()
        assert r["total_delta_v_m_s"] == batch["total_delta_v_m_s"].mean()
        assert r["correction_rms_m_s2"] == batch["correction_rms_m_s2"].mean()


def test_evaluation_inputs():
    root = resource_root()
    config = json.loads((root / "configs/evaluation.json").read_text())
    study = json.loads((DATA / "manifest.json").read_text())["allocation"]
    assert config["mission_seeds"] == study["mission_seeds"]
    assert config["initialization_seeds"] == study["fit_seeds"]
    with np.load(root / config["initial_states"]) as initial:
        assert {len(initial[name]) for name in initial.files} == {study["missions"]}
        assert np.all(initial["active_targets"].sum(axis=1) == 8)
    weights = root / "checkpoints/allocation"
    index = json.loads((weights / "index.json").read_text())
    for item in [*index["checkpoints"], index["controller_reference"]]:
        assert hashlib.sha256((weights / item["file"]).read_bytes()).hexdigest() == item["sha256"]
    assert root / config["controller_reference"] == weights / index["controller_reference"]["file"]
    fits = index["checkpoints"]
    assert [c["initialization_seed"] for c in fits] == study["fit_seeds"]
    assert {c["update"] for c in fits} == {5000}


def test_paper_methods_and_weights():
    root = resource_root()
    config = json.loads((root / "configs/evaluation.json").read_text())
    training = json.loads((root / "configs/training.json").read_text())
    assert (
        tuple(config["methods"])
        == METHODS
        == ("execution-aware", "hungarian", "compatibility", "da")
    )
    assert not config["allocation_pointing_rows"] and not config["controller_pointing_rows"]
    assert CONTROLLERS == ("qppo", "mappo", "ippo")
    with np.load(DATA / "allocation/evaluation.npz") as archive:
        methods = {name.split("__")[0] for name in archive.files}
    assert methods == {name.replace("-", "_") for name in METHODS}

    alloc = root / "checkpoints/allocation"
    index = json.loads((alloc / "index.json").read_text())
    fits = index["checkpoints"]
    assert {fit["method"] for fit in fits} == {config["primary_method"]}
    assert all(fit["model_config"] == training["model"] for fit in fits)
    assert all(fit["update"] == training["selected_update"] for fit in fits)
    expected = {row["file"] for row in [*fits, index["controller_reference"]]}
    assert {p.name for p in alloc.iterdir() if not p.name.startswith(".")} == expected | {
        "index.json"
    }

    actors = root / "checkpoints/controller"
    policies = json.loads((actors / "index.json").read_text())
    assert set(policies) == set(CONTROLLERS)
    expected = {row["file"] for row in policies.values()}
    assert {p.name for p in actors.iterdir() if not p.name.startswith(".")} == expected | {
        "index.json"
    }


def test_controller_training_schedule():
    root = resource_root()
    schedule = json.loads((root / "configs/controller_training.json").read_text())
    checkpoints = json.loads((root / "checkpoints/controller/index.json").read_text())
    history = np.genfromtxt(
        DATA / "components/training.csv", names=True, delimiter=",", dtype=None, encoding="utf-8"
    )
    for record in checkpoints.values():
        row = history[
            (history["policy"] == record["method"])
            & (history["training_seed"] == record["seed"])
            & (history["round"] == schedule["rounds"])
        ]
        assert (
            row["joint_steps"].item() + schedule["continuation_steps"]
            == record["environment_steps"]
        )
