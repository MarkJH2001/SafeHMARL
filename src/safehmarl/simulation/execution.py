"""Construct the inspection task and load the goal conditioned controller."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from safehmarl.control.qppo import load_policy
from safehmarl.environment.inspection import make_inspection_env
from safehmarl.paths import resource_root


@dataclass
class Execution:
    protocol: dict
    env: object
    controller: object
    controller_params: object
    provenance: dict

    def close(self):
        """Release this execution context."""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False


def load_config(path=None):
    source = Path(path) if path is not None else resource_root() / "configs/task.json"
    return json.loads(source.read_text())


def make_environment(
    config=None,
    *,
    collision_cbf=None,
    pointing_hocbf=None,
    retain_qp_diagnostics=True,
    record_substeps=False,
    **overrides,
):
    """Build an inspection environment with the paper's geometry and limits."""
    config = load_config(config) if not isinstance(config, dict) else config
    task, dynamics, safety = (config[name] for name in ("task", "dynamics", "safety"))
    collision_cbf = safety["collision_cbf"] if collision_cbf is None else collision_cbf
    pointing_hocbf = safety["pointing_hocbf"] if pointing_hocbf is None else pointing_hocbf
    kwargs = dict(
        num_agents=task["num_agents"],
        max_steps=task["max_steps"],
        dt=task["dt_s"],
        collision_cbf=collision_cbf,
        mass=dynamics.get("mass_kg", 12.0),
        diag_inertia=tuple(dynamics.get("diag_inertia_kg_m2", (2.6, 11.2, 10.6))),
        max_accel=dynamics.get("nominal_max_acceleration_m_s2", 0.35),
        max_torque=dynamics.get("nominal_max_torque_n_m", 0.45),
        pointing_cbf=pointing_hocbf,
        pointing_guidance=True,
        station_cbf_margin=safety["station_cbf_margin_m"],
        sample_hold_station_margin=safety["sample_hold_station_margin_m"],
        sample_hold_pair_margin=safety["sample_hold_pair_margin_m"],
        collision_cbf_k1=safety["collision_cbf_k1"],
        collision_cbf_k2=safety["collision_cbf_k2"],
        pointing_cbf_radius=safety["pointing_acquisition_radius_m"],
        pointing_cbf_k1=safety["pointing_hocbf_k1"],
        pointing_cbf_k2=safety["pointing_hocbf_k2"],
        pointing_kp=safety["pointing_kp"],
        pointing_kd=safety["pointing_kd"],
        safety_substeps=safety["safety_substeps"],
        body_radius=safety["inspector_bounding_radius_m"],
        actuator_max_accel=dynamics["max_acceleration_m_s2"],
        actuator_max_torque=dynamics["max_torque_n_m"],
        max_speed=dynamics["max_speed_m_s"],
        max_omega=dynamics["max_omega_rad_s"],
        visit_radius=task["visit_radius_m"],
        visit_alignment=task["visit_alignment"],
        visit_max_speed=task["visit_max_speed_m_s"],
        visit_max_omega=task["visit_max_omega_rad_s"],
        active_target_count=task["active_target_count"],
        start_noise_std=task["start_noise_std_m"],
        safety_diagnostics=retain_qp_diagnostics,
        record_substeps=record_substeps,
        **config["controller"]["guidance"],
    )
    if task["pointing_mode"] != "surface" or dynamics["backend"] != "lie":
        raise ValueError("Inspection requires surface targets and Lie group integration")
    kwargs.update(overrides)
    base = make_inspection_env(**kwargs)
    indices = np.asarray(task["target_indices"], dtype=np.int32)
    return make_inspection_env(
        targets=np.asarray(base.targets, dtype=np.float32)[indices],
        viewpoints=np.asarray(base.viewpoints, dtype=np.float32)[indices],
        surface_points=np.asarray(base.surface_points, dtype=np.float32)[indices],
        **kwargs,
    )


def load_execution(
    config=None,
    controller_checkpoint=None,
    *,
    controller=None,
    retain_qp_diagnostics=True,
    record_substeps=False,
    **environment_overrides,
):
    """Load an inspection environment and its selected maneuver policy."""
    protocol = load_config(config) if not isinstance(config, dict) else config
    env = make_environment(
        protocol,
        retain_qp_diagnostics=retain_qp_diagnostics,
        record_substeps=record_substeps,
        **environment_overrides,
    )
    name = controller or protocol["controller"]["algorithm"]
    if name not in ("qppo", "mappo", "ippo"):
        raise ValueError(f"Unknown controller {name!r}")
    if controller_checkpoint is None:
        controller_checkpoint = resource_root() / "checkpoints/controller" / f"{name}.npz"
    controller_checkpoint = Path(controller_checkpoint)
    actor, params = load_policy(name, controller_checkpoint)
    provenance = {
        "controller": name,
        "pointing_hocbf": env.pointing_cbf_enabled,
        "controller_sha256": hashlib.sha256(controller_checkpoint.read_bytes()).hexdigest(),
        "target_indices": protocol["task"]["target_indices"],
        "safety_solver": "working_set_qpax",
    }
    return Execution(protocol, env, actor, params, provenance)
