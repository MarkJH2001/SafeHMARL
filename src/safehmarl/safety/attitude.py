"""Sensor axis and pointing constraints for the joint safety filter."""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

SENSOR_AXIS_BODY = jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)


@dataclass(frozen=True)
class AttitudeShieldConfig:
    """Hard-HOCBF parameters for sensor-axis pointing constraints."""

    max_torque: float = 0.45
    diag_inertia: tuple[float, float, float] = (2.6, 11.2, 10.6)
    min_alignment: float = 0.85
    k1: float = 0.3
    k2: float = 0.3
    solver_tol: float = 1e-4
    inactive_margin: float = 1.0
