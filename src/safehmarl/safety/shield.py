"""Collision barriers and clearance geometry for spacecraft inspection."""

from __future__ import annotations

from dataclasses import dataclass, replace

import jax.numpy as jnp

from safehmarl.safety.geometry import multi_obb_signed_distance


@dataclass(frozen=True)
class ShieldConfig:
    """Safety-filter parameters for close-proximity inspection."""

    max_accel: float = 0.35
    min_separation: float = 4.8
    k1: float = 0.8
    k2: float = 1.2
    solver_tol: float = 1e-4
    station_obb_enabled: bool = True
    station_obb_centers: tuple[tuple[float, float, float], ...] = ()
    station_obb_half_extents: tuple[tuple[float, float, float], ...] = ()
    station_obb_rotations: tuple[tuple[tuple[float, float, float], ...], ...] = ()
    station_obb_margin: float = 0.35
    station_obb_margins: tuple[float, ...] = ()


DEFAULT_SHIELD = ShieldConfig()
# The inspector collision geometry fits inside a 2.3 m sphere.
INSPECTOR_SAT_BOUNDING_RADIUS = 2.3


def gateway_keepout_shield(*, max_accel=0.35, min_separation=4.8, **kwargs):
    """Load the Gateway collision boxes and waypoint margins."""
    from safehmarl.environment.geometry import load_geometry
    values = load_geometry()["shield"]
    values["max_accel"] = max_accel
    values["min_separation"] = min_separation
    return ShieldConfig(**values)


def inflate_shield_for_rigid_body(
    cfg: ShieldConfig,
    body_radius: float = INSPECTOR_SAT_BOUNDING_RADIUS,
    *,
    pair_clearance: float = 0.1,
    station_clearance: float = 0.0,
) -> ShieldConfig:
    """Expand the station boxes and pairwise distance to accommodate the spacecraft hulls."""
    radius = float(body_radius)
    station_margin = max(float(station_clearance), 0.0)
    inflated_margins = tuple(
        float(max(margin, radius) + station_margin) for margin in cfg.station_obb_margins
    )
    return replace(
        cfg,
        min_separation=max(cfg.min_separation, 2.0 * radius + float(pair_clearance)),
        station_obb_margin=max(cfg.station_obb_margin, radius) + station_margin,
        station_obb_margins=inflated_margins,
    )


def inflate_shield_for_sample_hold(
    cfg: ShieldConfig,
    *,
    pair_margin: float = 0.0,
    station_margin: float = 0.0,
) -> ShieldConfig:
    """Shrink the sampled-data safe set without changing the physical hull model.

    ``cfg`` is expected to describe the already inflated rigid-body envelope. The additional
    margins reserve bounded inter-sample travel for a zero-order-held controller and are used only
    by the online CBF-QP; physical-clearance metrics should continue to use the original config.
    """
    pair_margin = max(float(pair_margin), 0.0)
    station_margin = max(float(station_margin), 0.0)
    return replace(
        cfg,
        min_separation=cfg.min_separation + pair_margin,
        station_obb_margin=cfg.station_obb_margin + station_margin,
        station_obb_margins=tuple(margin + station_margin for margin in cfg.station_obb_margins),
    )


def raw_station_geometry_shield(cfg: ShieldConfig) -> ShieldConfig:
    """Return an uninflated station-geometry config for reporting raw clearance metrics."""
    zero_margins = tuple(0.0 for _ in cfg.station_obb_centers)
    return replace(
        cfg,
        station_obb_margin=0.0,
        station_obb_margins=zero_margins,
    )


def station_obb_clearance(positions, cfg: ShieldConfig | None = None):
    """Signed clearance to thin Gateway panel OBBs, or ``inf`` when none are configured."""
    cfg = cfg or DEFAULT_SHIELD
    positions = jnp.asarray(positions, dtype=jnp.float32)
    if not cfg.station_obb_enabled or not cfg.station_obb_centers:
        return jnp.full((positions.shape[0],), jnp.inf, dtype=positions.dtype)
    return jnp.min(
        multi_obb_signed_distance(
            positions,
            cfg.station_obb_centers,
            cfg.station_obb_half_extents,
            cfg.station_obb_rotations,
            margin=cfg.station_obb_margins or cfg.station_obb_margin,
        ),
        axis=-1,
    )


def station_clearance(positions, cfg: ShieldConfig | None = None):
    """Signed clearance to the Gateway OBB keep-out geometry."""
    return station_obb_clearance(positions, cfg)


def _pairwise_h2(positions, min_separation: float):
    n_agents = positions.shape[0]
    values = []
    for i in range(n_agents):
        for j in range(i + 1, n_agents):
            r = positions[i] - positions[j]
            values.append(jnp.dot(r, r) - min_separation**2)
    if not values:
        return jnp.zeros((0,), dtype=positions.dtype)
    return jnp.stack(values)


def _station_h2(positions, cfg: ShieldConfig):
    if not cfg.station_obb_enabled or not cfg.station_obb_centers:
        return jnp.zeros((0,), dtype=positions.dtype)
    return multi_obb_signed_distance(
        positions,
        cfg.station_obb_centers,
        cfg.station_obb_half_extents,
        cfg.station_obb_rotations,
        margin=cfg.station_obb_margins or cfg.station_obb_margin,
    ).reshape(-1)
