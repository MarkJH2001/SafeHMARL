"""Distances between inspectors and to the station collision boxes."""

from __future__ import annotations

import jax.numpy as jnp

EPS = 1e-8


def safe_norm(x, axis: int = -1, keepdims: bool = False, eps: float = EPS):
    """Euclidean norm with a small floor so gradients stay finite at zero."""
    return jnp.sqrt(jnp.sum(jnp.asarray(x) ** 2, axis=axis, keepdims=keepdims) + eps)


def pairwise_distances(points, eps: float = EPS):
    """Return an ``(N, N)`` matrix of distances between 3-D points."""
    points = jnp.asarray(points, dtype=jnp.float32)
    diff = points[:, None, :] - points[None, :, :]
    return safe_norm(diff, axis=-1, eps=eps)


def min_pairwise_distance(points):
    """Smallest off-diagonal pairwise distance, or ``inf`` for a singleton set."""
    points = jnp.asarray(points, dtype=jnp.float32)
    if points.shape[0] < 2:
        return jnp.asarray(jnp.inf, dtype=points.dtype)
    d = pairwise_distances(points)
    masked = d + jnp.eye(points.shape[0], dtype=points.dtype) * 1e6
    return jnp.min(masked)


def multi_obb_signed_distance(points, centers, half_extents, rotations, margin: float = 0.0):
    """Signed distances from ``points`` to many oriented boxes.

    Args:
        points: ``(N, 3)`` query points.
        centers: ``(B, 3)`` box centers.
        half_extents: ``(B, 3)`` box half sizes before margin inflation.
        rotations: ``(B, 3, 3)`` world-from-box rotations.
        margin: isotropic inflation applied to every half extent.

    Returns:
        ``(N, B)`` signed distances.
    """
    points = jnp.asarray(points, dtype=jnp.float32)
    centers = jnp.asarray(centers, dtype=points.dtype)
    margin = jnp.asarray(margin, dtype=points.dtype)
    if margin.ndim == 0:
        margin = jnp.full((centers.shape[0],), margin, dtype=points.dtype)
    half_extents = jnp.maximum(
        jnp.asarray(half_extents, dtype=points.dtype) + margin[:, None],
        0.05,
    )
    rotations = jnp.asarray(rotations, dtype=points.dtype)
    diff = points[:, None, :] - centers[None, :, :]
    local = jnp.einsum("nbj,bjk->nbk", diff, rotations)
    q = jnp.abs(local) - half_extents[None, :, :]
    outside = safe_norm(jnp.maximum(q, 0.0), axis=-1)
    inside = jnp.minimum(jnp.max(q, axis=-1), 0.0)
    return outside + inside
