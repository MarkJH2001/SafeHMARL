"""Continuous action and observation bounds."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class Box:
    low: float
    high: float
    shape: tuple[int, ...]
    dtype: object = jnp.float32

    def sample(self, key):
        return jax.random.uniform(key, self.shape, self.dtype, minval=self.low, maxval=self.high)

    def contains(self, value):
        value = jnp.asarray(value)
        return value.shape == self.shape and jnp.all((value >= self.low) & (value <= self.high))
