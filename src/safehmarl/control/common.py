"""Batched inspection environment operations."""

from __future__ import annotations

import jax
import jax.numpy as jnp


def obs_dict_to_array(env, obs: dict[str, jnp.ndarray]) -> jnp.ndarray:
    """Stack JaxMARL-style observations into ``(env, agent, obs)`` or ``(agent, obs)``."""
    axis = 1 if obs[env.agents[0]].ndim == 2 else 0
    return jnp.stack([obs[agent] for agent in env.agents], axis=axis)


def action_array_to_dict(env, actions: jnp.ndarray) -> dict[str, jnp.ndarray]:
    """Convert ``(..., agent, action)`` arrays into JaxMARL-style action dictionaries."""
    return {agent: actions[..., i, :] for i, agent in enumerate(env.agents)}


def reward_dict_to_array(env, rewards: dict[str, jnp.ndarray]) -> jnp.ndarray:
    """Stack batched per-agent rewards into ``(env, agent)``."""
    return jnp.stack([rewards[agent] for agent in env.agents], axis=1)


def _reset_batch(env, keys):
    obs, state = jax.vmap(env.reset)(keys)
    return obs_dict_to_array(env, obs), state


def _step_batch(env, keys, states, actions):
    obs, state, rewards, dones, info = jax.vmap(env.step_env, in_axes=(0, 0, 0))(
        keys,
        states,
        action_array_to_dict(env, actions),
    )
    reward = reward_dict_to_array(env, rewards)
    done = jnp.repeat(dones["__all__"][:, None], env.num_agents, axis=1)
    return obs_dict_to_array(env, obs), state, reward, done, info


def _select_reset(done, new, reset):
    mask = done.reshape(done.shape + (1,) * (new.ndim - done.ndim))
    return jnp.where(mask, reset, new)
