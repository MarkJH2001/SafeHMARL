"""Custom batching rule for a spacecraft wrench filter."""

from __future__ import annotations


def make_array_custom_vmap_bridge(single_fn, batch_fn):
    """Bind pure eight-array callables; scalar uses single_fn, vmap uses batch_fn.

    batch_fn receives every input with the same leading mission axis and must
    return an identical output PyTree, with that axis on every array leaf.
    This helper adds neither a vmap over batch_fn nor any custom derivative.
    """
    import jax
    import jax.numpy as jnp
    from jax.custom_batching import custom_vmap

    @custom_vmap
    def single_call(positions, velocities, quat, omega, surface_points_world,
                    active_mask, nominal_accel, nominal_torque):
        return single_fn(positions, velocities, quat, omega, surface_points_world,
                         active_mask, nominal_accel, nominal_torque)

    @single_call.def_vmap
    def mission_rule(axis_size, in_batched, positions, velocities, quat, omega,
                     surface_points_world, active_mask, nominal_accel, nominal_torque):
        if axis_size < 1:
            raise ValueError("The mission batch must be nonempty")
        if len(in_batched) != 8 or any(not isinstance(flag, bool) for flag in in_batched):
            raise TypeError("The bridge requires exactly eight array leaves")
        arguments = (positions, velocities, quat, omega, surface_points_world,
                     active_mask, nominal_accel, nominal_torque)
        batched = []
        for value, mapped in zip(arguments, in_batched):
            value = jnp.asarray(value)
            if mapped:
                if value.ndim == 0 or value.shape[0] != axis_size:
                    raise ValueError("Mapped input must have the leading mission axis")
                batched.append(value)
            else:
                batched.append(jnp.broadcast_to(value, (axis_size,) + value.shape))
        output = batch_fn(*batched)
        if any(leaf.ndim == 0 or leaf.shape[0] != axis_size for leaf in jax.tree.leaves(output)):
            raise ValueError("Every batch output array leaf must have the leading mission axis")
        return output, jax.tree.map(lambda _: True, output)

    return single_call
