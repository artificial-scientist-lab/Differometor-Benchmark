"""Muon optimizers for flat dfbench design coordinates."""

from math import isqrt
import re

import jax.numpy as jnp

from dfbench.algorithms.gradient_based.optax._common import (
    OptaxAlgorithm,
    build_optimizer,
    optax,
)
from dfbench.core.objective import Objective


def _matrix_shape(n_params: int) -> tuple[int, int]:
    """Use the closest exact factor pair if balanced, otherwise pad the tail."""
    if n_params < 1:
        raise ValueError("OptaxMuon requires at least one design coordinate.")
    root = isqrt(n_params)
    rows = next(r for r in range(root, 0, -1) if n_params % r == 0)
    cols = n_params // rows
    if cols <= 2 * rows:
        return rows, cols
    rows = max(2, root)
    return rows, (n_params + rows - 1) // rows


def _mirror_indices(objective: Objective):
    """Return complete mirror rows and their flat, native-order complement."""
    pairs = objective.optimization_pairs
    by_name: dict[str, dict[str, int]] = {}
    for index, entry in enumerate(pairs):
        # A nested group controls one shared coordinate in the complement.
        if len(entry) != 2 or not isinstance(entry[0], str):
            continue
        name, prop = entry
        if re.fullmatch(r"m[lrtb]\d+", name) and prop in ("reflectivity", "tuning"):
            by_name.setdefault(name, {})[prop] = index

    rows = [
        (props["reflectivity"], props["tuning"])
        for _, props in sorted(by_name.items())
        if len(props) == 2
    ]
    if not rows:
        raise ValueError(
            "OptaxMirrorMuon requires a complete interior mirror with independent "
            "reflectivity and tuning coordinates."
        )
    selected = {index for row in rows for index in row}
    remainder = [index for index in range(len(pairs)) if index not in selected]
    if 2 * len(rows) + len(remainder) != objective.n_params:
        raise ValueError(
            "Mirror and remainder indices must cover every design coordinate once."
        )
    return jnp.asarray(rows, dtype=jnp.int32), jnp.asarray(remainder, dtype=jnp.int32)


def _muon(learning_rate, options):
    return optax.contrib.muon(
        learning_rate,
        beta=options.get("beta", 0.95),
        ns_steps=options.get("ns_steps", 5),
        nesterov=options.get("nesterov", True),
        weight_decay=0.0,
    )


def _block_optimizer(n_params, blocks, grad_clip_norm):
    """Adapt disjoint index arrays and their Optax transforms to one flat vector."""

    def pack(vector, indices):
        # Indices past the last coordinate are zero padding in the full matrix.
        return jnp.take(vector, indices, mode="fill", fill_value=0)

    def init(params):
        if jnp.shape(params) != (n_params,):
            raise ValueError(f"Expected a flat parameter vector of length {n_params}.")
        return tuple(inner.init(pack(params, indices)) for indices, inner in blocks)

    def update(grads, state, params=None):
        delta = jnp.zeros_like(grads)
        next_state = []
        for (indices, inner), block_state in zip(blocks, state, strict=True):
            block_params = None if params is None else pack(params, indices)
            block_delta, block_state = inner.update(
                pack(grads, indices), block_state, block_params
            )
            # Drop padding updates while scattering real coordinates back in place.
            delta = delta.at[indices].set(block_delta, mode="drop")
            next_state.append(block_state)
        return delta, tuple(next_state)

    return build_optimizer(
        optax.GradientTransformation(init, update), grad_clip_norm=grad_clip_norm
    )


class OptaxMuon(OptaxAlgorithm):
    """Apply Muon to a near-square matrix of all coordinates in native order.

    ``optimize`` accepts ``learning_rate``, ``beta``, ``ns_steps`` and ``nesterov``
    alongside the standard Optax loop options.
    """

    algorithm_str = "optax_muon"

    def optimize(self, objective: Objective, *args, **kwargs) -> None:
        super().optimize(objective, *args, _n_params=objective.n_params, **kwargs)

    def _make_optimizer(self, learning_rate, grad_clip_norm, *, _n_params, **kw):
        rows, cols = _matrix_shape(_n_params)
        indices = jnp.arange(rows * cols, dtype=jnp.int32).reshape(rows, cols)
        return _block_optimizer(
            _n_params, [(indices, _muon(learning_rate, kw))], grad_clip_norm
        )


class OptaxMirrorMuon(OptaxAlgorithm):
    """Apply Muon to interior mirror reflectivity/tuning pairs and Adam elsewhere.

    ``optimize`` accepts the same Muon options as ``OptaxMuon``. The independent
    ``adam_learning_rate`` defaults to the Muon ``learning_rate``.
    """

    algorithm_str = "optax_mirror_muon"

    def optimize(self, objective: Objective, *args, **kwargs) -> None:
        super().optimize(objective, *args, _layout=_mirror_indices(objective), **kwargs)

    def _make_optimizer(
        self, learning_rate, grad_clip_norm, *, _layout, adam_learning_rate=None, **kw
    ):
        mirrors, remainder = _layout
        blocks = [(mirrors, _muon(learning_rate, kw))]
        if remainder.size:
            adam_lr = (
                learning_rate if adam_learning_rate is None else adam_learning_rate
            )
            blocks.append((remainder, optax.adam(adam_lr)))
        return _block_optimizer(mirrors.size + remainder.size, blocks, grad_clip_norm)
