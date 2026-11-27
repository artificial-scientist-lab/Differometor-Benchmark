"""Compare dfbench's flat iterates with two stateful steps of matrix Muon."""

import jax.numpy as jnp
import numpy as np
import optax
import pytest

from dfbench.algorithms import OptaxMirrorMuon, OptaxMuon
from dfbench.core.objective import Objective
from tests.conftest import QuadraticProblem


class MirrorProblem(QuadraticProblem):
    def __init__(self, pairs):
        super().__init__(len(pairs))
        self.pairs = pairs

    @property
    def optimization_pairs(self):
        return self.pairs


def _run(algorithm, problem, **kwargs):
    obj = Objective(problem, max_evals=3, save=["grad"])
    initial = jnp.asarray(np.random.default_rng(24).normal(size=problem.n_params))
    algorithm.optimize(obj, init_params=initial, random_seed=31, **kwargs)

    params = jnp.stack(obj.params_history)
    grads = jnp.stack(obj.grad_history)
    assert obj.eval_count == 3
    assert params.shape == grads.shape == (3, problem.n_params)
    assert np.isfinite(params).all() and np.isfinite(grads).all()
    np.testing.assert_array_equal(params[0], initial)
    return params, grads


@pytest.mark.parametrize(
    ("dimension", "shape", "clip_norm"),
    [
        (1, (1, 1), None),
        (2, (1, 2), None),
        (5, (2, 3), 0.7),
        (192, (12, 16), None),
        (193, (13, 15), 0.7),
    ],
)
def test_full_muon_matches_packed_matrix(dimension, shape, clip_norm):
    lr = 0.2
    settings = dict(beta=0.8, ns_steps=3, nesterov=False)
    params, grads = _run(
        OptaxMuon(),
        QuadraticProblem(dimension),
        learning_rate=lr,
        grad_clip_norm=clip_norm,
        **settings,
    )

    def pack(flat):
        return jnp.pad(flat, (0, shape[0] * shape[1] - dimension)).reshape(shape)

    reference = optax.contrib.muon(lr, **settings)
    if clip_norm is not None:
        reference = optax.chain(optax.clip_by_global_norm(clip_norm), reference)
    state = reference.init(pack(params[0]))
    for i in range(2):
        delta, state = reference.update(pack(grads[i]), state, pack(params[i]))
        np.testing.assert_allclose(
            params[i + 1] - params[i], delta.ravel()[:dimension], rtol=2e-5, atol=2e-6
        )


@pytest.mark.parametrize("adam_kwargs", [{}, {"adam_learning_rate": 0.035}])
def test_mirror_muon_matches_separate_muon_and_adam(adam_kwargs):
    pairs = [
        ("mr2", "tuning"),
        [("space_a", "length"), ("space_b", "length")],
        ("ml1", "reflectivity"),
        ("mt7", "reflectivity"),  # incomplete mirror
        ("mr2", "reflectivity"),
        ("ml1", "tuning"),
    ]
    mirror = jnp.array([[2, 5], [4, 0]])  # ml1, mr2
    remainder = jnp.array([1, 3])  # one Adam update for the shared length
    lr, clip_norm = 0.3, 0.6
    params, grads = _run(
        OptaxMirrorMuon(),
        MirrorProblem(pairs),
        learning_rate=lr,
        grad_clip_norm=clip_norm,
        **adam_kwargs,
    )

    clip = optax.clip_by_global_norm(clip_norm)
    muon = optax.contrib.muon(lr)
    adam = optax.adam(adam_kwargs.get("adam_learning_rate", lr))
    clip_state = clip.init(params[0])
    muon_state = muon.init(params[0][mirror])
    adam_state = adam.init(params[0][remainder])
    for i in range(2):
        g, clip_state = clip.update(grads[i], clip_state)
        mirror_delta, muon_state = muon.update(g[mirror], muon_state, params[i][mirror])
        other_delta, adam_state = adam.update(
            g[remainder], adam_state, params[i][remainder]
        )
        delta = params[i + 1] - params[i]
        np.testing.assert_allclose(delta[mirror], mirror_delta, rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(delta[remainder], other_delta, rtol=2e-5, atol=2e-6)


def test_mirror_muon_accepts_all_mirror_layout():
    problem = MirrorProblem([("mb3", "tuning"), ("mb3", "reflectivity")])
    params, grads = _run(
        OptaxMirrorMuon(), problem, learning_rate=0.1, grad_clip_norm=None
    )
    mirror = jnp.array([[1, 0]])
    muon = optax.contrib.muon(0.1)
    state = muon.init(params[0][mirror])
    for i in range(2):
        delta, state = muon.update(grads[i][mirror], state, params[i][mirror])
        np.testing.assert_allclose(
            params[i + 1][mirror] - params[i][mirror], delta, rtol=2e-5, atol=2e-6
        )


def test_mirror_muon_rechecks_topology_before_logging():
    pairs = [
        ("ml1", "reflectivity"),
        ("ml1", "tuning"),
        ("ml1_suspension", "reflectivity"),
        ("ml1_suspension", "tuning"),
    ]
    algorithm = OptaxMirrorMuon()
    _run(algorithm, MirrorProblem(pairs))

    # Coupling the tuning coordinate leaves no complete interior mirror.
    pairs[1] = [("ml1", "tuning"), ("mr2", "tuning")]
    obj = Objective(MirrorProblem(pairs), max_evals=3)
    with pytest.raises(ValueError, match="(?i)mirror"):
        algorithm.optimize(obj)
    assert obj.eval_count == 0
    assert obj.time_elapsed == 0
