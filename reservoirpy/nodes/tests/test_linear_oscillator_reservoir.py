# Licence: MIT License
# Copyright: Xavier Hinaut (2018) <xavier.hinaut@inria.fr>

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from reservoirpy.nodes import LinearOscillatorReservoir, Ridge


def _reference(node, X):
    """Complex-valued reference implementation (state and SDM read)."""
    M = node.units // 2
    h = np.zeros(M, dtype=complex)
    states, reads = [], []
    for x in X:
        v = node.B @ x
        g = 1 / (1 + np.exp(-(node.A @ x + node.beta)))
        h = np.exp(g * node.mu) * h + g * v
        states.append(np.concatenate([h.real, h.imag]))
        if node.C is not None:
            r = (node.C @ (h + v)).real
            reads.append(r / (1 + np.exp(-r)))
    return np.array(states), (np.array(reads) if reads else None)


def test_linear_oscillator_init():
    node = LinearOscillatorReservoir(100, seed=0)
    res = node.run(np.ones((20, 3)))

    assert res.shape == (20, 100)
    assert node.output_dim == 100
    assert node.B.shape == (50, 3)
    assert node.A.shape == (50, 3)
    assert node.mu.shape == (50,)
    assert node.C is None
    assert np.iscomplexobj(node.B)

    node = LinearOscillatorReservoir(100, output_units=30, seed=0)
    res = node.run(np.ones((20, 3)))
    assert res.shape == (20, 30)
    assert node.C.shape == (30, 50)

    node = LinearOscillatorReservoir(
        10,
        damping=np.linspace(0.01, 1, 5),
        frequency=np.linspace(0, 3, 5),
        step=np.linspace(0.1, 0.9, 5),
    )
    assert node.run(np.ones((20, 3))).shape == (20, 10)


def test_linear_oscillator_errors():
    for units in [None, 0, 11, -2]:
        with pytest.raises(ValueError):
            LinearOscillatorReservoir(units)
    for step in [0.0, 1.0, 1.5, np.array([0.5, 0.0])]:
        with pytest.raises(ValueError):
            LinearOscillatorReservoir(10, step=step)
    with pytest.raises(ValueError):
        LinearOscillatorReservoir(10, damping=-0.1)
    with pytest.raises(ValueError):
        LinearOscillatorReservoir(10, output_units=0)
    with pytest.raises(ValueError):  # parameter of the wrong shape
        LinearOscillatorReservoir(10, frequency=np.ones(10)).run(np.ones((5, 2)))


@pytest.mark.parametrize("output_units", [None, 15])
def test_linear_oscillator_matches_reference(output_units):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    node = LinearOscillatorReservoir(
        20,
        damping=np.exp(rng.uniform(np.log(1e-3), np.log(1.0), 10)),
        frequency=rng.uniform(0, np.pi, 10),
        step=np.exp(rng.uniform(np.log(1e-2), np.log(0.5), 10)),
        input_scaling=0.5,
        gate_scaling=2.0,
        output_units=output_units,
        seed=1,
    )
    out = node.run(X)
    states, reads = _reference(node, X)
    expected = states if output_units is None else reads
    assert_allclose(out, expected, rtol=1e-10, atol=1e-12)
    assert_allclose(node.state["internal"], states[-1], rtol=1e-10, atol=1e-12)

    # step by step (Node._step) gives the same result as the vectorized run
    node.reset()
    stepped = np.array([node.step(x) for x in X])
    assert_allclose(stepped, out, rtol=1e-10, atol=1e-12)

    # the state is carried over between two calls to run
    node.reset()
    out_split = np.concatenate([node.run(X[:80]), node.run(X[80:])])
    assert_allclose(out_split, out, rtol=1e-10, atol=1e-12)


def test_linear_oscillator_fixed_step():
    """gate_scaling=0: fixed step. Without damping or rotation, the state is a scaled sum of inputs."""
    X = np.random.default_rng(1).normal(size=(30, 2))
    node = LinearOscillatorReservoir(8, damping=0.0, frequency=0.0, step=0.25, gate_scaling=0.0, seed=0)
    out = node.run(X)

    assert_array_equal(node.A, np.zeros_like(node.A))
    V = X @ node.B.T
    H = 0.25 * np.cumsum(V, axis=0)
    assert_allclose(out, np.concatenate([H.real, H.imag], axis=1), rtol=1e-10, atol=1e-12)


def test_linear_oscillator_is_stable():
    """With positive damping, the transition has modulus < 1 and the state stays bounded."""
    X = np.random.default_rng(2).uniform(-1, 1, size=(5000, 1))
    node = LinearOscillatorReservoir(20, damping=0.05, frequency=2.0, step=0.5, seed=0)
    out = node.run(X)
    modulus = np.hypot(out[:, :10], out[:, 10:])
    # |h| <= max_t |g v| / (1 - max_t |exp(g mu)|) <= |B| / (1 - exp(-min_g * alpha))
    bound = np.abs(node.B).sum(axis=1) / (1 - np.exp(-0.05 * 1e-3))
    assert np.isfinite(out).all()
    assert np.all(modulus.max(axis=0) <= bound)
    assert modulus[-1000:].max() < 2 * modulus[:1000].max() + 1.0


def test_linear_oscillator_in_model():
    from reservoirpy.datasets import mackey_glass

    x = mackey_glass(500)
    node = LinearOscillatorReservoir(100, damping=1.0, frequency=np.linspace(0, 1, 50), step=0.5, seed=0)
    model = node >> Ridge(ridge=1e-6)
    model.fit(x[:300], x[1:301], warmup=20)
    pred = model.run(x[300:-1])

    assert pred.shape == (199, 1)
    assert np.mean((pred - x[301:]) ** 2) < 1e-2 * np.var(x)


def test_linear_oscillator_multiseries_dtype_seed():
    X = np.random.default_rng(3).normal(size=(3, 20, 2))

    node = LinearOscillatorReservoir(10, dtype=np.float32, seed=0)
    out = node.run(X)
    assert out.shape == (3, 20, 10)
    assert out.dtype == np.float32
    assert node.B.dtype == np.complex64

    out_list = LinearOscillatorReservoir(10, seed=0).run(list(X))
    assert isinstance(out_list, list) and len(out_list) == 3

    assert_array_equal(
        LinearOscillatorReservoir(10, seed=5).run(X[0]),
        LinearOscillatorReservoir(10, seed=5).run(X[0]),
    )
    assert not np.allclose(
        LinearOscillatorReservoir(10, seed=5).run(X[0]),
        LinearOscillatorReservoir(10, seed=6).run(X[0]),
    )

    # empty timeseries
    node = LinearOscillatorReservoir(10, seed=0)
    node.run(X[0])
    assert node.run(np.empty((0, 2))).shape == (0, 10)
