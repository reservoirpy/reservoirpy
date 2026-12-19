# Licence: MIT License
# Copyright: Xavier Hinaut (2018) <xavier.hinaut@inria.fr>

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from reservoirpy.activationsfunc import relu
from reservoirpy.mat_gen import bernoulli, zeros
from reservoirpy.nodes import Reservoir, Ridge


def test_reservoir_init():
    node = Reservoir(100, lr=0.8, bias=zeros)

    data = np.ones((10,))
    res = node(data)

    assert node.W.shape == (100, 100)
    assert node.Win.shape == (100, 10)
    assert node.lr == 0.8
    assert node.units == 100

    data = np.ones((10000, 10))
    res = node.run(data)

    assert res.shape == (10000, 100)

    with pytest.raises(ValueError):
        Reservoir()

    res = Reservoir(100, activation="relu")
    assert id(res.activation) == id(relu)


def test_reservoir_init_from_lr_is_arrays():
    lr = np.ones((100,)) * 0.5
    input_scaling = np.ones((10,)) * 0.8
    node = Reservoir(100, lr=lr, input_scaling=input_scaling)

    data = np.ones((2, 10))
    res = node.run(data)

    assert node.W.shape == (100, 100)
    assert node.Win.shape == (100, 10)
    assert_array_equal(node.lr, np.ones(100) * 0.5)
    assert_array_equal(node.input_scaling, np.ones(10) * 0.8)


def test_reservoir_init_from_matrices():
    Win = np.ones((100, 10))

    node = Reservoir(100, lr=0.8, Win=Win, bias=bernoulli)

    data = np.ones((10,))
    res = node(data)

    assert node.W.shape == (100, 100)
    assert_array_equal(node.Win, Win)
    assert node.lr == 0.8
    assert node.units == 100

    data = np.ones((10000, 10))
    res = node.run(data)

    assert res.shape == (10000, 100)

    Win = np.ones((100, 10))
    bias = np.ones((100,))

    node = Reservoir(100, lr=0.8, Win=Win, bias=bias)

    data = np.ones((10,))
    res = node(data)

    assert node.W.shape == (100, 100)
    assert node.lr == 0.8
    assert node.units == 100
    assert node.output_dim == 100

    data = np.ones((10000, 10))
    res = node.run(data)

    assert res.shape == (10000, 100)

    with pytest.raises(ValueError):  # Shape override (matrix.shape > units parameter)
        data = np.ones((10))
        W = np.ones((10, 10))
        res = Reservoir(100, W=W)
        _ = res(data)

    with pytest.raises(ValueError):  # Bad matrix shape
        W = np.ones((10, 11))
        res = Reservoir(W=W)
        res(data)

    with pytest.raises(ValueError):  # Bad matrix format
        res = Reservoir(100, W=1.0)
        res(data)

    with pytest.raises(ValueError):  # Bad Win shape
        res = Reservoir(100, Win=np.ones((100, 20)))
        res(data)

    with pytest.raises(ValueError):  # Bad Win shape
        res = Reservoir(100, Win=np.ones((101, 10)))
        res(data)

    with pytest.raises(ValueError):  # Bad matrix format
        res = Reservoir(100, Win=1.0)
        res(data)


def test_reservoir_bias():
    node = Reservoir(100, lr=0.8, bias=zeros)
    data = np.ones((10,))
    res = node(data)
    assert node.W.shape == (100, 100)
    assert node.Win.shape == (100, 10)
    assert node.bias.shape == (100,)
    assert_array_equal(node.bias, np.zeros((100,)))
    assert node.lr == 0.8
    assert node.units == 100

    node = Reservoir(100, lr=0.8, bias=bernoulli)
    data = np.ones((10,))
    res = node(data)
    assert node.bias.shape == (100,)

    bias = np.ones((100,))
    node = Reservoir(100, bias=bias)
    res = node(data)
    assert_array_equal(node.bias, bias)

    bias = np.ones((100,))
    node = Reservoir(100, bias=bias)
    res = node(data)
    assert_array_equal(node.bias, bias)

    data = np.zeros((100,))
    node = Reservoir(100, bias=1.0)
    res = node(data)
    assert_array_equal(res, np.tanh(np.ones((100,))))

    with pytest.raises(AssertionError):
        bias = np.ones((100, 1))
        node = Reservoir(100, bias=bias)
        res = node(data)
        assert res.shape == (100,)

    with pytest.raises(ValueError):
        bias = np.ones((100, 2))
        node = Reservoir(100, bias=bias)
        node(data)


def test_reservoir_run():
    x = np.ones((10, 5))

    res = Reservoir(100)
    out = res.run(x)
    assert out.shape == (10, 100)


# def test_reservoir_chain():
#     node1 = Reservoir(100, lr=0.8, input_bias=False)
#     node2 = Reservoir(50, lr=1.0, input_bias=False)

#     data = np.ones((1, 10))
#     res = (node1 >> node2)(data)

#     assert node1.W.shape == (100, 100)
#     assert node1.Win.shape == (100, 10)
#     assert node2.W.shape == (50, 50)
#     assert node2.Win.shape == (50, 100)

#     assert res.shape == (1, 50)


def test_reservoir_seed():
    node1 = Reservoir(100, seed=123)
    node2 = Reservoir(100, seed=123)

    data = np.ones((10, 10))

    assert_array_equal(node1.run(data), node2.run(data))

    node1 = Reservoir(100, seed=123)
    node2 = Reservoir(100, seed=123)

    data = np.ones((10, 10))

    assert_array_equal(node1.run(data), node2.run(data))


# ----------------------------------------------------------------------------- discretization methods


def _osc_reference(W, Win, bias, alpha, omega, dt, scheme, X):
    """Complex-valued reference implementation of the oscillator methods."""
    M = W.shape[0] // 2
    lam = -alpha + 1j * omega
    if scheme == "euler":
        A, B = 1 + dt * lam, dt * alpha
    else:
        A = np.exp(dt * lam)
        B = alpha * (A - 1) / lam
    z = np.zeros(M, dtype=complex)
    out = []
    for x in X:
        f = np.tanh(W @ np.concatenate([z.real, z.imag]) + Win @ x + bias)
        z = A * z + B * (f[:M] + 1j * f[M:])
        out.append(np.concatenate([z.real, z.imag]))
    return np.array(out)


def test_reservoir_default_method_is_euler():
    data = np.random.default_rng(0).normal(size=(50, 3))
    node = Reservoir(20, lr=0.3, seed=1)
    node_euler = Reservoir(20, lr=0.3, method="euler", seed=1)

    assert node.method == "euler"
    assert_array_equal(node.run(data), node_euler.run(data))


@pytest.mark.parametrize("method", ["euler_oscillator", "exp_oscillator"])
def test_reservoir_oscillator_init(method):
    node = Reservoir(100, method=method, dt=0.5, damping=0.1, frequency=1.0)
    data = np.ones((10, 3))
    res = node.run(data)

    assert res.shape == (10, 100)
    assert node.W.shape == (100, 100)
    assert node.Win.shape == (100, 3)
    assert np.isfinite(res).all()

    node = Reservoir(
        10,
        method=method,
        damping=np.linspace(0.1, 1.0, 5),
        frequency=np.linspace(0.0, 2.0, 5),
    )
    assert node.run(data).shape == (10, 10)


def test_reservoir_method_errors():
    with pytest.raises(ValueError):
        Reservoir(100, method="rk4")

    with pytest.raises(ValueError):  # odd number of units for oscillators
        Reservoir(11, method="exp_oscillator")

    with pytest.raises(ValueError):  # odd units through W
        Reservoir(W=np.ones((11, 11)), method="euler_oscillator")

    Reservoir(11, method="euler")  # odd units are fine for the leaky ESN

    data = np.ones((10, 3))
    with pytest.raises(ValueError):
        Reservoir(10, method="exp_oscillator", damping=-1.0).run(data)

    with pytest.raises(ValueError):
        Reservoir(10, method="exp_oscillator", dt=0.0).run(data)

    with pytest.raises(ValueError):  # damping of the wrong shape
        Reservoir(10, method="exp_oscillator", damping=np.ones(10)).run(data)


@pytest.mark.parametrize("method", ["euler_oscillator", "exp_oscillator"])
def test_reservoir_oscillator_matches_reference(method):
    rng = np.random.default_rng(0)
    data = rng.normal(size=(100, 3))
    alpha = np.exp(rng.uniform(np.log(0.01), np.log(1.0), 10))
    omega = rng.uniform(0, 1.0, 10)

    node = Reservoir(20, sr=0.9, bias=bernoulli, method=method, dt=0.7, damping=alpha, frequency=omega, seed=3)
    out = node.run(data)

    W = node.W.toarray() if hasattr(node.W, "toarray") else node.W
    scheme = "euler" if method == "euler_oscillator" else "exp"
    expected = _osc_reference(W, node.Win, node.bias, alpha, omega, 0.7, scheme, data)
    assert_allclose(out, expected, rtol=1e-10, atol=1e-12)

    # step by step gives the same result as run
    node.reset()
    stepped = np.array([node.step(x) for x in data])
    assert_allclose(stepped, out)


def test_reservoir_oscillator_without_rotation_is_leaky_esn():
    """With frequency=0, both schemes reduce to a leaky ESN with a known leak rate."""
    rng = np.random.default_rng(1)
    data = rng.normal(size=(100, 2))
    dt, alpha = 0.5, 0.4

    euler = Reservoir(20, method="euler_oscillator", dt=dt, damping=alpha, frequency=0.0, seed=7)
    leaky = Reservoir(20, lr=dt * alpha, seed=7)
    assert_allclose(euler.run(data), leaky.run(data), rtol=1e-10, atol=1e-12)

    exp = Reservoir(20, method="exp_oscillator", dt=dt, damping=alpha, frequency=0.0, seed=7)
    leaky = Reservoir(20, lr=1 - np.exp(-dt * alpha), seed=7)
    assert_allclose(exp.run(data), leaky.run(data), rtol=1e-10, atol=1e-12)


def test_reservoir_exp_oscillator_zero_damping():
    """alpha = omega = 0 is a removable singularity of (exp(dt*lam) - 1) / lam."""
    node = Reservoir(10, method="exp_oscillator", damping=0.0, frequency=0.0, seed=0)
    out = node.run(np.ones((20, 2)))
    assert_array_equal(out, np.zeros_like(out))  # alpha = 0: the input is never written

    alpha = np.array([0.0, 1e-12, 0.5, 0.0, 1.0])
    omega = np.array([0.0, 0.0, 0.0, 2.0, 1e-12])
    node = Reservoir(10, method="exp_oscillator", damping=alpha, frequency=omega, seed=0)
    assert np.isfinite(node.run(np.ones((20, 2)))).all()


def test_reservoir_exp_oscillator_stays_bounded():
    """Fast, weakly damped rotations: Euler leaves the unit circle, the exponential scheme does not."""
    data = np.random.default_rng(2).normal(size=(300, 1))
    kwargs = dict(units=20, sr=0.9, dt=1.0, damping=0.01, frequency=2.0, seed=0)

    euler = Reservoir(method="euler_oscillator", **kwargs)
    exp = Reservoir(method="exp_oscillator", **kwargs)

    with np.errstate(over="ignore", invalid="ignore"):
        out_euler = euler.run(data)
    out_exp = exp.run(data)

    assert not np.all(np.abs(out_euler) < 1e3)
    # |z| <= max|f| <= sqrt(2) for tanh: convex-combination bound of the ETD1 scheme
    modulus = np.hypot(out_exp[:, :10], out_exp[:, 10:])
    assert modulus.max() <= np.sqrt(2) + 1e-9


def test_reservoir_oscillator_schemes_agree_for_small_steps():
    """exp(dt*lam) = 1 + dt*lam + O(dt^2): the two schemes differ by O(dt)."""
    data = np.random.default_rng(3).normal(size=(50, 2))
    errors = []
    for dt in [1e-2, 1e-3]:
        kwargs = dict(units=20, dt=dt, damping=0.5, frequency=3.0, seed=0)
        out_euler = Reservoir(method="euler_oscillator", **kwargs).run(data)
        out_exp = Reservoir(method="exp_oscillator", **kwargs).run(data)
        errors.append(np.max(np.abs(out_euler - out_exp)) / np.max(np.abs(out_exp)))
        assert errors[-1] < 3 * dt
    assert errors[1] < errors[0] / 5


@pytest.mark.parametrize("method", ["euler", "euler_oscillator", "exp_oscillator"])
def test_reservoir_methods_in_model(method):
    from reservoirpy.datasets import mackey_glass

    x = mackey_glass(500)
    reservoir = Reservoir(50, sr=0.9, method=method, dt=0.5, damping=0.5, frequency=0.5, seed=0)
    model = reservoir >> Ridge(ridge=1e-6)
    model.fit(x[:300], x[1:301], warmup=20)
    pred = model.run(x[300:-1])

    assert pred.shape == (199, 1)
    assert np.mean((pred - x[301:]) ** 2) < 1e-2 * np.var(x)

    # multiseries and float32
    node = Reservoir(10, method=method, dtype=np.float32, seed=0)
    out = node.run(np.ones((3, 20, 2)))
    assert out.shape == (3, 20, 10)
