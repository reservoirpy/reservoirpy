# Licence: MIT License
# Copyright: Xavier Hinaut (2018) <xavier.hinaut@inria.fr>

from typing import Optional, Union

import numpy as np

from ..node import Node
from ..type import NodeInput, State, Timeseries, Timestep
from ..utils import rand_generator


def _sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


class LinearOscillatorReservoir(Node):
    """Linear exponential oscillators with an input-dependent step.

    Bank of :math:`M = \\mathrm{units}/2` uncoupled, linear, damped complex oscillators,
    discretized exponentially with a step :math:`g[t] \\in (0, 1)` that depends on the
    input. This is the linear complex memory of Stacked Dynamical Memories (SDM), used
    here with random and fixed weights, as in an echo state network. Unlike
    :py:class:`~reservoirpy.nodes.Reservoir`, it has no recurrent matrix and no
    activation function, and its cost per step is linear in the number of units.

    .. math::

        \\mathbf{v}[t] &= \\mathbf{B} \\cdot \\mathbf{u}[t]
        \\quad \\text{(complex)} \\\\
        \\mathbf{g}[t] &= \\sigma(\\mathbf{A} \\cdot \\mathbf{u}[t] + \\boldsymbol{\\beta}) \\\\
        \\mathbf{h}[t] &= e^{\\mathbf{g}[t] \\odot \\boldsymbol{\\mu}} \\odot \\mathbf{h}[t-1]
        + \\mathbf{g}[t] \\odot \\mathbf{v}[t],
        \\quad \\boldsymbol{\\mu} = -\\boldsymbol{\\alpha} + i \\boldsymbol{\\omega}

    where:
        - :math:`\\mathbf{u}` is the input timeseries;
        - :math:`\\mathbf{B} \\in \\mathbb{C}^{M \\times D}` is a random complex input matrix;
        - :math:`\\mathbf{A} \\in \\mathbb{R}^{M \\times D}` is a random gate matrix;
        - :math:`\\sigma(\\boldsymbol{\\beta})` is the step of each oscillator at rest (``step``);
        - :math:`\\boldsymbol{\\alpha}` and :math:`\\boldsymbol{\\omega}` are the damping and
          the angular frequency of each oscillator (``damping``, ``frequency``).

    The step :math:`\\mathbf{g}[t]` acts as an adaptive leak rate: it sets how much of the
    input is written and how far each oscillator moves along its spiral. With
    ``gate_scaling=0``, the step is fixed and equal to ``step``.

    By default, the node returns
    :math:`[\\mathrm{Re}\\,\\mathbf{h}[t], \\mathrm{Im}\\,\\mathbf{h}[t]]`. If ``output_units``
    is set, it returns instead the SDM read
    :math:`\\mathrm{SiLU}(\\mathrm{Re}\\,\\mathbf{C} \\cdot (\\mathbf{h}[t] + \\mathbf{v}[t]))`,
    with a random complex matrix :math:`\\mathbf{C} \\in \\mathbb{C}^{\\mathrm{output\\_units} \\times M}`.

    Parameters
    ----------
    units : int
        Number of real state dimensions. Must be even: the node has ``units // 2``
        complex oscillators.
    damping : float or array-like of shape (units // 2,), default to 0.1
        Damping rate :math:`\\alpha \\geq 0` of each oscillator. At step :math:`g`, the
        modulus of the transition is :math:`e^{-g \\alpha}`.
    frequency : float or array-like of shape (units // 2,), default to 0.0
        Angular frequency :math:`\\omega` of each oscillator. At step :math:`g`, the
        rotation is :math:`g \\omega` radians.
    step : float or array-like of shape (units // 2,), default to 0.5
        Step :math:`\\sigma(\\beta)` of each oscillator when the gate input is zero.
        Must be in :math:`]0, 1[`.
    input_scaling : float, default to 1.0
        Scale of the complex input matrix :math:`\\mathbf{B}`, whose entries are drawn from a
        standard complex normal distribution.
    gate_scaling : float, default to 1.0
        Scale of the gate matrix :math:`\\mathbf{A}`, whose entries are drawn from
        :math:`\\mathcal{N}(0, 1/D)`. ``0`` gives a fixed step.
    output_units : int, optional
        If set, size of the SDM read. By default, the node returns its state.
    output_scaling : float, default to 1.0
        Scale of the complex read matrix :math:`\\mathbf{C}`, whose entries are drawn from
        a complex normal distribution of variance :math:`1/M`.
    input_dim : int, optional
        Input dimension. Can be inferred at first call.
    dtype : Numpy dtype, default to np.float64
        Numerical type for node parameters.
    seed : int or :py:class:`numpy.random.Generator`, optional
        A random state seed, for weights generation.
    name : str, optional
        Node name.

    Example
    -------

    >>> import numpy as np
    >>> from reservoirpy.nodes import LinearOscillatorReservoir
    >>> rng = np.random.default_rng(0)
    >>> reservoir = LinearOscillatorReservoir(
    ...     100,
    ...     damping=np.exp(rng.uniform(np.log(1e-3), np.log(1.0), 50)),
    ...     frequency=rng.uniform(0, np.pi, 50),
    ...     step=0.1,
    ...     seed=42,
    ... )
    >>> from reservoirpy.datasets import mackey_glass
    >>> x = mackey_glass(200)
    >>> states = reservoir.run(x)
    >>> states.shape
    (200, 100)
    """

    #: Number of real state dimensions (``units // 2`` complex oscillators).
    units: int
    #: Damping of each oscillator (:math:`\alpha`).
    damping: Union[float, np.ndarray]
    #: Angular frequency of each oscillator (:math:`\omega`).
    frequency: Union[float, np.ndarray]
    #: Step of each oscillator at rest (:math:`\sigma(\beta)`).
    step_at_rest: Union[float, np.ndarray]
    #: Scale of the input matrix.
    input_scaling: float
    #: Scale of the gate matrix.
    gate_scaling: float
    #: Size of the SDM read (``None``: the node returns its state).
    output_units: Optional[int]
    #: Scale of the read matrix.
    output_scaling: float
    #: Complex input matrix (:math:`\mathbf{B}`), of shape (units // 2, input_dim).
    B: np.ndarray
    #: Gate matrix (:math:`\mathbf{A}`), of shape (units // 2, input_dim).
    A: np.ndarray
    #: Gate bias (:math:`\boldsymbol{\beta}`), of shape (units // 2,).
    beta: np.ndarray
    #: Complex eigenvalues of the continuous system (:math:`\boldsymbol{\mu}`).
    mu: np.ndarray
    #: Complex read matrix (:math:`\mathbf{C}`), if ``output_units`` is set.
    C: Optional[np.ndarray]
    #: Type of matrices elements. By default, ``np.float64``.
    dtype: type
    #: A random state generator. Used for generating the weights.
    rng: np.random.Generator

    def __init__(
        self,
        units: int,
        damping: Union[float, np.ndarray] = 0.1,
        frequency: Union[float, np.ndarray] = 0.0,
        step: Union[float, np.ndarray] = 0.5,
        input_scaling: float = 1.0,
        gate_scaling: float = 1.0,
        output_units: Optional[int] = None,
        output_scaling: float = 1.0,
        input_dim: Optional[int] = None,
        dtype: type = np.float64,
        seed: Optional[Union[int, np.random.Generator]] = None,
        name: Optional[str] = None,
    ):
        if units is None or units <= 0 or units % 2 != 0:
            raise ValueError(f"'units' must be a positive even number (units // 2 complex oscillators), got {units}.")
        step_arr = np.asarray(step, dtype=np.float64)
        if np.any(step_arr <= 0) or np.any(step_arr >= 1):
            raise ValueError("'step' must be in ]0, 1[.")
        if np.any(np.asarray(damping) < 0):
            raise ValueError("'damping' must be non-negative.")
        if output_units is not None and output_units <= 0:
            raise ValueError(f"'output_units' must be positive, got {output_units}.")

        self.units = units
        self.damping = damping
        self.frequency = frequency
        self.step_at_rest = step
        self.input_scaling = input_scaling
        self.gate_scaling = gate_scaling
        self.output_units = output_units
        self.output_scaling = output_scaling
        self.input_dim = input_dim
        self.output_dim = units if output_units is None else output_units
        self.dtype = dtype
        self.rng = rand_generator(seed=seed)
        self.name = name

    def initialize(self, x: Optional[Union[NodeInput, Timestep]], y: None = None):
        self._set_input_dim(x)

        n_osc = self.units // 2
        D = self.input_dim
        complex_dtype = np.result_type(self.dtype, np.complex64)
        [B_rng, A_rng, C_rng] = self.rng.spawn(3)

        alpha = np.broadcast_to(np.asarray(self.damping, dtype=np.float64), (n_osc,))
        omega = np.broadcast_to(np.asarray(self.frequency, dtype=np.float64), (n_osc,))
        g_rest = np.broadcast_to(np.asarray(self.step_at_rest, dtype=np.float64), (n_osc,))

        self.mu = (-alpha + 1j * omega).astype(complex_dtype)
        self.beta = np.log(g_rest / (1 - g_rest)).astype(self.dtype)
        B = B_rng.standard_normal((n_osc, D)) + 1j * B_rng.standard_normal((n_osc, D))
        self.B = (self.input_scaling * B / np.sqrt(2)).astype(complex_dtype)
        self.A = (self.gate_scaling * A_rng.standard_normal((n_osc, D)) / np.sqrt(D)).astype(self.dtype)
        if self.output_units is not None:
            C = C_rng.standard_normal((self.output_units, n_osc)) + 1j * C_rng.standard_normal(
                (self.output_units, n_osc)
            )
            self.C = (self.output_scaling * C / np.sqrt(2 * n_osc)).astype(complex_dtype)
        else:
            self.C = None

        self.state = {
            "internal": np.zeros((self.units,), dtype=self.dtype),
            "out": np.zeros((self.output_dim,), dtype=self.dtype),
        }
        self.initialized = True

    def _step(self, state: State, x: Timestep) -> State:
        n_osc = self.units // 2
        s = state["internal"]
        h = s[:n_osc] + 1j * s[n_osc:]

        v = self.B @ x
        g = _sigmoid(self.A @ x + self.beta)
        h = np.exp(g * self.mu) * h + g * v

        internal = np.concatenate([h.real, h.imag]).astype(self.dtype, copy=False)
        if self.C is None:
            out = internal
        else:
            r = (self.C @ (h + v)).real
            out = (r * _sigmoid(r)).astype(self.dtype, copy=False)  # SiLU

        return {"internal": internal, "out": out}

    def _run(self, state: State, x: Timeseries) -> tuple[State, Timeseries]:
        # The input and gate projections do not depend on the state: compute them
        # for the whole timeseries at once, then iterate the diagonal recurrence.
        n_osc = self.units // 2
        s = state["internal"]
        h = s[:n_osc] + 1j * s[n_osc:]

        V = x @ self.B.T  # (timesteps, n_osc)
        G = _sigmoid(x @ self.A.T + self.beta)
        decay = np.exp(G * self.mu)
        H = np.empty_like(V)
        for t in range(x.shape[0]):
            h = decay[t] * h + G[t] * V[t]
            H[t] = h

        if self.C is None:
            output = np.concatenate([H.real, H.imag], axis=-1).astype(self.dtype, copy=False)
        else:
            R = ((H + V) @ self.C.T).real
            output = (R * _sigmoid(R)).astype(self.dtype, copy=False)

        if x.shape[0] == 0:
            return state, np.empty((0, self.output_dim), dtype=self.dtype)
        internal = np.concatenate([h.real, h.imag]).astype(self.dtype, copy=False)
        return {"internal": internal, "out": output[-1]}, output
