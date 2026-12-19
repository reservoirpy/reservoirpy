# Licence: MIT License
# Copyright: Xavier Hinaut (2018) <xavier.hinaut@inria.fr>

from typing import Callable, Optional, Sequence, Union

import numpy as np

from ..activationsfunc import get_function, tanh
from ..mat_gen import bernoulli, normal
from ..node import Node
from ..type import NodeInput, State, Timestep, Weights, is_array
from ..utils import rand_generator

#: Discretization methods available in :py:class:`Reservoir`.
METHODS = ("euler", "euler_oscillator", "exp_oscillator")


class Reservoir(Node):
    """Pool of leaky-integrator neurons with random recurrent connexions.

    Reservoir neurons states, gathered in a vector :math:`\\mathbf{x}`, follow
    the update rule below:

    .. math::

        \\mathbf{x}[t+1] = (1 - \\mathrm{lr}) * \\mathbf{x}[t] + \\mathrm{lr}
         * f(\\mathbf{W}_{in} \\cdot (\\mathbf{u}[t+1])
          + \\mathbf{W} \\cdot \\mathbf{x}[t])

    where:
        - :math:`\\mathbf{x}` is the output activation vector of the reservoir;
        - :math:`\\mathbf{u}` is the input timeseries;
        - :math:`f` is the activation function.

    This update is the forward Euler discretization, with step :math:`\\mathrm{lr}`,
    of :math:`\\dot{\\mathbf{x}} = -\\mathbf{x} + f(\\mathbf{W}_{in} \\cdot \\mathbf{u}
    + \\mathbf{W} \\cdot \\mathbf{x})`. It is the default (``method="euler"``).

    **Oscillator reservoirs (optional).** With ``method="euler_oscillator"`` or
    ``method="exp_oscillator"``, the reservoir is a bank of :math:`M = \\mathrm{units}/2`
    damped complex oscillators :math:`\\mathbf{z} \\in \\mathbb{C}^M` coupled through
    :math:`f`. The state returned by the node is
    :math:`\\mathbf{x} = [\\mathrm{Re}\\,\\mathbf{z}, \\mathrm{Im}\\,\\mathbf{z}]`, and the
    continuous-time dynamics are

    .. math::

        \\dot{\\mathbf{z}} = \\boldsymbol{\\lambda} \\odot \\mathbf{z}
        + \\boldsymbol{\\alpha} \\odot \\mathbf{f}, \\quad
        \\boldsymbol{\\lambda} = -\\boldsymbol{\\alpha} + i \\boldsymbol{\\omega}, \\quad
        \\mathbf{f} = \\mathbf{a}_{1:M} + i\\, \\mathbf{a}_{M+1:2M}, \\quad
        \\mathbf{a} = f(\\mathbf{W}_{in} \\cdot \\mathbf{u}[t+1] + \\mathbf{W} \\cdot \\mathbf{x}[t]
        + \\mathbf{b})

    with a damping :math:`\\boldsymbol{\\alpha}` (``damping``) and an angular frequency
    :math:`\\boldsymbol{\\omega}` (``frequency``) per oscillator. With a step
    :math:`\\Delta` (``dt``), the two discretizations are:

    - ``"euler_oscillator"`` (forward Euler):
      :math:`\\mathbf{z}[t+1] = (1 + \\Delta \\boldsymbol{\\lambda}) \\odot \\mathbf{z}[t]
      + \\Delta \\boldsymbol{\\alpha} \\odot \\mathbf{f}`;
    - ``"exp_oscillator"`` (exponential, ETD1):
      :math:`\\mathbf{z}[t+1] = e^{\\Delta \\boldsymbol{\\lambda}} \\odot \\mathbf{z}[t]
      + \\boldsymbol{\\alpha} \\odot \\frac{e^{\\Delta \\boldsymbol{\\lambda}} - 1}
      {\\boldsymbol{\\lambda}} \\odot \\mathbf{f}`.

    The exponential scheme integrates the rotations exactly: its transition has modulus
    :math:`e^{-\\alpha \\Delta} < 1` whatever the frequency, whereas the Euler transition
    leaves the unit circle when :math:`\\omega` is large compared with :math:`\\alpha`.
    With ``frequency=0``, both reduce to the leaky update above, with a leak rate
    :math:`\\Delta\\alpha` (Euler) or :math:`1 - e^{-\\Delta\\alpha}` (exponential).
    The linear, input-gated variant of these oscillators is
    :py:class:`~reservoirpy.nodes.LinearOscillatorReservoir`.


    Parameters
    ----------
    units : int, optional
        Number of reservoir units. If None, the number of units will be inferred from
        the ``W`` matrix shape.
    lr : float or array-like of shape (units,), default to 1.0
        Neurons leak rate. Must be in :math:`[0, 1]`. Only used by ``method="euler"``.
    sr : float, optional
        Spectral radius of recurrent weight matrix.
    input_scaling : float or array-like of shape (features,), default to 1.0.
        Input gain. An array of the same dimension as the inputs can be used to
        set up different input scaling for each feature.
    input_connectivity : float, default to 0.1
        Connectivity of input neurons, i.e. ratio of input neurons connected
        to reservoir neurons. Must be in :math:`]0, 1]`.
    rc_connectivity : float, default to 0.1
        Connectivity of recurrent weight matrix, i.e. ratio of reservoir
        neurons connected to other reservoir neurons, including themselves.
        Must be in :math:`]0, 1]`.
    Win : callable or array-like of shape (units, features), default to :py:func:`~reservoirpy.mat_gen.bernoulli`
        Input weights matrix or initializer. If a callable (like a function) is used,
        then this function should accept any keywords
        parameters and at least two parameters that will be used to define the shape of
        the returned weight matrix.
    W : callable or array-like of shape (units, units), default to :py:func:`~reservoirpy.mat_gen.normal`
        Recurrent weights matrix or initializer. If a callable (like a function) is
        used, then this function should accept any keywords
        parameters and at least two parameters that will be used to define the shape of
        the returned weight matrix.
    bias : callable or array-like of shape (units, 1), default to :py:func:`~reservoirpy.mat_gen.bernoulli`
        Bias weights vector or initializer. If a callable (like a function) is
        used, then this function should accept any keywords
        parameters and at least two parameters that will be used to define the shape of
        the returned weight matrix.
    activation : str or callable, default to :py:func:`~reservoirpy.activationsfunc.tanh`
        Reservoir units activation function.
        - If a str, should be a :py:mod:`~reservoirpy.activationsfunc`
        function name.
        - If a callable, should be an element-wise operator on arrays.
    method : {"euler", "euler_oscillator", "exp_oscillator"}, default to "euler"
        Discretization of the reservoir dynamics. ``"euler"`` is the classic leaky
        reservoir. The two oscillator methods require an even number of ``units``
        (``units // 2`` complex oscillators) and use ``dt``, ``damping`` and
        ``frequency`` instead of ``lr``.
    dt : float, default to 1.0
        Integration step :math:`\\Delta` of the oscillator methods.
    damping : float or array-like of shape (units // 2,), default to 1.0
        Damping rate :math:`\\alpha \\geq 0` of each oscillator. Only used by the
        oscillator methods.
    frequency : float or array-like of shape (units // 2,), default to 0.0
        Angular frequency :math:`\\omega` of each oscillator, in radians per unit of time
        (the rotation per step is :math:`\\omega \\Delta`). Only used by the
        oscillator methods.
    input_dim : int, optional
        Input dimension. Can be inferred at first call.
    dtype : Numpy dtype, default to np.float64
        Numerical type for node parameters.
    seed : int or :py:class:`numpy.random.Generator`, optional
        A random state seed, for noise generation.
    name : str, optional
        Node name.

    Note
    ----

    If W, Win, bias or Wfb are initialized with an array-like matrix, then all
    initializers parameters such as spectral radius (``sr``) or input scaling
    (``input_scaling``) are ignored.
    See :py:mod:`~reservoirpy.mat_gen` for more information.

    Example
    -------

    >>> from reservoirpy.nodes import Reservoir
    >>> reservoir = Reservoir(100, lr=0.2, sr=0.8) # a 100 neurons reservoir

    Using the :py:func:`~reservoirpy.datasets.mackey_glass` timeseries:

    >>> from reservoirpy.datasets import mackey_glass
    >>> x = mackey_glass(200)
    >>> states = reservoir.run(x)

    An exponentially discretized oscillator reservoir with 50 oscillators of
    heterogeneous damping and frequency:

    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> osc = Reservoir(
    ...     100, sr=0.8, method="exp_oscillator", dt=0.5,
    ...     damping=np.exp(rng.uniform(np.log(0.01), np.log(1.0), 50)),
    ...     frequency=rng.uniform(0, 2.0, 50),
    ... )
    >>> states = osc.run(x)

    .. plot::

        from reservoirpy.nodes import Reservoir
        reservoir = Reservoir(100, lr=0.2, sr=0.8)
        from reservoirpy.datasets import mackey_glass
        x = mackey_glass(200)
        states = reservoir.run(x)
        fig, ax = plt.subplots(6, 1, figsize=(7, 10), sharex=True)
        ax[0].plot(x)
        ax[0].grid()
        ax[0].set_title("Neuron states (on Mackey-Glass)")
        for i in range(1, 6):
            ax[i].plot(states[:, i], label=f"Neuron {i}")
            ax[i].legend()
            ax[i].grid()
        ax[-1].set_xlabel("Timesteps")
    """

    initialized: bool
    input_dim: Optional[int]
    output_dim: int
    name: Optional[str]
    state: State

    # params
    #: Number of neuronal units in the reservoir.
    units: int
    #: Leaking rate (1.0 by default) (:math:`\mathrm{lr}`).
    lr: Union[float, np.ndarray]
    #: Spectral radius of ``W`` (optional).
    sr: float
    #: Input scaling (float or array) (1.0 by default).
    input_scaling: Union[float, Sequence]
    #: Connectivity (or density) of ``Win`` (0.1 by default).
    input_connectivity: float
    #: Connectivity (or density) of ``Wfb`` (0.1 by default).
    rc_connectivity: float
    #: Input weights matrix (:math:`\mathbf{W}_{in}`).
    Win: Union["Weights", Callable]
    #: Recurrent weights matrix (:math:`\mathbf{W}`).
    W: Union["Weights", Callable]
    #: Bias vector (:math:`\mathbf{b}`).
    bias: Union["Weights", Callable, float]
    #: Type of matrices elements. By default, ``np.float64``.
    dtype: type
    #: Activation of the reservoir units (tanh by default) (:math:`f`).
    activation: Callable
    #: A random state generator. Used for generating Win and W.
    rng: np.random.Generator
    #: Discretization method ("euler" by default).
    method: str
    #: Integration step of the oscillator methods (:math:`\Delta`).
    dt: float
    #: Damping of each oscillator (:math:`\alpha`).
    damping: Union[float, np.ndarray]
    #: Angular frequency of each oscillator (:math:`\omega`).
    frequency: Union[float, np.ndarray]

    def __init__(
        self,
        units: Optional[int] = None,
        lr: Union[float, np.ndarray] = 1.0,
        sr: float = 1.0,
        input_scaling: Union[float, Sequence] = 1.0,
        input_connectivity: float = 0.1,
        rc_connectivity: float = 0.1,
        Win: Union["Weights", Callable] = bernoulli,
        W: Union["Weights", Callable] = normal,
        bias: Union["Weights", Callable, float] = 0.0,
        activation: Union[str, Callable] = tanh,
        method: str = "euler",
        dt: float = 1.0,
        damping: Union[float, np.ndarray] = 1.0,
        frequency: Union[float, np.ndarray] = 0.0,
        input_dim: Optional[int] = None,
        dtype: type = np.float64,
        seed: Optional[Union[int, np.random.Generator]] = None,
        name: Optional[str] = None,
    ):

        if method not in METHODS:
            raise ValueError(f"Unknown method '{method}'. Available methods: {', '.join(METHODS)}.")

        self.lr = lr
        self.method = method
        self.dt = dt
        self.damping = damping
        self.frequency = frequency
        self.sr = sr
        self.input_scaling = input_scaling
        self.input_connectivity = input_connectivity
        self.rc_connectivity = rc_connectivity
        self.Win = Win
        self.W = W
        self.bias = bias
        self.activation = get_function(activation)
        self.dtype = dtype
        self.rng = rand_generator(seed=seed)
        self.name = name

        # set units / output_dim
        if units is None and not is_array(W):
            raise ValueError("'units' parameter must not be None if 'W' parameter is not a matrix.")
        if units is not None and is_array(W) and W.shape[-1] != units:
            raise ValueError(
                f"Both 'units' and 'W' are set but their dimensions doesn't match: " f"{units} != {W.shape[-1]}."
            )
        self.units = units if units is not None else W.shape[-1]
        self.output_dim = self.units

        if method != "euler" and self.units % 2 != 0:
            raise ValueError(
                f"Method '{method}' uses units // 2 complex oscillators and needs an even number of units, "
                f"got {self.units}."
            )

        # set input_dim (if possible)
        if input_dim is not None and is_array(Win) and Win.shape[-1] != input_dim:
            raise ValueError(
                f"Both 'input_dim' and 'Win' are set but their dimensions doesn't "
                f"match: {input_dim} != {Win.shape[-1]}."
            )
        self.input_dim = Win.shape[-1] if is_array(Win) else input_dim

    def initialize(self, x: Optional[Union[NodeInput, Timestep]], y: None = None):

        # set input_dim
        self._set_input_dim(x)

        [Win_rng, W_rng, bias_rng] = self.rng.spawn(3)

        if callable(self.Win):
            self.Win = self.Win(
                self.units,
                self.input_dim,
                input_scaling=self.input_scaling,
                connectivity=self.input_connectivity,
                dtype=self.dtype,
                seed=Win_rng,
            )

        if callable(self.W):
            self.W = self.W(
                self.units,
                self.units,
                sr=self.sr,
                connectivity=self.rc_connectivity,
                dtype=self.dtype,
                seed=W_rng,
            )

        if callable(self.bias):
            self.bias = self.bias(
                self.units,
                connectivity=1.0,
                dtype=self.dtype,
                seed=bias_rng,
            )

        if self.method != "euler":
            self._init_oscillators()

        self.state = {"out": np.zeros((self.units,))}

        self.initialized = True

    def _init_oscillators(self):
        """Compute the discrete transition of the oscillator methods, once.

        The complex update ``z <- A z + B f`` is stored as four real vectors
        (real and imaginary parts of ``A`` and ``B``) so that the state stays real.
        """
        n_osc = self.units // 2
        alpha = np.broadcast_to(np.asarray(self.damping, dtype=np.float64), (n_osc,))
        omega = np.broadcast_to(np.asarray(self.frequency, dtype=np.float64), (n_osc,))
        if np.any(alpha < 0):
            raise ValueError("'damping' must be non-negative.")
        dt = float(self.dt)
        if dt <= 0:
            raise ValueError(f"'dt' must be positive, got {dt}.")

        lam = -alpha + 1j * omega
        if self.method == "euler_oscillator":
            A = 1 + dt * lam
            B = dt * alpha + 0j
        else:  # exp_oscillator
            A = np.exp(dt * lam)
            # alpha * (exp(dt*lam) - 1) / lam, with its limit alpha * dt when lam -> 0
            small = np.abs(lam) < 1e-8
            B = alpha * np.where(small, dt, np.expm1(dt * lam) / np.where(small, 1.0, lam))

        self._A_re, self._A_im = A.real.astype(self.dtype), A.imag.astype(self.dtype)
        self._B_re, self._B_im = B.real.astype(self.dtype), B.imag.astype(self.dtype)

    def _step(self, state: State, x: Timestep) -> State:
        W = self.W  # NxN
        Win = self.Win  # NxI
        bias = self.bias  # N or float
        f = self.activation
        lr = self.lr
        s = state["out"]

        next_state = f(W @ s + Win @ x + bias)

        if self.method == "euler":
            next_state = (1 - lr) * s + lr * next_state
            return {"out": next_state}

        # Oscillator methods: z = s[:M] + i s[M:], f = next_state[:M] + i next_state[M:]
        n_osc = self.units // 2
        z_re, z_im = s[:n_osc], s[n_osc:]
        f_re, f_im = next_state[:n_osc], next_state[n_osc:]
        A_re, A_im, B_re, B_im = self._A_re, self._A_im, self._B_re, self._B_im
        out_re = A_re * z_re - A_im * z_im + B_re * f_re - B_im * f_im
        out_im = A_im * z_re + A_re * z_im + B_im * f_re + B_re * f_im

        return {"out": np.concatenate([out_re, out_im])}
