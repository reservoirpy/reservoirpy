# Licence: MIT License
# Copyright: Xavier Hinaut (2018) <xavier.hinaut@inria.fr>

import warnings
from functools import partial
from typing import Callable, Iterable, Literal, Optional, Union

import jax
import jax.numpy as jnp
from scipy import linalg

from ...utils.data_validation import filter_nan_targets
from ..node import ParallelNode
from ..type import NodeInput, State, Timeseries, Timestep, Weights, is_array, is_multiseries


class Ridge(ParallelNode):
    """A single layer of neurons learning with Tikhonov linear regression.

    Output weights of the layer are computed following:

    .. math::

        \\hat{\\mathbf{W}}_{out} = \\mathbf{YX}^\\top ~ (\\mathbf{XX}^\\top +
        \\lambda\\mathbf{Id})^{-1}

    Outputs :math:`\\mathbf{y}` of the node are the result of:

    .. math::

        \\mathbf{y} = \\mathbf{W}_{out}^\\top \\mathbf{x} + \\mathbf{b}

    where:
        - :math:`\\mathbf{X}` is the accumulation of all inputs during training;
        - :math:`\\mathbf{Y}` is the accumulation of all targets during training;
        - :math:`\\mathbf{b}` is the first row of :math:`\\hat{\\mathbf{W}}_{out}`;
        - :math:`\\mathbf{W}_{out}` is the rest of :math:`\\hat{\\mathbf{W}}_{out}`.

    If ``fit_bias`` is True, then :math:`\\mathbf{b}` is non-zero, and a constant
    term is added to :math:`\\mathbf{X}` to compute it.

    The regression is set by two arguments:

    - ``solver`` sets how the weights are computed. ``"normal_equations"`` (default) solves the
      normal equations with a symmetric (LDL) decomposition (Bunch-Kaufman, LAPACK
      ``sytrf``): fast, but forming :math:`\\mathbf{XX}^\\top` squares the condition
      number of the inputs, so that with nearly dependent inputs and a small ``ridge``
      the learned weights can be inaccurate. ``"svd"`` uses a singular value
      decomposition of the inputs themselves, as scikit-learn's ``Ridge(solver="svd")``:
      no normal equations, the most stable choice for ill-conditioned inputs.
    - ``centering`` sets when the means are removed (if ``fit_bias``). With ``"after"``,
      :math:`\\mathbf{XX}^\\top` and :math:`\\mathbf{YX}^\\top` are accumulated over the
      timeseries on the raw inputs, then centered by subtracting the outer products of
      the means: constant memory, but precision is lost when the inputs have a large
      mean compared to their spread. With ``"before"``, the inputs are centered first
      (no loss in the centering), and all the training data is kept in memory during
      ``fit``.

    ``solver="svd"`` needs ``centering="before"``. By default, ``centering`` is
    ``"after"`` with ``"normal_equations"`` and ``"before"`` with ``"svd"``.


    Parameters
    ----------
    ridge: float, default to 0.0
        L2 regularization parameter.
    fit_bias : bool, default to True
        If True, then a bias parameter will be learned along with output weights.
    Wout : callable or array-like of shape (input_dim, units), optional
        Output weights matrix or initializer. If a callable (like a function) is
        used, then this function should accept any keywords
        parameters and at least two parameters that will be used to define the shape of
        the returned weight matrix.
    bias : callable or array-like of shape (units,), optional
        Bias weights vector or initializer. If a callable (like a function) is
        used, then this function should accept any keywords
        parameters and at least two parameters that will be used to define the shape of
        the returned weight matrix.
    input_dim : int, optional
        Input dimension. Can be inferred at first call.
    output_dim : int, optional
        Number of units in the readout, can be inferred at first call.
    solver : {"normal_equations", "svd"}, default to "normal_equations"
        Method used to compute the weights (see above).
    centering : {"after", "before"}, optional
        When the means are removed (see above). By default, "after" with the
        "normal_equations" solver and "before" with "svd".
    name : str, optional
        Node name.

    Example
    -------

    >>> x = np.random.normal(size=(100, 3))
    >>> noise = np.random.normal(scale=0.1, size=(100, 1))
    >>> y = x @ np.array([[10], [-0.2], [7.]]) + noise + 12.
    >>>
    >>> from reservoirpy.nodes import Ridge
    >>> ridge_regressor = Ridge(ridge=0.001)
    >>>
    >>> ridge_regressor.fit(x, y)
    >>> ridge_regressor.Wout, ridge_regressor.bias
    array([[ 9.992, -0.205,  6.989]]).T, array([[12.011]])
    """

    #: Regularization parameter (:math:`\\lambda`) (0.0 by default).
    ridge: float
    #: If True, learn a bias term (True by default).
    fit_bias: bool
    #: Learned output weights (:math:`\\mathbf{W}_{out}`).
    Wout: Weights
    #: Learned bias (:math:`\\mathbf{b}`).
    bias: Weights
    #: Method used to compute the weights ("normal_equations" by default).
    solver: str
    #: When the means are removed: "after" or "before" the accumulation of the inputs.
    centering: str

    def __init__(
        self,
        ridge: float = 0.0,
        fit_bias: bool = True,
        Wout: Optional[Union[Weights, Callable]] = None,
        bias: Optional[Union[Weights, Callable]] = None,
        input_dim: Optional[int] = None,
        output_dim: Optional[int] = None,
        solver: Literal["normal_equations", "svd"] = "normal_equations",
        centering: Optional[Literal["after", "before"]] = None,
        name: Optional[str] = None,
    ):
        if solver not in ("normal_equations", "svd"):
            raise ValueError(f"Unknown solver '{solver}': must be 'normal_equations' or 'svd'.")
        if centering is None:
            centering = "before" if solver == "svd" else "after"
        if centering not in ("after", "before"):
            raise ValueError(f"Unknown centering '{centering}': must be 'after' or 'before'.")
        if solver == "svd" and centering == "after":
            raise ValueError("solver='svd' decomposes the inputs themselves: it needs centering='before'.")
        self.ridge = ridge
        self.fit_bias = fit_bias
        self.solver = solver
        self.centering = centering
        self.Wout = Wout
        self.bias = bias
        self.name = name
        self.state = {}

        # set input_dim/output_dim (if possible)
        self.input_dim = input_dim
        self.output_dim = output_dim
        if is_array(Wout):
            if input_dim is not None and Wout.shape[0] != input_dim:
                raise ValueError(
                    f"Both 'input_dim' and 'Wout' are set but their dimensions doesn't "
                    f"match: {input_dim} != {Wout.shape[0]}."
                )
            self.input_dim = Wout.shape[0]
            if output_dim is not None and Wout.shape[1] != output_dim:
                raise ValueError(
                    f"Both 'output_dim' and 'Wout' are set but their dimensions doesn't "
                    f"match: {output_dim} != {Wout.shape[1]}."
                )
            self.output_dim = Wout.shape[1]
        if is_array(bias):
            if output_dim is not None and bias.shape[0] != output_dim:
                raise ValueError(
                    f"Both 'output_dim' and 'Wout' are set but their dimensions doesn't "
                    f"match: {output_dim} != {bias.shape[0]}."
                )
            self.output_dim = bias.shape[0]

    def initialize(
        self,
        x: Union[NodeInput, Timestep],
        y: Optional[Union[NodeInput, Timestep]] = None,
    ):
        self._set_input_dim(x)
        self._set_output_dim(y)

        # initialize matrices
        if isinstance(self.Wout, Callable):
            self.Wout = self.Wout(self.input_dim, self.output_dim)
        if isinstance(self.bias, Callable):
            self.bias = self.bias(self.output_dim)
        self.state = {"out": jnp.zeros((self.output_dim,))}

        self.initialized = True

    @partial(jax.jit, static_argnums=(0,))
    def _step(self, state: State, x: Timestep) -> State:
        return {"out": x @ self.Wout + self.bias}

    def _run(self, state: State, x: Timeseries) -> tuple[State, Timeseries]:
        out = x @ self.Wout + self.bias
        return {"out": out[-1]}, out

    def fit(self, x: NodeInput, y: Optional[NodeInput] = None, warmup: int = 0, workers: int = 1) -> "Ridge":
        if self.centering == "before" and is_multiseries(x):
            # solved on all the samples at once: the timeseries (possibly of different lengths, that the results of
            # the workers could not be stacked with) are concatenated into one, each without its warmup
            x, y = filter_nan_targets(x, y)
            x = jnp.concatenate([x_ts[warmup:] for x_ts in x])
            y = jnp.concatenate([y_ts[warmup:] for y_ts in y])
            warmup = 0
        return super().fit(x, y, warmup=warmup, workers=workers)

    def worker(self, x: Timeseries, y: Timeseries):
        if self.centering == "before":
            return x, y
        x_sum = jnp.sum(x, axis=0)
        y_sum = jnp.sum(y, axis=0)
        sample_size = x.shape[0]
        XXT = x.T @ x
        YXT = x.T @ y
        return XXT, YXT, x_sum, y_sum, sample_size

    def master(self, generator: Iterable):
        # "after" centers the accumulated sums (X^T X - N mean mean^T): constant memory, but precision lost when
        # the input means are large compared with their spread. "before" centers the samples first.
        if self.centering == "after":
            Wout, bias = self._fit_from_accumulated_sums_centered_after(generator)
        else:
            Wout, bias = self._fit_from_all_samples_centered_before(generator)

        self.Wout = Wout
        self.bias = bias

    def _solve_normal_equations(self, XXT_regularized, YXT):
        # scipy warns when XX^T + ridge Id is ill-conditioned: the warning is completed with the arguments to change
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            Wout = linalg.solve(XXT_regularized, YXT, assume_a="sym")
        for caught in caught_warnings:
            message = str(caught.message)
            if issubclass(caught.category, linalg.LinAlgWarning):
                other_arguments = "solver='svd'" if self.centering == "before" else "centering='before' or solver='svd'"
                message += f" The learned weights may be inaccurate: increase `ridge`, or use Ridge({other_arguments})."
            warnings.warn(message, caught.category)
        return Wout

    def _fit_from_accumulated_sums_centered_after(self, generator: Iterable):
        xxt, yxt, x_sum, y_sum, sample_size = generator
        XXT = jnp.sum(xxt, axis=0)
        YXT = jnp.sum(yxt, axis=0)
        X_sum = jnp.sum(x_sum, axis=0)
        Y_sum = jnp.sum(y_sum, axis=0)
        total_samples = jnp.sum(sample_size)
        ridge_In = self.ridge * jnp.eye(self.input_dim)

        if self.fit_bias:
            X_means = X_sum / total_samples
            Y_means = Y_sum / total_samples
            XXT -= total_samples * jnp.outer(X_means, X_means)
            YXT -= total_samples * jnp.outer(X_means, Y_means)

        Wout = self._solve_normal_equations(XXT + ridge_In, YXT)

        if self.fit_bias:
            bias = Y_means - X_means @ Wout
        else:
            bias = jnp.zeros((self.output_dim,))

        return Wout, bias

    def _fit_from_all_samples_centered_before(self, generator: Iterable):
        # one timeseries (see fit), stacked as by jax.vmap
        x, y = generator
        X, Y = x.reshape(-1, self.input_dim), y.reshape(-1, self.output_dim)

        if self.fit_bias:
            X_means, Y_means = X.mean(axis=0), Y.mean(axis=0)
            X, Y = X - X_means, Y - Y_means

        if self.solver == "normal_equations":
            Wout = self._solve_normal_equations(X.T @ X + self.ridge * jnp.eye(self.input_dim), X.T @ Y)
        else:  # svd
            U, s, Vt = jnp.linalg.svd(X, full_matrices=False)
            # (negligible singular values ignored, tolerance of np.linalg.pinv: no division by 0 with ridge=0)
            keep = s > s[0] * jnp.finfo(X.dtype).eps * max(X.shape)
            d = jnp.where(keep, s / jnp.where(keep, s**2 + self.ridge, 1.0), 0.0)
            Wout = Vt.T @ (d[:, None] * (U.T @ Y))

        if self.fit_bias:
            bias = Y_means - X_means @ Wout
        else:
            bias = jnp.zeros((self.output_dim,))

        return Wout, bias
