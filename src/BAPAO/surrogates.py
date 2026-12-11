"""Wrapper that evaluates a trained neural network as a profile model.

SurrogateModel turns keyword parameters into the network's input matrix
(broadcasting over an ensemble of walkers, log10-transforming k) and returns the
predicted thickness profile, with the same evaluate(xi, **params) interface as
PhysicsModel.

Classes:
    SurrogateModel: Neural network surrogate for the thickness profile.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from BAPAO.parameters import (
    PARAM_INDEX,
    PARAM_ORDER,
    canonicalize_param_names,
    model_columns_for,
)


def _to_numpy(value) -> np.ndarray:
    """Convert a tensor or array-like to a float32 NumPy array.

    Objects with a .numpy() method (TensorFlow tensors) are converted through it.

    Args:
        value (object): A tensor, Keras output or array-like.

    Returns:
        np.ndarray: The values as a float32 array.

    Examples:
        >>> _to_numpy(np.array([1, 2, 3]))
        array([1., 2., 3.], dtype=float32)
    """
    if hasattr(value, "numpy"):
        return np.asarray(value.numpy(), dtype=np.float32)
    return np.asarray(value, dtype=np.float32)


class SurrogateModel:
    """Neural network surrogate for the normalised thickness profile.

    Attributes:
        model (object): Trained network, callable as model(inputs,
            training=False) on a float32 array whose columns are xi followed by
            model_columns (k as log10 k).
        active_param_names (tuple[str, ...]): Canonical names of the parameters
            the model covers, e.g. ("s0", "k", "d0").
        model_columns (tuple[str, ...]): Parameter columns fed to the network
            after xi, in network order, e.g. ("k", "s0", "d0").

    Examples:
        >>> surrogate = SurrogateModel(  # doctest: +SKIP
        ...     model=trained_nn,
        ...     active_param_names=("s0", "k", "d0"),
        ...     model_columns=("k", "s0", "d0"),
        ... )
        >>> xi, theta = surrogate.evaluate(  # doctest: +SKIP
        ...     xi=np.linspace(0, 1, 100),
        ...     s0=0.5,
        ...     k=50.0,
        ...     d0=1e-3,
        ... )
    """

    def __init__(
        self,
        model,
        active_param_names: Sequence[str],
        model_columns: Sequence[str] | None = None,
    ):
        """Wrap a trained network.

        model_columns is not checked against active_param_names.

        Args:
            model (object): Trained network, callable as model(inputs,
                training=False).
            active_param_names (Sequence[str]): Parameter names the model
                covers; must include "s0" and "k". Stored in canonical order.
            model_columns (Sequence[str] | None): Parameter columns fed to the
                network after xi. None (or empty) uses
                model_columns_for(active_param_names).

        Raises:
            ValueError: If active_param_names has unknown names or lacks "s0" or
                "k".
        """
        self.model = model
        self.active_param_names = canonicalize_param_names(active_param_names)
        self.model_columns = tuple(
            model_columns or model_columns_for(self.active_param_names)
        )

    def _broadcast_params(self, params: Mapping[str, object]) -> dict[str, np.ndarray]:
        """Broadcast the parameter values to a common ensemble size.

        Every value is flattened to a float32 array; n_walkers is the largest
        size, and size-1 values are repeated to it.

        Args:
            params (Mapping[str, object]): Parameter names mapped to scalars or
                array-likes.

        Returns:
            dict[str, np.ndarray]: The same names mapped to float32 arrays of
                shape (n_walkers,).

        Raises:
            ValueError: If params is empty, or a value's size is neither 1 nor
                n_walkers.
        """
        arrays = {
            name: np.atleast_1d(np.asarray(value, dtype=np.float32))
            for name, value in params.items()
        }
        if not arrays:
            raise ValueError("At least one parameter must be supplied.")

        n_walkers = max(array.size for array in arrays.values())
        broadcast = {}
        for name, array in arrays.items():
            if array.size == 1 and n_walkers > 1:
                array = np.repeat(array, n_walkers)
            elif array.size != n_walkers:
                raise ValueError(
                    f"Parameter '{name}' has length {array.size}, "
                    f"expected 1 or {n_walkers}."
                )
            broadcast[name] = array.astype(np.float32)

        return broadcast

    def evaluate(self, xi, **params):
        """Predict the thickness profile for one or more parameter sets.

        The parameters are broadcast to n_walkers sets (see _broadcast_params)
        and the network is called once on all n_walkers * n_points rows. k is
        passed as log10 k, with k clipped to at least 1e-30 first, so k <= 0
        silently becomes log10 k = -30. Parameters not in model_columns
        (including unknown names) are silently ignored, but still count towards
        n_walkers; a model column missing from params is fed as 0.

        Args:
            xi (ArrayLike): Positions to evaluate, shape (n_points,).
            **params (float | ArrayLike): Parameter values, each a scalar or an
                array of length 1 or n_walkers.

        Returns:
            tuple[np.ndarray, np.ndarray]: xi as a float32 array of shape
                (n_points,), and the predicted thickness, shape (n_points,) for
                one walker or (n_walkers, n_points) for several.

        Raises:
            ValueError: If no parameters are given or their sizes are
                incompatible.

        Examples:
            >>> surrogate = SurrogateModel(model, ("s0", "k"))  # doctest: +SKIP
            >>> xi, theta = surrogate.evaluate(  # doctest: +SKIP
            ...     xi=np.array([0.0, 0.5, 1.0]),
            ...     s0=np.array([0.1, 0.2]),  # 2 walkers
            ...     k=50.0,
            ... )
            >>> theta.shape  # doctest: +SKIP
            (2, 3)
        """
        xi = np.atleast_1d(np.asarray(xi, dtype=np.float32))
        broadcast_params = self._broadcast_params(params)

        n_walkers = len(next(iter(broadcast_params.values())))
        n_points = len(xi)

        xi_tiled = np.tile(xi, n_walkers)
        full_inputs = np.zeros(
            (n_walkers * n_points, len(PARAM_ORDER)), dtype=np.float32
        )
        full_inputs[:, PARAM_INDEX["xi"]] = xi_tiled

        for name in PARAM_ORDER[1:]:
            if name not in broadcast_params:
                continue

            values = broadcast_params[name]
            if name == "k":
                values = np.log10(np.clip(values, 1e-30, None))

            full_inputs[:, PARAM_INDEX[name]] = np.repeat(values, n_points)

        selected_columns = [
            PARAM_INDEX["xi"],
            *[PARAM_INDEX[name] for name in self.model_columns],
        ]
        inputs = full_inputs[:, selected_columns]

        out = self.model(inputs, training=False)
        out_np = _to_numpy(out)
        if out_np.ndim == 1:
            out_np = out_np.reshape(-1, 1)

        theta = out_np[:, 0].reshape(n_walkers, n_points)
        if n_walkers == 1:
            return xi, theta[0]
        return xi, theta
