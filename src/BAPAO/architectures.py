"""Neural-network architecture for the surrogate models.

Importing this module sets the global Keras mixed-precision policy to float32.
"""

from __future__ import annotations

from collections.abc import Sequence

import keras
import tensorflow as tf

# CVD models need float32 to avoid NaN loss values during training.
# Their input ranges are wide enough that extra precision helps avoid underflow
# and overflow.
# mixed_float16 is faster, but not stable enough for the CVD models.
tf.keras.mixed_precision.set_global_policy("float32")


def build_parameterized_dnn(
    model_columns: Sequence[str],
    width: int = 128,
    depth: int = 5,
):
    """Build a fully connected surrogate network and initialise its weights.

    The network maps one row per (depth, parameter set) to one predicted profile
    value. Input column 0 is the normalised depth xi, column 1 is log10(k) (the
    caller, e.g. SurrogateModel.evaluate, takes the log10), and the remaining
    columns are the other model columns in linear space, which the network
    log-transforms itself. Only the column order is used: the network assumes
    the first model column is k. The output layer starts with zero weights and
    a bias of 0.5, so an untrained network predicts 0.5 everywhere.

    Args:
        model_columns (Sequence[str]): Names of the parameter input columns,
            without xi, in the order the inputs use (e.g. ("k", "s0", "d0")).
        width (int): Number of units in each hidden layer.
        depth (int): Number of hidden GELU layers.

    Returns:
        keras.Model: The ParameterizedDNN, already called once on a zero batch
            of shape (1, 1 + len(model_columns)) so its weights exist.
    """

    class ParameterizedDNN(keras.Model):
        """Fully connected network with fixed input scaling.

        Attributes:
            model_columns (tuple[str, ...]): Names of the parameter input
                columns, without xi.
            width (int): Number of units in each hidden layer.
            depth (int): Number of hidden layers.
            hidden (list[keras.layers.Dense]): The hidden GELU layers.
            out (keras.layers.Dense): The float32 output layer with one unit.
        """

        def __init__(self):
            """Create the hidden and output layers from the enclosing settings."""
            super().__init__()
            self.model_columns = tuple(model_columns)
            self.width = width
            self.depth = depth

            self.hidden = [
                keras.layers.Dense(
                    width,
                    activation="gelu",
                    kernel_initializer="he_normal",
                    name=f"hidden_{idx}",
                )
                for idx in range(depth)
            ]

            # Force float32 on the output layer for mixed_precision stability.
            self.out = keras.layers.Dense(
                1,
                name="out",
                kernel_initializer="zeros",
                bias_initializer=keras.initializers.Constant(0.5),  # type: ignore
                dtype="float32",  # float32 for mixed_precision
            )

        def call(self, inputs):
            """Scale the inputs and run them through the network.

            xi is mapped with (xi - 0.5) * 2 and log10(k) with
            (log10(k) + 2.5) / 2.5. Any further columns are clipped at 1e-10,
            then mapped with (ln(p) + 11.5) / 5.

            Args:
                inputs (tf.Tensor): Batch of shape (n_rows, 1 + n_model_columns)
                    holding xi, log10(k) and the other parameters, in that
                    order.

            Returns:
                tf.Tensor: Predictions of shape (n_rows, 1).
            """
            xi = inputs[:, 0:1]
            k_log = inputs[:, 1:2]

            features = [
                (xi - 0.5) * 2.0,
                (k_log + 2.5) / 2.5,
            ]

            if inputs.shape[1] > 2:
                extra_params = inputs[:, 2:]
                safe_params = tf.maximum(extra_params, 1e-10)
                extra_params_n = (tf.math.log(safe_params) + 11.5) / 5.0
                features.append(extra_params_n)

            x = tf.concat(features, axis=1)
            for layer in self.hidden:
                x = layer(x)
            return self.out(x)

    model = ParameterizedDNN()
    _ = model(tf.zeros((1, 1 + len(tuple(model_columns))), dtype=tf.float32))
    return model
