"""Unit tests for the SurrogateModel wrapper, on fake numpy models, not real weights."""

from __future__ import annotations

import unittest

import numpy as np

from BAPAO.surrogates import SurrogateModel, _to_numpy

# column weights for the fake model; powers of ten make each input column recoverable
# by eye
FAKE_COLUMN_WEIGHTS = (1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
# surrogate inputs are float32 (eps ~1.2e-7) and numpy's simd log10 can differ by 1 ulp
# between cpus, so the default rtol of 1e-7 is too strict
FLOAT32_RTOL = 1e-6


class FakeTensor:
    """Minimal stand-in for a TensorFlow tensor exposing a .numpy() method."""

    def __init__(self, values: np.ndarray):
        """Store the wrapped values.

        Args:
            values (np.ndarray): Array returned by .numpy().
        """
        self._values = values

    def numpy(self) -> np.ndarray:
        """Return the wrapped values.

        Returns:
            np.ndarray: The stored array.
        """
        return self._values


class FakeModel:
    """Fake Keras model that records its inputs and returns a weighted column sum."""

    def __init__(
        self,
        *,
        flat_output: bool = False,
        as_tensor: bool = False,
        extra_outputs: int = 0,
    ):
        """Configure the output format of the fake model.

        Args:
            flat_output (bool): Return a 1-D array instead of shape (n_rows, 1).
            as_tensor (bool): Wrap the output in a FakeTensor.
            extra_outputs (int): Number of additional -1.0 output columns appended
                after the first; ignored when flat_output is True.
        """
        self.flat_output = flat_output
        self.as_tensor = as_tensor
        self.extra_outputs = extra_outputs
        self.calls: list[tuple[np.ndarray, bool]] = []

    def __call__(
        self, inputs: np.ndarray, training: bool = True
    ) -> np.ndarray | FakeTensor:
        """Record the call and return a deterministic function of the inputs.

        Args:
            inputs (np.ndarray): Input matrix of shape (n_rows, n_columns).
            training (bool): Training flag as passed by the caller.

        Returns:
            np.ndarray | FakeTensor: float32 weighted column sum, shaped according
                to the configured output format.
        """
        self.calls.append((np.array(inputs, copy=True), training))
        weights = np.asarray(FAKE_COLUMN_WEIGHTS[: inputs.shape[1]], dtype=np.float64)
        out = (inputs.astype(np.float64) @ weights).astype(np.float32)
        if self.flat_output:
            result = out
        else:
            columns = [out[:, None]] + [
                np.full((len(out), 1), -1.0, np.float32)
            ] * self.extra_outputs
            result = np.concatenate(columns, axis=1)
        return FakeTensor(result) if self.as_tensor else result

    @property
    def last_inputs(self) -> np.ndarray:
        """Inputs of the most recent call.

        Returns:
            np.ndarray: The recorded input matrix.
        """
        return self.calls[-1][0]


class TestToNumpy(unittest.TestCase):
    """Tests for the _to_numpy conversion helper."""

    def test_plain_array_cast_to_float32(self):
        """A float64 array is converted to float32 with the same values."""
        result = _to_numpy(np.array([1.0, 2.5, -3.0], dtype=np.float64))
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_array_equal(result, [1.0, 2.5, -3.0])

    def test_list_input(self):
        """Nested lists are converted to a float32 array."""
        result = _to_numpy([[1, 2], [3, 4]])
        self.assertEqual(result.dtype, np.float32)
        self.assertEqual(result.shape, (2, 2))

    def test_object_with_numpy_method(self):
        """Objects exposing .numpy() (tensors) are unwrapped first."""
        result = _to_numpy(FakeTensor(np.array([[0.5], [1.5]], dtype=np.float64)))
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_array_equal(result, [[0.5], [1.5]])


class TestSurrogateConstruction(unittest.TestCase):
    """Tests for SurrogateModel.__init__."""

    def test_active_param_names_canonicalised(self):
        """Parameter names are reordered into the canonical user order."""
        surrogate = SurrogateModel(FakeModel(), ["d0", "k", "s0"])
        self.assertEqual(surrogate.active_param_names, ("s0", "k", "d0"))

    def test_default_model_columns_follow_param_order(self):
        """Without explicit columns, model columns follow PARAM_ORDER minus xi."""
        surrogate = SurrogateModel(FakeModel(), ["s_CVD", "d0", "r", "s0", "k"])
        self.assertEqual(surrogate.model_columns, ("k", "s0", "r", "d0", "s_CVD"))

    def test_explicit_model_columns_kept(self):
        """Explicit model columns are stored verbatim as a tuple."""
        surrogate = SurrogateModel(FakeModel(), ["s0", "k"], model_columns=["s0", "k"])
        self.assertEqual(surrogate.model_columns, ("s0", "k"))

    def test_unknown_parameter_rejected(self):
        """Unknown parameter names raise ValueError."""
        with self.assertRaises(ValueError):
            SurrogateModel(FakeModel(), ["s0", "k", "bogus"])

    def test_missing_required_parameter_rejected(self):
        """Omitting a required parameter (k) raises ValueError."""
        with self.assertRaises(ValueError):
            SurrogateModel(FakeModel(), ["s0"])


class TestSurrogateInputMatrix(unittest.TestCase):
    """Tests for how evaluate() assembles the network input matrix."""

    def test_thermal_column_order(self):
        """For (s0, k) the columns are [xi, log10(k), s0]."""
        model = FakeModel()
        surrogate = SurrogateModel(model, ["s0", "k"])
        surrogate.evaluate([0.0, 0.5, 1.0], s0=0.01, k=100.0)

        inputs = model.last_inputs
        self.assertEqual(inputs.shape, (3, 3))
        self.assertEqual(inputs.dtype, np.float32)
        np.testing.assert_allclose(inputs[:, 0], [0.0, 0.5, 1.0], rtol=FLOAT32_RTOL)
        np.testing.assert_allclose(inputs[:, 1], 2.0, rtol=FLOAT32_RTOL)
        np.testing.assert_allclose(inputs[:, 2], 0.01, rtol=FLOAT32_RTOL)

    def test_full_parameter_column_order(self):
        """All five parameters appear as [xi, log10(k), s0, r, d0, s_CVD]."""
        model = FakeModel()
        surrogate = SurrogateModel(model, ["s0", "k", "r", "d0", "s_CVD"])
        surrogate.evaluate([0.25], s_CVD=5.0, d0=4.0, r=3.0, k=10.0, s0=2.0)
        np.testing.assert_allclose(
            model.last_inputs, [[0.25, 1.0, 2.0, 3.0, 4.0, 5.0]], rtol=FLOAT32_RTOL
        )

    def test_custom_model_columns_select_and_order(self):
        """Explicit model_columns set which columns follow xi, and in which order."""
        model = FakeModel()
        surrogate = SurrogateModel(
            model, ["s0", "k", "d0"], model_columns=["d0", "s0", "k"]
        )
        surrogate.evaluate([0.5], s0=2.0, k=1000.0, d0=7.0)
        np.testing.assert_allclose(
            model.last_inputs, [[0.5, 7.0, 2.0, 3.0]], rtol=FLOAT32_RTOL
        )

    def test_params_outside_model_columns_ignored(self):
        """Parameters not listed in model_columns do not reach the network."""
        model = FakeModel()
        surrogate = SurrogateModel(model, ["s0", "k"])
        surrogate.evaluate([0.5], s0=2.0, k=1.0, r=9.0, d0=8.0)
        np.testing.assert_allclose(
            model.last_inputs, [[0.5, 0.0, 2.0]], rtol=FLOAT32_RTOL
        )

    def test_k_log10_transform(self):
        """k is passed as log10(k) for every walker."""
        model = FakeModel()
        surrogate = SurrogateModel(model, ["s0", "k"])
        surrogate.evaluate([0.0], s0=1.0, k=[1e-3, 1.0, 1e4])
        np.testing.assert_allclose(model.last_inputs[:, 1], [-3.0, 0.0, 4.0], atol=1e-6)

    def test_non_positive_k_clipped(self):
        """k <= 0 is clipped to 1e-30 before the log, giving -30 instead of -inf/nan."""
        model = FakeModel()
        surrogate = SurrogateModel(model, ["s0", "k"])
        surrogate.evaluate([0.0], s0=1.0, k=[0.0, -1.0])
        np.testing.assert_allclose(model.last_inputs[:, 1], [-30.0, -30.0], atol=1e-5)

    def test_other_params_not_log_transformed(self):
        """Only k is log-transformed; the network itself handles ln() of the others."""
        model = FakeModel()
        surrogate = SurrogateModel(model, ["s0", "k", "r", "d0", "s_CVD"])
        surrogate.evaluate([0.0], s0=1e-3, k=1.0, r=1e-7, d0=1e-6, s_CVD=1e-8)
        np.testing.assert_allclose(
            model.last_inputs[0, 2:], [1e-3, 1e-7, 1e-6, 1e-8], rtol=1e-6
        )

    def test_xi_tiled_and_params_repeated_per_walker(self):
        """xi is tiled per walker; each walker's parameters fill one block of rows."""
        model = FakeModel()
        surrogate = SurrogateModel(model, ["s0", "k"])
        surrogate.evaluate([0.0, 0.5, 1.0], s0=[0.1, 0.2], k=[10.0, 100.0])

        inputs = model.last_inputs
        self.assertEqual(inputs.shape, (6, 3))
        np.testing.assert_allclose(inputs[:, 0], [0.0, 0.5, 1.0] * 2, rtol=FLOAT32_RTOL)
        np.testing.assert_allclose(
            inputs[:, 1], [1.0, 1.0, 1.0, 2.0, 2.0, 2.0], rtol=FLOAT32_RTOL
        )
        np.testing.assert_allclose(
            inputs[:, 2], [0.1, 0.1, 0.1, 0.2, 0.2, 0.2], rtol=FLOAT32_RTOL
        )

    def test_scalar_broadcast_against_walker_array(self):
        """A scalar parameter is repeated to match another parameter's walker count."""
        model = FakeModel()
        surrogate = SurrogateModel(model, ["s0", "k"])
        surrogate.evaluate([0.0, 1.0], s0=0.3, k=[1.0, 10.0, 100.0])

        inputs = model.last_inputs
        self.assertEqual(inputs.shape, (6, 3))
        np.testing.assert_allclose(inputs[:, 2], 0.3, rtol=FLOAT32_RTOL)
        np.testing.assert_allclose(
            inputs[:, 1], [0.0, 0.0, 1.0, 1.0, 2.0, 2.0], rtol=FLOAT32_RTOL
        )

    def test_length_one_array_broadcast(self):
        """A length-1 array broadcasts like a scalar."""
        model = FakeModel()
        surrogate = SurrogateModel(model, ["s0", "k"])
        surrogate.evaluate([0.5], s0=np.array([0.3]), k=[1.0, 10.0])
        np.testing.assert_allclose(
            model.last_inputs[:, 2], [0.3, 0.3], rtol=FLOAT32_RTOL
        )

    def test_model_called_once_with_training_false(self):
        """The network is called once per evaluate() in inference mode."""
        model = FakeModel()
        surrogate = SurrogateModel(model, ["s0", "k"])
        surrogate.evaluate([0.0, 1.0], s0=[0.1, 0.2], k=1.0)
        self.assertEqual(len(model.calls), 1)
        self.assertIs(model.calls[0][1], False)


class TestSurrogateValidation(unittest.TestCase):
    """Tests for evaluate() input validation."""

    def test_mismatched_lengths_raise(self):
        """Parameter arrays of incompatible lengths raise ValueError."""
        surrogate = SurrogateModel(FakeModel(), ["s0", "k"])
        with self.assertRaisesRegex(ValueError, "expected 1 or 3"):
            surrogate.evaluate([0.0], s0=[0.1, 0.2], k=[1.0, 2.0, 3.0])

    def test_no_params_raise(self):
        """Calling evaluate() without parameters raises ValueError."""
        surrogate = SurrogateModel(FakeModel(), ["s0", "k"])
        with self.assertRaisesRegex(ValueError, "At least one parameter"):
            surrogate.evaluate([0.0, 1.0])


class TestSurrogateOutput(unittest.TestCase):
    """Tests for the shape and content of evaluate() outputs."""

    def test_single_walker_shape(self):
        """One walker gives theta of shape (n_points,)."""
        surrogate = SurrogateModel(FakeModel(), ["s0", "k"])
        xi, theta = surrogate.evaluate(np.linspace(0, 1, 7), s0=0.1, k=1.0)
        self.assertEqual(xi.shape, (7,))
        self.assertEqual(theta.shape, (7,))

    def test_many_walkers_shape(self):
        """Several walkers give theta of shape (n_walkers, n_points)."""
        surrogate = SurrogateModel(FakeModel(), ["s0", "k"])
        _, theta = surrogate.evaluate(
            np.linspace(0, 1, 5), s0=[0.1, 0.2, 0.3, 0.4], k=1.0
        )
        self.assertEqual(theta.shape, (4, 5))

    def test_output_values_mapped_to_walkers(self):
        """Row w, column p of theta holds the output for walker w at xi[p]."""
        surrogate = SurrogateModel(FakeModel(), ["s0", "k"])
        xi_in = np.array([0.0, 0.5, 1.0])
        s0 = np.array([0.1, 0.2])
        k = np.array([10.0, 1000.0])
        _, theta = surrogate.evaluate(xi_in, s0=s0, k=k)

        # fake output = xi * 1 + log10(k) * 10 + s0 * 100
        expected = xi_in[None, :] + 10.0 * np.log10(k)[:, None] + 100.0 * s0[:, None]
        np.testing.assert_allclose(theta, expected, rtol=1e-6)

    def test_xi_returned_as_float32(self):
        """xi is returned unchanged in value but cast to float32."""
        surrogate = SurrogateModel(FakeModel(), ["s0", "k"])
        xi, _ = surrogate.evaluate([0.0, 0.25, 1.0], s0=0.1, k=1.0)
        self.assertEqual(xi.dtype, np.float32)
        np.testing.assert_array_equal(xi, [0.0, 0.25, 1.0])

    def test_scalar_xi(self):
        """A scalar xi is promoted to a length-1 array."""
        surrogate = SurrogateModel(FakeModel(), ["s0", "k"])
        xi, theta = surrogate.evaluate(0.5, s0=0.1, k=1.0)
        self.assertEqual(xi.shape, (1,))
        self.assertEqual(theta.shape, (1,))

    def test_flat_model_output(self):
        """A 1-D network output is handled like an (n, 1) output."""
        reference = SurrogateModel(FakeModel(), ["s0", "k"])
        flat = SurrogateModel(FakeModel(flat_output=True), ["s0", "k"])
        kwargs = {"s0": [0.1, 0.2], "k": [1.0, 10.0]}
        _, expected = reference.evaluate([0.0, 1.0], **kwargs)
        _, theta = flat.evaluate([0.0, 1.0], **kwargs)
        self.assertEqual(theta.shape, (2, 2))
        np.testing.assert_array_equal(theta, expected)

    def test_tensor_model_output(self):
        """A tensor-like output with .numpy() is unwrapped."""
        surrogate = SurrogateModel(FakeModel(as_tensor=True), ["s0", "k"])
        _, theta = surrogate.evaluate([0.0, 1.0], s0=0.1, k=1.0)
        self.assertIsInstance(theta, np.ndarray)
        np.testing.assert_allclose(theta, [10.0, 11.0], rtol=1e-6)

    def test_only_first_output_column_used(self):
        """Additional output columns are ignored."""
        surrogate = SurrogateModel(FakeModel(extra_outputs=2), ["s0", "k"])
        _, theta = surrogate.evaluate([0.0, 1.0], s0=0.1, k=1.0)
        np.testing.assert_allclose(theta, [10.0, 11.0], rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
