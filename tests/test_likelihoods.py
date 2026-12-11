"""Unit tests for ``BAPAO.likelihoods`` terms and the ``BAPAO.presets`` factories."""

import unittest

import numpy as np
from scipy.stats import norm

from BAPAO.constraints import constraint_s0_gt_d0
from BAPAO.likelihoods import (
    GaussianObservation,
    ProfileObservation,
    ScaleParameterTransform,
    coerce_likelihood_term,
)
from BAPAO.presets import (
    desorption_config,
    gaussian_observation,
    make_config,
    paired_profile_observations,
    plasma_config,
    single_profile_observation,
    thermal_config,
)

RANDOM_STATE = 42
SIGMA = 0.05
# a fully measured profile (max depth >= 0.9) so no censoring is triggered
FULL_XI = np.linspace(0.0, 1.0, 11)
# an early-stopped profile whose tail has dropped to zero, so censoring is triggered
STOPPED_XI = np.array([0.0, 0.1, 0.2, 0.3])
STOPPED_THETA = np.array([1.0, 0.6, 0.2, 0.0])
THERMAL_BOUNDS = {"s0": (1e-5, 1e-1), "k": (1e-3, 1e2)}


class FakeModel:
    """Deterministic stand-in for a surrogate with a known analytic prediction.

    The prediction is ``exp(-xi * s0 / k)`` per walker. Like the real surrogates it
    returns a 1D array for a single walker and a 2D ``(n_walkers, n_xi)`` array
    otherwise.
    """

    def __init__(self):
        """Initialise the call log."""
        self.calls: list[np.ndarray] = []

    @staticmethod
    def predict(xi: np.ndarray, s0: np.ndarray, k: np.ndarray) -> np.ndarray:
        """Compute the analytic prediction.

        Args:
            xi (np.ndarray): Depth grid, shape (n_xi,).
            s0 (np.ndarray): Sticking probabilities, shape (n_walkers,).
            k (np.ndarray): Dose parameters, shape (n_walkers,).

        Returns:
            np.ndarray: Predictions of shape (n_walkers, n_xi).
        """
        xi = np.asarray(xi, dtype=float)
        s0 = np.atleast_1d(np.asarray(s0, dtype=float))
        k = np.atleast_1d(np.asarray(k, dtype=float))
        return np.exp(-xi[None, :] * s0[:, None] / k[:, None])

    def evaluate(
        self, xi: np.ndarray, **params: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate the model on a depth grid.

        Args:
            xi (np.ndarray): Depth grid.
            **params (np.ndarray): Parameter batch; must contain ``s0`` and ``k``.

        Returns:
            tuple[np.ndarray, np.ndarray]: The depth grid and the prediction, 1D for
                a single walker and ``(n_walkers, n_xi)`` otherwise.
        """
        self.calls.append(np.asarray(xi, dtype=float))
        pred = self.predict(xi, params["s0"], params["k"])
        if pred.shape[0] == 1:
            pred = pred[0]
        return np.asarray(xi, dtype=float), pred


def gaussian_loglike(
    pred: np.ndarray, observed: np.ndarray, sigma: float | np.ndarray
) -> np.ndarray:
    """Reference Gaussian log-likelihood summed over observations.

    Args:
        pred (np.ndarray): Predictions, shape (n_walkers, n_obs).
        observed (np.ndarray): Observations, shape (n_obs,).
        sigma (np.ndarray): Noise standard deviation, scalar or shape (n_obs,).

    Returns:
        np.ndarray: Log-likelihood per walker, shape (n_walkers,).
    """
    return norm.logpdf(observed[None, :], loc=pred, scale=sigma).sum(axis=1)


def make_params(n_walkers: int) -> dict[str, np.ndarray]:
    """Draw a reproducible parameter batch.

    Args:
        n_walkers (int): Number of walkers.

    Returns:
        dict[str, np.ndarray]: Parameter batch with ``s0`` and ``k``.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    return {
        "s0": rng.uniform(0.5, 5.0, n_walkers),
        "k": rng.uniform(0.5, 2.0, n_walkers),
    }


class TestProfileObservation(unittest.TestCase):
    """Tests for the uncensored ``ProfileObservation`` log-likelihood."""

    def setUp(self):
        """Create observed data from a known parameter set plus noise."""
        rng = np.random.default_rng(RANDOM_STATE)
        truth = FakeModel.predict(FULL_XI, np.array([2.0]), np.array([1.0]))[0]
        self.theta = truth + rng.normal(0.0, SIGMA, FULL_XI.size)
        self.model = FakeModel()

    def test_inputs_are_converted_to_float_arrays(self):
        """List inputs become numpy arrays with a default censoring grid."""
        obs = ProfileObservation([0.0, 0.5, 1.0], [1, 0, 0], 0.1)
        self.assertIsInstance(obs.xi_obs, np.ndarray)
        self.assertEqual(obs.theta_obs.dtype, float)
        self.assertEqual(obs.full_xi.shape, (200,))
        self.assertEqual(obs.full_xi[0], 0.0)
        self.assertEqual(obs.full_xi[-1], 1.0)

    def test_num_observations(self):
        """num_observations counts the measured points."""
        obs = ProfileObservation(FULL_XI, self.theta, SIGMA)
        self.assertEqual(obs.num_observations, FULL_XI.size)

    def test_multiple_walkers_match_scipy(self):
        """The many-walker log-likelihood equals the scipy reference."""
        params = make_params(6)
        obs = ProfileObservation(FULL_XI, self.theta, SIGMA)
        result = obs.log_likelihood_vectorized(self.model, params)

        pred = FakeModel.predict(FULL_XI, params["s0"], params["k"])
        self.assertEqual(result.shape, (6,))
        np.testing.assert_allclose(result, gaussian_loglike(pred, self.theta, SIGMA))

    def test_single_walker_1d_prediction(self):
        """A 1D model output for one walker is broadcast to shape (1,)."""
        params = {"s0": np.array([2.0]), "k": np.array([1.0])}
        obs = ProfileObservation(FULL_XI, self.theta, SIGMA)
        result = obs.log_likelihood_vectorized(self.model, params)

        pred = FakeModel.predict(FULL_XI, params["s0"], params["k"])
        self.assertEqual(result.shape, (1,))
        np.testing.assert_allclose(result, gaussian_loglike(pred, self.theta, SIGMA))

    def test_true_parameters_beat_wrong_parameters(self):
        """The generating parameters have a higher likelihood than a poor guess."""
        params = {"s0": np.array([2.0, 20.0]), "k": np.array([1.0, 1.0])}
        obs = ProfileObservation(FULL_XI, self.theta, SIGMA)
        result = obs.log_likelihood_vectorized(self.model, params)
        self.assertGreater(result[0], result[1])

    def test_vector_sigma(self):
        """Per-point sigma values are used elementwise."""
        sigma = np.linspace(0.01, 0.1, FULL_XI.size)
        params = make_params(4)
        obs = ProfileObservation(FULL_XI, self.theta, sigma)
        result = obs.log_likelihood_vectorized(self.model, params)

        pred = FakeModel.predict(FULL_XI, params["s0"], params["k"])
        np.testing.assert_allclose(result, gaussian_loglike(pred, self.theta, sigma))

    def test_model_is_evaluated_on_measured_depths_only(self):
        """Without censoring the model is called once, at xi_obs."""
        obs = ProfileObservation(FULL_XI, self.theta, SIGMA)
        obs.log_likelihood_vectorized(self.model, make_params(3))
        self.assertEqual(len(self.model.calls), 1)
        np.testing.assert_array_equal(self.model.calls[0], FULL_XI)

    def test_custom_predictor_replaces_model_evaluate(self):
        """A predictor callable is used instead of model.evaluate."""
        received: list[dict[str, np.ndarray]] = []

        def predictor(
            model: object, params: dict[str, np.ndarray], xi: np.ndarray
        ) -> np.ndarray:
            """Return a constant prediction and record the call.

            Args:
                model (object): Model passed through by the likelihood.
                params (dict[str, np.ndarray]): Parameter batch.
                xi (np.ndarray): Depths to predict at.

            Returns:
                np.ndarray: Constant 0.5 predictions of shape (n_walkers, n_xi).
            """
            received.append(params)
            return np.full((len(params["s0"]), xi.size), 0.5)

        params = make_params(3)
        obs = ProfileObservation(FULL_XI, self.theta, SIGMA, predictor=predictor)
        result = obs.log_likelihood_vectorized(self.model, params)

        self.assertEqual(self.model.calls, [])
        self.assertEqual(len(received), 1)
        expected = gaussian_loglike(np.full((3, FULL_XI.size), 0.5), self.theta, SIGMA)
        np.testing.assert_allclose(result, expected)

    def test_transform_is_applied_before_prediction(self):
        """A transform rescales parameters without mutating the caller's batch."""
        params = make_params(4)
        original_k = params["k"].copy()
        obs = ProfileObservation(
            FULL_XI, self.theta, SIGMA, transform=ScaleParameterTransform("k", 3.0)
        )
        result = obs.log_likelihood_vectorized(self.model, params)

        pred = FakeModel.predict(FULL_XI, params["s0"], 3.0 * params["k"])
        np.testing.assert_allclose(result, gaussian_loglike(pred, self.theta, SIGMA))
        np.testing.assert_array_equal(params["k"], original_k)

    def test_summary(self):
        """The summary reports counts, censoring and transform information."""
        obs = ProfileObservation(
            STOPPED_XI,
            STOPPED_THETA,
            SIGMA,
            transform=ScaleParameterTransform("k", 3.0),
            name="tma",
        )
        summary = obs.summary()
        self.assertEqual(summary["kind"], "profile")
        self.assertEqual(summary["name"], "tma")
        self.assertEqual(summary["num_observations"], STOPPED_XI.size)
        self.assertEqual(summary["num_censored"], obs.num_censored)
        self.assertGreater(summary["num_censored"], 0)
        self.assertAlmostEqual(summary["max_measured_depth"], STOPPED_XI.max())
        self.assertTrue(summary["has_transform"])
        self.assertEqual(summary["transform"], "ScaleParameterTransform")
        self.assertFalse(summary["uses_custom_predictor"])

    def test_summary_defaults(self):
        """A fully measured profile without name or transform reports defaults."""
        summary = ProfileObservation(FULL_XI, self.theta, SIGMA).summary()
        self.assertEqual(summary["name"], "profile")
        self.assertEqual(summary["num_censored"], 0)
        self.assertFalse(summary["has_transform"])
        self.assertIsNone(summary["transform"])


class TestProfileObservationCensoring(unittest.TestCase):
    """Tests for early-stop detection and soft censoring in ``ProfileObservation``."""

    def test_no_censoring_for_fully_measured_profile(self):
        """Profiles reaching xi >= 0.9 are not censored."""
        obs = ProfileObservation(FULL_XI, np.zeros(FULL_XI.size), SIGMA)
        self.assertIsNone(obs._get_censor_depths())
        self.assertEqual(obs.num_censored, 0)

    def test_no_censoring_at_exact_threshold_depth(self):
        """The depth threshold is inclusive at 0.9."""
        obs = ProfileObservation([0.0, 0.5, 0.9], [1.0, 0.5, 0.0], SIGMA)
        self.assertIsNone(obs._get_censor_depths())

    def test_no_censoring_when_last_theta_still_high(self):
        """An early stop with theta >= 0.1 at the deepest point is not censored."""
        for last in (0.1, 0.5):
            with self.subTest(last=last):
                obs = ProfileObservation(STOPPED_XI, [1.0, 0.6, 0.3, last], SIGMA)
                self.assertIsNone(obs._get_censor_depths())

    def test_censor_depths_lie_beyond_measured_range(self):
        """Censor depths are drawn from full_xi beyond the deepest measurement."""
        obs = ProfileObservation(STOPPED_XI, STOPPED_THETA, SIGMA)
        depths = obs._get_censor_depths()

        self.assertIsNotNone(depths)
        self.assertGreater(len(depths), 0)
        self.assertLessEqual(len(depths), obs.max_censor_points)
        self.assertTrue(np.all(depths > STOPPED_XI.max()))
        self.assertTrue(np.all(np.isin(depths, obs.full_xi)))
        # subsampling keeps both ends of the tail
        self.assertEqual(depths[-1], 1.0)
        self.assertEqual(obs.num_censored, len(depths))

    def test_max_censor_points_limits_subsampling(self):
        """The number of censor points respects max_censor_points."""
        for limit in (1, 3, 15, 500):
            with self.subTest(limit=limit):
                obs = ProfileObservation(
                    STOPPED_XI, STOPPED_THETA, SIGMA, max_censor_points=limit
                )
                tail = obs.full_xi[obs.full_xi > STOPPED_XI.max()]
                self.assertEqual(obs.num_censored, min(limit, len(tail)))

    def test_custom_full_xi_without_subsampling(self):
        """A short custom grid is used as-is beyond the measured depth."""
        full_xi = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        obs = ProfileObservation(STOPPED_XI, STOPPED_THETA, SIGMA, full_xi=full_xi)
        np.testing.assert_array_equal(obs._get_censor_depths(), [0.4, 0.6, 0.8, 1.0])

    def test_duplicate_max_depth_points(self):
        """Repeated measurements at the deepest point still trigger censoring."""
        obs = ProfileObservation([0.0, 0.1, 0.3, 0.3], [1.0, 0.5, 0.0, 0.0], SIGMA)
        depths = obs._get_censor_depths()
        self.assertIsNotNone(depths)
        self.assertTrue(np.all(depths > 0.3))

    def test_duplicate_max_depth_with_high_repeat_is_not_censored(self):
        """A repeat at the deepest xi that still shows coverage prevents censoring."""
        obs = ProfileObservation([0.0, 0.1, 0.3, 0.3], [1.0, 0.5, 0.0, 0.4], SIGMA)
        self.assertIsNone(obs._get_censor_depths())

    def test_censoring_term_matches_scipy(self):
        """Censoring adds ``norm.logcdf((censor_value - pred) / sigma[-1])``."""
        sigma = np.array([0.02, 0.03, 0.04, 0.07])
        censor_value = 0.01
        params = make_params(5)
        model = FakeModel()
        obs = ProfileObservation(
            STOPPED_XI,
            STOPPED_THETA,
            sigma,
            censor_value=censor_value,
            max_censor_points=7,
        )
        result = obs.log_likelihood_vectorized(model, params)

        depths = obs._get_censor_depths()
        pred_meas = FakeModel.predict(STOPPED_XI, params["s0"], params["k"])
        pred_cens = FakeModel.predict(depths, params["s0"], params["k"])
        expected = gaussian_loglike(pred_meas, STOPPED_THETA, sigma) + norm.logcdf(
            (censor_value - pred_cens) / sigma[-1]
        ).sum(axis=1)

        np.testing.assert_allclose(result, expected)
        # the model is evaluated once on the measured depths and once on the censor
        # depths
        self.assertEqual(len(model.calls), 2)
        np.testing.assert_array_equal(model.calls[1], depths)

    def test_censoring_penalises_high_tail_predictions(self):
        """Predicting a large tail signal is penalised relative to a decayed tail."""
        model = FakeModel()
        obs = ProfileObservation(STOPPED_XI, STOPPED_THETA, SIGMA)
        params = {"s0": np.array([20.0, 0.1]), "k": np.array([1.0, 1.0])}
        # max_censor_points=0 leaves an empty censor grid, isolating the censoring
        # contribution
        uncensored = ProfileObservation(
            STOPPED_XI, STOPPED_THETA, SIGMA, max_censor_points=0
        )
        diff = obs.log_likelihood_vectorized(
            model, params
        ) - uncensored.log_likelihood_vectorized(model, params)
        self.assertGreater(diff[0], diff[1])
        self.assertTrue(np.all(diff <= 0.0))

    def test_single_walker_censoring(self):
        """Censoring works with a 1D single-walker model output."""
        params = {"s0": np.array([10.0]), "k": np.array([1.0])}
        obs = ProfileObservation(STOPPED_XI, STOPPED_THETA, SIGMA)
        result = obs.log_likelihood_vectorized(FakeModel(), params)

        depths = obs._get_censor_depths()
        pred_meas = FakeModel.predict(STOPPED_XI, params["s0"], params["k"])
        pred_cens = FakeModel.predict(depths, params["s0"], params["k"])
        expected = gaussian_loglike(pred_meas, STOPPED_THETA, SIGMA) + norm.logcdf(
            -pred_cens / SIGMA
        ).sum(axis=1)
        self.assertEqual(result.shape, (1,))
        np.testing.assert_allclose(result, expected)

    def test_custom_predictor_censoring_matches_default_path(self):
        """A predictor mirroring model.evaluate gives the same censored likelihood."""
        params = make_params(3)

        requested: list[np.ndarray] = []

        def predictor(
            model: FakeModel, batch: dict[str, np.ndarray], xi: np.ndarray
        ) -> np.ndarray:
            """Mirror the default evaluate call and record the requested depths.

            Args:
                model (FakeModel): Fake model.
                batch (dict[str, np.ndarray]): Parameter batch.
                xi (np.ndarray): Depths to predict at.

            Returns:
                np.ndarray: Model prediction at xi.
            """
            requested.append(np.asarray(xi))
            return model.evaluate(xi, **batch)[1]

        default = ProfileObservation(STOPPED_XI, STOPPED_THETA, SIGMA)
        custom = ProfileObservation(
            STOPPED_XI, STOPPED_THETA, SIGMA, predictor=predictor
        )
        np.testing.assert_allclose(
            custom.log_likelihood_vectorized(FakeModel(), params),
            default.log_likelihood_vectorized(FakeModel(), params),
        )
        # the predictor is asked for the measured depths and then for the censor depths
        self.assertEqual(len(requested), 2)
        np.testing.assert_array_equal(requested[0], STOPPED_XI)
        np.testing.assert_array_equal(requested[1], custom._get_censor_depths())

    def test_prediction_with_wrong_shape_raises(self):
        """A prediction that fits neither the walkers nor the depths fails loudly."""

        def predictor(
            model: object, batch: dict[str, np.ndarray], xi: np.ndarray
        ) -> np.ndarray:
            """Return one column too many.

            Args:
                model (object): Unused model.
                batch (dict[str, np.ndarray]): Parameter batch.
                xi (np.ndarray): Depths to predict at.

            Returns:
                np.ndarray: Zeros of shape (n_walkers, n_xi + 1).
            """
            return np.zeros((len(batch["s0"]), xi.size + 1))

        obs = ProfileObservation(
            FULL_XI, np.zeros_like(FULL_XI), SIGMA, predictor=predictor
        )
        with self.assertRaisesRegex(ValueError, "Prediction has shape"):
            obs.log_likelihood_vectorized(None, make_params(3))


class TestGaussianObservation(unittest.TestCase):
    """Tests for ``GaussianObservation``."""

    @staticmethod
    def product_predictor(model: object, params: dict[str, np.ndarray]) -> np.ndarray:
        """Predict s0 * k per walker.

        Args:
            model (object): Unused model.
            params (dict[str, np.ndarray]): Parameter batch.

        Returns:
            np.ndarray: Predictions of shape (n_walkers,).
        """
        return params["s0"] * params["k"]

    @staticmethod
    def column_predictor(model: object, params: dict[str, np.ndarray]) -> np.ndarray:
        """Predict s0 * k per walker as an explicit (n_walkers, 1) column.

        Args:
            model (object): Unused model.
            params (dict[str, np.ndarray]): Parameter batch.

        Returns:
            np.ndarray: Predictions of shape (n_walkers, 1).
        """
        return (params["s0"] * params["k"])[:, None]

    def test_scalar_observation_with_column_prediction(self):
        """A scalar observable with (n_walkers, 1) predictions gives one per walker."""
        params = make_params(5)
        obs = GaussianObservation(
            observed=2.0, sigma=0.3, predictor=self.column_predictor
        )
        result = obs.log_likelihood_vectorized(None, params)
        expected = norm.logpdf(2.0, loc=params["s0"] * params["k"], scale=0.3)
        self.assertEqual(result.shape, (5,))
        np.testing.assert_allclose(result, expected)
        self.assertEqual(obs.num_observations, 1)

    def test_scalar_observation_matches_scipy(self):
        """A scalar observable reproduces the normal log-density per walker."""
        params = make_params(5)
        obs = GaussianObservation(
            observed=2.0, sigma=0.3, predictor=self.product_predictor
        )
        result = obs.log_likelihood_vectorized(None, params)
        expected = norm.logpdf(2.0, loc=params["s0"] * params["k"], scale=0.3)
        self.assertEqual(result.shape, (5,))
        np.testing.assert_allclose(result, expected)

    def test_shared_prediction_is_broadcast_to_walkers(self):
        """A parameter-independent prediction gives the same value for every walker."""
        obs = GaussianObservation(
            observed=2.0, sigma=0.3, predictor=lambda model, params: 1.0
        )
        result = obs.log_likelihood_vectorized(None, make_params(4))
        np.testing.assert_allclose(
            result, np.full(4, norm.logpdf(2.0, loc=1.0, scale=0.3))
        )

    def test_vector_observation_matches_scipy(self):
        """Multiple observables with per-entry sigma are summed."""
        params = make_params(4)
        observed = np.array([1.0, 2.0, 3.0])
        sigma = np.array([0.1, 0.2, 0.3])

        def predictor(model: object, batch: dict[str, np.ndarray]) -> np.ndarray:
            """Predict s0 * k * (1, 2, 3).

            Args:
                model (object): Unused model.
                batch (dict[str, np.ndarray]): Parameter batch.

            Returns:
                np.ndarray: Predictions of shape (n_walkers, 3).
            """
            return np.outer(batch["s0"] * batch["k"], [1.0, 2.0, 3.0])

        obs = GaussianObservation(observed=observed, sigma=sigma, predictor=predictor)
        result = obs.log_likelihood_vectorized(None, params)
        expected = gaussian_loglike(predictor(None, params), observed, sigma)
        np.testing.assert_allclose(result, expected)
        self.assertEqual(obs.num_observations, 3)

    def test_model_is_passed_to_predictor(self):
        """The model argument is forwarded to the predictor."""
        sentinel = object()
        seen: list[object] = []

        def predictor(model: object, params: dict[str, np.ndarray]) -> np.ndarray:
            """Record the model and return zeros.

            Args:
                model (object): Model forwarded by the likelihood.
                params (dict[str, np.ndarray]): Parameter batch.

            Returns:
                np.ndarray: Zero predictions per walker.
            """
            seen.append(model)
            return np.zeros(len(params["s0"]))

        GaussianObservation(0.0, 1.0, predictor).log_likelihood_vectorized(
            sentinel, make_params(2)
        )
        self.assertEqual(seen, [sentinel])

    def test_transform_is_applied(self):
        """A transform rescales parameters before prediction."""
        params = make_params(3)
        obs = GaussianObservation(
            observed=1.0,
            sigma=0.5,
            predictor=self.column_predictor,
            transform=ScaleParameterTransform("k", 0.5),
        )
        result = obs.log_likelihood_vectorized(None, params)
        expected = norm.logpdf(1.0, loc=params["s0"] * params["k"] * 0.5, scale=0.5)
        np.testing.assert_allclose(result, expected)

    def test_summary(self):
        """The summary reports kind, name and transform information."""
        obs = GaussianObservation(
            observed=[1.0, 2.0],
            sigma=0.1,
            predictor=self.product_predictor,
            transform=ScaleParameterTransform("k", 2.0),
            name="gpc",
        )
        summary = obs.summary()
        self.assertEqual(summary["kind"], "gaussian")
        self.assertEqual(summary["name"], "gpc")
        self.assertEqual(summary["num_observations"], 2)
        self.assertTrue(summary["has_transform"])
        self.assertEqual(summary["transform"], "ScaleParameterTransform")

    def test_summary_defaults(self):
        """Without a name or transform the summary uses defaults."""
        summary = GaussianObservation(1.0, 0.1, self.product_predictor).summary()
        self.assertEqual(summary["name"], "gaussian")
        self.assertFalse(summary["has_transform"])
        self.assertIsNone(summary["transform"])


class TestScaleParameterTransform(unittest.TestCase):
    """Tests for ``ScaleParameterTransform``."""

    def test_returns_only_scaled_parameter(self):
        """Only the target parameter is returned, multiplied by the factor."""
        params = {"k": np.array([1.0, 2.0]), "s0": np.array([0.1, 0.2])}
        result = ScaleParameterTransform(parameter="k", factor=2.5)(params)
        self.assertEqual(set(result), {"k"})
        np.testing.assert_allclose(result["k"], [2.5, 5.0])
        np.testing.assert_array_equal(params["k"], [1.0, 2.0])

    def test_missing_parameter_raises(self):
        """Scaling an absent parameter raises a KeyError."""
        with self.assertRaises(KeyError):
            ScaleParameterTransform("r", 2.0)({"k": np.ones(2)})

    def test_is_frozen(self):
        """The transform is immutable."""
        transform = ScaleParameterTransform("k", 2.0)
        with self.assertRaises(AttributeError):
            transform.factor = 3.0  # type: ignore[misc]


class TestCoerceLikelihoodTerm(unittest.TestCase):
    """Tests for ``coerce_likelihood_term``."""

    def test_likelihood_objects_are_returned_unchanged(self):
        """Existing likelihood terms are passed through."""
        obs = ProfileObservation(FULL_XI, np.zeros(FULL_XI.size), SIGMA)
        self.assertIs(coerce_likelihood_term(obs), obs)
        gauss = GaussianObservation(1.0, 0.1, lambda model, params: params["s0"])
        self.assertIs(coerce_likelihood_term(gauss), gauss)

    def test_profile_mapping_becomes_profile_observation(self):
        """A mapping with profile keys is converted to a ProfileObservation."""
        transform = ScaleParameterTransform("k", 2.0)
        term = coerce_likelihood_term(
            {
                "xi_obs": [0.0, 0.5, 1.0],
                "theta_obs": [1.0, 0.5, 0.0],
                "theta_sigma": 0.05,
                "transform": transform,
                "name": "run-1",
                "ignored": "extra keys are allowed",
            }
        )
        self.assertIsInstance(term, ProfileObservation)
        np.testing.assert_array_equal(term.xi_obs, [0.0, 0.5, 1.0])
        np.testing.assert_array_equal(term.theta_obs, [1.0, 0.5, 0.0])
        self.assertEqual(term.theta_sigma, 0.05)
        self.assertIs(term.transform, transform)
        self.assertIsNone(term.predictor)
        self.assertEqual(term.name, "run-1")

    def test_mapping_missing_profile_keys_raises(self):
        """Mappings without all profile keys raise a ValueError."""
        with self.assertRaisesRegex(ValueError, "Unsupported observation mapping"):
            coerce_likelihood_term({"xi_obs": [0.0], "theta_obs": [1.0]})

    def test_non_mapping_raises(self):
        """Unsupported types raise a TypeError."""
        for bad in ([0.0, 1.0], 1.0, "profile", None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                coerce_likelihood_term(bad)

    def test_object_without_num_observations_raises(self):
        """A log_likelihood_vectorized method alone is not enough."""

        class Incomplete:
            """Object missing the num_observations property."""

            def log_likelihood_vectorized(
                self, model: object, params: dict[str, np.ndarray]
            ) -> np.ndarray:
                """Return zeros.

                Args:
                    model (object): Unused model.
                    params (dict[str, np.ndarray]): Parameter batch.

                Returns:
                    np.ndarray: Zeros per walker.
                """
                return np.zeros(len(params["s0"]))

        with self.assertRaises(TypeError):
            coerce_likelihood_term(Incomplete())


class TestPresetConfigs(unittest.TestCase):
    """Tests for the config factories in ``BAPAO.presets``."""

    def test_make_config_without_constraint(self):
        """make_config returns a validated config without a constraint key."""
        config = make_config(
            names=("s0", "k"), bounds=THERMAL_BOUNDS, fixed_params={"d0": 1e-3}
        )
        self.assertEqual(config["names"], ["s0", "k"])
        self.assertEqual(config["bounds"], THERMAL_BOUNDS)
        self.assertEqual(config["fixed_params"], {"d0": 1e-3})
        self.assertNotIn("constraint", config)

    def test_make_config_attaches_constraint(self):
        """A supplied constraint is stored in the config."""
        config = make_config(names=["s0", "k"], bounds=THERMAL_BOUNDS, constraint=all)
        self.assertIs(config["constraint"], all)

    def test_make_config_validates(self):
        """Invalid configs are rejected."""
        with self.assertRaises(ValueError):
            make_config(names=["s0", "k"], bounds={"s0": (1e-5, 1e-1)})

    def test_thermal_config(self):
        """thermal_config samples s0 and k without a constraint."""
        config = thermal_config(THERMAL_BOUNDS)
        self.assertEqual(config["names"], ["s0", "k"])
        self.assertEqual(config["fixed_params"], {})
        self.assertNotIn("constraint", config)

    def test_desorption_config_attaches_s0_gt_d0(self):
        """desorption_config samples d0 and attaches the s0 > d0 constraint."""
        config = desorption_config({**THERMAL_BOUNDS, "d0": (1e-8, 1e-1)})
        self.assertEqual(config["names"], ["s0", "k", "d0"])
        self.assertIs(config["constraint"], constraint_s0_gt_d0)

    def test_plasma_config(self):
        """plasma_config samples s0, k and r."""
        config = plasma_config({**THERMAL_BOUNDS, "r": (1e-20, 1e-5)})
        self.assertEqual(config["names"], ["s0", "k", "r"])
        self.assertNotIn("constraint", config)

    def test_preset_missing_bounds_raise(self):
        """Presets need bounds for every sampled parameter."""
        with self.assertRaises(ValueError):
            desorption_config(THERMAL_BOUNDS)
        with self.assertRaises(ValueError):
            plasma_config(THERMAL_BOUNDS)


class TestPresetObservations(unittest.TestCase):
    """Tests for the observation factories in ``BAPAO.presets``."""

    def test_single_profile_observation(self):
        """single_profile_observation builds a plain ProfileObservation."""
        obs = single_profile_observation(list(FULL_XI), list(FULL_XI), SIGMA)
        self.assertIsInstance(obs, ProfileObservation)
        self.assertEqual(obs.xi_obs.shape, FULL_XI.shape)
        self.assertIsNone(obs.transform)
        self.assertIsNone(obs.predictor)

    def test_gaussian_observation(self):
        """gaussian_observation forwards all arguments."""
        transform = ScaleParameterTransform("k", 2.0)

        def predictor(model: object, params: dict[str, np.ndarray]) -> np.ndarray:
            """Predict s0 per walker.

            Args:
                model (object): Unused model.
                params (dict[str, np.ndarray]): Parameter batch.

            Returns:
                np.ndarray: The s0 values.
            """
            return params["s0"]

        obs = gaussian_observation(
            0.5, 0.05, predictor, transform=transform, name="gpc"
        )
        self.assertIsInstance(obs, GaussianObservation)
        self.assertEqual(float(obs.observed), 0.5)
        self.assertEqual(float(obs.sigma), 0.05)
        self.assertIs(obs.predictor, predictor)
        self.assertIs(obs.transform, transform)
        self.assertEqual(obs.name, "gpc")

    def test_paired_profiles_scale_k_by_dose_ratio(self):
        """The second paired observation evaluates the model at k * dose_ratio."""
        dose_ratio = 2.0
        params = make_params(4)
        theta1 = FakeModel.predict(FULL_XI, [2.0], [1.0])[0]
        theta2 = FakeModel.predict(FULL_XI, [2.0], [dose_ratio])[0]
        first, second = paired_profile_observations(
            xi_obs=FULL_XI,
            profiles_obs=[theta1, theta2],
            sigma_profiles=SIGMA,
            dose_ratio=dose_ratio,
        )

        self.assertIsNone(first.transform)
        self.assertEqual(second.transform, ScaleParameterTransform("k", dose_ratio))
        self.assertEqual(second.name, "paired_profile_scaled_dose")

        model = FakeModel()
        pred1 = FakeModel.predict(FULL_XI, params["s0"], params["k"])
        pred2 = FakeModel.predict(FULL_XI, params["s0"], dose_ratio * params["k"])
        np.testing.assert_allclose(
            first.log_likelihood_vectorized(model, params),
            gaussian_loglike(pred1, theta1, SIGMA),
        )
        np.testing.assert_allclose(
            second.log_likelihood_vectorized(model, params),
            gaussian_loglike(pred2, theta2, SIGMA),
        )

    def test_paired_profiles_accept_separate_grids_and_sigmas(self):
        """Tuples of xi grids and sigmas are split across the two observations."""
        xi_1 = np.linspace(0.0, 1.0, 5)
        xi_2 = np.linspace(0.0, 1.0, 7)
        first, second = paired_profile_observations(
            xi_obs=(xi_1, xi_2),
            profiles_obs=[np.zeros(5), np.zeros(7)],
            sigma_profiles=(0.01, 0.02),
            dose_ratio=0.5,
        )
        np.testing.assert_array_equal(first.xi_obs, xi_1)
        np.testing.assert_array_equal(second.xi_obs, xi_2)
        self.assertEqual(float(first.theta_sigma), 0.01)
        self.assertEqual(float(second.theta_sigma), 0.02)
        self.assertEqual(second.transform.factor, 0.5)


if __name__ == "__main__":
    unittest.main()
