"""Unit tests for the MCMC engine in BAPAO.mcmc.

A cheap analytic double-exponential model stands in for the neural network surrogate,
so these tests exercise the sampling machinery without evaluating TensorFlow models.
"""

import contextlib
import io
import time
import unittest
from collections.abc import Callable, Mapping
from unittest.mock import patch

import numpy as np

from BAPAO import uncertainty
from BAPAO.likelihoods import GaussianObservation, ProfileObservation
from BAPAO.mcmc import (
    _build_initial_positions,
    compute_bic,
    log_posterior_vectorized,
    log_prior_vectorized,
    observation_count,
    resolve_parameter_batch,
    run_mcmc,
    unpack_theta,
)
from BAPAO.parameters import S0_SLOPE_FACTOR
from BAPAO.presets import make_config, single_profile_observation
from BAPAO.priors import GaussianPrior

RANDOM_STATE = 42
ASPECT_RATIO = 1000.0
BOUNDS = {"s0": (1e-6, 1e-1), "k": (1e-2, 1e1)}
TRUE_S0 = 2e-3
TRUE_K = 0.5
NOISE_SIGMA = 0.01
N_XI = 60

SMALL_NWALKERS = 16
SMALL_NSTEPS = 60
RECOVERY_NWALKERS = 32
RECOVERY_NSTEPS = 800
RECOVERY_MAX_SECONDS = 10.0
MAP_RELATIVE_TOLERANCE = 0.15
POSTERIOR_STD_TOLERANCE = 3.0

RESULT_KEYS = {
    "samples",
    "samples_log",
    "logp",
    "loglike",
    "parameter_names",
    "all_parameter_names",
    "map",
    "map_log",
    "mle",
    "mle_log",
    "max_loglike",
    "bic",
    "n_parameters",
    "n_observations",
    "sampler",
    "thin",
    "acceptance_fraction",
    "fixed_params",
    "runtime_seconds",
    "posterior_std",
    "posterior_std_log",
    "uncertainty_scale",
    "posterior_std_scaled",
    "posterior_std_log_scaled",
    "prior",
}


def thermal_double_exponential(
    xi: np.ndarray, s0: np.ndarray, k: np.ndarray
) -> np.ndarray:
    """Evaluate the thermal ALD double-exponential profile for a batch of walkers.

    Args:
        xi (np.ndarray): Normalised depths, shape (n,).
        s0 (np.ndarray): Sticking probabilities, shape (n_walkers,).
        k (np.ndarray): Dimensionless doses, shape (n_walkers,).

    Returns:
        np.ndarray: Coverage profiles of shape (n_walkers, n).
    """
    s0 = np.atleast_1d(np.asarray(s0, dtype=float)).reshape(-1, 1)
    k = np.atleast_1d(np.asarray(k, dtype=float)).reshape(-1, 1)
    amplitude = 0.75 * ASPECT_RATIO**2 * s0 * k
    slope = ASPECT_RATIO * np.sqrt(0.75 * S0_SLOPE_FACTOR * s0)
    return 1.0 - np.exp(-amplitude * np.exp(-slope * xi[np.newaxis, :]))


class FakeThermalModel:
    """Analytic surrogate stand-in that follows the SurrogateModel.evaluate contract."""

    def __init__(self):
        """Initialise the evaluation counter."""
        self.rows_evaluated = 0

    def evaluate(
        self, xi: np.ndarray, **params: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate the profile and count the walker rows evaluated.

        Args:
            xi (np.ndarray): Normalised depths.
            **params (np.ndarray): Parameter arrays; only 's0' and 'k' are used.

        Returns:
            tuple[np.ndarray, np.ndarray]: The evaluation depths and the predicted
                coverage, shape (n,) for one walker and (n_walkers, n) otherwise.
        """
        xi = np.atleast_1d(np.asarray(xi, dtype=float))
        theta = thermal_double_exponential(xi, params["s0"], params["k"])
        self.rows_evaluated += theta.shape[0]
        if theta.shape[0] == 1:
            return xi, theta[0]
        return xi, theta


class RecordingTerm:
    """Likelihood term that returns -1.0 per walker and records the batch sizes."""

    def __init__(self, n_observations: int = 1):
        """Initialise the recorder.

        Args:
            n_observations (int): Value reported by num_observations.
        """
        self.batch_sizes: list[int] = []
        self._n_observations = n_observations

    @property
    def num_observations(self) -> int:
        """Return the configured number of observations.

        Returns:
            int: The number of observations given at construction.
        """
        return self._n_observations

    def log_likelihood_vectorized(
        self, model: object, params: Mapping[str, np.ndarray]
    ) -> np.ndarray:
        """Record the batch size and return a constant log-likelihood.

        Args:
            model (object): Ignored.
            params (Mapping[str, np.ndarray]): Parameter batch.

        Returns:
            np.ndarray: Array of -1.0 values, one per walker.
        """
        n_rows = len(next(iter(params.values())))
        self.batch_sizes.append(n_rows)
        return np.full(n_rows, -1.0)


class RecordingPrior:
    """Prior that wraps GaussianPrior and records which rows it was evaluated on."""

    def __init__(self, prior: GaussianPrior):
        """Store the wrapped prior.

        Args:
            prior (GaussianPrior): Prior whose values are returned.
        """
        self.prior = prior
        self.received: list[dict[str, np.ndarray]] = []

    def log_prior_vectorized(self, params: dict[str, np.ndarray]) -> np.ndarray:
        """Record the parameters and delegate to the wrapped prior.

        Args:
            params (dict[str, np.ndarray]): Parameter batch.

        Returns:
            np.ndarray: Log-prior values from the wrapped prior.
        """
        self.received.append({name: np.array(value) for name, value in params.items()})
        return self.prior.log_prior_vectorized(params)

    def summary(self) -> dict[str, object]:
        """Return the wrapped prior's summary.

        Returns:
            dict[str, object]: The summary of the wrapped prior.
        """
        return self.prior.summary()


def make_synthetic_profile(seed: int = RANDOM_STATE) -> tuple[np.ndarray, np.ndarray]:
    """Generate a noisy synthetic profile from the analytic model at the truth.

    Args:
        seed (int): Seed for the noise generator.

    Returns:
        tuple[np.ndarray, np.ndarray]: The depths and the noisy observed coverage.
    """
    rng = np.random.default_rng(seed)
    xi = np.linspace(0.0, 1.0, N_XI)
    theta = thermal_double_exponential(xi, TRUE_S0, TRUE_K)[0]
    return xi, theta + rng.normal(0.0, NOISE_SIGMA, size=xi.size)


def run_quietly(
    random_state: int | np.random.Generator = RANDOM_STATE, **kwargs: object
) -> dict[str, object]:
    """Run run_mcmc with a given random_state and its console output suppressed.

    Args:
        random_state (int | np.random.Generator): Seed or generator forwarded to
            run_mcmc.
        **kwargs (object): Forwarded to run_mcmc.

    Returns:
        dict[str, object]: The run_mcmc results dictionary.
    """
    # tqdm writes to stderr; the uncalibrated-lambda note goes to stdout
    with (
        contextlib.redirect_stderr(io.StringIO()),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        return run_mcmc(random_state=random_state, **kwargs)


def thermal_config(
    constraint: Callable[[dict[str, float]], bool] | None = None,
) -> dict[str, object]:
    """Build the standard (s0, k) config used throughout these tests.

    Args:
        constraint (Callable[[dict[str, float]], bool] | None): Optional physical
            constraint.

    Returns:
        dict[str, object]: A validated config dictionary.
    """
    return make_config(names=["s0", "k"], bounds=BOUNDS, constraint=constraint)


class TestParameterUnpacking(unittest.TestCase):
    """Tests for unpack_theta and resolve_parameter_batch."""

    def test_unpack_theta_converts_from_log10(self):
        """Columns are mapped to names and raised to the power of ten."""
        theta = np.array([[-3.0, 0.0], [-2.0, 1.0]])
        unpacked = unpack_theta(theta, ["s0", "k"])
        np.testing.assert_allclose(unpacked["s0"], [1e-3, 1e-2])
        np.testing.assert_allclose(unpacked["k"], [1.0, 10.0])

    def test_resolve_without_fixed_params(self):
        """Only the active parameters are returned when nothing is fixed."""
        resolved = resolve_parameter_batch(np.array([[-3.0, 0.0]]), thermal_config())
        self.assertEqual(set(resolved), {"s0", "k"})
        np.testing.assert_allclose(resolved["s0"], [1e-3])

    def test_resolve_broadcasts_scalar_fixed_param(self):
        """A scalar fixed parameter is repeated for every walker."""
        config = make_config(
            names=["s0", "k"], bounds=BOUNDS, fixed_params={"d0": 1e-4}
        )
        theta = np.zeros((3, 2))
        resolved = resolve_parameter_batch(theta, config)
        np.testing.assert_allclose(resolved["d0"], np.full(3, 1e-4))

    def test_resolve_keeps_per_walker_fixed_param(self):
        """A fixed parameter with one value per walker is passed through unchanged."""
        values = [1e-4, 2e-4, 3e-4]
        config = make_config(
            names=["s0", "k"], bounds=BOUNDS, fixed_params={"d0": values}
        )
        resolved = resolve_parameter_batch(np.zeros((3, 2)), config)
        np.testing.assert_allclose(resolved["d0"], values)

    def test_resolve_rejects_mismatched_fixed_param_length(self):
        """A fixed parameter of length neither 1 nor n_walkers raises ValueError."""
        config = make_config(
            names=["s0", "k"], bounds=BOUNDS, fixed_params={"d0": [1e-4, 2e-4]}
        )
        with self.assertRaises(ValueError):
            resolve_parameter_batch(np.zeros((3, 2)), config)


class TestLogPrior(unittest.TestCase):
    """Tests for log_prior_vectorized."""

    def setUp(self):
        """Build a batch with two rows inside the bounds and two outside."""
        self.config = thermal_config()
        self.theta = np.array(
            [
                [np.log10(TRUE_S0), np.log10(TRUE_K)],
                [-5.0, 0.5],
                [0.0, 0.0],  # s0 = 1 is above the upper bound
                [-3.0, -3.0],  # k = 1e-3 is below the lower bound
            ]
        )

    def test_uniform_prior_inside_and_outside_bounds(self):
        """The flat prior is 0 inside the log10 box and -inf outside."""
        lp = log_prior_vectorized(self.theta, self.config)
        np.testing.assert_array_equal(lp, [0.0, 0.0, -np.inf, -np.inf])

    def test_bounds_are_inclusive(self):
        """Points exactly on the bounds are accepted."""
        theta = np.log10(
            [[BOUNDS["s0"][0], BOUNDS["k"][1]], [BOUNDS["s0"][1], BOUNDS["k"][0]]]
        )
        np.testing.assert_array_equal(
            log_prior_vectorized(theta, self.config), [0.0, 0.0]
        )

    def test_constraint_rejects_rows(self):
        """Rows violating the configured constraint receive -inf."""
        config = thermal_config(constraint=lambda params: params["s0"] > 1e-4)
        lp = log_prior_vectorized(self.theta[:2], config)
        np.testing.assert_array_equal(lp, [0.0, -np.inf])

    def test_constraint_sees_fixed_params(self):
        """The constraint callable receives fixed parameters alongside active ones."""
        seen: list[dict[str, float]] = []

        def constraint(params: dict[str, float]) -> bool:
            """Record the parameters and accept everything.

            Args:
                params (dict[str, float]): Active and fixed parameters of one walker.

            Returns:
                bool: Always True.
            """
            seen.append(params)
            return True

        config = make_config(
            names=["s0", "k"],
            bounds=BOUNDS,
            fixed_params={"d0": 1e-5},
            constraint=constraint,
        )
        log_prior_vectorized(self.theta[:1], config)
        self.assertEqual(set(seen[0]), {"s0", "k", "d0"})
        self.assertAlmostEqual(seen[0]["d0"], 1e-5)

    def test_gaussian_prior_added_only_for_valid_rows(self):
        """The informative prior is added to valid rows and skips the invalid ones."""
        gaussian = GaussianPrior(means={"s0": TRUE_S0}, sigmas={"s0": 0.2 * TRUE_S0})
        recorder = RecordingPrior(gaussian)
        lp = log_prior_vectorized(self.theta, self.config, prior=recorder)

        expected = gaussian.log_prior_vectorized(
            unpack_theta(self.theta[:2], ["s0", "k"])
        )
        np.testing.assert_allclose(lp[:2], expected)
        self.assertTrue(np.all(np.isneginf(lp[2:])))
        self.assertEqual(len(recorder.received), 1)
        self.assertEqual(recorder.received[0]["s0"].shape, (2,))

    def test_prior_skipped_when_no_rows_valid(self):
        """The informative prior is not called when every row is out of bounds."""
        recorder = RecordingPrior(
            GaussianPrior(means={"s0": TRUE_S0}, sigmas={"s0": 1e-3})
        )
        lp = log_prior_vectorized(self.theta[2:], self.config, prior=recorder)
        self.assertTrue(np.all(np.isneginf(lp)))
        self.assertEqual(recorder.received, [])


class TestLogPosterior(unittest.TestCase):
    """Tests for log_posterior_vectorized."""

    def test_posterior_is_prior_plus_likelihood(self):
        """For valid rows the posterior is the prior plus the profile log-likelihood."""
        xi, theta_obs = make_synthetic_profile()
        observation = single_profile_observation(xi, theta_obs, NOISE_SIGMA)
        model = FakeThermalModel()
        config = thermal_config()
        prior = GaussianPrior(means={"s0": TRUE_S0}, sigmas={"s0": 0.2 * TRUE_S0})
        theta = np.array([[np.log10(TRUE_S0), np.log10(TRUE_K)], [-2.5, -0.5]])

        posterior = log_posterior_vectorized(
            theta, config, model, [observation], prior=prior
        )
        expected = log_prior_vectorized(
            theta, config, prior=prior
        ) + observation.log_likelihood_vectorized(
            model, unpack_theta(theta, ["s0", "k"])
        )
        np.testing.assert_allclose(posterior, expected)
        # the truth should be far more probable than a displaced point
        self.assertGreater(posterior[0], posterior[1])

    def test_invalid_rows_skip_likelihood(self):
        """Rows with -inf prior stay -inf and are never passed to the likelihood."""
        term = RecordingTerm()
        theta = np.array([[-3.0, 0.0], [0.0, 0.0], [-2.0, -1.0]])
        posterior = log_posterior_vectorized(theta, thermal_config(), None, [term])
        np.testing.assert_array_equal(posterior, [-1.0, -np.inf, -1.0])
        self.assertEqual(term.batch_sizes, [2])

    def test_all_invalid_rows_never_call_likelihood(self):
        """When every row is out of bounds the likelihood is not evaluated."""
        term = RecordingTerm()
        posterior = log_posterior_vectorized(
            np.zeros((3, 2)), thermal_config(), None, [term]
        )
        self.assertTrue(np.all(np.isneginf(posterior)))
        self.assertEqual(term.batch_sizes, [])

    def test_term_with_wrong_shape_raises(self):
        """A term returning one value for the whole batch is rejected, not broadcast."""

        class LumpingTerm(RecordingTerm):
            """Likelihood term that returns a single value for all walkers."""

            def log_likelihood_vectorized(
                self, model: object, params: Mapping[str, np.ndarray]
            ) -> np.ndarray:
                """Return a shape (1,) log-likelihood.

                Args:
                    model (object): Ignored.
                    params (Mapping[str, np.ndarray]): Parameter batch.

                Returns:
                    np.ndarray: Array holding one value.
                """
                return np.array([-1.0])

        theta = np.array([[-3.0, 0.0], [-2.0, -1.0]])
        with self.assertRaisesRegex(ValueError, "returned shape"):
            log_posterior_vectorized(theta, thermal_config(), None, [LumpingTerm()])


class TestBicAndObservationCount(unittest.TestCase):
    """Tests for compute_bic and observation_count."""

    def test_bic_formula(self):
        """BIC equals k ln(n) - 2 ln(L)."""
        self.assertAlmostEqual(compute_bic(-10.0, 2, 50), 2 * np.log(50) + 20.0)
        self.assertIsInstance(compute_bic(-10.0, 2, 50), float)

    def test_bic_none_cases(self):
        """BIC is None without observations or with a non-finite likelihood."""
        self.assertIsNone(compute_bic(-10.0, 2, 0))
        self.assertIsNone(compute_bic(-10.0, 2, -1))
        self.assertIsNone(compute_bic(-np.inf, 2, 10))
        self.assertIsNone(compute_bic(np.nan, 2, 10))

    def test_observation_count_sums_terms(self):
        """Profile points and scalar Gaussian observations are summed."""
        observations = [
            ProfileObservation(np.linspace(0, 1, 10), np.zeros(10), 0.1),
            ProfileObservation(np.linspace(0, 1, 15), np.zeros(15), 0.1),
            GaussianObservation(
                observed=1.0, sigma=0.1, predictor=lambda model, params: 1.0
            ),
        ]
        self.assertEqual(observation_count(observations), 26)

    def test_observation_count_empty(self):
        """An empty observation list counts zero points."""
        self.assertEqual(observation_count([]), 0)


class TestInitialPositions(unittest.TestCase):
    """Tests for the private _build_initial_positions helper."""

    def test_positions_inside_bounds(self):
        """All initial positions lie inside the log10 bounds with the expected shape."""
        p0 = _build_initial_positions(
            thermal_config(), 64, random_state=np.random.default_rng(RANDOM_STATE)
        )
        self.assertEqual(p0.shape, (64, 2))
        for index, name in enumerate(["s0", "k"]):
            lo, hi = np.log10(BOUNDS[name])
            self.assertTrue(np.all((p0[:, index] >= lo) & (p0[:, index] <= hi)))

    def test_positions_respect_constraint(self):
        """Walkers violating the constraint are redrawn until every walker is valid."""
        # the default k centre is ~0.32, so roughly half the first draw is rejected
        config = thermal_config(constraint=lambda params: params["k"] < 0.3)
        p0 = _build_initial_positions(
            config, 64, random_state=np.random.default_rng(RANDOM_STATE)
        )
        self.assertTrue(np.all(10 ** p0[:, 1] < 0.3))

    def test_impossible_constraint_raises(self):
        """An unsatisfiable constraint raises RuntimeError instead of looping on."""
        config = thermal_config(constraint=lambda params: False)
        with self.assertRaises(RuntimeError):
            _build_initial_positions(
                config, 4, random_state=np.random.default_rng(RANDOM_STATE)
            )

    def test_positions_reproducible(self):
        """Identically seeded generators give identical positions."""
        first = _build_initial_positions(
            thermal_config(), 16, random_state=np.random.default_rng(RANDOM_STATE)
        )
        second = _build_initial_positions(
            thermal_config(), 16, random_state=np.random.default_rng(RANDOM_STATE)
        )
        np.testing.assert_array_equal(first, second)

    def test_positions_honour_initial_estimates(self):
        """Walkers cluster around the given initial estimates with the given spreads."""
        p0 = _build_initial_positions(
            thermal_config(),
            200,
            initial_estimates={"s0": TRUE_S0, "k": TRUE_K},
            initial_spreads={"s0": 0.01, "k": 0.02},
            random_state=np.random.default_rng(RANDOM_STATE),
        )
        np.testing.assert_allclose(
            p0.mean(axis=0), np.log10([TRUE_S0, TRUE_K]), atol=0.01
        )
        np.testing.assert_allclose(p0.std(axis=0), [0.01, 0.02], rtol=0.2)


class TestRunMcmc(unittest.TestCase):
    """Tests for the run_mcmc entry point using short chains."""

    @classmethod
    def setUpClass(cls):
        """Generate the synthetic profile and a reference run shared by the tests."""
        cls.xi, cls.theta_obs = make_synthetic_profile()
        cls.config = thermal_config()
        cls.results = run_quietly(
            model=FakeThermalModel(),
            config=cls.config,
            xi_obs=cls.xi,
            theta_obs=cls.theta_obs,
            theta_sigma=NOISE_SIGMA,
            nwalkers=SMALL_NWALKERS,
            nsteps=SMALL_NSTEPS,
        )

    def test_result_keys(self):
        """The results dictionary exposes every documented key."""
        self.assertTrue(RESULT_KEYS.issubset(self.results))

    def test_result_shapes_and_consistency(self):
        """Arrays have consistent shapes and summary values agree with the samples."""
        results = self.results
        n_samples = results["samples"].shape[0]
        self.assertGreater(n_samples, 0)
        self.assertEqual(n_samples % SMALL_NWALKERS, 0)
        self.assertEqual(results["samples"].shape, (n_samples, 2))
        self.assertEqual(results["samples_log"].shape, (n_samples, 2))
        self.assertEqual(results["logp"].shape, (n_samples,))
        self.assertEqual(results["loglike"].shape, (n_samples,))
        self.assertEqual(results["map"].shape, (2,))
        self.assertEqual(results["mle"].shape, (2,))
        self.assertEqual(results["posterior_std_log"].shape, (2,))
        np.testing.assert_allclose(
            results["posterior_std"], results["samples"].std(axis=0)
        )
        np.testing.assert_allclose(
            results["posterior_std_log"], results["samples_log"].std(axis=0)
        )
        # (s0, k) has a calibrated lambda, applied in sampling order
        table = uncertainty.UNCERTAINTY_SCALES[("k", "s0")]
        expected_scale = [table["s0"], table["k"]]
        np.testing.assert_array_equal(results["uncertainty_scale"], expected_scale)
        np.testing.assert_allclose(
            results["posterior_std_scaled"], results["posterior_std"] * expected_scale
        )
        self.assertEqual(
            results["sampler"].get_chain().shape, (SMALL_NSTEPS, SMALL_NWALKERS, 2)
        )

        np.testing.assert_allclose(results["samples"], 10 ** results["samples_log"])
        np.testing.assert_allclose(
            results["map"], results["samples"][np.argmax(results["logp"])]
        )
        np.testing.assert_allclose(
            results["mle"], results["samples"][np.argmax(results["loglike"])]
        )
        self.assertAlmostEqual(
            results["max_loglike"], float(np.max(results["loglike"]))
        )
        self.assertAlmostEqual(
            results["bic"], compute_bic(results["max_loglike"], 2, N_XI)
        )
        # with a flat prior the posterior and likelihood coincide inside the bounds
        np.testing.assert_allclose(results["logp"], results["loglike"])

    def test_result_metadata(self):
        """Bookkeeping entries describe the run."""
        results = self.results
        self.assertEqual(results["parameter_names"], ["s0", "k"])
        self.assertEqual(results["all_parameter_names"], ["s0", "k"])
        self.assertEqual(results["n_parameters"], 2)
        self.assertEqual(results["n_observations"], N_XI)
        self.assertEqual(results["fixed_params"], {})
        self.assertGreaterEqual(results["thin"], 1)
        self.assertGreaterEqual(results["acceptance_fraction"], 0.0)
        self.assertLessEqual(results["acceptance_fraction"], 1.0)
        self.assertGreaterEqual(results["runtime_seconds"], 0.0)
        self.assertIsNone(results["prior"])

    def test_observations_list_matches_trio(self):
        """An observations list gives the same chain as the xi/theta/sigma trio."""
        results = run_quietly(
            model=FakeThermalModel(),
            config=self.config,
            observations=[
                single_profile_observation(self.xi, self.theta_obs, NOISE_SIGMA)
            ],
            nwalkers=SMALL_NWALKERS,
            nsteps=SMALL_NSTEPS,
        )
        np.testing.assert_array_equal(results["samples"], self.results["samples"])

    def test_observation_mapping_accepted(self):
        """A plain mapping with profile keys is accepted as an observation."""
        observation = {
            "xi_obs": self.xi,
            "theta_obs": self.theta_obs,
            "theta_sigma": NOISE_SIGMA,
        }
        results = run_quietly(
            model=FakeThermalModel(),
            config=self.config,
            observations=[observation],
            nwalkers=SMALL_NWALKERS,
            nsteps=SMALL_NSTEPS,
        )
        self.assertEqual(results["n_observations"], N_XI)

    def test_prior_is_reflected_in_logp(self):
        """With a Gaussian prior, logp - loglike equals the prior on the samples."""
        prior = GaussianPrior(means={"s0": TRUE_S0}, sigmas={"s0": 0.2 * TRUE_S0})
        results = run_quietly(
            model=FakeThermalModel(),
            config=self.config,
            xi_obs=self.xi,
            theta_obs=self.theta_obs,
            theta_sigma=NOISE_SIGMA,
            nwalkers=SMALL_NWALKERS,
            nsteps=SMALL_NSTEPS,
            prior=prior,
        )
        expected = prior.log_prior_vectorized(
            unpack_theta(results["samples_log"], ["s0", "k"])
        )
        np.testing.assert_allclose(
            results["logp"] - results["loglike"], expected, atol=1e-6
        )
        self.assertIs(results["prior"], prior)

    def test_fixed_params_reported(self):
        """Fixed parameters are echoed back and included in all_parameter_names."""
        config = make_config(
            names=["s0", "k"], bounds=BOUNDS, fixed_params={"d0": 1e-6}
        )
        results = run_quietly(
            model=FakeThermalModel(),
            config=config,
            xi_obs=self.xi,
            theta_obs=self.theta_obs,
            theta_sigma=NOISE_SIGMA,
            nwalkers=SMALL_NWALKERS,
            nsteps=10,
        )
        self.assertEqual(results["fixed_params"], {"d0": 1e-6})
        self.assertEqual(results["all_parameter_names"], ["s0", "k", "d0"])
        self.assertEqual(results["parameter_names"], ["s0", "k"])

    def test_init_theta_log_used(self):
        """A correctly shaped init_theta_log is accepted and the run starts from it."""
        p0 = np.tile(np.log10([TRUE_S0, TRUE_K]), (SMALL_NWALKERS, 1))
        p0 += np.random.default_rng(RANDOM_STATE).normal(0.0, 1e-4, p0.shape)
        results = run_quietly(
            model=FakeThermalModel(),
            config=self.config,
            xi_obs=self.xi,
            theta_obs=self.theta_obs,
            theta_sigma=NOISE_SIGMA,
            nwalkers=SMALL_NWALKERS,
            nsteps=5,
            burn_frac=0.0,
            init_theta_log=p0,
        )
        first_step = results["sampler"].get_chain()[0]
        # a single stretch move cannot carry walkers far from such a tight start
        np.testing.assert_allclose(first_step, p0, atol=0.01)

    def test_init_theta_log_shape_validated(self):
        """A wrongly shaped init_theta_log raises ValueError."""
        with self.assertRaises(ValueError):
            run_quietly(
                model=FakeThermalModel(),
                config=self.config,
                xi_obs=self.xi,
                theta_obs=self.theta_obs,
                theta_sigma=NOISE_SIGMA,
                nwalkers=SMALL_NWALKERS,
                nsteps=5,
                init_theta_log=np.zeros((SMALL_NWALKERS, 3)),
            )

    def test_uncertainty_scale_multiplies_std(self):
        """An explicit lambda scales the reported standard deviations per parameter."""
        results = run_quietly(
            model=FakeThermalModel(),
            config=self.config,
            xi_obs=self.xi,
            theta_obs=self.theta_obs,
            theta_sigma=NOISE_SIGMA,
            nwalkers=SMALL_NWALKERS,
            nsteps=SMALL_NSTEPS,
            uncertainty_scale={"s0": 2.5},
        )
        np.testing.assert_array_equal(results["uncertainty_scale"], [2.5, 1.0])
        np.testing.assert_allclose(
            results["posterior_std_scaled"], results["posterior_std"] * [2.5, 1.0]
        )
        np.testing.assert_allclose(
            results["posterior_std_log_scaled"],
            results["posterior_std_log"] * [2.5, 1.0],
        )

    def test_uncalibrated_run_prints_note(self):
        """Without a calibration, run_mcmc says that the std is unscaled."""
        stdout = io.StringIO()
        with (
            patch.dict(uncertainty.UNCERTAINTY_SCALES, clear=True),
            contextlib.redirect_stderr(io.StringIO()),
            contextlib.redirect_stdout(stdout),
        ):
            run_mcmc(
                model=FakeThermalModel(),
                config=self.config,
                xi_obs=self.xi,
                theta_obs=self.theta_obs,
                theta_sigma=NOISE_SIGMA,
                nwalkers=SMALL_NWALKERS,
                nsteps=5,
                random_state=RANDOM_STATE,
            )
        self.assertIn("No uncertainty scale calibrated", stdout.getvalue())

    def test_unidentifiable_combination_prints_note(self):
        """A combination the paper found unidentifiable is flagged and not scaled."""
        config = make_config(
            names=["s0", "k"], bounds=BOUNDS, fixed_params={"r": 1e-3, "d0": 1e-6}
        )
        stdout = io.StringIO()
        with (
            contextlib.redirect_stderr(io.StringIO()),
            contextlib.redirect_stdout(stdout),
        ):
            results = run_mcmc(
                model=FakeThermalModel(),
                config=config,
                xi_obs=self.xi,
                theta_obs=self.theta_obs,
                theta_sigma=NOISE_SIGMA,
                nwalkers=SMALL_NWALKERS,
                nsteps=5,
                random_state=RANDOM_STATE,
            )
        self.assertIn("is unidentifiable", stdout.getvalue())
        self.assertIn("No uncertainty scale calibrated", stdout.getvalue())
        np.testing.assert_array_equal(results["uncertainty_scale"], [1.0, 1.0])

    def test_bad_uncertainty_scale_fails_before_sampling(self):
        """A lambda for a parameter that is not sampled raises before any step."""
        model = FakeThermalModel()
        with self.assertRaises(ValueError):
            run_quietly(
                model=model,
                config=self.config,
                xi_obs=self.xi,
                theta_obs=self.theta_obs,
                theta_sigma=NOISE_SIGMA,
                nwalkers=SMALL_NWALKERS,
                nsteps=SMALL_NSTEPS,
                uncertainty_scale={"r": 2.0},
            )
        self.assertEqual(model.rows_evaluated, 0)

    def test_missing_observations_raise(self):
        """Neither observations nor the full trio raises ValueError."""
        with self.assertRaises(ValueError):
            run_mcmc(model=FakeThermalModel(), config=self.config, nwalkers=4, nsteps=2)
        with self.assertRaises(ValueError):
            run_mcmc(
                model=FakeThermalModel(),
                config=self.config,
                xi_obs=self.xi,
                theta_obs=self.theta_obs,
                nwalkers=4,
                nsteps=2,
            )

    def test_no_free_parameters_raise(self):
        """A config with every parameter fixed raises ValueError."""
        config = make_config(
            names=[], bounds={}, fixed_params={"s0": TRUE_S0, "k": TRUE_K}
        )
        with self.assertRaises(ValueError):
            run_mcmc(
                model=FakeThermalModel(),
                config=config,
                xi_obs=self.xi,
                theta_obs=self.theta_obs,
                theta_sigma=NOISE_SIGMA,
                nwalkers=4,
                nsteps=2,
            )


class TestDeterminism(unittest.TestCase):
    """Reproducibility of run_mcmc from random_state alone."""

    def run_short(
        self, random_state: int | np.random.Generator, global_seed: int = 0
    ) -> dict[str, object]:
        """Run a short chain on the synthetic profile.

        Args:
            random_state (int | np.random.Generator): Seed or generator passed to
                run_mcmc.
            global_seed (int): Seed for the global numpy RNG, which must not
                influence the chain.

        Returns:
            dict[str, object]: The run_mcmc results dictionary.
        """
        xi, theta_obs = make_synthetic_profile()
        np.random.seed(global_seed)
        return run_quietly(
            random_state=random_state,
            model=FakeThermalModel(),
            config=thermal_config(),
            xi_obs=xi,
            theta_obs=theta_obs,
            theta_sigma=NOISE_SIGMA,
            nwalkers=SMALL_NWALKERS,
            nsteps=SMALL_NSTEPS,
        )

    def test_same_seed_gives_identical_chains(self):
        """Equal integer seeds give bit-identical samples and log-probabilities."""
        first = self.run_short(RANDOM_STATE)
        second = self.run_short(RANDOM_STATE)
        np.testing.assert_array_equal(first["samples"], second["samples"])
        np.testing.assert_array_equal(first["logp"], second["logp"])
        np.testing.assert_array_equal(
            first["sampler"].get_chain(), second["sampler"].get_chain()
        )

    def test_global_rng_does_not_affect_chain(self):
        """The global numpy seed is irrelevant once random_state is given."""
        first = self.run_short(RANDOM_STATE, global_seed=1)
        second = self.run_short(RANDOM_STATE, global_seed=2)
        np.testing.assert_array_equal(first["samples"], second["samples"])

    def test_int_seed_matches_generator(self):
        """An int seed behaves exactly like np.random.default_rng(seed)."""
        from_int = self.run_short(RANDOM_STATE)
        from_generator = self.run_short(np.random.default_rng(RANDOM_STATE))
        np.testing.assert_array_equal(from_int["samples"], from_generator["samples"])

    def test_different_seeds_give_different_chains(self):
        """Different seeds explore differently, so random_state is really used."""
        first = self.run_short(RANDOM_STATE)
        second = self.run_short(RANDOM_STATE + 1)
        self.assertFalse(np.array_equal(first["samples"], second["samples"]))

    def test_emcee_moves_are_seeded(self):
        """From one start, other seeds diverge: emcee's moves follow random_state."""
        xi, theta_obs = make_synthetic_profile()
        p0 = _build_initial_positions(
            thermal_config(),
            SMALL_NWALKERS,
            random_state=np.random.default_rng(RANDOM_STATE),
        )
        common = {
            "model": FakeThermalModel(),
            "config": thermal_config(),
            "xi_obs": xi,
            "theta_obs": theta_obs,
            "theta_sigma": NOISE_SIGMA,
            "nwalkers": SMALL_NWALKERS,
            "nsteps": SMALL_NSTEPS,
            "init_theta_log": p0,
        }
        np.testing.assert_array_equal(
            run_quietly(random_state=1, **common)["samples"],
            run_quietly(random_state=1, **common)["samples"],
        )
        self.assertFalse(
            np.array_equal(
                run_quietly(random_state=1, **common)["samples"],
                run_quietly(random_state=2, **common)["samples"],
            )
        )

    def test_global_rng_state_untouched(self):
        """A seeded run neither reads nor advances the global numpy RNG."""
        np.random.seed(RANDOM_STATE)
        expected_next = np.random.random()
        np.random.seed(RANDOM_STATE)
        self.run_short(RANDOM_STATE + 7, global_seed=RANDOM_STATE)
        self.assertEqual(np.random.random(), expected_next)


class TestSyntheticRecovery(unittest.TestCase):
    """End-to-end parameter recovery on data generated from the analytic model."""

    def test_recovers_true_parameters(self):
        """MAP and posterior recover s0 and k from a noisy synthetic profile."""
        xi, theta_obs = make_synthetic_profile()
        start = time.perf_counter()
        results = run_quietly(
            model=FakeThermalModel(),
            config=thermal_config(),
            xi_obs=xi,
            theta_obs=theta_obs,
            theta_sigma=NOISE_SIGMA,
            nwalkers=RECOVERY_NWALKERS,
            nsteps=RECOVERY_NSTEPS,
        )
        elapsed = time.perf_counter() - start
        self.assertLess(elapsed, RECOVERY_MAX_SECONDS)

        map_s0, map_k = results["map"]
        self.assertAlmostEqual(map_s0 / TRUE_S0, 1.0, delta=MAP_RELATIVE_TOLERANCE)
        self.assertAlmostEqual(map_k / TRUE_K, 1.0, delta=MAP_RELATIVE_TOLERANCE)

        truth_log = np.log10([TRUE_S0, TRUE_K])
        posterior_mean = results["samples_log"].mean(axis=0)
        posterior_std = results["posterior_std_log"]
        self.assertTrue(np.all(posterior_std > 0))
        np.testing.assert_array_less(
            np.abs(posterior_mean - truth_log), POSTERIOR_STD_TOLERANCE * posterior_std
        )
        self.assertTrue(np.isfinite(results["bic"]))


if __name__ == "__main__":
    unittest.main()
