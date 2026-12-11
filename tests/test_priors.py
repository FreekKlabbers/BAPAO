"""Unit tests for the prior terms in ``BAPAO.priors``."""

import unittest

import numpy as np
from scipy.stats import norm

from BAPAO.priors import DoubleExpPrior, GaussianPrior, UniformPrior, coerce_prior_term

RANDOM_STATE = 42
N_WALKERS = 8


def make_batch(rng: np.random.Generator, names: list[str]) -> dict[str, np.ndarray]:
    """Draw a random positive parameter batch.

    Args:
        rng: Random generator used to draw the values.
        names: Parameter names to include.

    Returns:
        Mapping of parameter name to an array of shape (N_WALKERS,).
    """
    return {name: rng.uniform(1e-3, 1.0, N_WALKERS) for name in names}


class TestUniformPrior(unittest.TestCase):
    """Tests for ``UniformPrior``."""

    def test_returns_zeros_with_walker_length(self):
        """The flat prior contributes zero for every walker."""
        rng = np.random.default_rng(RANDOM_STATE)
        result = UniformPrior().log_prior_vectorized(make_batch(rng, ["s0", "k"]))
        np.testing.assert_array_equal(result, np.zeros(N_WALKERS))

    def test_ignores_parameter_values(self):
        """Values far outside any plausible range still give zero."""
        params = {"s0": np.array([-1e9, 0.0, 1e9])}
        np.testing.assert_array_equal(UniformPrior().log_prior_vectorized(params), np.zeros(3))

    def test_summary(self):
        """The summary identifies the prior kind."""
        self.assertEqual(UniformPrior().summary(), {"kind": "uniform"})


class TestGaussianPrior(unittest.TestCase):
    """Tests for ``GaussianPrior``."""

    def setUp(self):
        """Create a reproducible parameter batch."""
        self.rng = np.random.default_rng(RANDOM_STATE)
        self.params = make_batch(self.rng, ["s0", "k", "d0"])

    def test_single_parameter_matches_scipy(self):
        """A one-parameter prior equals the normal log-density."""
        prior = GaussianPrior(means={"s0": 0.3}, sigmas={"s0": 0.05})
        expected = norm.logpdf(self.params["s0"], loc=0.3, scale=0.05)
        np.testing.assert_allclose(prior.log_prior_vectorized(self.params), expected)

    def test_multiple_parameters_sum_log_densities(self):
        """Independent priors add in log space."""
        means = {"s0": 0.3, "k": 0.6}
        sigmas = {"s0": 0.05, "k": 0.2}
        prior = GaussianPrior(means=means, sigmas=sigmas)
        expected = sum(norm.logpdf(self.params[n], loc=means[n], scale=sigmas[n]) for n in means)
        np.testing.assert_allclose(prior.log_prior_vectorized(self.params), expected)

    def test_ignores_parameters_not_in_batch(self):
        """Priors on absent parameters contribute nothing."""
        prior = GaussianPrior(means={"s0": 0.3, "r": 1e-4}, sigmas={"s0": 0.05, "r": 1e-5})
        expected = norm.logpdf(self.params["s0"], loc=0.3, scale=0.05)
        np.testing.assert_allclose(prior.log_prior_vectorized(self.params), expected)

    def test_only_absent_parameters_gives_zeros(self):
        """If no prior parameter is present the result is all zeros."""
        prior = GaussianPrior(means={"r": 1e-4}, sigmas={"r": 1e-5})
        np.testing.assert_array_equal(prior.log_prior_vectorized(self.params), np.zeros(N_WALKERS))

    def test_peak_is_at_mean(self):
        """The log-density is highest at the mean."""
        prior = GaussianPrior(means={"s0": 0.5}, sigmas={"s0": 0.1})
        values = prior.log_prior_vectorized({"s0": np.array([0.3, 0.5, 0.7])})
        self.assertEqual(int(np.argmax(values)), 1)
        self.assertAlmostEqual(values[0], values[2])

    def test_mismatched_keys_raise(self):
        """means and sigmas must share the same names."""
        with self.assertRaisesRegex(ValueError, "identical parameter names"):
            GaussianPrior(means={"s0": 0.1}, sigmas={"k": 0.1})
        with self.assertRaises(ValueError):
            GaussianPrior(means={"s0": 0.1, "k": 1.0}, sigmas={"s0": 0.1})

    def test_non_positive_sigma_raises(self):
        """Zero or negative widths are rejected."""
        for sigma in (0.0, -0.1):
            with self.subTest(sigma=sigma), self.assertRaisesRegex(ValueError, "positive"):
                GaussianPrior(means={"s0": 0.1}, sigmas={"s0": sigma})

    def test_summary(self):
        """The summary reports kind, means and sigmas."""
        prior = GaussianPrior(means={"s0": 0.1}, sigmas={"s0": 0.01})
        self.assertEqual(
            prior.summary(),
            {"kind": "gaussian", "means": {"s0": 0.1}, "sigmas": {"s0": 0.01}},
        )


class TestDoubleExpPrior(unittest.TestCase):
    """Tests for ``DoubleExpPrior``."""

    C = 30.0
    ASPECT_RATIO = 1000.0

    def setUp(self):
        """Compute the expected D for the class constants."""
        self.D = (4.0 / 3.0) * self.C**2 * self.ASPECT_RATIO**-2

    def test_zero_on_the_double_exponential_line(self):
        """The prior is maximal (zero) where 0.79*s0 + r == D."""
        prior = DoubleExpPrior(c=self.C, aspect_ratio=self.ASPECT_RATIO)
        s0 = np.array([1e-4, 5e-4, 1e-3])
        r = self.D - 0.79 * s0
        result = prior.log_prior_vectorized({"s0": s0, "k": np.ones(3), "r": r})
        np.testing.assert_allclose(result, np.zeros(3), atol=1e-12)

    def test_default_sigma_is_half_d(self):
        """With sigma_D=None the width is 0.5*D, so one sigma away gives -0.5."""
        prior = DoubleExpPrior(c=self.C, aspect_ratio=self.ASPECT_RATIO)
        s0 = np.array([1e-4, 1e-4])
        offset = 0.5 * self.D
        r = self.D - 0.79 * s0 + np.array([offset, -offset])
        result = prior.log_prior_vectorized({"s0": s0, "r": r})
        np.testing.assert_allclose(result, [-0.5, -0.5])

    def test_custom_sigma(self):
        """An explicit sigma_D sets the Gaussian width."""
        sigma = 2e-4
        prior = DoubleExpPrior(c=self.C, aspect_ratio=self.ASPECT_RATIO, sigma_D=sigma)
        s0 = np.array([1e-4, 2e-4, 3e-4])
        r = np.array([1e-4, 5e-4, 2e-3])
        combination = 0.79 * s0 + r
        expected = -((combination - self.D) ** 2) / (2.0 * sigma**2)
        result = prior.log_prior_vectorized({"s0": s0, "r": r})
        np.testing.assert_allclose(result, expected)
        # equivalent to an unnormalised gaussian log-density
        np.testing.assert_allclose(
            result - result[0],
            norm.logpdf(combination, self.D, sigma) - norm.logpdf(combination[0], self.D, sigma),
        )

    def test_default_aspect_ratio(self):
        """The default aspect ratio is 1000."""
        self.assertEqual(DoubleExpPrior(c=1.0).aspect_ratio, 1000.0)

    def test_zeros_when_r_missing(self):
        """Without r the prior is flat."""
        prior = DoubleExpPrior(c=self.C)
        result = prior.log_prior_vectorized({"s0": np.full(4, 0.1), "k": np.ones(4)})
        np.testing.assert_array_equal(result, np.zeros(4))

    def test_zeros_when_s0_missing(self):
        """Without s0 the prior is flat."""
        prior = DoubleExpPrior(c=self.C)
        result = prior.log_prior_vectorized({"k": np.ones(5), "r": np.full(5, 0.1)})
        np.testing.assert_array_equal(result, np.zeros(5))

    def test_summary_reports_d(self):
        """The summary includes the derived D."""
        summary = DoubleExpPrior(c=self.C, aspect_ratio=self.ASPECT_RATIO).summary()
        self.assertEqual(summary["kind"], "double_exp")
        self.assertAlmostEqual(summary["D"], self.D)
        self.assertIsNone(summary["sigma_D"])


class TestCoercePriorTerm(unittest.TestCase):
    """Tests for ``coerce_prior_term``."""

    def test_none_becomes_uniform_prior(self):
        """None maps to a flat prior."""
        self.assertIsInstance(coerce_prior_term(None), UniformPrior)

    def test_prior_objects_are_returned_unchanged(self):
        """Objects with log_prior_vectorized are passed through."""
        prior = GaussianPrior(means={"s0": 0.1}, sigmas={"s0": 0.01})
        self.assertIs(coerce_prior_term(prior), prior)

    def test_duck_typed_prior_is_accepted(self):
        """Any object exposing log_prior_vectorized counts as a prior."""

        class CustomPrior:
            """Minimal duck-typed prior."""

            def log_prior_vectorized(self, params: dict[str, np.ndarray]) -> np.ndarray:
                """Return zeros.

                Args:
                    params: Parameter batch.

                Returns:
                    Zero log-prior per walker.
                """
                return np.zeros(len(params["s0"]))

        custom = CustomPrior()
        self.assertIs(coerce_prior_term(custom), custom)

    def test_invalid_objects_raise(self):
        """Objects without log_prior_vectorized are rejected."""
        for bad in ({"kind": "gaussian"}, "uniform", 1.0):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                coerce_prior_term(bad)


if __name__ == "__main__":
    unittest.main()
