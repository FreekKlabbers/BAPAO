"""Unit tests for the posterior uncertainty scaling (``BAPAO.uncertainty``)."""

import unittest

import numpy as np

from BAPAO import uncertainty
from BAPAO.uncertainty import calibrate_uncertainty_scale, resolve_uncertainty_scale

RANDOM_STATE = 42
N_RUNS = 20_000


class TestCalibrateUncertaintyScale(unittest.TestCase):
    """Tests for ``calibrate_uncertainty_scale``."""

    def test_well_calibrated_posterior_gives_lambda_near_one(self):
        """N(0, std) errors need lambda ~ 1.96 / 2 for 95% within 2 lambda std."""
        rng = np.random.default_rng(RANDOM_STATE)
        stds = rng.uniform(0.5, 2.0, size=N_RUNS)
        truths = np.zeros(N_RUNS)
        estimates = rng.normal(0.0, stds)
        scale = calibrate_uncertainty_scale(estimates, truths, stds)
        self.assertAlmostEqual(float(scale), 1.96 / 2.0, delta=0.03)

    def test_overconfident_posterior_gives_lambda_above_one(self):
        """Errors three times the reported std give lambda ~ 3 * 1.96 / 2."""
        rng = np.random.default_rng(RANDOM_STATE)
        stds = np.full(N_RUNS, 0.1)
        estimates = rng.normal(0.0, 3 * stds)
        scale = calibrate_uncertainty_scale(estimates, np.zeros(N_RUNS), stds)
        self.assertAlmostEqual(float(scale), 3 * 1.96 / 2.0, delta=0.08)

    def test_lambda_gives_requested_coverage(self):
        """Once scaled, the requested share of errors is within n_sigma scaled stds."""
        rng = np.random.default_rng(RANDOM_STATE)
        stds = rng.uniform(0.1, 1.0, size=(N_RUNS, 2))
        truths = rng.normal(size=(N_RUNS, 2))
        estimates = truths + rng.standard_t(df=3, size=(N_RUNS, 2)) * stds
        for coverage, n_sigma in [(0.95, 2.0), (0.68, 1.0)]:
            with self.subTest(coverage=coverage, n_sigma=n_sigma):
                scale = calibrate_uncertainty_scale(
                    estimates, truths, stds, coverage=coverage, n_sigma=n_sigma
                )
                self.assertEqual(scale.shape, (2,))
                inside = np.abs(estimates - truths) <= n_sigma * scale * stds
                np.testing.assert_allclose(inside.mean(axis=0), coverage, atol=0.005)

    def test_invalid_inputs_raise(self):
        """Mismatched shapes, empty input, non-positive stds and bad settings raise."""
        ones = np.ones(3)
        cases = {
            "shape": lambda: calibrate_uncertainty_scale(ones, np.ones(2), ones),
            "empty": lambda: calibrate_uncertainty_scale([], [], []),
            "std": lambda: calibrate_uncertainty_scale(
                ones, ones, np.array([1.0, 0.0, 1.0])
            ),
            "coverage": lambda: calibrate_uncertainty_scale(
                ones, ones, ones, coverage=1.0
            ),
            "n_sigma": lambda: calibrate_uncertainty_scale(
                ones, ones, ones, n_sigma=0.0
            ),
        }
        for name, call in cases.items():
            with self.subTest(case=name), self.assertRaises(ValueError):
                call()


class TestResolveUncertaintyScale(unittest.TestCase):
    """Tests for ``resolve_uncertainty_scale`` and the ``UNCERTAINTY_SCALES`` table."""

    def setUp(self):
        """Snapshot the global calibration table so each test can modify it."""
        self.saved_table = dict(uncertainty.UNCERTAINTY_SCALES)

    def tearDown(self):
        """Restore the global calibration table."""
        uncertainty.UNCERTAINTY_SCALES.clear()
        uncertainty.UNCERTAINTY_SCALES.update(self.saved_table)

    def test_uncalibrated_combination_gives_ones(self):
        """Without a calibration lambda is 1 and the result is flagged uncalibrated."""
        uncertainty.UNCERTAINTY_SCALES.clear()
        scales, calibrated = resolve_uncertainty_scale(["s0", "k"], ["s0", "k"])
        np.testing.assert_array_equal(scales, [1.0, 1.0])
        self.assertFalse(calibrated)

    def test_table_lookup_uses_canonical_order(self):
        """The table is keyed by the canonical combination, whatever the input order."""
        uncertainty.UNCERTAINTY_SCALES[("s0", "k", "r")] = {
            "s0": 2.0,
            "k": 1.5,
            "r": 3.0,
        }
        scales, calibrated = resolve_uncertainty_scale(
            ["k", "s0", "r"], ["r", "k", "s0"]
        )
        np.testing.assert_array_equal(scales, [1.5, 2.0, 3.0])
        self.assertTrue(calibrated)

    def test_table_entries_for_fixed_parameters_are_skipped(self):
        """A table entry for a parameter that this run fixes is ignored."""
        uncertainty.UNCERTAINTY_SCALES[("s0", "k", "r")] = {
            "s0": 2.0,
            "k": 1.5,
            "r": 3.0,
        }
        scales, calibrated = resolve_uncertainty_scale(["s0", "k"], ["s0", "k", "r"])
        np.testing.assert_array_equal(scales, [2.0, 1.5])
        self.assertTrue(calibrated)

    def test_explicit_scale_overrides_table(self):
        """An explicit mapping wins over the table; parameters left out get 1."""
        uncertainty.UNCERTAINTY_SCALES[("s0", "k")] = {"s0": 2.0, "k": 1.5}
        scales, calibrated = resolve_uncertainty_scale(
            ["s0", "k"], ["s0", "k"], {"k": 4.0}
        )
        np.testing.assert_array_equal(scales, [1.0, 4.0])
        self.assertTrue(calibrated)

    def test_explicit_scale_rejects_unknown_and_non_positive(self):
        """Explicit scales must name sampled parameters and be positive."""
        for bad in ({"r": 2.0}, {"s0": 0.0}, {"k": -1.0}):
            with self.subTest(scale=bad), self.assertRaises(ValueError):
                resolve_uncertainty_scale(["s0", "k"], ["s0", "k"], bad)


if __name__ == "__main__":
    unittest.main()
