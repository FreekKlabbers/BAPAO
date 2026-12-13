"""Unit and regression tests for the double-exponential fitter in ``BAPAO.fitter``."""

import contextlib
import io
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from BAPAO.fitter import ALDType, FitModule, ModelType
from BAPAO.parameters import S0_SLOPE_FACTOR
from BAPAO.utils import load_experimental_profile_csv

REPO_ROOT = Path(__file__).resolve().parents[1]
RANDOM_STATE = 42

AR = 1000
XI = np.linspace(0.0, 1.0, 101)

TRUE_S0 = 1e-3
TRUE_K = 10.0
TRUE_R = 1e-4
NOISE_SIGMA = 0.02

TMA_CSV = REPO_ROOT / "examples" / "example_data" / "TMA_Puurunen_1.csv"
# value reported by Puurunen for this TMA profile
PUURUNEN_S0 = 5.02e-3
# values produced by the current fitter on TMA_Puurunen_1.csv (regression pins)
TMA_PINNED_S0 = 5.3421374e-3
TMA_PINNED_DOSE = 29.74410
TMA_PINNED_RTOL = 1e-3


def thermal_coefficients(s0: float, k: float) -> tuple[float, float]:
    """Return the double-exponential coefficients of a thermal ALD profile.

    Args:
        s0 (float): Sticking probability.
        k (float): Dimensionless dose.

    Returns:
        tuple[float, float]: ``(A, B)`` with ``A = (3/4) AR^2 s0 k`` and
            ``B = AR sqrt((3/4) 0.8 s0)``.
    """
    a = 0.75 * AR**2 * s0 * k
    b = AR * np.sqrt(0.75 * S0_SLOPE_FACTOR * s0)
    return a, b


def plasma_coefficients(s0: float, r: float, k: float) -> tuple[float, float]:
    """Return the double-exponential coefficients of a plasma ALD profile.

    Args:
        s0 (float): Sticking probability.
        r (float): Recombination probability.
        k (float): Dimensionless dose.

    Returns:
        tuple[float, float]: ``(A, B)`` with ``A = (3/4) AR^2 s0 k`` and
            ``B = AR sqrt((3/4)(0.8 s0 + r))``.
    """
    a = 0.75 * AR**2 * s0 * k
    b = AR * np.sqrt(0.75 * (S0_SLOPE_FACTOR * s0 + r))
    return a, b


def quiet_fit(
    xi: np.ndarray,
    theta: np.ndarray,
    model_type: ModelType = ModelType.DOUBLE_EXP_STABLE,
    ald_type: ALDType = ALDType.THERMAL,
) -> tuple[object, dict[str, float], str]:
    """Run ``FitModule.fit_profile`` with stdout captured.

    Args:
        xi (np.ndarray): Normalised depth points.
        theta (np.ndarray): Normalised thickness values.
        model_type (ModelType): Fit model to use.
        ald_type (ALDType): ALD type used for the physical extraction.

    Returns:
        tuple[object, dict[str, float], str]: The fitted parameters, the physical
            results and the captured stdout.
    """
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        popt, results = FitModule().fit_profile(xi, theta, model_type, ald_type)
    return popt, results, buffer.getvalue()


class TestModelFunctions(unittest.TestCase):
    """Tests for the analytic model functions on ``FitModule``."""

    def test_stable_matches_original_when_a_from_x50(self):
        """The stable form equals the original when ``A = ln2 exp(B x50)``."""
        for x50, b in [(0.2, 50.0), (0.38, 24.3), (0.7, 10.0), (0.05, 120.0)]:
            with self.subTest(x50=x50, b=b):
                a = np.log(2) * np.exp(b * x50)
                np.testing.assert_allclose(
                    FitModule.double_exponential_stable(XI, x50, b),
                    FitModule.double_exponential(XI, a, b),
                    rtol=1e-12,
                    atol=1e-14,
                )

    def test_stable_is_half_at_x50(self):
        """The stable form passes through 0.5 at ``x50`` by construction."""
        self.assertAlmostEqual(FitModule.double_exponential_stable(0.4, 0.4, 30.0), 0.5)

    def test_double_exponential_entrance_and_decay(self):
        """The original form gives ``1 - exp(-A)`` at the entrance and then decays."""
        a, b = 5.0, 20.0
        self.assertAlmostEqual(
            FitModule.double_exponential(0.0, a, b), 1.0 - np.exp(-a)
        )
        self.assertTrue(np.all(np.diff(FitModule.double_exponential(XI, a, b)) < 0))

    def test_boltzmann_sigmoid_midpoint_and_limits(self):
        """Sigmoid is midway at ``x50`` and nears ``d_top``/``d_base`` at the ends."""
        d_top, d_base, x50, w = 1.0, 0.1, 0.4, 0.01
        sig = FitModule.boltzmann_sigmoid
        self.assertAlmostEqual(sig(x50, d_top, d_base, x50, w), 0.5 * (d_top + d_base))
        self.assertAlmostEqual(sig(0.0, d_top, d_base, x50, w), d_top, places=10)
        self.assertAlmostEqual(sig(1.0, d_top, d_base, x50, w), d_base, places=10)
        self.assertTrue(np.all(np.diff(sig(XI, d_top, d_base, x50, w)) <= 0))

    def test_model_type_func_mapping(self):
        """Each ``ModelType`` maps to its function and has a matching initial guess."""
        self.assertIs(ModelType.DOUBLE_EXP.func, FitModule.double_exponential)
        self.assertIs(
            ModelType.DOUBLE_EXP_STABLE.func, FitModule.double_exponential_stable
        )
        self.assertIs(ModelType.SIGMOID.func, FitModule.boltzmann_sigmoid)
        self.assertEqual(len(ModelType.DOUBLE_EXP.initial_guess), 2)
        self.assertEqual(len(ModelType.DOUBLE_EXP_STABLE.initial_guess), 2)
        self.assertEqual(len(ModelType.SIGMOID.initial_guess), 4)


class TestFitProfileSynthetic(unittest.TestCase):
    """Parameter recovery from synthetic double-exponential profiles."""

    def test_thermal_noise_free_recovery(self):
        """Noise-free thermal data gives ``s0`` and ``k`` for both double-exp models."""
        theta = FitModule.double_exponential(XI, *thermal_coefficients(TRUE_S0, TRUE_K))
        for model_type in (ModelType.DOUBLE_EXP_STABLE, ModelType.DOUBLE_EXP):
            with self.subTest(model_type=model_type.name):
                _, results, _ = quiet_fit(XI, theta, model_type, ALDType.THERMAL)
                self.assertEqual(set(results), {"sticking_prob", "dim_dose"})
                self.assertAlmostEqual(
                    results["sticking_prob"] / TRUE_S0, 1.0, delta=1e-5
                )
                self.assertAlmostEqual(results["dim_dose"] / TRUE_K, 1.0, delta=1e-5)

    def test_plasma_noise_free_recovery(self):
        """Noise-free plasma data recovers ``0.8 s0 + r`` and ``s0 k``."""
        theta = FitModule.double_exponential(
            XI, *plasma_coefficients(TRUE_S0, TRUE_R, TRUE_K)
        )
        for model_type in (ModelType.DOUBLE_EXP_STABLE, ModelType.DOUBLE_EXP):
            with self.subTest(model_type=model_type.name):
                _, results, _ = quiet_fit(XI, theta, model_type, ALDType.PLASMA)
                self.assertEqual(set(results), {"stick_recomb", "stick_dose"})
                np.testing.assert_allclose(
                    results["stick_recomb"],
                    S0_SLOPE_FACTOR * TRUE_S0 + TRUE_R,
                    rtol=1e-5,
                )
                np.testing.assert_allclose(
                    results["stick_dose"], TRUE_S0 * TRUE_K, rtol=1e-5
                )

    def test_stable_popt_is_converted_to_a_b(self):
        """The stable model returns ``(A, B)`` rather than ``(x50, B)``."""
        a, b = thermal_coefficients(TRUE_S0, TRUE_K)
        popt, _, stdout = quiet_fit(XI, FitModule.double_exponential(XI, a, b))
        self.assertEqual(len(popt), 2)
        np.testing.assert_allclose(popt, (a, b), rtol=1e-5)
        self.assertIn("Fitted x50", stdout)

    def test_sigmoid_returns_est_s0_r(self):
        """The sigmoid model returns four parameters and only ``est_s0_r``."""
        theta = FitModule.double_exponential(XI, *thermal_coefficients(TRUE_S0, TRUE_K))
        popt, results, _ = quiet_fit(XI, theta, ModelType.SIGMOID)
        self.assertEqual(len(popt), 4)
        self.assertEqual(set(results), {"est_s0_r"})
        self.assertTrue(np.isfinite(results["est_s0_r"]))
        self.assertGreater(results["est_s0_r"], 0.0)
        # the sigmoid midpoint must sit at the analytic front position
        a, b = thermal_coefficients(TRUE_S0, TRUE_K)
        self.assertAlmostEqual(popt[2], np.log(a / np.log(2)) / b, delta=0.01)

    def test_noisy_thermal_recovery(self):
        """Gaussian noise of 0.02 still gives ``s0`` within 5% and ``k`` within 20%."""
        rng = np.random.default_rng(RANDOM_STATE)
        theta = FitModule.double_exponential(XI, *thermal_coefficients(TRUE_S0, TRUE_K))
        theta_noisy = theta + rng.normal(0.0, NOISE_SIGMA, XI.size)
        for model_type in (ModelType.DOUBLE_EXP_STABLE, ModelType.DOUBLE_EXP):
            with self.subTest(model_type=model_type.name):
                _, results, _ = quiet_fit(XI, theta_noisy, model_type)
                np.testing.assert_allclose(results["sticking_prob"], TRUE_S0, rtol=0.05)
                # k sits in the exponent prefactor, so it is far less well constrained
                np.testing.assert_allclose(results["dim_dose"], TRUE_K, rtol=0.2)

    def test_runtime_error_returns_empty(self):
        """A non-converging ``curve_fit`` yields ``(None, {})``."""
        with mock.patch(
            "BAPAO.fitter.curve_fit", side_effect=RuntimeError("no convergence")
        ):
            popt, results, _ = quiet_fit(XI, np.zeros_like(XI))
        self.assertIsNone(popt)
        self.assertEqual(results, {})


class TestFitProfileExperimental(unittest.TestCase):
    """Regression tests on the Puurunen TMA example profile."""

    @classmethod
    def setUpClass(cls):
        """Load the example profile once."""
        cls.data = load_experimental_profile_csv(TMA_CSV)

    def test_tma_sticking_probability(self):
        """The TMA fit is pinned and stays within a factor 2 of Puurunen's 5.02e-3."""
        for model_type in (ModelType.DOUBLE_EXP_STABLE, ModelType.DOUBLE_EXP):
            with self.subTest(model_type=model_type.name):
                _, results, _ = quiet_fit(
                    self.data["xi_obs"], self.data["theta_obs"], model_type
                )
                s0 = results["sticking_prob"]
                np.testing.assert_allclose(s0, TMA_PINNED_S0, rtol=TMA_PINNED_RTOL)
                np.testing.assert_allclose(
                    results["dim_dose"], TMA_PINNED_DOSE, rtol=TMA_PINNED_RTOL
                )
                self.assertGreater(s0, PUURUNEN_S0 / 2)
                self.assertLess(s0, PUURUNEN_S0 * 2)

    def test_tma_sigmoid_same_order_of_magnitude(self):
        """The empirical sigmoid estimate is of the same order as Puurunen's value."""
        _, results, _ = quiet_fit(
            self.data["xi_obs"], self.data["theta_obs"], ModelType.SIGMOID
        )
        self.assertGreater(results["est_s0_r"], PUURUNEN_S0 / 2)
        self.assertLess(results["est_s0_r"], PUURUNEN_S0 * 2)


if __name__ == "__main__":
    unittest.main()
