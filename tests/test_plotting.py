"""Smoke tests for the plotting helpers in BAPAO.plotting.

Each public plot function must return a Figure, write a non-empty PNG when given a save
path and close its figure when show_plot is False. Sample counts and bins are kept small
because the figures are saved at 300 dpi.
"""

import matplotlib

matplotlib.use("Agg")

import tempfile
import unittest
import warnings
from collections.abc import Callable
from pathlib import Path

import emcee
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from BAPAO.fitter import ALDType, FitModule, ModelType
from BAPAO.likelihoods import GaussianObservation
from BAPAO.parameters import S0_SLOPE_FACTOR
from BAPAO.plotting import (
    plot_bic_comparison,
    plot_chain_traces,
    plot_double_exponential_fit,
    plot_pairwise_posteriors,
    plot_posterior_2d,
    plot_prediction_comparison,
    plot_profile_fit,
    plot_profile_observations,
    plot_truth_vs_estimate,
)
from BAPAO.presets import paired_profile_observations, single_profile_observation

RANDOM_STATE = 42
ASPECT_RATIO = 1000.0
PARAMETER_NAMES = ["s0", "k", "r", "d0"]
PARAMETER_LOG_MEANS = np.array([-2.5, -0.3, -6.0, -5.0])
PARAMETER_LOG_STDS = np.array([0.05, 0.1, 0.3, 0.2])
N_SAMPLES = 300
N_BINS = 12
N_XI = 40
TRUE_S0 = 2e-3
TRUE_K = 0.5
NOISE_SIGMA = 0.02
DOSE_RATIO = 2.0
PNG_SIGNATURE = b"\x89PNG"


def gaussian_log_samples(n_params: int, seed: int = RANDOM_STATE) -> np.ndarray:
    """Draw linear-space samples whose log10 values are independent Gaussians.

    Args:
        n_params (int): Number of parameters (columns) to draw.
        seed (int): Seed for the generator.

    Returns:
        np.ndarray: Array of shape (N_SAMPLES, n_params) in linear space.
    """
    rng = np.random.default_rng(seed)
    log_samples = rng.normal(
        PARAMETER_LOG_MEANS[:n_params],
        PARAMETER_LOG_STDS[:n_params],
        (N_SAMPLES, n_params),
    )
    return 10**log_samples


def results_for(n_params: int) -> dict[str, object]:
    """Build a minimal run_mcmc-style results dictionary.

    Args:
        n_params (int): Number of sampled parameters.

    Returns:
        dict[str, object]: Dictionary with 'samples', 'parameter_names' and 'map'.
    """
    samples = gaussian_log_samples(n_params)
    return {
        "samples": samples,
        "parameter_names": PARAMETER_NAMES[:n_params],
        "map": 10 ** PARAMETER_LOG_MEANS[:n_params],
    }


def thermal_profile(
    xi: np.ndarray, s0: float = TRUE_S0, k: float = TRUE_K
) -> np.ndarray:
    """Evaluate the thermal double-exponential profile for a single parameter set.

    Args:
        xi (np.ndarray): Normalised depths.
        s0 (float): Sticking probability.
        k (float): Dimensionless dose.

    Returns:
        np.ndarray: Coverage at each depth.
    """
    amplitude = 0.75 * ASPECT_RATIO**2 * s0 * k
    slope = ASPECT_RATIO * np.sqrt(0.75 * S0_SLOPE_FACTOR * s0)
    return 1.0 - np.exp(-amplitude * np.exp(-slope * xi))


def noisy_profile(seed: int = RANDOM_STATE) -> tuple[np.ndarray, np.ndarray]:
    """Generate a noisy synthetic thermal profile.

    Args:
        seed (int): Seed for the noise generator.

    Returns:
        tuple[np.ndarray, np.ndarray]: The depths and the noisy coverage.
    """
    rng = np.random.default_rng(seed)
    xi = np.linspace(0.0, 1.0, N_XI)
    return xi, thermal_profile(xi) + rng.normal(0.0, NOISE_SIGMA, xi.size)


class FakeModel:
    """Analytic model exposing evaluate(xi, **params).

    It records the parameters of every call.
    """

    def __init__(self):
        """Initialise the call log."""
        self.calls: list[dict[str, float]] = []

    def evaluate(
        self, xi: np.ndarray, **params: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate the analytic profile for a single walker.

        Args:
            xi (np.ndarray): Normalised depths.
            **params (np.ndarray): One-element parameter arrays; 's0' and 'k' are
                used.

        Returns:
            tuple[np.ndarray, np.ndarray]: The depths and the predicted coverage of
                shape (1, n).
        """
        values = {
            name: float(np.asarray(value).ravel()[0]) for name, value in params.items()
        }
        self.calls.append(values)
        xi = np.asarray(xi, dtype=float)
        return xi, thermal_profile(xi, values["s0"], values["k"])[np.newaxis, :]


class ChainStub:
    """Minimal stand-in for an emcee sampler exposing get_chain()."""

    def __init__(self, chain: np.ndarray):
        """Store the chain.

        Args:
            chain (np.ndarray): Array of shape (n_steps, n_walkers, n_params).
        """
        self.chain = chain

    def get_chain(self) -> np.ndarray:
        """Return the stored chain.

        Returns:
            np.ndarray: The chain of shape (n_steps, n_walkers, n_params).
        """
        return self.chain


class PlottingTestCase(unittest.TestCase):
    """Base class providing a temporary directory and figure bookkeeping."""

    def setUp(self):
        """Close stray figures, mute layout warnings and create a temp directory."""
        plt.close("all")
        # the 2d posterior grid is not tight_layout compatible, which is cosmetic only
        self.enterContext(warnings.catch_warnings())
        warnings.filterwarnings(
            "ignore", message="This figure includes Axes", category=UserWarning
        )
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self):
        """Close figures and remove the temporary directory."""
        plt.close("all")
        self._tmp.cleanup()

    def assert_plot_saved(
        self, plot: Callable[..., object], name: str, **kwargs: object
    ):
        """Call a plot function and check its return value, PNG file and cleanup.

        Args:
            plot (Callable[..., object]): Plot function accepting save_path and
                show_plot keywords.
            name (str): File name stem for the PNG.
            **kwargs (object): Forwarded to the plot function.

        Returns:
            Figure: The figure returned by the plot function.
        """
        save_path = self.tmp_dir / f"{name}.png"
        fig = plot(save_path=save_path, show_plot=False, **kwargs)
        self.assertIsInstance(fig, Figure)
        self.assertTrue(save_path.is_file())
        self.assertGreater(save_path.stat().st_size, 0)
        self.assertEqual(save_path.read_bytes()[:4], PNG_SIGNATURE)
        self.assertEqual(plt.get_fignums(), [])
        return fig

    def assert_plot_unsaved(self, plot: Callable[..., object], **kwargs: object):
        """Call a plot function without a save path and check nothing is written.

        Args:
            plot (Callable[..., object]): Plot function accepting save_path and
                show_plot keywords.
            **kwargs (object): Forwarded to the plot function.

        Returns:
            Figure: The figure returned by the plot function.
        """
        fig = plot(save_path=None, show_plot=False, **kwargs)
        self.assertIsInstance(fig, Figure)
        self.assertEqual(list(self.tmp_dir.iterdir()), [])
        self.assertEqual(plt.get_fignums(), [])
        return fig


class TestPairwisePosteriors(PlottingTestCase):
    """Tests for plot_pairwise_posteriors and the posterior helpers it dispatches to."""

    def test_one_parameter(self):
        """A single parameter yields a histogram figure."""
        fig = self.assert_plot_saved(
            plot_pairwise_posteriors,
            "posterior_1d",
            results=results_for(1),
            truths={"s0": 10 ** PARAMETER_LOG_MEANS[0]},
            bins=N_BINS,
        )
        self.assertEqual(len(fig.axes), 1)

    def test_two_parameters(self):
        """Two parameters yield a joint KDE panel with two marginals."""
        truths = dict(
            zip(PARAMETER_NAMES[:2], 10 ** PARAMETER_LOG_MEANS[:2], strict=True)
        )
        fig = self.assert_plot_saved(
            plot_pairwise_posteriors,
            "posterior_2d",
            results=results_for(2),
            truths=truths,
            bins=N_BINS,
        )
        self.assertEqual(len(fig.axes), 3)

    def test_three_parameters(self):
        """Three parameters yield a 3x3 corner plot."""
        fig = self.assert_plot_saved(
            plot_pairwise_posteriors,
            "posterior_3d",
            results=results_for(3),
            bins=N_BINS,
        )
        self.assertEqual(len(fig.axes), 9)

    def test_four_parameters(self):
        """Four parameters yield a 4x4 corner plot."""
        truths = dict(zip(PARAMETER_NAMES, 10**PARAMETER_LOG_MEANS, strict=True))
        fig = self.assert_plot_saved(
            plot_pairwise_posteriors,
            "posterior_4d",
            results=results_for(4),
            truths=truths,
            bins=N_BINS,
        )
        self.assertEqual(len(fig.axes), 16)

    def test_without_save_path(self):
        """No file is written when save_path is None."""
        self.assert_plot_unsaved(
            plot_pairwise_posteriors, results=results_for(1), bins=N_BINS
        )

    def test_missing_inputs_raise(self):
        """Omitting both results and samples raises ValueError."""
        with self.assertRaises(ValueError):
            plot_pairwise_posteriors(show_plot=False)

    def test_samples_without_results(self):
        """Samples and parameter names can be passed instead of a results dict."""
        fig = plot_pairwise_posteriors(
            samples=gaussian_log_samples(1),
            parameter_names=PARAMETER_NAMES[:1],
            bins=N_BINS,
            show_plot=False,
        )
        self.assertIsInstance(fig, Figure)

    def test_posterior_2d_without_map(self):
        """plot_posterior_2d estimates the MAP from a KDE when none is supplied."""
        self.assert_plot_saved(
            plot_posterior_2d,
            "posterior_2d_kde_map",
            samples=gaussian_log_samples(2),
            parameter_names=PARAMETER_NAMES[:2],
            bins=N_BINS,
        )

    def test_posterior_2d_rejects_wrong_dimension(self):
        """plot_posterior_2d requires exactly two columns."""
        with self.assertRaises(ValueError):
            plot_posterior_2d(
                gaussian_log_samples(3), PARAMETER_NAMES[:3], show_plot=False
            )


class TestChainTraces(PlottingTestCase):
    """Tests for plot_chain_traces."""

    def test_with_real_sampler(self):
        """A tiny emcee run can be plotted, one panel per parameter."""
        n_walkers, n_dim = 8, 2
        np.random.seed(RANDOM_STATE)
        sampler = emcee.EnsembleSampler(n_walkers, n_dim, lambda x: -0.5 * np.sum(x**2))
        p0 = np.random.default_rng(RANDOM_STATE).normal(0.0, 1.0, (n_walkers, n_dim))
        sampler.run_mcmc(p0, 20, progress=False)
        results = {"sampler": sampler, "parameter_names": ["s0", "k"]}
        fig = self.assert_plot_saved(plot_chain_traces, "traces_emcee", results=results)
        self.assertEqual(len(fig.axes), n_dim)
        self.assertEqual(fig.axes[0].get_ylabel(), "log10(s0)")

    def test_with_stub_and_default_names(self):
        """A stub exposing get_chain() works and default names are generated."""
        chain = np.random.default_rng(RANDOM_STATE).normal(size=(15, 4, 3))
        fig = self.assert_plot_saved(
            plot_chain_traces, "traces_stub", results={"sampler": ChainStub(chain)}
        )
        self.assertEqual(
            [ax.get_ylabel() for ax in fig.axes],
            ["log10(p0)", "log10(p1)", "log10(p2)"],
        )

    def test_missing_sampler_raises(self):
        """Results without a sampler raise ValueError."""
        with self.assertRaises(ValueError):
            plot_chain_traces({"samples": np.ones((4, 2))}, show_plot=False)


class TestProfilePlots(PlottingTestCase):
    """Tests for the profile-level plot functions."""

    def test_double_exponential_fit(self):
        """The double-exponential fit from FitModule can be plotted over the data."""
        xi, theta = noisy_profile()
        popt, _ = FitModule().fit_profile(
            xi, theta, model_type=ModelType.DOUBLE_EXP, ald_type=ALDType.THERMAL
        )
        self.assert_plot_saved(
            plot_double_exponential_fit,
            "double_exp",
            xi_obs=xi,
            theta_obs=theta,
            popt=popt,
        )

    def test_double_exponential_fit_unsaved(self):
        """Without a save path the figure is still returned and closed."""
        xi, theta = noisy_profile()
        self.assert_plot_unsaved(
            plot_double_exponential_fit, xi_obs=xi, theta_obs=theta, popt=(750.0, 34.4)
        )

    def test_profile_observations(self):
        """Profile observations, including plain mappings, give one panel each."""
        xi, theta = noisy_profile()
        observations = [
            single_profile_observation(xi, theta, NOISE_SIGMA),
            {
                "xi_obs": xi,
                "theta_obs": theta,
                "theta_sigma": NOISE_SIGMA,
                "name": "mapping",
            },
        ]
        predictions = [
            {"xi_obs": xi, "theta_pred": thermal_profile(xi), "label": "truth"}
        ]
        fig = self.assert_plot_saved(
            plot_profile_observations,
            "profile_observations",
            observations=observations,
            predicted_profiles=predictions,
        )
        self.assertEqual(len(fig.axes), 2)
        self.assertEqual(fig.axes[1].get_title(), "mapping")

    def test_profile_observations_without_profiles_raise(self):
        """Only non-profile likelihood terms raise ValueError."""
        gaussian = GaussianObservation(
            observed=1.0, sigma=0.1, predictor=lambda model, p: 1.0
        )
        with self.assertRaises(ValueError):
            plot_profile_observations([gaussian], show_plot=False)

    def test_prediction_comparison(self):
        """Predictions are evaluated per profile and dose transforms are applied."""
        xi, theta = noisy_profile()
        observations = paired_profile_observations(
            xi_obs=xi,
            profiles_obs=[theta, theta],
            sigma_profiles=NOISE_SIGMA,
            dose_ratio=DOSE_RATIO,
        )
        model = FakeModel()
        fig = self.assert_plot_saved(
            plot_prediction_comparison,
            "prediction_comparison",
            model=model,
            observations=observations,
            params={"s0": TRUE_S0, "k": TRUE_K},
        )
        self.assertEqual(len(fig.axes), 2)
        self.assertEqual(len(model.calls), 2)
        self.assertAlmostEqual(model.calls[0]["k"], TRUE_K)
        self.assertAlmostEqual(model.calls[1]["k"], TRUE_K * DOSE_RATIO)
        self.assertAlmostEqual(model.calls[1]["s0"], TRUE_S0)

    def test_profile_fit(self):
        """A single profile with styled prediction curves can be plotted."""
        xi, theta = noisy_profile()
        predictions = [
            {"xi_obs": xi, "theta_pred": thermal_profile(xi), "label": "truth"},
            {
                "xi_obs": xi,
                "theta_pred": thermal_profile(xi, k=0.6),
                "label": "alt",
                "linestyle": "--",
                "linewidth": 1.0,
                "color": "tab:green",
            },
        ]
        fig = self.assert_plot_saved(
            plot_profile_fit,
            "profile_fit",
            xi_obs=xi,
            theta_obs=theta,
            predictions=predictions,
            title="fit",
        )
        self.assertEqual(fig.axes[0].get_title(), "fit")
        self.assertEqual(len(fig.axes[0].get_lines()), 2)

    def test_profile_fit_without_predictions(self):
        """Observations alone can be plotted."""
        xi, theta = noisy_profile()
        self.assert_plot_unsaved(plot_profile_fit, xi_obs=xi, theta_obs=theta)


class TestSummaryPlots(PlottingTestCase):
    """Tests for truth-versus-estimate and BIC comparison plots."""

    def test_truth_vs_estimate(self):
        """One log-log panel is drawn per parameter."""
        rows = [
            {"s0_true": 1e-3, "s0_map": 1.1e-3, "k_true": 0.5, "k_map": 0.45},
            {"s0_true": 1e-2, "s0_map": 0.9e-2, "k_true": 2.0, "k_map": 2.2},
        ]
        fig = self.assert_plot_saved(
            plot_truth_vs_estimate,
            "truth_vs_estimate",
            rows=rows,
            parameter_names=["s0", "k"],
        )
        self.assertEqual(len(fig.axes), 2)
        self.assertEqual(fig.axes[0].get_xscale(), "log")

    def test_bic_comparison(self):
        """Bars take 'label', else 'name', else a default label; one bar per row."""
        rows = [
            {"label": "thermal", "bic": 120.0, "delta_bic": 0.0},
            {"name": "desorption", "bic": 125.5, "delta_bic": 5.5},
            {"bic": 140.0},
        ]
        fig = self.assert_plot_saved(plot_bic_comparison, "bic", rows=rows)
        labels = [tick.get_text() for tick in fig.axes[0].get_xticklabels()]
        self.assertEqual(labels, ["thermal", "desorption", "model_3"])
        self.assertEqual(len(fig.axes[0].patches), 3)

    def test_bic_comparison_more_than_three_rows(self):
        """More rows than predefined colours still produce one bar per row."""
        rows = [{"label": f"m{index}", "bic": 100.0 + index} for index in range(5)]
        fig = self.assert_plot_saved(plot_bic_comparison, "bic_many", rows=rows)
        self.assertEqual(len(fig.axes[0].patches), 5)

    def test_bic_comparison_empty_raises(self):
        """An empty row list raises ValueError."""
        with self.assertRaises(ValueError):
            plot_bic_comparison([], show_plot=False)


if __name__ == "__main__":
    unittest.main()
