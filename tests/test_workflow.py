"""End-to-end test of the thermal ALD workflow on experimental data.

Mirrors examples/thermal_ald_experimental_data.ipynb: load the TMA/water profile of Puurunen,
fit the double exponential, turn the fitted sticking probability into a Gaussian prior, build the
thermal surrogate and run MCMC, then plot the MAP prediction of the physics model against the
data. The chain is much shorter than in the notebook to keep the runtime acceptable.
"""

import matplotlib

matplotlib.use("Agg")

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from BAPAO import (
    ALDType,
    FitModule,
    GaussianPrior,
    ModelType,
    PhysicsModel,
    build_surrogate,
    load_experimental_profile_csv,
    make_config,
    plot_prediction_comparison,
    run_mcmc,
    single_profile_observation,
)

RANDOM_STATE = 42
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = REPO_ROOT / "examples" / "example_data" / "TMA_Puurunen_1.csv"

PARAMETERS = ["s0", "k"]
PARAM_BOUNDS = {"s0": (1e-6, 1e-1), "k": (1e-2, 1e1)}
OBSERVATION_NOISE = 0.03
PRIOR_RELATIVE_SIGMA = 0.2
ASPECT_RATIO = 1000

NWALKERS = 16
NSTEPS = 400

# literature sticking probability for this Puurunen TMA/water profile (300 degC)
LITERATURE_S0 = 5.02e-3
# k found by the notebook's 32 walker x 5000 step run
NOTEBOOK_MAP_K = 2.385e-2
# runs over several seeds land within ~4 % of both references; 1.25 still flags real drift
RELATIVE_FACTOR_TOLERANCE = 1.25
ACCEPTANCE_BAND = (0.1, 0.8)


def within_factor(value: float, reference: float, factor: float) -> bool:
    """Check whether a positive value lies within a multiplicative factor of a reference.

    Args:
        value: Value to check.
        reference: Reference value.
        factor: Allowed multiplicative deviation (> 1).

    Returns:
        True if reference / factor <= value <= reference * factor.
    """
    return reference / factor <= value <= reference * factor


class TestThermalExperimentalWorkflow(unittest.TestCase):
    """Runs the notebook pipeline once and checks each stage."""

    @classmethod
    def setUpClass(cls):
        """Load the data, fit, build the prior and surrogate, and run a short MCMC chain."""
        cls.dataset = load_experimental_profile_csv(DATA_PATH)
        cls.xi_obs = cls.dataset["xi_obs"]
        cls.theta_obs = cls.dataset["theta_obs"]

        # fit_profile prints the fitted front position, which would clutter test output
        with contextlib.redirect_stdout(io.StringIO()):
            cls.popt, cls.fit_results = FitModule().fit_profile(
                cls.xi_obs,
                cls.theta_obs,
                model_type=ModelType.DOUBLE_EXP_STABLE,
                ald_type=ALDType.THERMAL,
            )
        cls.s0_from_fit = cls.fit_results["sticking_prob"]
        cls.prior = GaussianPrior(
            means={"s0": cls.s0_from_fit},
            sigmas={"s0": PRIOR_RELATIVE_SIGMA * cls.s0_from_fit},
        )

        cls.config = make_config(
            names=PARAMETERS, bounds={name: PARAM_BOUNDS[name] for name in PARAMETERS}
        )
        cls.model = build_surrogate(cls.config["names"])
        cls.observations = [
            single_profile_observation(cls.xi_obs, cls.theta_obs, OBSERVATION_NOISE)
        ]

        # emcee draws its moves from the global numpy RNG, random_state only seeds the start
        np.random.seed(RANDOM_STATE)
        with contextlib.redirect_stderr(io.StringIO()):
            cls.results = run_mcmc(
                model=cls.model,
                config=cls.config,
                observations=cls.observations,
                nwalkers=NWALKERS,
                nsteps=NSTEPS,
                prior=cls.prior,
                random_state=np.random.default_rng(RANDOM_STATE),
            )
        cls.map_dict = {
            name: float(value)
            for name, value in zip(cls.config["names"], cls.results["map"], strict=True)
        }

    def test_dataset_loaded(self):
        """The CSV is parsed into matching, normalised depth and signal arrays."""
        self.assertEqual(self.dataset["dataset_name"], "TMA_Puurunen_1")
        self.assertEqual(self.dataset["num_points"], self.xi_obs.size)
        self.assertEqual(self.xi_obs.shape, self.theta_obs.shape)
        self.assertGreater(self.xi_obs.size, 10)
        self.assertTrue(np.all((self.xi_obs >= 0.0) & (self.xi_obs <= 1.0)))
        self.assertAlmostEqual(float(np.max(self.theta_obs)), 1.0)

    def test_double_exponential_fit(self):
        """The double-exponential fit gives a sticking probability close to the literature."""
        self.assertEqual(len(self.popt), 2)
        self.assertEqual(set(self.fit_results), {"sticking_prob", "dim_dose"})
        self.assertTrue(
            within_factor(self.s0_from_fit, LITERATURE_S0, RELATIVE_FACTOR_TOLERANCE),
            msg=f"s0 from fit {self.s0_from_fit:.3e} vs literature {LITERATURE_S0:.3e}",
        )

    def test_map_matches_literature(self):
        """The MAP sticking probability and dose agree with the literature and notebook."""
        self.assertEqual(self.results["parameter_names"], PARAMETERS)
        self.assertTrue(
            within_factor(self.map_dict["s0"], LITERATURE_S0, RELATIVE_FACTOR_TOLERANCE),
            msg=f"MAP s0 {self.map_dict['s0']:.3e} vs literature {LITERATURE_S0:.3e}",
        )
        self.assertTrue(
            within_factor(self.map_dict["k"], NOTEBOOK_MAP_K, RELATIVE_FACTOR_TOLERANCE),
            msg=f"MAP k {self.map_dict['k']:.3e} vs notebook {NOTEBOOK_MAP_K:.3e}",
        )

    def test_acceptance_fraction_sane(self):
        """The mean acceptance fraction lies in a healthy band."""
        low, high = ACCEPTANCE_BAND
        self.assertGreaterEqual(self.results["acceptance_fraction"], low)
        self.assertLessEqual(self.results["acceptance_fraction"], high)

    def test_samples_finite_and_within_bounds(self):
        """Every posterior sample is finite and inside the prior bounds."""
        samples = self.results["samples"]
        self.assertEqual(samples.shape[1], len(PARAMETERS))
        self.assertTrue(np.all(np.isfinite(samples)))
        self.assertTrue(np.all(np.isfinite(self.results["logp"])))
        self.assertTrue(np.all(np.isfinite(self.results["loglike"])))
        for index, name in enumerate(PARAMETERS):
            lo, hi = PARAM_BOUNDS[name]
            self.assertTrue(np.all((samples[:, index] >= lo) & (samples[:, index] <= hi)))

    def test_bic_finite(self):
        """The BIC is finite and counts every profile point."""
        self.assertIsNotNone(self.results["bic"])
        self.assertTrue(np.isfinite(self.results["bic"]))
        self.assertEqual(self.results["n_observations"], self.xi_obs.size)

    def test_prediction_comparison_plot(self):
        """The physics model at the MAP can be plotted against the data and saved."""
        with tempfile.TemporaryDirectory() as tmp:
            save_path = Path(tmp) / "prediction_comparison.png"
            fig = plot_prediction_comparison(
                model=PhysicsModel(AR=ASPECT_RATIO),
                observations=self.observations,
                params=self.map_dict,
                save_path=save_path,
                show_plot=False,
            )
            self.assertIsInstance(fig, Figure)
            self.assertTrue(save_path.is_file())
            self.assertGreater(save_path.stat().st_size, 0)
        self.assertEqual(plt.get_fignums(), [])


if __name__ == "__main__":
    unittest.main()
