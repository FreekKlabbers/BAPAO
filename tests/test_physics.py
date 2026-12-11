"""Unit and regression tests for the continuum solver in ``BAPAO.physics``.

Run ``python tests/test_physics.py --regenerate`` to rewrite the golden reference
profiles in ``tests/fixtures/physics_reference.json``.
"""

import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.sparse.linalg import spsolve

from BAPAO.fitter import FitModule
from BAPAO.physics import DoseBasedContinuumUnified, PhysicsModel, transient_worker

REPO_ROOT = Path(__file__).resolve().parents[1]
RANDOM_STATE = 42

AR = 1000
N_GRID = 200
NUM_TIME_STEPS = 200
BASE_S0 = 1e-3
BASE_K = 0.1

REFERENCE_PATH = REPO_ROOT / "tests" / "fixtures" / "physics_reference.json"
REFERENCE_XI = np.linspace(0.0, 1.0, 21)
REFERENCE_TOL = 1e-6
REFERENCE_CASES: dict[str, dict[str, float]] = {
    "thermal": {"s0": BASE_S0, "k": BASE_K},
    "thermal_recombination": {"s0": BASE_S0, "k": BASE_K, "r": 1e-4},
    "thermal_desorption": {"s0": BASE_S0, "k": BASE_K, "d0": 1e-5},
    "thermal_cvd": {"s0": BASE_S0, "k": BASE_K, "s_CVD": 1e-6},
}
REFERENCE_NOTE = (
    "Golden physics profiles for tests/test_physics.py. Regenerate with "
    "`python tests/test_physics.py --regenerate`. A test failure against this file means "
    "the solver output changed: only regenerate if that change is intended."
)

# the 0.79-corrected double exponential reproduces the solver's front slope to ~0.1% here
CONSISTENCY_S0_RTOL = 0.02


def solve(
    s0: float,
    k: float,
    r: float = 0.0,
    d0: float = 0.0,
    s_cvd: float = 0.0,
    n: int = N_GRID,
    num_time_steps: int = NUM_TIME_STEPS,
) -> DoseBasedContinuumUnified:
    """Solve the unified continuum model on a reduced grid.

    Args:
        s0: Thermal ALD sticking probability.
        k: Dimensionless dose, also used as the target dose.
        r: Recombination probability.
        d0: Desorption probability.
        s_cvd: CVD sticking probability.
        n: Number of spatial grid points.
        num_time_steps: Number of dose steps.

    Returns:
        The solved simulation object.
    """
    sim = DoseBasedContinuumUnified(
        sticking_prob=s0,
        sticking_prob_cvd=s_cvd,
        recombination_prob=r,
        desorption_prob=d0,
        dim_dose=k,
        AR=AR,
    )
    sim.solve_transient(target_dose=k, N=n, num_time_steps=num_time_steps)
    return sim


def front_position(xi: np.ndarray, theta: np.ndarray, level: float = 0.5) -> float:
    """Return the first depth at which the profile drops below ``level``.

    Args:
        xi: Monotonically increasing depth points.
        theta: Profile values at ``xi``.
        level: Threshold value.

    Returns:
        Linearly interpolated depth of the crossing, or ``xi[-1]`` if never crossed.
    """
    below = np.flatnonzero(theta < level)
    if below.size == 0:
        return float(xi[-1])
    i = below[0]
    if i == 0:
        return float(xi[0])
    return float(np.interp(level, [theta[i], theta[i - 1]], [xi[i], xi[i - 1]]))


def compute_reference() -> dict[str, object]:
    """Compute the golden reference profiles.

    Returns:
        JSON-serialisable dictionary with the grid settings and one profile per case.
    """
    cases = {}
    for name, params in REFERENCE_CASES.items():
        sim = solve(
            params["s0"],
            params["k"],
            r=params.get("r", 0.0),
            d0=params.get("d0", 0.0),
            s_cvd=params.get("s_CVD", 0.0),
        )
        cases[name] = {"params": params, "theta": sim.evaluate_at(REFERENCE_XI).tolist()}
    return {
        "_note": REFERENCE_NOTE,
        "AR": AR,
        "N": N_GRID,
        "num_time_steps": NUM_TIME_STEPS,
        "xi": REFERENCE_XI.tolist(),
        "cases": cases,
    }


def regenerate_reference():
    """Rewrite the golden reference file from the current solver."""
    REFERENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    REFERENCE_PATH.write_text(json.dumps(compute_reference(), indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {REFERENCE_PATH}")


class TestDoseBasedContinuumUnified(unittest.TestCase):
    """Physical properties of the unified continuum solver."""

    @classmethod
    def setUpClass(cls):
        """Solve the baseline thermal case once."""
        cls.base = solve(BASE_S0, BASE_K)

    def test_result_dict_and_shapes(self):
        """The solver returns ``xi``/``theta`` of length N and stores consistent state."""
        sim = DoseBasedContinuumUnified(sticking_prob=BASE_S0, dim_dose=BASE_K, AR=AR)
        result = sim.solve_transient(BASE_K, N=N_GRID, num_time_steps=NUM_TIME_STEPS)
        self.assertEqual(set(result), {"xi", "theta"})
        self.assertEqual(result["xi"].shape, (N_GRID,))
        self.assertEqual(result["theta"].shape, (N_GRID,))
        np.testing.assert_array_equal(result["xi"], np.linspace(0, 1, N_GRID))
        np.testing.assert_array_equal(sim.theta_total, sim.theta_ald + sim.h_cvd)

    def test_entrance_saturated(self):
        """Coverage at the entrance is saturated for a sufficient dose."""
        self.assertAlmostEqual(self.base.theta_total[0], 1.0, places=6)

    def test_thermal_profile_monotonic(self):
        """A thermal ALD profile is non-increasing in depth."""
        self.assertTrue(np.all(np.diff(self.base.theta_total) <= 1e-12))

    def test_thermal_coverage_bounded(self):
        """ALD coverage stays within [0, 1] and no CVD thickness is produced."""
        self.assertTrue(np.all(self.base.theta_ald >= 0.0))
        self.assertTrue(np.all(self.base.theta_ald <= 1.0))
        np.testing.assert_array_equal(self.base.h_cvd, 0.0)

    def test_front_inside_channel(self):
        """The baseline front lies well inside the channel, so the profile is informative."""
        x50 = front_position(self.base.xi, self.base.theta_total)
        self.assertGreater(x50, 0.2)
        self.assertLess(x50, 0.8)

    def test_no_sticking_no_growth(self):
        """Without any sticking there is no growth."""
        sim = solve(0.0, BASE_K)
        np.testing.assert_array_equal(sim.theta_total, 0.0)

    def test_more_dose_penetrates_deeper(self):
        """A larger dose moves the growth front deeper into the channel."""
        fronts = [
            front_position(self.base.xi, solve(BASE_S0, k).theta_total) for k in (0.03, 0.1, 0.3)
        ]
        self.assertTrue(np.all(np.diff(fronts) > 0.05), fronts)

    def test_larger_s0_sharpens_front(self):
        """A larger ``s0`` at fixed dose gives a steeper front.

        In this dose normalisation the penetration depth is set mainly by the dose
        (diffusion-limited), while ``s0`` controls the decay length ``~ 1/(AR sqrt(s0))``.
        """
        slopes = []
        for s0 in (1e-4, 1e-3, 1e-2):
            sim = solve(s0, BASE_K)
            slopes.append(np.max(-np.gradient(sim.theta_total, sim.xi)))
        self.assertTrue(np.all(np.diff(slopes) > 0), slopes)

    def test_recombination_reduces_penetration(self):
        """Recombination is an extra loss channel and shortens penetration."""
        x50_base = front_position(self.base.xi, self.base.theta_total)
        previous = x50_base
        for r in (1e-4, 1e-3):
            sim = solve(BASE_S0, BASE_K, r=r)
            x50 = front_position(sim.xi, sim.theta_total)
            self.assertLess(x50, previous, f"r={r}")
            previous = x50

    def test_cvd_adds_unbounded_thickness(self):
        """CVD adds thickness ``(3/4) AR^2 s_CVD k`` at the entrance, exceeding 1."""
        s_cvd = 1e-5
        sim = solve(BASE_S0, BASE_K, s_cvd=s_cvd)
        self.assertGreater(sim.theta_total[0], 1.0)
        # precursor concentration is 1 at the entrance and the cvd update is exact there
        np.testing.assert_allclose(sim.h_cvd[0], 0.75 * AR**2 * s_cvd * BASE_K, rtol=1e-9)
        self.assertTrue(np.all(sim.theta_ald <= 1.0))
        # cvd consumes precursor too, so the ald front ends up shallower
        self.assertLess(
            front_position(sim.xi, sim.theta_ald),
            front_position(self.base.xi, self.base.theta_ald),
        )

    def test_desorption_lowers_coverage(self):
        """Desorption lowers coverage to the Langmuir value ``s0/(s0 + d0)`` at the entrance."""
        d0 = 1e-5
        sim = solve(BASE_S0, BASE_K, d0=d0)
        self.assertTrue(np.all(sim.theta_total <= self.base.theta_total + 1e-12))
        np.testing.assert_allclose(sim.theta_ald[0], BASE_S0 / (BASE_S0 + d0), rtol=1e-6)

    def test_evaluate_at_before_solve_raises(self):
        """``evaluate_at`` refuses to interpolate before a solve."""
        sim = DoseBasedContinuumUnified(sticking_prob=BASE_S0, dim_dose=BASE_K)
        with self.assertRaises(ValueError):
            sim.evaluate_at(np.array([0.0, 0.5]))

    def test_evaluate_at_interpolates(self):
        """``evaluate_at`` reproduces grid values on grid points."""
        idx = [0, 37, 120, N_GRID - 1]
        np.testing.assert_allclose(
            self.base.evaluate_at(self.base.xi[idx]), self.base.theta_total[idx], rtol=1e-12
        )


class TestSolverStepCount(unittest.TestCase):
    """Number of implicit dose steps taken by ``solve_transient``."""

    def count_steps(self, target_dose: float, num_time_steps: int) -> int:
        """Count the linear solves performed by ``solve_transient``.

        Args:
            target_dose: Target dose passed to the solver.
            num_time_steps: Requested number of dose steps.

        Returns:
            Number of ``spsolve`` calls.
        """
        sim = DoseBasedContinuumUnified(sticking_prob=BASE_S0, dim_dose=target_dose)
        with mock.patch("BAPAO.physics.spsolve", wraps=spsolve) as spy:
            sim.solve_transient(target_dose, N=20, num_time_steps=num_time_steps)
        return spy.call_count

    def test_step_count_for_exact_dose(self):
        """A dose without accumulation error takes exactly ``num_time_steps`` steps."""
        self.assertEqual(self.count_steps(0.1, 200), 200)

    # known bug: float accumulation in the `while current_dose < target_dose` loop adds a step
    @unittest.expectedFailure
    def test_step_count_with_float_accumulation(self):
        """``target_dose=3.3`` with 1000 steps must take 1000 steps, not 1001."""
        self.assertEqual(self.count_steps(3.3, 1000), 1000)


class TestTransientWorker(unittest.TestCase):
    """Tests for the multiprocessing worker (called directly, without a pool)."""

    @classmethod
    def setUpClass(cls):
        """Run the worker once on a plain thermal job."""
        cls.job = {"s0": BASE_S0, "k": BASE_K, "AR": AR}
        cls.returned_job, cls.result = transient_worker(cls.job)

    def test_returns_job_and_profile(self):
        """The worker echoes the job and returns a default-grid profile."""
        self.assertIs(self.returned_job, self.job)
        self.assertEqual(self.result["theta"].shape, (1000,))
        self.assertAlmostEqual(self.result["theta"][0], 1.0, places=6)

    # known bug: transient_worker reads "s0_CVD" while the package uses "s_CVD"
    @unittest.expectedFailure
    def test_s_cvd_job_key_is_used(self):
        """A job with ``s_CVD > 0`` must add CVD thickness."""
        _, result = transient_worker({**self.job, "s_CVD": 1e-5})
        self.assertGreater(result["theta"][0], 1.0)
        self.assertFalse(np.allclose(result["theta"], self.result["theta"]))


class TestPhysicsModel(unittest.TestCase):
    """Tests for the ``PhysicsModel`` wrapper."""

    def test_evaluate_returns_xi_and_shape(self):
        """``evaluate`` returns ``xi`` unchanged and a matching profile."""
        xi = np.linspace(0.0, 1.0, 37)
        xi_out, theta = PhysicsModel(AR=AR, N=N_GRID).evaluate(xi, s0=BASE_S0, k=BASE_K)
        np.testing.assert_array_equal(xi_out, xi)
        self.assertEqual(theta.shape, xi.shape)

    def test_evaluate_matches_direct_solve(self):
        """``evaluate`` forwards all parameters to the unified solver."""
        xi = [0.0, 0.25, 0.5]
        params = {"s0": BASE_S0, "k": BASE_K, "r": 1e-4, "d0": 1e-5, "s_CVD": 1e-6}
        _, theta = PhysicsModel(AR=AR, N=N_GRID).evaluate(xi, **params)
        expected = solve(
            BASE_S0, BASE_K, r=1e-4, d0=1e-5, s_cvd=1e-6, num_time_steps=1000
        ).evaluate_at(np.asarray(xi))
        np.testing.assert_allclose(theta, expected, rtol=1e-12)
        # s_CVD is forwarded, so the entrance exceeds the desorption-limited ALD coverage
        self.assertGreater(theta[0], 1.0)

    def test_evaluate_requires_s0_and_k(self):
        """Missing ``s0`` or ``k`` raises ``KeyError``."""
        model = PhysicsModel(AR=AR, N=N_GRID)
        with self.assertRaises(KeyError):
            model.evaluate([0.0], k=BASE_K)
        with self.assertRaises(KeyError):
            model.evaluate([0.0], s0=BASE_S0)


class TestPhysicsFitterConsistency(unittest.TestCase):
    """The solver profile agrees with the paper's analytic double-exponential model."""

    def test_fit_recovers_s0_from_solver_profile(self):
        """Fitting a default-grid thermal solver profile recovers ``s0`` within 2%.

        Only ``s0`` is compared: the solver's dose ``k`` is not normalised like the
        double-exponential ``k`` (the solver front moves like ``sqrt(2k)``).
        """
        sim = DoseBasedContinuumUnified(sticking_prob=BASE_S0, dim_dose=BASE_K, AR=AR)
        result = sim.solve_transient(target_dose=BASE_K)
        with contextlib.redirect_stdout(io.StringIO()):
            _, fitted = FitModule().fit_profile(result["xi"], result["theta"])
        np.testing.assert_allclose(fitted["sticking_prob"], BASE_S0, rtol=CONSISTENCY_S0_RTOL)


class TestGoldenReference(unittest.TestCase):
    """Golden regression against ``tests/fixtures/physics_reference.json``."""

    @classmethod
    def setUpClass(cls):
        """Load the stored reference."""
        cls.reference = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))

    def test_reference_layout(self):
        """The stored reference matches the current case definitions and grid."""
        self.assertEqual(self.reference["N"], N_GRID)
        self.assertEqual(self.reference["num_time_steps"], NUM_TIME_STEPS)
        self.assertEqual(self.reference["AR"], AR)
        np.testing.assert_allclose(self.reference["xi"], REFERENCE_XI)
        self.assertEqual(set(self.reference["cases"]), set(REFERENCE_CASES))
        for name, case in self.reference["cases"].items():
            self.assertEqual(case["params"], REFERENCE_CASES[name], name)

    def test_profiles_match_reference(self):
        """Every reference case reproduces the stored profile."""
        current = compute_reference()["cases"]
        for name, case in self.reference["cases"].items():
            with self.subTest(case=name):
                np.testing.assert_allclose(
                    current[name]["theta"],
                    case["theta"],
                    rtol=REFERENCE_TOL,
                    atol=REFERENCE_TOL,
                )


if __name__ == "__main__":
    if "--regenerate" in sys.argv:
        regenerate_reference()
    else:
        unittest.main()
