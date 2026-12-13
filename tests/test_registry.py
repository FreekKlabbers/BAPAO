"""Tests for the surrogate registry and golden regressions for the bundled surrogates.

The golden values live in tests/fixtures/surrogate_reference.json. After an intentional
change to the weights or architecture, regenerate them with::

    python tests/test_registry.py --regenerate
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import patch

import numpy as np

from BAPAO import registry
from BAPAO.parameters import model_columns_for
from BAPAO.physics import PhysicsModel
from BAPAO.registry import (
    MODEL_REGISTRY,
    ModelSpec,
    available_models,
    build_surrogate,
    default_model_directories,
    register_model_instance,
    register_model_spec,
)
from BAPAO.surrogates import SurrogateModel

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_MODEL_DIR = Path(registry.__file__).resolve().parent / "models"
FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "surrogate_reference.json"

BUNDLED_MODELS: dict[tuple[str, ...], str] = {
    ("s0", "k"): "model_final_lbfgs_dnn_thermal.weights.h5",
    ("s0", "k", "d0"): "model_final_lbfgs_dnn_desorp.weights.h5",
    ("s0", "k", "r"): "model_final_lbfgs_dnn_plasma.weights.h5",
    ("s0", "k", "r", "d0"): "model_final_lbfgs_dnn_desorp_recomb.weights.h5",
    ("s0", "k", "s_CVD"): "model_final_lbfgs_dnn_thermal_cvd.weights.h5",
    ("s0", "k", "r", "s_CVD"): "model_final_lbfgs_dnn_plasma_cvd.weights.h5",
    ("s0", "k", "d0", "s_CVD"): "model_final_lbfgs_dnn_desorp_cvd.weights.h5",
    (
        "s0",
        "k",
        "r",
        "d0",
        "s_CVD",
    ): "model_final_lbfgs_dnn_desorp_recomb_cvd.weights.h5",
}

# "mid" saturates the feature (theta ~ 1 everywhere); "front" puts a coverage front
# inside it
REFERENCE_POINTS: dict[str, dict[str, float]] = {
    "mid": {"s0": 1e-3, "k": 1.0, "r": 1e-7, "d0": 1e-6, "s_CVD": 1e-8},
    "front": {"s0": 1e-2, "k": 0.3, "r": 1e-5, "d0": 1e-4, "s_CVD": 1e-6},
}
REFERENCE_XI = np.linspace(0.0, 1.0, 11)

# float32 network plus oneDNN/platform differences between Windows and Linux;
# don't tighten
GOLDEN_ATOL = 1e-4
# plausible output band for a normalised thickness profile, allowing for network
# overshoot
THETA_RANGE = (-0.2, 1.3)

THERMAL_AR = 1000
THERMAL_PHYSICS_ATOL = 0.02

FIXTURE_NOTE = (
    "Golden surrogate outputs for tests/test_registry.py. "
    "Each model is evaluated at the "
    "parameter points in 'points' "
    "(only the parameters in the model key are used) on 'xi'. "
    "If a change to weights, architecture or dependencies "
    "intentionally alters predictions, "
    "regenerate with: python tests/test_registry.py --regenerate"
)


def _model_label(key: Sequence[str]) -> str:
    """Build the JSON key for a registry key.

    Args:
        key (Sequence[str]): Canonical parameter names of the model.

    Returns:
        str: The names joined by commas, e.g. "s0,k,r".
    """
    return ",".join(key)


def _point_params(key: Sequence[str], point: dict[str, float]) -> dict[str, float]:
    """Select the parameters of a reference point that a model uses.

    Args:
        key (Sequence[str]): Canonical parameter names of the model.
        point (dict[str, float]): Values for all parameters.

    Returns:
        dict[str, float]: The subset of point restricted to key.
    """
    return {name: point[name] for name in key}


def _snapshot_registry(test_case: unittest.TestCase):
    """Snapshot MODEL_REGISTRY and restore it when the test finishes.

    Args:
        test_case (unittest.TestCase): The test whose cleanup restores the registry.
    """
    saved = dict(MODEL_REGISTRY)

    def restore():
        """Put the saved registry entries back."""
        MODEL_REGISTRY.clear()
        MODEL_REGISTRY.update(saved)

    test_case.addCleanup(restore)


def _compute_reference() -> dict[str, object]:
    """Evaluate every bundled surrogate at the reference points.

    Returns:
        dict[str, object]: The fixture content as a JSON-serialisable dictionary.
    """
    models: dict[str, dict[str, list[float]]] = {}
    for key in BUNDLED_MODELS:
        surrogate = build_surrogate(key)
        models[_model_label(key)] = {
            name: [
                round(float(value), 7)
                for value in surrogate.evaluate(
                    REFERENCE_XI, **_point_params(key, point)
                )[1]
            ]
            for name, point in REFERENCE_POINTS.items()
        }
    return {
        "_note": FIXTURE_NOTE,
        "xi": REFERENCE_XI.tolist(),
        "points": REFERENCE_POINTS,
        "models": models,
    }


def _regenerate_fixture():
    """Recompute the golden values and write them to FIXTURE_PATH."""
    FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(_compute_reference(), indent=2) + "\n"
    FIXTURE_PATH.write_text(content, encoding="utf-8")
    print(f"Wrote {FIXTURE_PATH}")


class FakeNetwork:
    """Fake Keras model returning a constant profile and recording weight loading."""

    def __init__(self, model_columns: tuple[str, ...]):
        """Store the columns the builder was called with.

        Args:
            model_columns (tuple[str, ...]): Columns passed by the registry to the
                builder.
        """
        self.model_columns = model_columns
        self.input_shapes: list[tuple[int, ...]] = []
        self.loaded_from: list[Path] = []

    def __call__(self, inputs: np.ndarray, training: bool = False) -> np.ndarray:
        """Return 0.5 for every input row.

        Args:
            inputs (np.ndarray): Input matrix; its shape is recorded.
            training (bool): Ignored.

        Returns:
            np.ndarray: float32 array of shape (n_rows, 1) filled with 0.5.
        """
        self.input_shapes.append(tuple(np.shape(inputs)))
        return np.full((np.shape(inputs)[0], 1), 0.5, dtype=np.float32)

    def load_weights(self, path: Path):
        """Record the weight path instead of loading anything.

        Args:
            path (Path): Path of the weight file.
        """
        self.loaded_from.append(Path(path))


class CountingBuilder:
    """Builder that creates FakeNetwork instances and counts calls."""

    def __init__(self):
        """Start with no built models."""
        self.built: list[FakeNetwork] = []

    def __call__(self, model_columns: tuple[str, ...]) -> FakeNetwork:
        """Build and remember a FakeNetwork.

        Args:
            model_columns (tuple[str, ...]): Columns passed by the registry.

        Returns:
            FakeNetwork: A new FakeNetwork.
        """
        network = FakeNetwork(model_columns)
        self.built.append(network)
        return network


class TestBundledRegistry(unittest.TestCase):
    """Static checks on the bundled registry entries (no weights are loaded)."""

    def test_all_bundled_keys_registered(self):
        """All eight bundled parameter sets are present in MODEL_REGISTRY."""
        for key in BUNDLED_MODELS:
            with self.subTest(key=key):
                self.assertIn(key, MODEL_REGISTRY)

    def test_weight_filenames(self):
        """Each bundled spec points at its expected weight file."""
        for key, filename in BUNDLED_MODELS.items():
            with self.subTest(key=key):
                self.assertEqual(MODEL_REGISTRY[key].weight_filename, filename)

    def test_weight_files_exist(self):
        """Every bundled weight file is shipped inside the package."""
        for key, filename in BUNDLED_MODELS.items():
            with self.subTest(key=key):
                self.assertTrue((PACKAGE_MODEL_DIR / filename).is_file(), filename)

    def test_model_columns_start_with_k(self):
        """Network input column 1 is log10(k), so k must be the first model column."""
        for key in BUNDLED_MODELS:
            with self.subTest(key=key):
                columns = MODEL_REGISTRY[key].model_columns
                self.assertEqual(columns, model_columns_for(key))
                self.assertEqual(columns[0], "k")

    def test_available_models_descriptions(self):
        """available_models() gives each bundled model a 'Bundled ...' description."""
        models = available_models()
        for key in BUNDLED_MODELS:
            with self.subTest(key=key):
                self.assertTrue(models[key].startswith("Bundled "), models[key])
                self.assertEqual(models[key], MODEL_REGISTRY[key].description)

    def test_available_models_default_description(self):
        """A model registered without description is listed as 'registered'."""
        _snapshot_registry(self)
        register_model_instance(("s0", "k", "r"), FakeNetwork(("k", "s0", "r")))
        self.assertEqual(available_models()[("s0", "k", "r")], "registered")


class TestDefaultModelDirectories(unittest.TestCase):
    """Tests for default_model_directories()."""

    def test_package_directory_first(self):
        """The package models/ directory has the highest precedence."""
        with patch.dict(os.environ):
            os.environ.pop("BAPAO_MODEL_DIRS", None)
            directories = default_model_directories()
        self.assertEqual(directories[0], PACKAGE_MODEL_DIR)

    def test_env_var_appends_directories(self):
        """BAPAO_MODEL_DIRS entries are appended in order, skipping empty entries."""
        with (
            tempfile.TemporaryDirectory() as first,
            tempfile.TemporaryDirectory() as second,
        ):
            value = os.pathsep.join([first, "", second])
            with patch.dict(os.environ, {"BAPAO_MODEL_DIRS": value}):
                directories = default_model_directories()
        self.assertEqual(directories[-2:], [Path(first), Path(second)])
        self.assertNotIn(Path(""), directories)

    def test_duplicates_removed(self):
        """Repeated directories (including the package one) appear only once."""
        with tempfile.TemporaryDirectory() as extra:
            value = os.pathsep.join([extra, str(PACKAGE_MODEL_DIR), extra])
            with patch.dict(os.environ, {"BAPAO_MODEL_DIRS": value}):
                directories = default_model_directories()
        self.assertEqual(len(directories), len(set(directories)))
        self.assertEqual(directories.count(Path(extra)), 1)
        self.assertEqual(directories[0], PACKAGE_MODEL_DIR)


class TestModelLoading(unittest.TestCase):
    """Tests for build_surrogate() lookup, loading, errors and caching on fakes."""

    def setUp(self):
        """Restore the global registry after every test."""
        _snapshot_registry(self)

    def test_unknown_combination_lists_available(self):
        """An unregistered combination raises ValueError listing the registered ones."""
        del MODEL_REGISTRY[("s0", "k", "r")]
        with self.assertRaises(ValueError) as context:
            build_surrogate(["s0", "k", "r"])
        message = str(context.exception)
        self.assertIn("No surrogate model is registered", message)
        self.assertIn("Available", message)
        self.assertIn(str(("s0", "k")), message)

    def test_unknown_parameter_name(self):
        """An unknown parameter name raises ValueError."""
        with self.assertRaisesRegex(ValueError, "Unknown parameters"):
            build_surrogate(["s0", "k", "bogus"])

    def test_missing_weights_raise(self):
        """A spec whose weight file cannot be found raises FileNotFoundError."""
        register_model_spec(
            ("s0", "k", "r"), weight_filename="does_not_exist.weights.h5"
        )
        with self.assertRaisesRegex(FileNotFoundError, "does_not_exist.weights.h5"):
            build_surrogate(["s0", "k", "r"])

    def test_spec_without_weights_raises(self):
        """A spec with neither weight file nor instance raises FileNotFoundError."""
        register_model_spec(("s0", "k", "r"))
        with self.assertRaisesRegex(FileNotFoundError, "No weight file is configured"):
            build_surrogate(["s0", "k", "r"])

    def test_register_model_instance_round_trip(self):
        """A registered instance is returned by build_surrogate and evaluates."""
        network = FakeNetwork(("k", "s0", "d0"))
        register_model_instance(
            ["d0", "k", "s0"], network, description="fake desorption"
        )

        surrogate = build_surrogate(["s0", "k", "d0"])
        self.assertIsInstance(surrogate, SurrogateModel)
        self.assertIs(surrogate.model, network)
        self.assertEqual(surrogate.active_param_names, ("s0", "k", "d0"))
        self.assertEqual(surrogate.model_columns, ("k", "s0", "d0"))
        self.assertEqual(available_models()[("s0", "k", "d0")], "fake desorption")

        _, theta = surrogate.evaluate([0.0, 1.0], s0=0.1, k=1.0, d0=1e-3)
        np.testing.assert_array_equal(theta, [0.5, 0.5])
        self.assertEqual(network.input_shapes[-1], (2, 4))

    def test_weights_found_via_env_dirs_and_cached(self):
        """Weights are found through BAPAO_MODEL_DIRS and the built model is cached."""
        builder = CountingBuilder()
        filename = "fake_model.weights.h5"
        register_model_spec(("s0", "k", "r"), weight_filename=filename, builder=builder)

        with tempfile.TemporaryDirectory() as tmp:
            weight_path = Path(tmp) / filename
            weight_path.write_bytes(b"")
            with patch.dict(os.environ, {"BAPAO_MODEL_DIRS": tmp}):
                first = build_surrogate(["s0", "k", "r"])
                second = build_surrogate(["s0", "k", "r"])

        self.assertEqual(len(builder.built), 1)
        network = builder.built[0]
        self.assertEqual(network.model_columns, ("k", "s0", "r"))
        self.assertEqual(network.loaded_from, [weight_path])
        # the registry runs one dummy forward pass of shape (1, n_columns + 1) before
        # loading
        self.assertEqual(network.input_shapes[0], (1, 4))
        self.assertIs(first.model, network)
        self.assertIs(second.model, network)
        self.assertIs(MODEL_REGISTRY[("s0", "k", "r")].model_instance, network)

    def test_candidate_paths_without_filename(self):
        """A spec without weight filename only searches its explicit search paths."""
        spec = ModelSpec(active_param_names=("s0", "k"), model_columns=("k", "s0"))
        self.assertEqual(spec.candidate_paths(), [])


class TestBundledSurrogates(unittest.TestCase):
    """Loads every bundled surrogate once and checks how it builds and evaluates."""

    surrogates: dict[tuple[str, ...], SurrogateModel]

    @classmethod
    def setUpClass(cls):
        """Build all bundled surrogates once."""
        cls.surrogates = {key: build_surrogate(key) for key in BUNDLED_MODELS}

    def test_outputs_finite_and_plausible(self):
        """Every model gives finite float32 output in THETA_RANGE at both points."""
        for key, surrogate in self.surrogates.items():
            for name, point in REFERENCE_POINTS.items():
                with self.subTest(key=key, point=name):
                    xi, theta = surrogate.evaluate(
                        REFERENCE_XI, **_point_params(key, point)
                    )
                    self.assertEqual(theta.shape, xi.shape)
                    self.assertEqual(theta.dtype, np.float32)
                    self.assertTrue(np.all(np.isfinite(theta)))
                    self.assertGreaterEqual(theta.min(), THETA_RANGE[0])
                    self.assertLessEqual(theta.max(), THETA_RANGE[1])

    def test_entrance_fully_covered(self):
        """At the mid-range point the profile starts near theta = 1 at xi = 0."""
        for key, surrogate in self.surrogates.items():
            with self.subTest(key=key):
                params = _point_params(key, REFERENCE_POINTS["mid"])
                _, theta = surrogate.evaluate([0.0], **params)
                self.assertAlmostEqual(float(theta[0]), 1.0, delta=0.05)

    def test_build_cached_on_spec(self):
        """A second build_surrogate reuses the cached model instance."""
        for key, surrogate in self.surrogates.items():
            with self.subTest(key=key):
                self.assertIs(MODEL_REGISTRY[key].model_instance, surrogate.model)
                self.assertIs(build_surrogate(key).model, surrogate.model)

    def test_build_from_config_dict(self):
        """A config dict with names and fixed_params resolves to the right model."""
        config = {"names": ["s0", "k"], "fixed_params": {"d0": 1e-6, "r": 1e-7}}
        surrogate = build_surrogate(config)
        self.assertEqual(surrogate.active_param_names, ("s0", "k", "r", "d0"))
        self.assertIs(surrogate.model, self.surrogates[("s0", "k", "r", "d0")].model)

    def test_build_from_list_any_order(self):
        """A list of names in any order resolves to the canonical key."""
        surrogate = build_surrogate(["s_CVD", "k", "s0"])
        self.assertEqual(surrogate.active_param_names, ("s0", "k", "s_CVD"))
        self.assertEqual(surrogate.model_columns, ("k", "s0", "s_CVD"))

    def test_build_with_fixed_params_argument(self):
        """fixed_params keys are merged into the lookup key."""
        surrogate = build_surrogate(["s0", "k"], fixed_params={"s_CVD": 1e-8})
        self.assertEqual(surrogate.active_param_names, ("s0", "k", "s_CVD"))

    def test_vectorised_matches_loop(self):
        """Evaluating three walkers at once equals three single-walker evaluations."""
        walker_s0 = [1e-3, 3e-3, 1e-2]
        walker_k = [1.0, 0.5, 0.3]
        for key, surrogate in self.surrogates.items():
            with self.subTest(key=key):
                fixed = {
                    name: value
                    for name, value in REFERENCE_POINTS["front"].items()
                    if name in key and name not in ("s0", "k")
                }
                _, batch = surrogate.evaluate(
                    REFERENCE_XI, s0=walker_s0, k=walker_k, **fixed
                )
                self.assertEqual(batch.shape, (3, len(REFERENCE_XI)))
                for idx, (s0, k) in enumerate(zip(walker_s0, walker_k, strict=True)):
                    _, single = surrogate.evaluate(REFERENCE_XI, s0=s0, k=k, **fixed)
                    np.testing.assert_allclose(batch[idx], single, atol=1e-5)


class TestGoldenRegression(unittest.TestCase):
    """Compares every bundled surrogate against the stored golden outputs."""

    reference: dict[str, object]

    @classmethod
    def setUpClass(cls):
        """Load the golden fixture."""
        cls.reference = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))

    def test_fixture_matches_test_setup(self):
        """The fixture was generated with the current xi grid, points and model set."""
        np.testing.assert_allclose(self.reference["xi"], REFERENCE_XI)
        self.assertEqual(self.reference["points"], REFERENCE_POINTS)
        self.assertEqual(
            set(self.reference["models"]), {_model_label(key) for key in BUNDLED_MODELS}
        )

    def test_predictions_match_golden_values(self):
        """Every model reproduces its golden outputs within GOLDEN_ATOL."""
        for key in BUNDLED_MODELS:
            surrogate = build_surrogate(key)
            expected_by_point = self.reference["models"][_model_label(key)]
            for name, point in REFERENCE_POINTS.items():
                with self.subTest(key=key, point=name):
                    _, theta = surrogate.evaluate(
                        REFERENCE_XI, **_point_params(key, point)
                    )
                    np.testing.assert_allclose(
                        theta,
                        expected_by_point[name],
                        rtol=0,
                        atol=GOLDEN_ATOL,
                        err_msg=(
                            "Surrogate output changed; if intentional, run "
                            "python tests/test_registry.py --regenerate"
                        ),
                    )


class TestThermalPhysicsAgreement(unittest.TestCase):
    """Sanity check of the thermal surrogate against the physics solver."""

    def test_thermal_surrogate_matches_physics(self):
        """At s0=1e-3, k=1 (AR=1000) the surrogate is within 0.02 of the physics."""
        # measured at ~0.004; other models are not compared as their training ranges
        # are unknown
        xi = np.linspace(0.0, 1.0, 51)
        params = {"s0": 1e-3, "k": 1.0}
        _, physics = PhysicsModel(AR=THERMAL_AR).evaluate(xi, **params)
        _, surrogate = build_surrogate(("s0", "k")).evaluate(xi, **params)
        self.assertLess(
            float(np.max(np.abs(physics - surrogate))), THERMAL_PHYSICS_ATOL
        )


if __name__ == "__main__":
    if "--regenerate" in sys.argv:
        _regenerate_fixture()
    else:
        unittest.main()
