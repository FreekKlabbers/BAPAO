"""Unit tests for the helpers in ``BAPAO.utils``."""

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from BAPAO.utils import load_experimental_profile_csv, uniform_log_sample

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_DATA_DIR = REPO_ROOT / "examples" / "example_data"
EXAMPLE_FILES = [EXAMPLE_DATA_DIR / f"TMA_Puurunen_{i}.csv" for i in (1, 2, 3)]
EXPECTED_KEYS = {"dataset_name", "source_path", "xi_obs", "theta_obs", "num_points"}
RANDOM_STATE = 42


class TestLoadExperimentalProfileCsv(unittest.TestCase):
    """Tests for ``load_experimental_profile_csv``."""

    def setUp(self):
        """Create a temporary directory for synthetic CSV files."""
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self):
        """Remove the temporary directory."""
        self._tmp.cleanup()

    def write_csv(self, text: str, name: str = "profile.csv", encoding: str = "utf-8") -> Path:
        """Write a CSV file into the temporary directory.

        Args:
            text: File contents.
            name: File name.
            encoding: Text encoding to write with.

        Returns:
            Path to the written file.
        """
        path = self.tmp_dir / name
        path.write_text(text, encoding=encoding)
        return path

    def test_example_files_load(self):
        """The bundled Puurunen profiles load with sane values."""
        for path in EXAMPLE_FILES:
            with self.subTest(path=path.name):
                data = load_experimental_profile_csv(path)

                self.assertEqual(set(data), EXPECTED_KEYS)
                self.assertEqual(data["dataset_name"], path.stem)
                self.assertEqual(Path(data["source_path"]), path.resolve())
                xi = data["xi_obs"]
                theta = data["theta_obs"]
                self.assertIsInstance(xi, np.ndarray)
                self.assertEqual(xi.dtype, float)
                self.assertEqual(data["num_points"], xi.size)
                self.assertEqual(theta.shape, xi.shape)
                self.assertGreater(data["num_points"], 50)
                self.assertTrue(np.all((xi >= 0.0) & (xi <= 1.0)))
                self.assertTrue(np.all(np.diff(xi) > 0.0))
                self.assertTrue(np.all((theta >= 0.0) & (theta <= 1.0)))
                # profiles start saturated and decay to (near) zero
                self.assertGreater(theta[0], 0.9)
                self.assertLess(theta[-1], 0.1)

    def test_example_row_counts(self):
        """Each example file yields one observation per data row."""
        for path in EXAMPLE_FILES:
            with self.subTest(path=path.name):
                n_rows = len(path.read_text(encoding="utf-8-sig").strip().splitlines()) - 1
                self.assertEqual(load_experimental_profile_csv(path)["num_points"], n_rows)

    def test_accepts_string_path(self):
        """A str path works as well as a Path."""
        data = load_experimental_profile_csv(str(EXAMPLE_FILES[0]))
        self.assertEqual(data["dataset_name"], "TMA_Puurunen_1")

    def test_parses_values_and_handles_bom(self):
        """Values are parsed exactly and a UTF-8 BOM does not break the header."""
        path = self.write_csv(
            "Distance,Normalized signal,Extra\n0.0,1.0,a\n0.25,0.5,b\n0.5,0.0,c\n",
            encoding="utf-8-sig",
        )
        data = load_experimental_profile_csv(path)
        np.testing.assert_array_equal(data["xi_obs"], [0.0, 0.25, 0.5])
        np.testing.assert_array_equal(data["theta_obs"], [1.0, 0.5, 0.0])
        self.assertEqual(data["num_points"], 3)
        self.assertEqual(data["dataset_name"], "profile")

    def test_missing_columns_raise(self):
        """Files without both required columns are rejected."""
        for header in ("Distance,Signal", "Depth,Normalized signal", "Distance"):
            with self.subTest(header=header):
                path = self.write_csv(f"{header}\n0.0,1.0\n")
                with self.assertRaisesRegex(ValueError, "must contain"):
                    load_experimental_profile_csv(path)

    def test_empty_file_raises(self):
        """A completely empty file has no header."""
        path = self.write_csv("")
        with self.assertRaisesRegex(ValueError, "No CSV header"):
            load_experimental_profile_csv(path)

    def test_header_only_raises(self):
        """A header without data rows has no observations."""
        path = self.write_csv("Distance,Normalized signal\n")
        with self.assertRaisesRegex(ValueError, "did not contain any observations"):
            load_experimental_profile_csv(path)

    def test_non_numeric_value_raises(self):
        """Unparseable values raise a ValueError."""
        path = self.write_csv("Distance,Normalized signal\n0.0,high\n")
        with self.assertRaises(ValueError):
            load_experimental_profile_csv(path)

    def test_missing_file_raises(self):
        """A non-existent path raises FileNotFoundError."""
        with self.assertRaises(FileNotFoundError):
            load_experimental_profile_csv(self.tmp_dir / "missing.csv")


class TestUniformLogSample(unittest.TestCase):
    """Tests for ``uniform_log_sample``."""

    def test_samples_within_bounds(self):
        """All samples lie within [low, high]."""
        rng = np.random.default_rng(RANDOM_STATE)
        samples = uniform_log_sample(1e-6, 1e-1, rng=rng, size=10_000)
        self.assertEqual(samples.shape, (10_000,))
        self.assertTrue(np.all(samples >= 1e-6))
        self.assertTrue(np.all(samples <= 1e-1))

    def test_log_samples_are_uniform(self):
        """The log of the samples is roughly uniform across decades."""
        rng = np.random.default_rng(RANDOM_STATE)
        log_samples = np.log10(uniform_log_sample(1e-6, 1e-2, rng=rng, size=40_000))
        counts, _ = np.histogram(log_samples, bins=4, range=(-6.0, -2.0))
        np.testing.assert_allclose(counts / log_samples.size, 0.25, atol=0.02)

    def test_reproducible_with_seeded_generator(self):
        """Equal seeds give identical samples, matching exp of a log-uniform draw."""
        first = uniform_log_sample(1e-3, 10.0, rng=np.random.default_rng(RANDOM_STATE), size=5)
        second = uniform_log_sample(1e-3, 10.0, rng=np.random.default_rng(RANDOM_STATE), size=5)
        np.testing.assert_array_equal(first, second)

        reference = np.exp(
            np.random.default_rng(RANDOM_STATE).uniform(math.log(1e-3), math.log(10.0), 5)
        )
        np.testing.assert_allclose(first, reference)

    def test_size_tuple(self):
        """Tuple sizes produce arrays of that shape."""
        samples = uniform_log_sample(1.0, 2.0, rng=np.random.default_rng(RANDOM_STATE), size=(3, 4))
        self.assertEqual(samples.shape, (3, 4))

    def test_scalar_when_size_is_none(self):
        """Without a size a single float is returned."""
        sample = uniform_log_sample(1.0, 2.0, rng=np.random.default_rng(RANDOM_STATE))
        self.assertEqual(np.ndim(sample), 0)
        self.assertTrue(1.0 <= float(sample) <= 2.0)

    def test_without_rng_uses_global_state(self):
        """Without rng the legacy global numpy generator is used."""
        state = np.random.get_state()
        try:
            np.random.seed(RANDOM_STATE)
            first = uniform_log_sample(1e-2, 1.0, size=3)
            np.random.seed(RANDOM_STATE)
            second = uniform_log_sample(1e-2, 1.0, size=3)
        finally:
            np.random.set_state(state)
        np.testing.assert_array_equal(first, second)

    def test_invalid_bounds_raise(self):
        """low must be positive and strictly below high."""
        for low, high in [(0.0, 1.0), (-1.0, 1.0), (1.0, 1.0), (2.0, 1.0)]:
            with self.subTest(low=low, high=high), self.assertRaises(ValueError):
                uniform_log_sample(low, high, rng=np.random.default_rng(RANDOM_STATE))


if __name__ == "__main__":
    unittest.main()
