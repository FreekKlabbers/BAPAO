"""Tests for the public API exposed by the top-level BAPAO package."""

from __future__ import annotations

import unittest

import keras

import BAPAO

EXPECTED_DTYPE_POLICY = "float32"


class TestPublicApi(unittest.TestCase):
    """Checks on BAPAO.__all__, __version__ and import side effects."""

    def test_all_names_are_attributes(self):
        """Every name in __all__ exists on the package."""
        for name in BAPAO.__all__:
            with self.subTest(name=name):
                self.assertTrue(hasattr(BAPAO, name), name)

    def test_all_has_no_duplicates(self):
        """__all__ lists each name once."""
        self.assertEqual(len(BAPAO.__all__), len(set(BAPAO.__all__)))

    def test_version_is_non_empty_string(self):
        """__version__ is a non-empty string."""
        self.assertIsInstance(BAPAO.__version__, str)
        self.assertTrue(BAPAO.__version__.strip())

    def test_registry_reexports_are_the_module_objects(self):
        """Re-exported registry objects are the module objects, not copies."""
        from BAPAO import registry

        self.assertIs(BAPAO.MODEL_REGISTRY, registry.MODEL_REGISTRY)
        self.assertIs(BAPAO.build_surrogate, registry.build_surrogate)

    def test_import_sets_float32_dtype_policy(self):
        """Importing BAPAO sets the global keras dtype policy to float32."""
        # set by BAPAO.architectures at import time; the CVD surrogates need float32
        self.assertEqual(
            keras.mixed_precision.global_policy().name, EXPECTED_DTYPE_POLICY
        )


if __name__ == "__main__":
    unittest.main()
