"""Unit tests for parameter names and config validation in ``BAPAO.parameters``."""

import unittest

from BAPAO.parameters import (
    PARAM_ORDER,
    REQUIRED_PARAMS,
    USER_PARAM_ORDER,
    canonicalize_param_names,
    model_columns_for,
    resolve_config_param_names,
    validate_config,
)

VALID_BOUNDS = {"s0": (1e-5, 1e-1), "k": (1e-3, 1e2), "r": (1e-8, 1e-2)}


def make_valid_config() -> dict[str, object]:
    """Build a minimal valid config with sampled s0/k and a fixed d0.

    Returns:
        dict[str, object]: A fresh config mapping that passes ``validate_config``.
    """
    return {
        "names": ("s0", "k"),
        "bounds": {"s0": (1e-5, 1e-1), "k": (1e-3, 1e2)},
        "fixed_params": {"d0": 1e-4},
    }


class TestParameterConstants(unittest.TestCase):
    """Tests for the module-level parameter ordering constants."""

    def test_param_order_matches_model_input_layout(self):
        """PARAM_ORDER is the surrogate input column order."""
        self.assertEqual(PARAM_ORDER, ["xi", "k", "s0", "r", "d0", "s_CVD"])

    def test_required_params_are_s0_and_k(self):
        """s0 and k are always required."""
        self.assertEqual(set(REQUIRED_PARAMS), {"s0", "k"})

    def test_user_param_order_excludes_xi(self):
        """xi is a coordinate, not an inferable parameter."""
        self.assertNotIn("xi", USER_PARAM_ORDER)
        self.assertEqual(set(USER_PARAM_ORDER), set(PARAM_ORDER) - {"xi"})


class TestCanonicalizeParamNames(unittest.TestCase):
    """Tests for ``canonicalize_param_names``."""

    def test_reorders_to_user_param_order(self):
        """Names are returned in USER_PARAM_ORDER regardless of input order."""
        result = canonicalize_param_names(["s_CVD", "r", "k", "d0", "s0"])
        self.assertEqual(result, ("s0", "k", "r", "d0", "s_CVD"))

    def test_removes_duplicates(self):
        """Repeated names appear only once."""
        result = canonicalize_param_names(["k", "s0", "k", "s0", "r"])
        self.assertEqual(result, ("s0", "k", "r"))

    def test_returns_tuple(self):
        """The result is an immutable tuple."""
        self.assertIsInstance(canonicalize_param_names(["k", "s0"]), tuple)

    def test_unknown_parameter_raises(self):
        """Unknown names raise a ValueError mentioning the offending name."""
        with self.assertRaisesRegex(ValueError, "Unknown parameters.*foo"):
            canonicalize_param_names(["s0", "k", "foo"])

    def test_xi_is_rejected_as_unknown(self):
        """xi is not a user parameter and must be rejected."""
        with self.assertRaisesRegex(ValueError, "Unknown parameters"):
            canonicalize_param_names(["s0", "k", "xi"])

    def test_missing_required_parameter_raises(self):
        """Omitting k or s0 raises a ValueError."""
        with self.assertRaisesRegex(ValueError, "Missing required parameters.*k"):
            canonicalize_param_names(["s0", "r"])
        with self.assertRaisesRegex(ValueError, "Missing required parameters.*s0"):
            canonicalize_param_names(["k"])


class TestModelColumnsFor(unittest.TestCase):
    """Tests for ``model_columns_for``."""

    def test_full_set_follows_param_order_without_xi(self):
        """All parameters are returned in PARAM_ORDER with xi dropped."""
        result = model_columns_for(["s0", "k", "r", "d0", "s_CVD"])
        self.assertEqual(result, ("k", "s0", "r", "d0", "s_CVD"))

    def test_k_precedes_s0(self):
        """The model column order differs from the user order (k before s0)."""
        self.assertEqual(model_columns_for(["s0", "k"]), ("k", "s0"))

    def test_subset_keeps_relative_order(self):
        """Optional parameters keep their PARAM_ORDER position."""
        self.assertEqual(model_columns_for(["d0", "s0", "k"]), ("k", "s0", "d0"))
        self.assertEqual(
            model_columns_for(["s_CVD", "r", "k", "s0"]), ("k", "s0", "r", "s_CVD")
        )

    def test_invalid_names_propagate_errors(self):
        """Validation from canonicalize_param_names still applies."""
        with self.assertRaises(ValueError):
            model_columns_for(["s0"])
        with self.assertRaises(ValueError):
            model_columns_for(["s0", "k", "bogus"])


class TestResolveConfigParamNames(unittest.TestCase):
    """Tests for ``resolve_config_param_names``."""

    def test_combines_sampled_and_fixed_names(self):
        """Fixed parameters count towards the resolved name set."""
        config = {"names": ["s0"], "fixed_params": {"k": 10.0, "d0": 1e-3}}
        self.assertEqual(resolve_config_param_names(config), ("s0", "k", "d0"))

    def test_fixed_params_must_be_mapping(self):
        """A non-mapping fixed_params entry raises a TypeError."""
        with self.assertRaises(TypeError):
            resolve_config_param_names(
                {"names": ["s0", "k"], "fixed_params": [("d0", 1.0)]}
            )


class TestValidateConfig(unittest.TestCase):
    """Tests for ``validate_config``."""

    def test_valid_config_returns_normalised_copy(self):
        """Valid configs are returned as a new dict with list/dict containers."""
        config = make_valid_config()
        config["constraint"] = "keep-me"
        result = validate_config(config)

        self.assertIsNot(result, config)
        self.assertEqual(result["names"], ["s0", "k"])
        self.assertIsInstance(result["names"], list)
        self.assertIsInstance(result["bounds"], dict)
        self.assertIsInstance(result["fixed_params"], dict)
        self.assertEqual(result["fixed_params"], {"d0": 1e-4})
        # extra keys such as constraints must survive validation
        self.assertEqual(result["constraint"], "keep-me")

    def test_does_not_mutate_input(self):
        """The input config and its containers are left untouched."""
        config = make_valid_config()
        result = validate_config(config)
        result["bounds"]["r"] = (1.0, 2.0)
        result["fixed_params"]["s_CVD"] = 1.0

        self.assertEqual(config["names"], ("s0", "k"))
        self.assertNotIn("r", config["bounds"])
        self.assertNotIn("s_CVD", config["fixed_params"])

    def test_missing_fixed_params_defaults_to_empty_dict(self):
        """fixed_params is optional and normalised to an empty dict."""
        result = validate_config({"names": ["s0", "k"], "bounds": VALID_BOUNDS})
        self.assertEqual(result["fixed_params"], {})

    def test_missing_names_raises(self):
        """A config without 'names' is rejected."""
        with self.assertRaisesRegex(ValueError, "names"):
            validate_config({"bounds": VALID_BOUNDS})

    def test_missing_bounds_raises(self):
        """A config without 'bounds' is rejected."""
        with self.assertRaisesRegex(ValueError, "bounds"):
            validate_config({"names": ["s0", "k"]})

    def test_sampled_and_fixed_overlap_raises(self):
        """A parameter cannot be both sampled and fixed."""
        config = {
            "names": ["s0", "k"],
            "bounds": VALID_BOUNDS,
            "fixed_params": {"k": 1.0},
        }
        with self.assertRaisesRegex(ValueError, "both sampled and fixed"):
            validate_config(config)

    def test_missing_required_parameter_raises(self):
        """k must be either sampled or fixed."""
        with self.assertRaisesRegex(ValueError, "Missing required"):
            validate_config({"names": ["s0"], "bounds": VALID_BOUNDS})

    def test_required_parameter_may_be_fixed(self):
        """Fixing k satisfies the required-parameter check."""
        config = {"names": ["s0"], "bounds": VALID_BOUNDS, "fixed_params": {"k": 5.0}}
        self.assertEqual(validate_config(config)["fixed_params"], {"k": 5.0})

    def test_bounds_must_be_mapping(self):
        """Non-mapping bounds raise a TypeError."""
        with self.assertRaises(TypeError):
            validate_config(
                {"names": ["s0", "k"], "bounds": [(1e-5, 1e-1), (1e-3, 1e2)]}
            )

    def test_fixed_params_must_be_mapping(self):
        """Non-mapping fixed_params raise a TypeError."""
        config = {"names": ["s0", "k"], "bounds": VALID_BOUNDS, "fixed_params": ["d0"]}
        with self.assertRaises(TypeError):
            validate_config(config)

    def test_missing_bounds_for_sampled_parameter_raises(self):
        """Every sampled parameter needs bounds."""
        config = {"names": ["s0", "k", "d0"], "bounds": VALID_BOUNDS}
        with self.assertRaisesRegex(ValueError, "Missing bounds for parameter 'd0'"):
            validate_config(config)

    def test_non_positive_bounds_raise(self):
        """Zero or negative bounds are rejected (sampling happens in log space)."""
        for lo, hi in [(0.0, 1.0), (-1.0, 1.0), (-2.0, -1.0)]:
            with self.subTest(lo=lo, hi=hi):
                config = {
                    "names": ["s0", "k"],
                    "bounds": {**VALID_BOUNDS, "s0": (lo, hi)},
                }
                with self.assertRaisesRegex(ValueError, "strictly positive"):
                    validate_config(config)

    def test_lower_bound_not_below_upper_raises(self):
        """lo must be strictly smaller than hi."""
        for lo, hi in [(1.0, 1.0), (2.0, 1.0)]:
            with self.subTest(lo=lo, hi=hi):
                config = {
                    "names": ["s0", "k"],
                    "bounds": {**VALID_BOUNDS, "k": (lo, hi)},
                }
                with self.assertRaisesRegex(ValueError, "lo < hi"):
                    validate_config(config)

    def test_unknown_fixed_parameter_raises(self):
        """Fixed parameters must be known user parameters."""
        config = {
            "names": ["s0", "k"],
            "bounds": VALID_BOUNDS,
            "fixed_params": {"T": 300.0},
        }
        with self.assertRaises(ValueError):
            validate_config(config)

    def test_non_positive_fixed_values_raise(self):
        """Fixed values must be strictly positive."""
        for value in [0.0, -1.0]:
            with self.subTest(value=value):
                config = {
                    "names": ["s0", "k"],
                    "bounds": VALID_BOUNDS,
                    "fixed_params": {"d0": value},
                }
                with self.assertRaisesRegex(ValueError, "strictly positive"):
                    validate_config(config)

    def test_none_fixed_value_raises(self):
        """None is not a valid fixed value."""
        config = {
            "names": ["s0", "k"],
            "bounds": VALID_BOUNDS,
            "fixed_params": {"d0": None},
        }
        with self.assertRaisesRegex(ValueError, "cannot be None"):
            validate_config(config)

    def test_fixed_value_sequences_are_validated_elementwise(self):
        """Sequences of fixed values are checked entry by entry."""
        ok = {
            "names": ["s0"],
            "bounds": VALID_BOUNDS,
            "fixed_params": {"k": [1.0, 2.0]},
        }
        self.assertEqual(validate_config(ok)["fixed_params"], {"k": [1.0, 2.0]})

        for bad in ([1.0, 0.0], (2.0, -3.0), [1.0, None], [[1.0], [-1.0]]):
            with self.subTest(bad=bad):
                config = {
                    "names": ["s0"],
                    "bounds": VALID_BOUNDS,
                    "fixed_params": {"k": bad},
                }
                with self.assertRaises(ValueError):
                    validate_config(config)


if __name__ == "__main__":
    unittest.main()
