"""Unit tests for the physical constraint helpers in ``BAPAO.constraints``."""

import unittest

import numpy as np

from BAPAO.constraints import (
    constraint_s0_gt_d0,
    constraint_s0_gt_s_cvd,
    default_physical_constraint,
)


class TestConstraintS0GtD0(unittest.TestCase):
    """Tests for ``constraint_s0_gt_d0``."""

    def test_satisfied_when_s0_exceeds_d0(self):
        """s0 > d0 passes."""
        self.assertTrue(constraint_s0_gt_d0({"s0": 0.8, "d0": 0.1}))

    def test_violated_when_s0_below_d0(self):
        """s0 < d0 fails."""
        self.assertFalse(constraint_s0_gt_d0({"s0": 0.05, "d0": 0.1}))

    def test_equality_is_violation(self):
        """The inequality is strict."""
        self.assertFalse(constraint_s0_gt_d0({"s0": 0.1, "d0": 0.1}))

    def test_returns_python_bool_for_numpy_scalars(self):
        """Numpy scalar inputs give a plain bool."""
        result = constraint_s0_gt_d0({"s0": np.float64(0.2), "d0": np.array(0.1)})
        self.assertIs(result, True)

    def test_missing_key_raises(self):
        """Both parameters are required."""
        with self.assertRaises(KeyError):
            constraint_s0_gt_d0({"s0": 0.1})


class TestConstraintS0GtSCvd(unittest.TestCase):
    """Tests for ``constraint_s0_gt_s_cvd``."""

    def test_satisfied_when_s0_exceeds_s_cvd(self):
        """s0 > s_CVD passes."""
        self.assertTrue(constraint_s0_gt_s_cvd({"s0": 0.8, "s_CVD": 0.1}))

    def test_violated_when_s0_below_s_cvd(self):
        """s0 < s_CVD fails."""
        self.assertFalse(constraint_s0_gt_s_cvd({"s0": 0.05, "s_CVD": 0.1}))

    def test_equality_is_violation(self):
        """The inequality is strict."""
        self.assertFalse(constraint_s0_gt_s_cvd({"s0": 0.1, "s_CVD": 0.1}))

    def test_missing_key_raises(self):
        """Both parameters are required."""
        with self.assertRaises(KeyError):
            constraint_s0_gt_s_cvd({"s0": 0.1})


class TestDefaultPhysicalConstraint(unittest.TestCase):
    """Tests for ``default_physical_constraint``."""

    def test_only_s0_and_k_is_always_satisfied(self):
        """With no optional parameters every constraint is skipped."""
        self.assertTrue(default_physical_constraint({"s0": 1e-6, "k": 1.0}))

    def test_s0_only_is_satisfied(self):
        """Absent optional parameters do not raise."""
        self.assertTrue(default_physical_constraint({"s0": 0.1}))

    def test_checks_d0_when_present(self):
        """The d0 constraint applies when d0 is supplied."""
        self.assertTrue(default_physical_constraint({"s0": 0.2, "d0": 0.1}))
        self.assertFalse(default_physical_constraint({"s0": 0.05, "d0": 0.1}))

    def test_checks_s_cvd_when_present(self):
        """The s_CVD constraint applies when s_CVD is supplied."""
        self.assertTrue(default_physical_constraint({"s0": 0.2, "s_CVD": 0.1}))
        self.assertFalse(default_physical_constraint({"s0": 0.05, "s_CVD": 0.1}))

    def test_all_constraints_must_hold(self):
        """Failing either constraint fails the combined check."""
        self.assertTrue(
            default_physical_constraint({"s0": 0.5, "d0": 0.1, "s_CVD": 0.2})
        )
        self.assertFalse(
            default_physical_constraint({"s0": 0.5, "d0": 0.6, "s_CVD": 0.2})
        )
        self.assertFalse(
            default_physical_constraint({"s0": 0.5, "d0": 0.1, "s_CVD": 0.6})
        )

    def test_r_is_unconstrained(self):
        """Recombination is not part of the built-in constraints."""
        self.assertTrue(default_physical_constraint({"s0": 0.01, "k": 1.0, "r": 10.0}))


if __name__ == "__main__":
    unittest.main()
