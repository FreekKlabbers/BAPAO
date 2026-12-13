"""Physical constraints for parameter inference.

Constraint functions take one parameter set and return a bool. Passed as a
config's 'constraint', they give unphysical parameter combinations a log-prior
of -inf during MCMC sampling.

Key functions:
    constraint_s0_gt_d0: Require s0 > d0 (sticking above desorption).
    constraint_s0_gt_s_cvd: Require s0 > s_CVD (ALD above CVD sticking).
    default_physical_constraint: Apply every built-in constraint that applies.
"""

from __future__ import annotations

from collections.abc import Mapping


def constraint_s0_gt_d0(params: Mapping[str, float]) -> bool:
    """Check that the sticking probability exceeds the desorption probability.

    Physical constraint for ALD with desorption: removal of adsorbed species by
    desorption (d0) should be slower than adsorption (s0) for the film to grow.

    Args:
        params (Mapping[str, float]): Parameter values with keys 's0' and 'd0'.

    Returns:
        bool: True if s0 > d0, False otherwise.

    Examples:
        >>> constraint_s0_gt_d0({"s0": 0.8, "d0": 0.1})
        True
        >>> constraint_s0_gt_d0({"s0": 0.05, "d0": 0.1})
        False
    """
    return float(params["s0"]) > float(params["d0"])


def constraint_s0_gt_s_cvd(params: Mapping[str, float]) -> bool:
    """Check that the ALD sticking probability exceeds the CVD sticking probability.

    Physical constraint for hybrid ALD-CVD processes: saturating ALD adsorption
    (s0) should dominate over non-saturating CVD adsorption (s_CVD).

    Args:
        params (Mapping[str, float]): Parameter values with keys 's0' and 's_CVD'.

    Returns:
        bool: True if s0 > s_CVD, False otherwise.

    Examples:
        >>> constraint_s0_gt_s_cvd({"s0": 0.8, "s_CVD": 0.1})
        True
        >>> constraint_s0_gt_s_cvd({"s0": 0.05, "s_CVD": 0.1})
        False
    """
    return float(params["s0"]) > float(params["s_CVD"])


def default_physical_constraint(params: Mapping[str, float]) -> bool:
    """Apply every built-in constraint that the supplied parameters allow.

    Missing optional parameters are tolerated: the s0 > d0 check runs only when
    'd0' is present and the s0 > s_CVD check only when 's_CVD' is present. That
    makes it a safe default for sweeps over different surrogate families.

    Args:
        params (Mapping[str, float]): Parameter values; 's0' is needed whenever
            'd0' or 's_CVD' is present.

    Returns:
        bool: True when all applicable constraints hold (also when none apply).
    """
    if "d0" in params and not constraint_s0_gt_d0(params):
        return False
    return not ("s_CVD" in params and not constraint_s0_gt_s_cvd(params))
