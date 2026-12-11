"""Uncertainty scaling (lambda) for MCMC posterior standard deviations.

The surrogate is assumed error-free and the noise Gaussian, which makes the raw
posteriors overconfident. Following the paper, each posterior standard deviation is
multiplied by a scaling factor lambda, calibrated on synthetic validation data so
that 95% of the errors fall within two (scaled) standard deviations.

Key functions:
    calibrate_uncertainty_scale: Compute lambda from repeated synthetic runs.
    resolve_uncertainty_scale: Look up lambda per sampled parameter.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from BAPAO.parameters import canonicalize_param_names

# calibrated lambda per parameter, keyed by the model's full parameter combination in
# canonical order, e.g. ("s0", "k") or ("s0", "k", "r"); fill with the values from the
# synthetic validation, for example via calibrate_uncertainty_scale
UNCERTAINTY_SCALES: dict[tuple[str, ...], dict[str, float]] = {}


def calibrate_uncertainty_scale(
    estimates: np.ndarray,
    truths: np.ndarray,
    stds: np.ndarray,
    *,
    coverage: float = 0.95,
    n_sigma: float = 2.0,
) -> np.ndarray:
    """Calibrate lambda so that the errors fall within n_sigma * lambda * std.

    Lambda is the coverage quantile of |estimate - truth| / std over the runs,
    divided by n_sigma, so that a fraction coverage of the runs falls inside the
    scaled interval.

    Args:
        estimates (np.ndarray): Point estimates (e.g. the MAP) from repeated
            synthetic runs, shape (n_runs,) or (n_runs, n_params).
        truths (np.ndarray): Ground-truth values, same shape as estimates.
        stds (np.ndarray): Raw posterior standard deviations, same shape as
            estimates, in the same space (linear or log10) as estimates and truths.
        coverage (float): Fraction of runs whose error should fall inside the
            interval, in (0, 1).
        n_sigma (float): Half-width of the interval in standard deviations.

    Returns:
        np.ndarray: Lambda per parameter, shape () or (n_params,).

    Raises:
        ValueError: If the shapes differ, there are no runs, a std is not
            positive, or coverage or n_sigma is out of range.
    """
    estimates = np.asarray(estimates, dtype=float)
    truths = np.asarray(truths, dtype=float)
    stds = np.asarray(stds, dtype=float)
    if not estimates.shape == truths.shape == stds.shape:
        raise ValueError(
            f"estimates, truths and stds must share one shape, got {estimates.shape}, "
            f"{truths.shape} and {stds.shape}."
        )
    if estimates.size == 0:
        raise ValueError("Need at least one run to calibrate the uncertainty scale.")
    if np.any(stds <= 0):
        raise ValueError("All posterior standard deviations must be strictly positive.")
    if not 0.0 < coverage < 1.0:
        raise ValueError(f"coverage must lie in (0, 1), got {coverage}.")
    if n_sigma <= 0:
        raise ValueError(f"n_sigma must be positive, got {n_sigma}.")

    standardised_errors = np.abs(estimates - truths) / stds
    return np.quantile(standardised_errors, coverage, axis=0) / n_sigma


def resolve_uncertainty_scale(
    parameter_names: Sequence[str],
    all_parameter_names: Sequence[str],
    uncertainty_scale: Mapping[str, float] | None = None,
) -> tuple[np.ndarray, bool]:
    """Look up lambda for each sampled parameter.

    A given uncertainty_scale overrides the table. From the table, entries for
    parameters this run fixes instead of samples are skipped.

    Args:
        parameter_names (Sequence[str]): Sampled (active) parameter names, in
            sampling order.
        all_parameter_names (Sequence[str]): All model parameters (active and
            fixed); selects the calibration in UNCERTAINTY_SCALES.
        uncertainty_scale (Mapping[str, float] | None): Lambda per parameter,
            overriding the table. Parameters left out get 1.

    Returns:
        tuple[np.ndarray, bool]: Lambda per sampled parameter (all ones without a
            calibration), and whether a calibration (given or from the table) was
            found.

    Raises:
        ValueError: If a given uncertainty_scale names a parameter that is not
            sampled, or a lambda is not strictly positive.
    """
    from_table = uncertainty_scale is None
    if from_table:
        combination = canonicalize_param_names(all_parameter_names)
        uncertainty_scale = UNCERTAINTY_SCALES.get(combination)
        if uncertainty_scale is None:
            return np.ones(len(parameter_names)), False

    # the table also holds parameters that a run may fix instead of sample; skip those
    unknown = sorted(set(uncertainty_scale) - set(parameter_names))
    if unknown and not from_table:
        raise ValueError(
            f"uncertainty_scale has parameters that are not sampled: {unknown}; "
            f"sampled parameters are {list(parameter_names)}."
        )
    scales = np.array(
        [float(uncertainty_scale.get(name, 1.0)) for name in parameter_names]
    )
    if np.any(scales <= 0):
        raise ValueError(
            "Uncertainty scales must be strictly positive, got "
            f"{dict(uncertainty_scale)}."
        )
    return scales, True
