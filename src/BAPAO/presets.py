"""Preset configurations and observation factories for common ALD scenarios.

Helper functions to build validated MCMC configurations and likelihood terms for
standard ALD processes (thermal, thermal with desorption, plasma with
recombination). The caller supplies the parameter bounds; the presets fix the
parameter names and constraints.

Key functions:
    make_config: Create an MCMC configuration from names, bounds and fixed values.
    thermal_config: Preset for basic thermal ALD (s0, k).
    desorption_config: Preset for thermal ALD with desorption (s0, k, d0).
    plasma_config: Preset for plasma ALD with recombination (s0, k, r).
    single_profile_observation: Create an observation from one profile.
    paired_profile_observations: Create linked observations at two doses.
    gaussian_observation: Create a Gaussian likelihood term for other observables.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from BAPAO.constraints import constraint_s0_gt_d0
from BAPAO.likelihoods import (
    GaussianObservation,
    ProfileObservation,
    ScaleParameterTransform,
)
from BAPAO.parameters import validate_config


def make_config(
    *,
    names: Sequence[str],
    bounds: Mapping[str, tuple[float, float]],
    fixed_params: Mapping[str, float] | None = None,
    constraint=None,
) -> dict[str, object]:
    """Create a validated MCMC configuration for parameter inference.

    Args:
        names (Sequence[str]): Sampled (active) parameter names, e.g. ["s0", "k"];
            their order is kept.
        bounds (Mapping[str, tuple[float, float]]): (lower, upper) bounds in linear
            space per sampled parameter.
        fixed_params (Mapping[str, float] | None): Values in linear space for
            parameters held fixed during inference.
        constraint (Callable[[Mapping[str, float]], bool] | None): Called with the
            parameter values of one walker; samples for which it returns False are
            rejected (see BAPAO.constraints).

    Returns:
        dict[str, object]: Validated config with 'names', 'bounds', 'fixed_params'
            and, if given, 'constraint'.

    Raises:
        ValueError: If the config fails validation, e.g. missing bounds, an
            unknown name or s0 or k neither sampled nor fixed.
        TypeError: If bounds or fixed_params is not a mapping.

    Examples:
        >>> config = make_config(
        ...     names=["d0", "s0"],
        ...     bounds={"d0": (1e-8, 1e-1), "s0": (1e-5, 1e-1)},
        ...     fixed_params={"k": 100.0},
        ... )
        >>> config["names"]
        ['d0', 's0']
    """
    config: dict[str, object] = {
        "names": list(names),
        "bounds": dict(bounds),
        "fixed_params": dict(fixed_params or {}),
    }
    if constraint is not None:
        config["constraint"] = constraint
    return validate_config(config)


def single_profile_observation(xi_obs, theta_obs, theta_sigma):
    """Create a profile observation for the MCMC likelihood.

    Wraps one measured coverage profile in a ProfileObservation with default
    settings (model prediction, automatic soft censoring of an early-stopped
    profile).

    Args:
        xi_obs (array-like): Normalised depths, shape (n,), values in [0, 1].
        theta_obs (array-like): Observed normalised coverage or thickness at
            xi_obs, shape (n,).
        theta_sigma (float | array-like): Measurement noise standard deviation;
            a scalar applies to every point, an array must have shape (n,).

    Returns:
        ProfileObservation: Likelihood term for the profile.

    Examples:
        >>> import numpy as np
        >>> xi = np.linspace(0, 1, 50)
        >>> theta = 0.5 * xi
        >>> obs = single_profile_observation(xi, theta, 0.05)
        >>> obs.xi_obs.shape
        (50,)
    """
    return ProfileObservation(
        xi_obs=xi_obs, theta_obs=theta_obs, theta_sigma=theta_sigma
    )


def gaussian_observation(
    observed, sigma, predictor, *, transform=None, name: str | None = None
):
    """Create a Gaussian likelihood observation for a non-profile observable.

    Args:
        observed (float | array-like): Observed value or values (n_observed of
            them after flattening).
        sigma (float | array-like): Measurement noise standard deviation; a scalar
            or one per observed value.
        predictor (Predictor): Called as predictor(model, params), where params
            maps each parameter name to a (n_walkers,) array. Returns
            (n_walkers, n_observed), (n_walkers,) when there is one observed
            value, or a prediction shared by all walkers (a scalar or
            (n_observed,)).
        transform (Transform | None): Called with the parameter batch before
            prediction; the entries it returns replace those in the batch.
        name (str | None): Label for this observation.

    Returns:
        GaussianObservation: Likelihood term for the observable.

    Examples:
        >>> obs = gaussian_observation(
        ...     observed=0.5,
        ...     sigma=0.05,
        ...     predictor=lambda model, params: params["s0"] ** 2,
        ...     name="quadratic_measurement",
        ... )
    """
    return GaussianObservation(
        observed=observed,
        sigma=sigma,
        predictor=predictor,
        transform=transform,
        name=name,
    )


def paired_profile_observations(
    *,
    xi_obs,
    profiles_obs,
    sigma_profiles,
    dose_ratio: float,
):
    """Create two linked profile observations measured at different doses.

    Both profiles share the sampled parameters; the second one sees the dose k
    multiplied by dose_ratio through a ScaleParameterTransform.

    Args:
        xi_obs (np.ndarray | list | tuple): Normalised depths. A list or tuple is
            read as the pair (xi_1, xi_2); anything else (e.g. one np.ndarray) is
            used for both profiles.
        profiles_obs (Sequence[array-like]): The two coverage profiles,
            [theta_obs_1, theta_obs_2].
        sigma_profiles (float | np.ndarray | list | tuple): Noise standard
            deviation. A list or tuple is read as the pair (sigma_1, sigma_2);
            anything else is used for both profiles.
        dose_ratio (float): Dose ratio k_2 / k_1 of the second profile to the
            first.

    Returns:
        list[ProfileObservation]: The first profile as is, and the second with
            the dose transform and the name "paired_profile_scaled_dose".

    Examples:
        >>> import numpy as np
        >>> xi = np.linspace(0, 1, 50)
        >>> theta1 = 0.5 * xi
        >>> theta2 = 0.7 * xi
        >>> obs_list = paired_profile_observations(
        ...     xi_obs=xi,
        ...     profiles_obs=[theta1, theta2],
        ...     sigma_profiles=0.05,
        ...     dose_ratio=2.0,
        ... )
        >>> len(obs_list)
        2
    """
    if isinstance(sigma_profiles, (list, tuple)):
        sigma1, sigma2 = sigma_profiles
    else:
        sigma1 = sigma2 = sigma_profiles

    if isinstance(xi_obs, (list, tuple)):
        xi_1, xi_2 = xi_obs
    else:
        xi_1 = xi_2 = xi_obs

    return [
        single_profile_observation(xi_1, profiles_obs[0], sigma1),
        ProfileObservation(
            xi_obs=xi_2,
            theta_obs=profiles_obs[1],
            theta_sigma=sigma2,
            transform=ScaleParameterTransform(parameter="k", factor=dose_ratio),
            name="paired_profile_scaled_dose",
        ),
    ]


def thermal_config(bounds: Mapping[str, tuple[float, float]]):
    """Create the configuration for basic thermal ALD (s0, k).

    Samples the sticking probability s0 and the dose k, without desorption or
    recombination and without a constraint.

    Args:
        bounds (Mapping[str, tuple[float, float]]): (lower, upper) bounds in linear
            space for 's0' and 'k'.

    Returns:
        dict[str, object]: Validated config sampling s0 and k.

    Raises:
        ValueError: If bounds for 's0' or 'k' are missing or invalid.

    Examples:
        >>> bounds = {"s0": (1e-5, 1e-1), "k": (1e-5, 1e1)}
        >>> config = thermal_config(bounds)
        >>> config["names"]
        ['s0', 'k']
    """
    return make_config(names=["s0", "k"], bounds=bounds)


def desorption_config(bounds: Mapping[str, tuple[float, float]]):
    """Create the configuration for thermal ALD with desorption (s0, k, d0).

    Samples s0, k and the desorption probability d0, with constraint_s0_gt_d0
    rejecting samples where d0 >= s0.

    Args:
        bounds (Mapping[str, tuple[float, float]]): (lower, upper) bounds in linear
            space for 's0', 'k' and 'd0'.

    Returns:
        dict[str, object]: Validated config sampling s0, k and d0, with
            constraint_s0_gt_d0 as its constraint.

    Raises:
        ValueError: If bounds for 's0', 'k' or 'd0' are missing or invalid.

    Examples:
        >>> bounds = {"s0": (1e-5, 1e-1), "k": (1e-5, 1e1), "d0": (1e-8, 1e-1)}
        >>> config = desorption_config(bounds)
        >>> config["names"]
        ['s0', 'k', 'd0']
    """
    return make_config(
        names=["s0", "k", "d0"],
        bounds=bounds,
        constraint=constraint_s0_gt_d0,
    )


def plasma_config(bounds: Mapping[str, tuple[float, float]]):
    """Create the configuration for plasma ALD with recombination (s0, k, r).

    Samples s0, k and the recombination probability r, without a constraint.
    Pair it with DoubleExpPrior to use the double-exponential fit (paper Eq. 7).

    Args:
        bounds (Mapping[str, tuple[float, float]]): (lower, upper) bounds in linear
            space for 's0', 'k' and 'r'.

    Returns:
        dict[str, object]: Validated config sampling s0, k and r.

    Raises:
        ValueError: If bounds for 's0', 'k' or 'r' are missing or invalid.

    Examples:
        >>> bounds = {"s0": (1e-5, 1e-1), "k": (1e-5, 1e1), "r": (1e-20, 1e-5)}
        >>> config = plasma_config(bounds)
        >>> config["names"]
        ['s0', 'k', 'r']
    """
    return make_config(names=["s0", "k", "r"], bounds=bounds)
