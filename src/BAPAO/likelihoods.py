"""Likelihood terms for Bayesian parameter inference.

Defines the protocol for likelihood evaluation and implementations for 1D
coverage profiles and for other Gaussian observables. Both support parameter
transforms and custom predictors.

Key classes:
    LikelihoodTerm: Protocol for likelihood evaluation.
    ProfileObservation: Coverage profile, with soft censoring of early stops.
    GaussianObservation: Gaussian observable with an explicit predictor.
    ScaleParameterTransform: Multiply one parameter by a fixed factor.

Key functions:
    coerce_likelihood_term: Convert a mapping to a likelihood term.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.stats import norm

ParameterBatch = dict[str, np.ndarray]
Transform = Callable[[ParameterBatch], Mapping[str, object]]
Predictor = Callable[[object, ParameterBatch], object]
# a profile predictor also gets the depths, so it can be evaluated on the censoring
# grid too
ProfilePredictor = Callable[[object, ParameterBatch, np.ndarray], object]


class LikelihoodTerm(Protocol):
    """Protocol for likelihood evaluation in MCMC inference.

    Any object with these members can be passed as an observation to run_mcmc.
    The log-likelihood is evaluated for the whole walker ensemble at once.
    """

    def log_likelihood_vectorized(self, model, params: ParameterBatch) -> np.ndarray:
        """Compute the log-likelihood for every walker.

        Args:
            model (SurrogateModel): Model with an evaluate(xi, **params) method,
                or whatever object a custom predictor expects.
            params (dict[str, np.ndarray]): Parameter name to (n_walkers,) array
                in linear space.

        Returns:
            np.ndarray: Log-likelihood per walker, shape (n_walkers,).
        """
        ...

    @property
    def num_observations(self) -> int:
        """Number of observed datapoints, as counted in the BIC.

        Returns:
            int: Number of observed values.
        """
        ...

    def summary(self) -> dict[str, object]:
        """Describe the observation.

        Returns:
            dict[str, object]: The observation's kind, name and settings.
        """
        ...


def _num_walkers(params: ParameterBatch) -> int:
    """Return the number of walkers in a parameter batch.

    Args:
        params (dict[str, np.ndarray]): Parameter batch with one (n_walkers,) array
            (or a scalar) per parameter.

    Returns:
        int: The largest leading dimension over the parameters (1 for scalars).

    Raises:
        ValueError: If the batch is empty.
    """
    if not params:
        raise ValueError(
            "Parameter batch is empty, cannot infer the number of walkers."
        )
    return max(np.atleast_1d(np.asarray(value)).shape[0] for value in params.values())


def _broadcast_prediction(prediction, n_observed: int, n_walkers: int) -> np.ndarray:
    """Reshape a prediction to one row per walker and one column per observation.

    Accepted shapes are (n_walkers, n_observed), (n_walkers,) when n_observed is
    1, and a prediction shared by all walkers: a scalar or (n_observed,).

    Args:
        prediction (array-like): Model or predictor output.
        n_observed (int): Number of observed values the prediction is compared
            with.
        n_walkers (int): Number of walkers in the parameter batch.

    Returns:
        np.ndarray: Prediction of shape (n_walkers, n_observed); a shared
            prediction is a read-only broadcast view.

    Raises:
        ValueError: If the prediction shape fits none of the accepted shapes.
    """
    pred = np.asarray(prediction, dtype=float)

    # the walker count must be passed in: inferring it from the prediction shape
    # cannot tell (n_walkers,) for one observable apart from (n_observed,) for a
    # single walker
    if (
        pred.ndim > 0
        and pred.shape[0] == n_walkers
        and pred.size == n_walkers * n_observed
    ):
        return pred.reshape(n_walkers, n_observed)
    if pred.size == n_observed:
        return np.broadcast_to(pred.reshape(1, n_observed), (n_walkers, n_observed))
    raise ValueError(
        f"Prediction has shape {pred.shape}, expected ({n_walkers}, {n_observed}), "
        f"({n_observed},) or a scalar for {n_walkers} walkers and {n_observed} "
        "observations."
    )


def _flatten_observed(value) -> np.ndarray:
    """Flatten an observed value (or noise level) to a 1D float array.

    Args:
        value (float | array-like): Scalar, 1D or multidimensional value.

    Returns:
        np.ndarray: Flattened 1D float array; a scalar becomes shape (1,).
    """
    observed = np.asarray(value, dtype=float)
    if observed.ndim == 0:
        observed = observed.reshape(1)
    return observed.reshape(-1)


def _apply_transform(
    params: ParameterBatch, transform: Transform | None
) -> ParameterBatch:
    """Apply an optional parameter transform to a copy of the batch.

    The transform receives a copy of the batch and returns only the entries it
    changes or adds (e.g. a scaled dose); those overwrite the copy. Useful for
    dose scaling, unit conversions or derived parameters.

    Args:
        params (dict[str, np.ndarray]): Parameter batch.
        transform (Transform | None): Callable taking the batch and returning a
            mapping of updated entries, or None.

    Returns:
        dict[str, np.ndarray]: New batch with the transformed entries as float
            arrays; an unchanged copy if transform is None.
    """
    updated = dict(params)
    if transform is None:
        return updated

    for name, value in transform(dict(params)).items():
        updated[name] = np.asarray(value, dtype=float)
    return updated


@dataclass
class ProfileObservation(LikelihoodTerm):
    """Coverage profile with automatic early-stop detection and soft censoring.

    The likelihood is Gaussian at the measured points. A profile counts as stopped
    early when its deepest measured depth is below 0.9 and the coverage there is
    below 0.1; then the depths of full_xi beyond the deepest measurement (at most
    max_censor_points of them) add a soft-censoring term, sum(log Phi((censor_value
    - prediction) / sigma)), with sigma the last entry of theta_sigma.

    Without a predictor the model is evaluated as model.evaluate(xi, **params). A
    custom predictor (ProfilePredictor) is called as predictor(model, params, xi)
    and must return the coverage at depths xi. It is called for the measured depths
    and, when the profile stops early, for the censoring depths too. Predictions
    may be (n_walkers, n_points), (n_walkers,) for a single point, or shared by all
    walkers (a scalar or (n_points,)).

    Attributes:
        xi_obs (np.ndarray): Measured depths only, shape (n,); converted to float.
        theta_obs (np.ndarray): Measured coverage at xi_obs, shape (n,).
        theta_sigma (np.ndarray): Noise standard deviation, scalar or shape (n,).
        transform (Transform | None): Applied to the parameter batch before
            prediction, e.g. a ScaleParameterTransform for a different dose.
        predictor (ProfilePredictor | None): Custom predictor; None uses
            model.evaluate.
        name (str | None): Label for the observation.
        full_xi (np.ndarray | None): Depth grid the censoring depths are taken
            from; 200 points on [0, 1] if None.
        censor_value (float): Coverage the tail is assumed to lie below.
        max_censor_points (int): Most censoring depths used, for speed.
    """

    xi_obs: object  # Measured depths only
    theta_obs: object
    theta_sigma: object
    transform: Transform | None = None
    predictor: ProfilePredictor | None = None
    name: str | None = None

    # Censoring options
    full_xi: np.ndarray | None = None  # Default set in __post_init__
    censor_value: float = 0.0
    max_censor_points: int = 15  # Limit for performance

    def __post_init__(self):
        """Convert the data to float arrays and set the default censoring grid."""
        self.xi_obs = np.asarray(self.xi_obs, dtype=float)
        self.theta_obs = np.asarray(self.theta_obs, dtype=float)
        self.theta_sigma = np.asarray(self.theta_sigma, dtype=float)

        # Default full trench grid if not provided
        if self.full_xi is None:
            self.full_xi = np.linspace(0.0, 1.0, 200)
        else:
            self.full_xi = np.asarray(self.full_xi, dtype=float)

    @property
    def num_observations(self) -> int:
        """Number of measured points (censoring depths excluded).

        Returns:
            int: Size of theta_obs.
        """
        return int(np.asarray(self.theta_obs).size)

    @property
    def num_censored(self) -> int:
        """Number of censoring depths used for an early-stopped profile.

        Returns:
            int: Number of censoring depths, 0 for a full profile.
        """
        censor_d = self._get_censor_depths()
        return len(censor_d) if censor_d is not None else 0

    def _get_censor_depths(self):
        """Detect early stopping and return the depths to censor.

        The profile counts as stopped early when the deepest measured depth is
        below 0.9 and the largest coverage measured at that depth is below 0.1.

        Returns:
            np.ndarray | None: Depths of full_xi beyond the deepest measurement,
                evenly subsampled to at most max_censor_points, or None for a
                full profile.
        """
        max_meas = np.max(self.xi_obs)
        # several points can share the deepest xi (repeats, digitised data); only censor
        # when every one of them has decayed
        theta_at_max_depth = np.max(self.theta_obs[self.xi_obs == max_meas])

        # check if the depth profile is fully measured (no early stopping)
        if (
            max_meas >= 0.9
            # if the final value is still high, the censor assumption makes no sense
            or theta_at_max_depth >= 0.1
        ):
            return None  # Full profile

        # Early stopping detected, which means we need to censor the tail of the profile
        tail_mask = self.full_xi > max_meas
        censor_pts = self.full_xi[tail_mask]

        # Subsample to avoid too many points
        if len(censor_pts) > self.max_censor_points:
            idx = np.linspace(0, len(censor_pts) - 1, self.max_censor_points, dtype=int)
            censor_pts = censor_pts[idx]

        return censor_pts

    def log_likelihood_vectorized(self, model, params):
        """Compute the profile log-likelihood for every walker.

        Sums the Gaussian log-density of the measured points and, for an
        early-stopped profile, the soft-censoring term at the censoring depths.

        Args:
            model (SurrogateModel): Model evaluated at the depths, or passed to the
                custom predictor.
            params (dict[str, np.ndarray]): Parameter name to (n_walkers,) array in
                linear space, before the transform.

        Returns:
            np.ndarray: Log-likelihood per walker, shape (n_walkers,).

        Raises:
            ValueError: If a prediction has a shape that cannot be broadcast to
                (n_walkers, n_points).
        """
        obs_params = _apply_transform(params, self.transform)
        n_walkers = _num_walkers(obs_params)

        # Measured points likelihood
        observed = _flatten_observed(self.theta_obs)
        pred_meas = _broadcast_prediction(
            self._predict(model, obs_params, self.xi_obs), observed.size, n_walkers
        )

        sigma = _flatten_observed(self.theta_sigma)
        sigma2 = sigma**2

        resid = pred_meas - observed.reshape(1, -1)
        logl = -0.5 * np.sum((resid**2 / sigma2) + np.log(2 * np.pi * sigma2), axis=1)

        # Soft censoring
        censor_depths = self._get_censor_depths()
        if censor_depths is not None and len(censor_depths) > 0:
            pred_censor = _broadcast_prediction(
                self._predict(model, obs_params, censor_depths),
                censor_depths.size,
                n_walkers,
            )
            sigma_c = sigma[0] if np.isscalar(sigma) else sigma[-1]

            z = (self.censor_value - pred_censor) / sigma_c
            logl += np.sum(norm.logcdf(z), axis=1)

        return logl

    def _predict(self, model, params: ParameterBatch, xi: np.ndarray) -> object:
        """Predict the coverage at depths xi with the custom predictor or the model.

        Args:
            model (SurrogateModel): Model passed to the predictor, or evaluated as
                model.evaluate(xi, **params) without one.
            params (dict[str, np.ndarray]): Parameter batch (after the transform).
            xi (np.ndarray): Depths to predict at.

        Returns:
            object: Coverage prediction at xi (array-like), not yet broadcast.
        """
        if self.predictor is None:
            _, prediction = model.evaluate(xi, **params)
            return prediction
        return self.predictor(model, params, xi)

    def summary(self) -> dict[str, object]:
        """Return summary metadata about the observation.

        Returns:
            dict[str, object]: Observation kind, name, point counts, the deepest
                measured depth and the transform, predictor and censoring settings.
        """
        return {
            "kind": "profile",
            "name": self.name or "profile",
            "num_observations": self.num_observations,
            "num_censored": self.num_censored,
            "max_measured_depth": float(np.max(self.xi_obs)),
            "censor_value": self.censor_value,
            "has_transform": self.transform is not None,
            "transform": type(self.transform).__name__
            if self.transform is not None
            else None,
            "uses_custom_predictor": self.predictor is not None,
        }


@dataclass
class GaussianObservation:
    """Gaussian likelihood for one or more scalar observables.

    Unlike ProfileObservation it needs an explicit predictor, called as
    predictor(model, params) (type Predictor). The prediction may be
    (n_walkers, n_observed), (n_walkers,) when there is one observed value, or
    shared by all walkers (a scalar or (n_observed,)).

    Attributes:
        observed (np.ndarray): Observed value(s); flattened to n_observed values.
        sigma (np.ndarray): Noise standard deviation, scalar or one per observed
            value.
        predictor (Predictor): Computes the prediction from the model and the
            parameter batch.
        transform (Transform | None): Applied to the parameter batch before
            prediction.
        name (str | None): Label for the observation.

    Examples:
        >>> obs = GaussianObservation(
        ...     observed=5.0,
        ...     sigma=0.1,
        ...     predictor=lambda model, params: params["s0"] * params["k"],
        ...     name="growth_rate",
        ... )
    """

    observed: object
    sigma: object
    predictor: Predictor
    transform: Transform | None = None
    name: str | None = None

    def __post_init__(self):
        """Convert observed and sigma to float arrays."""
        self.observed = np.asarray(self.observed, dtype=float)
        self.sigma = np.asarray(self.sigma, dtype=float)

    @property
    def num_observations(self) -> int:
        """Number of observed values.

        Returns:
            int: Size of observed.
        """
        return int(np.asarray(self.observed).size)

    def log_likelihood_vectorized(self, model, params: ParameterBatch) -> np.ndarray:
        """Compute the Gaussian log-likelihood for every walker.

        Args:
            model (object): Model passed to the predictor.
            params (dict[str, np.ndarray]): Parameter name to (n_walkers,) array in
                linear space, before the transform.

        Returns:
            np.ndarray: Log-likelihood per walker, shape (n_walkers,).

        Raises:
            ValueError: If the prediction has a shape that cannot be broadcast to
                (n_walkers, n_observed).
        """
        obs_params = _apply_transform(params, self.transform)
        observed = _flatten_observed(self.observed)
        prediction = _broadcast_prediction(
            self.predictor(model, obs_params), observed.size, _num_walkers(obs_params)
        )
        sigma2 = _flatten_observed(self.sigma) ** 2
        resid = prediction - observed.reshape(1, -1)
        return -0.5 * np.sum((resid**2 / sigma2) + np.log(2 * np.pi * sigma2), axis=1)

    def summary(self) -> dict[str, object]:
        """Return summary metadata about the observation.

        Returns:
            dict[str, object]: Observation kind, name, number of observed values
                and the transform and predictor settings.
        """
        return {
            "kind": "gaussian",
            "name": self.name or "gaussian",
            "num_observations": self.num_observations,
            "has_transform": self.transform is not None,
            "transform": type(self.transform).__name__
            if self.transform is not None
            else None,
            "uses_custom_predictor": True,
        }


@dataclass(frozen=True)
class ScaleParameterTransform:
    """Parameter scaling transform for multi-condition observations.

    Multiplies one parameter by a fixed factor (e.g. the dose k of the second
    profile in paired_profile_observations). Useful for linking observations that
    share parameters but at different scales.

    Attributes:
        parameter (str): Name of the parameter to scale (e.g. 'k' for the dose).
        factor (float): Multiplicative factor.

    Examples:
        >>> transform = ScaleParameterTransform(parameter="k", factor=2.0)
        >>> transform({"k": np.array([100.0]), "s0": np.array([0.5])})
        {'k': array([200.])}
    """

    parameter: str
    factor: float

    def __call__(self, params: ParameterBatch) -> Mapping[str, object]:
        """Scale the parameter.

        Args:
            params (dict[str, np.ndarray]): Parameter batch.

        Returns:
            Mapping[str, object]: Only the scaled parameter,
                {parameter: params[parameter] * factor}.
        """
        return {self.parameter: params[self.parameter] * self.factor}


def coerce_likelihood_term(observation) -> LikelihoodTerm:
    """Convert an observation mapping or object to a likelihood term.

    An object with log_likelihood_vectorized and num_observations is returned as
    it is; a mapping with the profile keys becomes a ProfileObservation.

    Args:
        observation (LikelihoodTerm | Mapping[str, object]): A likelihood-term
            object, or a mapping with 'xi_obs', 'theta_obs' and 'theta_sigma'
            plus optional 'transform', 'predictor' and 'name' (other keys are
            ignored).

    Returns:
        LikelihoodTerm: Likelihood term ready for MCMC inference.

    Raises:
        TypeError: If observation is neither a likelihood term nor a mapping.
        ValueError: If the mapping lacks any of the three profile keys.

    Examples:
        >>> obs_dict = {
        ...     "xi_obs": np.linspace(0, 1, 50),
        ...     "theta_obs": np.ones(50) * 0.5,
        ...     "theta_sigma": 0.05,
        ... }
        >>> term = coerce_likelihood_term(obs_dict)
        >>> type(term).__name__
        'ProfileObservation'
    """
    if hasattr(observation, "log_likelihood_vectorized") and hasattr(
        observation, "num_observations"
    ):
        return observation

    if not isinstance(observation, Mapping):
        raise TypeError(
            "Observations must be mappings or likelihood-term objects with "
            "'log_likelihood_vectorized' and 'num_observations'."
        )

    if {"xi_obs", "theta_obs", "theta_sigma"}.issubset(observation):
        return ProfileObservation(
            xi_obs=observation["xi_obs"],
            theta_obs=observation["theta_obs"],
            theta_sigma=observation["theta_sigma"],
            transform=observation.get("transform"),
            predictor=observation.get("predictor"),
            name=observation.get("name"),
        )

    raise ValueError(
        "Unsupported observation mapping. Expected profile observation keys."
    )
