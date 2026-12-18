"""MCMC inference engine for Bayesian parameter estimation.

Samples the active parameters in log10 space with emcee's vectorised ensemble
sampler. The module evaluates the log-prior, log-likelihood and log-posterior for
a whole batch of walkers at once, fills in fixed parameters, applies physical
constraints and post-processes the chain into point estimates and the BIC. The
prior terms themselves live in BAPAO.priors and the likelihood terms in
BAPAO.likelihoods.

Key functions:
    run_mcmc: Main entry point for MCMC inference.
    unpack_theta: Convert a log10 walker batch to linear parameters.
    resolve_parameter_batch: Combine active and fixed parameters per walker.
    log_prior_vectorized: Log-prior over the walker ensemble.
    log_likelihood_vectorized: Summed log-likelihood of all observations.
    log_posterior_vectorized: Log-prior plus log-likelihood.
    compute_bic: Bayesian information criterion for model comparison.
    observation_count: Total number of observed datapoints.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence

import numpy as np

from BAPAO.likelihoods import LikelihoodTerm, coerce_likelihood_term
from BAPAO.parameters import resolve_config_param_names, validate_config
from BAPAO.priors import PriorTerm
from BAPAO.uncertainty import is_identifiable_combination, resolve_uncertainty_scale

# ---------------------------------------------------------------------------
# Parameter unpacking helpers
# ---------------------------------------------------------------------------


def unpack_theta(
    theta_batch: np.ndarray, param_names: Sequence[str]
) -> dict[str, np.ndarray]:
    """Convert a log10-space parameter batch to linear space.

    Args:
        theta_batch (np.ndarray): Walker positions, shape (n_walkers, n_params), one
            parameter per column in log10 space.
        param_names (Sequence[str]): Parameter name of each column of theta_batch.

    Returns:
        dict[str, np.ndarray]: Parameter name to (n_walkers,) array in linear space.
    """
    return {name: 10 ** theta_batch[:, index] for index, name in enumerate(param_names)}


def resolve_parameter_batch(
    theta_batch: np.ndarray, config: Mapping[str, object]
) -> dict[str, np.ndarray]:
    """Unpack the active parameters and add the fixed ones into a single batch.

    The config is validated first. A fixed parameter with one value is repeated
    for every walker; one with n_walkers values is used per walker.

    Args:
        theta_batch (np.ndarray): Active parameters in log10 space, shape
            (n_walkers, n_active).
        config (Mapping[str, object]): Configuration with 'names', 'bounds' and
            optional 'fixed_params' (linear space).

    Returns:
        dict[str, np.ndarray]: Every parameter name (active and fixed) mapped to a
            (n_walkers,) array in linear space.

    Raises:
        ValueError: If a fixed parameter has neither 1 nor n_walkers values.
    """
    config = validate_config(config)
    param_names = config["names"]  # type: ignore[assignment]
    fixed_params = config.get("fixed_params", {})  # type: ignore[assignment]

    resolved = unpack_theta(theta_batch, param_names)
    n_walkers = theta_batch.shape[0]

    for name, value in fixed_params.items():
        array = np.atleast_1d(np.asarray(value, dtype=float))
        if array.size == 1 and n_walkers > 1:
            array = np.repeat(array, n_walkers)
        elif array.size != n_walkers:
            raise ValueError(
                f"Fixed parameter '{name}' has length {array.size}, "
                f"expected 1 or {n_walkers}."
            )
        resolved[name] = array

    return resolved


# ---------------------------------------------------------------------------
# Log-prior
# ---------------------------------------------------------------------------


def log_prior_vectorized(
    theta_batch: np.ndarray,
    config: Mapping[str, object],
    prior: PriorTerm | None = None,
) -> np.ndarray:
    """Evaluate the log-prior for every walker in the ensemble.

    Combines a uniform prior in log10 space inside the bounds with an optional
    physical constraint and an optional informative prior term. Walkers outside
    the bounds or violating the constraint get -inf. The informative prior is
    evaluated only for the remaining walkers, on the linear-space batch of active
    and fixed parameters. DoubleExpPrior (paper Eq. 7), for instance, only acts
    when both 's0' and 'r' are in that batch, so it is flat for thermal ALD.

    Args:
        theta_batch (np.ndarray): Active parameters in log10 space, shape
            (n_walkers, n_active).
        config (Mapping[str, object]): Configuration with 'names', 'bounds' and
            optional 'fixed_params' and 'constraint'. The constraint is called once
            per walker with a dict of all parameter values and must return a bool.
        prior (PriorTerm | None): Informative prior added inside the bounds, e.g.
            GaussianPrior or DoubleExpPrior. None gives the uniform prior alone.

    Returns:
        np.ndarray: Log-prior per walker, shape (n_walkers,): -inf outside the
            bounds or when the constraint fails, otherwise 0 plus the prior term.
    """
    param_names = config["names"]  # type: ignore[assignment]
    bounds = config["bounds"]  # type: ignore[assignment]

    n = theta_batch.shape[0]
    lp = np.zeros(n)
    valid = np.ones(n, dtype=bool)

    # --- Uniform (flat) prior: zero inside bounds, -inf outside --------------
    for index, name in enumerate(param_names):
        lo, hi = bounds[name]  # type: ignore[index]
        log_lo, log_hi = np.log10(lo), np.log10(hi)
        valid &= (theta_batch[:, index] >= log_lo) & (theta_batch[:, index] <= log_hi)

    # --- Optional physical constraint ----------------------------------------
    constraint = config.get("constraint")
    if constraint is not None:
        params = resolve_parameter_batch(theta_batch, config)
        all_param_names = resolve_config_param_names(config)
        physical = np.array(
            [
                bool(constraint({name: params[name][row] for name in all_param_names}))
                for row in range(n)
            ]
        )
        valid &= physical

    lp[~valid] = -np.inf

    if prior is not None and np.any(valid):
        params_valid = resolve_parameter_batch(theta_batch[valid], config)
        lp[valid] += prior.log_prior_vectorized(params_valid)

    return lp


# ---------------------------------------------------------------------------
# Observation normalisation helpers
# ---------------------------------------------------------------------------


def _normalize_observations(
    *,
    observations: Sequence[object] | None = None,
    xi_obs=None,
    theta_obs=None,
    theta_sigma=None,
) -> list[LikelihoodTerm]:
    """Turn the observation arguments of run_mcmc into a list of likelihood terms.

    Args:
        observations (Sequence[object] | None): Likelihood terms or mappings that
            coerce_likelihood_term accepts. If None, the trio below is used.
        xi_obs (array-like | None): Measured depths of a single profile.
        theta_obs (array-like | None): Measured coverage at xi_obs.
        theta_sigma (float | array-like | None): Measurement noise standard
            deviation.

    Returns:
        list[LikelihoodTerm]: One likelihood term per observation.

    Raises:
        ValueError: If observations is None and any of the trio is missing.
    """
    if observations is None:
        if xi_obs is None or theta_obs is None or theta_sigma is None:
            raise ValueError(
                "Provide either 'observations' or the trio 'xi_obs', 'theta_obs', "
                "'theta_sigma'."
            )
        observations = [
            {
                "xi_obs": xi_obs,
                "theta_obs": theta_obs,
                "theta_sigma": theta_sigma,
            }
        ]

    return [coerce_likelihood_term(observation) for observation in observations]


# ---------------------------------------------------------------------------
# Log-likelihood and log-posterior
# ---------------------------------------------------------------------------


def log_likelihood_vectorized(
    theta_batch: np.ndarray,
    model,
    observations: Sequence[LikelihoodTerm],
    config: Mapping[str, object],
) -> np.ndarray:
    """Evaluate the summed log-likelihood of all observations for every walker.

    Args:
        theta_batch (np.ndarray): Active parameters in log10 space, shape
            (n_walkers, n_active).
        model (SurrogateModel): Model passed to each likelihood term.
        observations (Sequence[LikelihoodTerm]): Likelihood terms, e.g.
            ProfileObservation or GaussianObservation.
        config (Mapping[str, object]): Configuration with 'names', 'bounds' and
            optional 'fixed_params'.

    Returns:
        np.ndarray: Sum of the log-likelihoods of all terms, shape (n_walkers,).

    Raises:
        ValueError: If a likelihood term returns a shape other than (n_walkers,).
    """
    params = resolve_parameter_batch(theta_batch, config)
    n_walkers = theta_batch.shape[0]
    total_log_like = np.zeros(n_walkers)

    for observation in observations:
        log_like = np.asarray(
            observation.log_likelihood_vectorized(model, params), dtype=float
        )
        # `+=` would silently broadcast a (1,) result onto every walker
        if log_like.shape != (n_walkers,):
            raise ValueError(
                f"Likelihood term {type(observation).__name__} returned shape "
                f"{log_like.shape}, expected ({n_walkers},)."
            )
        total_log_like += log_like

    return total_log_like


def log_posterior_vectorized(
    theta_batch: np.ndarray,
    config: Mapping[str, object],
    model,
    observations: Sequence[LikelihoodTerm],
    prior: PriorTerm | None = None,
) -> np.ndarray:
    """Evaluate the log-posterior (log-prior plus log-likelihood) for every walker.

    The likelihood is only evaluated for walkers with a finite log-prior. This is
    the log-probability function handed to emcee.

    Args:
        theta_batch (np.ndarray): Active parameters in log10 space, shape
            (n_walkers, n_active).
        config (Mapping[str, object]): Configuration with 'names', 'bounds' and
            optional 'fixed_params' and 'constraint'.
        model (SurrogateModel): Model passed to each likelihood term.
        observations (Sequence[LikelihoodTerm]): Likelihood terms.
        prior (PriorTerm | None): Informative prior, forwarded to
            log_prior_vectorized.

    Returns:
        np.ndarray: Log-posterior per walker, shape (n_walkers,); -inf where the
            log-prior is -inf.
    """
    lp = log_prior_vectorized(theta_batch, config, prior=prior)

    valid = np.isfinite(lp)
    if np.any(valid):
        lp[valid] += log_likelihood_vectorized(
            theta_batch[valid], model, observations, config
        )

    return lp


# ---------------------------------------------------------------------------
# Miscellaneous helpers
# ---------------------------------------------------------------------------


def _default_log_center(bounds: tuple[float, float]) -> float:
    """Return the midpoint of linear-space bounds in log10 space.

    Args:
        bounds (tuple[float, float]): Lower and upper bound in linear space.

    Returns:
        float: Mean of the log10 bounds.
    """
    return 0.5 * (np.log10(bounds[0]) + np.log10(bounds[1]))


def observation_count(observations: Sequence[LikelihoodTerm]) -> int:
    """Count the observed datapoints over all likelihood terms.

    Args:
        observations (Sequence[LikelihoodTerm]): Likelihood terms.

    Returns:
        int: Sum of num_observations over the terms (censoring points excluded).
    """
    return int(sum(observation.num_observations for observation in observations))


def _default_postprocess_batch_size(observations: Sequence[LikelihoodTerm]) -> int:
    """Choose a post-processing batch size that keeps model calls to ~131k rows.

    Args:
        observations (Sequence[LikelihoodTerm]): Likelihood terms.

    Returns:
        int: 131072 divided by the largest num_observations, but at least 32.
    """
    largest_observation = max(
        (int(observation.num_observations) for observation in observations), default=1
    )
    target_model_rows = 131_072
    return max(32, target_model_rows // max(1, largest_observation))


def _batched_log_likelihood(
    theta_batch: np.ndarray,
    model,
    observations: Sequence[LikelihoodTerm],
    config: Mapping[str, object],
    *,
    batch_size: int,
) -> np.ndarray:
    """Evaluate log_likelihood_vectorized in batches to bound memory use.

    Args:
        theta_batch (np.ndarray): Parameters in log10 space, shape
            (n_samples, n_active).
        model (SurrogateModel): Model passed to each likelihood term.
        observations (Sequence[LikelihoodTerm]): Likelihood terms.
        config (Mapping[str, object]): Configuration with 'names', 'bounds' and
            optional 'fixed_params'.
        batch_size (int): Number of rows per call.

    Returns:
        np.ndarray: Log-likelihood per row, shape (n_samples,).

    Raises:
        ValueError: If batch_size is not positive.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    chunks = []
    for start in range(0, theta_batch.shape[0], batch_size):
        stop = min(start + batch_size, theta_batch.shape[0])
        chunks.append(
            log_likelihood_vectorized(
                theta_batch[start:stop], model, observations, config
            )
        )
    return np.concatenate(chunks, axis=0) if chunks else np.empty(0, dtype=float)


def compute_bic(
    max_log_likelihood: float, n_parameters: int, n_observations: int
) -> float | None:
    """Compute the Bayesian information criterion for model comparison.

    BIC = k ln(n) - 2 ln(L_max), with k = n_parameters, n = n_observations and
    L_max the maximum likelihood. A lower BIC means a better fit after the
    penalty for model complexity.

    Args:
        max_log_likelihood (float): Highest log-likelihood found during inference.
        n_parameters (int): Number of fitted (active) parameters.
        n_observations (int): Number of observed datapoints.

    Returns:
        float | None: The BIC, or None if n_observations <= 0 or the
            log-likelihood is not finite.
    """
    if n_observations <= 0 or not np.isfinite(max_log_likelihood):
        return None
    return float(n_parameters * np.log(n_observations) - 2.0 * max_log_likelihood)


def _build_initial_positions(
    config: Mapping[str, object],
    nwalkers: int,
    initial_estimates: Mapping[str, float] | None = None,
    initial_spreads: Mapping[str, float] | None = None,
    random_state: np.random.Generator | None = None,
    prior: PriorTerm | None = None,
) -> np.ndarray:
    """Draw starting positions for the walkers inside the prior support.

    Each parameter is drawn from a normal distribution in log10 space around its
    initial estimate (default: the log-midpoint of the bounds) and clipped to the
    bounds. Walkers with a non-finite log-prior (e.g. a failed constraint) are
    redrawn, for up to 100 rounds.

    Args:
        config (Mapping[str, object]): Configuration with 'names', 'bounds' and
            optional 'fixed_params' and 'constraint'.
        nwalkers (int): Number of walkers.
        initial_estimates (Mapping[str, float] | None): Centre per parameter in
            linear space.
        initial_spreads (Mapping[str, float] | None): Standard deviation per
            parameter in log10 decades; 0.5 for parameters left out.
        random_state (np.random.Generator | None): Generator for the draws; a fresh
            unseeded one if None.
        prior (PriorTerm | None): Informative prior, forwarded to
            log_prior_vectorized.

    Returns:
        np.ndarray: Starting positions in log10 space, shape (nwalkers, n_active).

    Raises:
        RuntimeError: If some walkers are still invalid after 100 rounds.
    """
    rng = random_state or np.random.default_rng()
    config = validate_config(config)
    param_names = config["names"]  # type: ignore[assignment]
    bounds = config["bounds"]  # type: ignore[assignment]

    ndim = len(param_names)
    p0 = np.zeros((nwalkers, ndim))

    for index, name in enumerate(param_names):
        lo, hi = bounds[name]  # type: ignore[index]
        center_value = (
            initial_estimates[name]
            if initial_estimates is not None and name in initial_estimates
            else np.sqrt(lo * hi)
        )
        spread = (
            initial_spreads[name]
            if initial_spreads is not None and name in initial_spreads
            else 0.5
        )
        center = np.log10(center_value)
        p0[:, index] = rng.normal(center, spread, nwalkers)
        p0[:, index] = np.clip(p0[:, index], np.log10(lo), np.log10(hi))

    for _ in range(100):
        lp = log_prior_vectorized(p0, config, prior=prior)
        invalid = ~np.isfinite(lp)
        if not np.any(invalid):
            return p0

        for row in np.where(invalid)[0]:
            for index, name in enumerate(param_names):
                lo, hi = bounds[name]  # type: ignore[index]
                center = (
                    np.log10(initial_estimates[name])
                    if initial_estimates is not None and name in initial_estimates
                    else _default_log_center(bounds[name])  # type: ignore[index]
                )
                spread = (
                    initial_spreads[name]
                    if initial_spreads is not None and name in initial_spreads
                    else 0.5
                )
                p0[row, index] = np.clip(
                    rng.normal(center, spread),
                    np.log10(lo),
                    np.log10(hi),
                )

    raise RuntimeError(
        "Failed to generate valid initial walker positions for the supplied config."
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def run_mcmc(
    *,
    model,
    config: Mapping[str, object],
    observations: Sequence[Mapping[str, object]] | None = None,
    xi_obs=None,
    theta_obs=None,
    theta_sigma=None,
    nwalkers: int = 128,
    nsteps: int = 10_000,
    burn_frac: float = 0.25,
    initial_estimates: Mapping[str, float] | None = None,
    initial_spreads: Mapping[str, float] | None = None,
    init_theta_log: np.ndarray | None = None,
    random_state: int | np.random.Generator | None = None,
    postprocess_batch_size: int | None = None,
    prior: PriorTerm | None = None,
    uncertainty_scale: Mapping[str, float] | None = None,
):
    """Run ensemble MCMC inference with emcee.

    Samples the active parameters in log10 space with the affine-invariant ensemble
    sampler, discards burn-in, thins the chain and post-processes the samples into
    MAP and MLE estimates, posterior standard deviations and the BIC.

    The thinning factor is half the smallest integrated autocorrelation time
    (rounded down). When emcee cannot estimate the autocorrelation time reliably
    (emcee.autocorr.AutocorrError, e.g. a chain that is short compared with tau),
    the chain is silently left unthinned (thin=1).

    Args:
        model (SurrogateModel): Surrogate used to predict the coverage profiles.
        config (Mapping[str, object]): Configuration with 'names' (active
            parameters), 'bounds' and optional 'fixed_params' and 'constraint';
            build it with make_config, thermal_config, plasma_config or
            desorption_config.
        observations (Sequence[LikelihoodTerm | Mapping[str, object]] | None):
            Likelihood terms (ProfileObservation, GaussianObservation) or mappings
            that coerce_likelihood_term accepts. If None, xi_obs, theta_obs and
            theta_sigma are used to build a single profile observation.
        xi_obs (array-like | None): Measured depths, used when observations is None.
        theta_obs (array-like | None): Measured coverage at xi_obs, used when
            observations is None.
        theta_sigma (float | array-like | None): Measurement noise standard
            deviation, used when observations is None.
        nwalkers (int): Number of walkers; emcee needs at least twice the number of
            active parameters.
        nsteps (int): Number of steps per walker.
        burn_frac (float): Fraction of steps discarded as burn-in, in [0, 1).
        initial_estimates (Mapping[str, float] | None): Starting values per
            parameter in linear space; the bounds' log-midpoint is used for
            parameters left out.
        initial_spreads (Mapping[str, float] | None): Spread of the starting
            positions per parameter, in log10 decades; 0.5 for parameters left out.
        init_theta_log (np.ndarray | None): Explicit starting positions, shape
            (nwalkers, n_active), in log10 space; overrides initial_estimates and
            initial_spreads.
        random_state (int | np.random.Generator | None): Seed or generator. It seeds
            both the starting positions and emcee's moves, so equal seeds give
            identical chains. If None, the starting positions are unseeded and
            emcee copies the global numpy random state.
        postprocess_batch_size (int | None): Batch size for re-evaluating the
            likelihood of the flattened samples. If None, 131072 divided by the
            largest observation count, but at least 32.
        prior (PriorTerm | None): Informative prior added on top of the uniform
            prior inside the bounds, e.g. GaussianPrior or DoubleExpPrior.
            DoubleExpPrior (paper Eq. 7) only acts when both 's0' and 'r' are
            present, so it is flat for thermal ALD. None gives the uniform prior
            alone.
        uncertainty_scale (Mapping[str, float] | None): Lambda per active parameter
            that multiplies the posterior standard deviations (see
            BAPAO.uncertainty). If None, the calibration for this parameter
            combination in UNCERTAINTY_SCALES is used; without one, lambda is 1 and
            a note is printed.

    Returns:
        dict[str, object]: Results with keys:
            - 'samples', 'samples_log': posterior samples (n_samples, n_active) in
              linear and log10 space
            - 'logp', 'loglike': log-posterior and log-likelihood per sample
            - 'parameter_names': active parameter names, in column order
            - 'all_parameter_names': active and fixed parameter names, in
              canonical order
            - 'map', 'map_log': maximum-a-posteriori sample in linear and log10
              space
            - 'mle', 'mle_log': maximum-likelihood sample in linear and log10 space
            - 'max_loglike': highest log-likelihood
            - 'bic': Bayesian information criterion, or None
            - 'n_parameters', 'n_observations': counts used in the BIC
            - 'sampler': the emcee.EnsembleSampler with the full chain
            - 'thin': thinning factor used in post-processing
            - 'acceptance_fraction': mean acceptance fraction
            - 'fixed_params': the fixed parameter values
            - 'runtime_seconds': wall-clock time of sampling and post-processing
            - 'posterior_std', 'posterior_std_log': raw posterior standard
              deviation per active parameter in linear and log10 space
            - 'uncertainty_scale': lambda per active parameter
            - 'posterior_std_scaled', 'posterior_std_log_scaled': the standard
              deviations multiplied by lambda
            - 'prior': the prior term passed in, or None

    Raises:
        ValueError: If no parameter is left to sample, init_theta_log has the wrong
            shape, or neither observations nor the xi_obs/theta_obs/theta_sigma trio
            is given.
        RuntimeError: If no valid starting positions can be drawn.
    """
    import emcee

    config = validate_config(config)
    observations_list = _normalize_observations(
        observations=observations,
        xi_obs=xi_obs,
        theta_obs=theta_obs,
        theta_sigma=theta_sigma,
    )

    if postprocess_batch_size is None:
        postprocess_batch_size = _default_postprocess_batch_size(observations_list)

    ndim = len(config["names"])  # type: ignore[arg-type]
    if ndim == 0:
        raise ValueError("At least one parameter must remain free for inference.")

    all_parameter_names = list(resolve_config_param_names(config))
    # raw posteriors are overconfident (error-free surrogate, Gaussian noise), so the
    # standard deviations are scaled by the lambda calibrated on synthetic data;
    # resolved before sampling so a bad uncertainty_scale fails fast
    scales, calibrated = resolve_uncertainty_scale(
        config["names"], all_parameter_names, uncertainty_scale
    )
    if not is_identifiable_combination(all_parameter_names):
        print(
            f"Parameter combination {tuple(all_parameter_names)} is unidentifiable "
            "(paper, Table II): expect a poorly constrained posterior."
        )
    if not calibrated:
        print(
            f"No uncertainty scale calibrated for {tuple(all_parameter_names)}: "
            "the scaled posterior std equals the raw one."
        )

    # default_rng passes a Generator through unchanged and seeds one from an int
    rng = np.random.default_rng(random_state) if random_state is not None else None
    if init_theta_log is None:
        p0 = _build_initial_positions(
            config,
            nwalkers,
            initial_estimates=initial_estimates,
            initial_spreads=initial_spreads,
            random_state=rng,
            prior=prior,
        )
    else:
        init_theta_log = np.asarray(init_theta_log, dtype=float)
        if init_theta_log.shape != (nwalkers, ndim):
            raise ValueError(f"init_theta_log must have shape {(nwalkers, ndim)}.")
        p0 = init_theta_log

    start_time = time.perf_counter()
    sampler = emcee.EnsembleSampler(
        nwalkers,
        ndim,
        log_posterior_vectorized,
        args=(config, model, observations_list, prior),
        vectorize=True,
    )
    # emcee draws its moves from a legacy RandomState that it copies from the global
    # numpy state, so hand it one seeded from rng to make runs reproducible from
    # random_state alone
    initial_state = emcee.State(p0)
    if rng is not None:
        emcee_seed = int(rng.integers(2**32))
        initial_state.random_state = np.random.RandomState(emcee_seed).get_state()
    sampler.run_mcmc(initial_state, nsteps, progress=True)

    burn = int(burn_frac * nsteps)
    try:
        tau = sampler.get_autocorr_time(discard=burn, c=1)
        thin = int(np.min(tau) / 2) if np.min(tau) > 0 else 1
    except emcee.autocorr.AutocorrError:
        # chain too short for a reliable tau estimate: keep every sample
        thin = 1

    flat_logp = sampler.get_log_prob(discard=burn, flat=True, thin=thin)
    flat_samples_log = sampler.get_chain(discard=burn, flat=True, thin=thin)
    flat_samples = 10**flat_samples_log
    flat_loglike = _batched_log_likelihood(
        flat_samples_log,
        model,
        observations_list,
        config,
        batch_size=postprocess_batch_size,
    )

    map_idx = int(np.argmax(flat_logp))
    mle_idx = int(np.argmax(flat_loglike))
    n_observations = observation_count(observations_list)
    n_parameters = ndim
    max_loglike = float(flat_loglike[mle_idx])
    bic = compute_bic(max_loglike, n_parameters, n_observations)
    acceptance_fraction = float(np.mean(sampler.acceptance_fraction))
    runtime_seconds = time.perf_counter() - start_time

    posterior_std = np.std(flat_samples, axis=0)
    posterior_std_log = np.std(flat_samples_log, axis=0)

    lower_log, median_log, upper_log = np.percentile(
        flat_samples_log, [16, 50, 84], axis=0
    )

    # convert endpoints to linear space — percentiles transform correctly under monotonic maps
    lower = 10**lower_log
    median = 10**median_log
    upper = 10**upper_log

    param_uncertainty = {
        name: {
            "median": median[i],
            "minus": median[i] - lower[i],
            "plus": upper[i] - median[i],
        }
        for i, name in enumerate(config["names"])
    }

    parameter_uncertainty_log = {
        name: {
            "median": median_log[i],
            "minus": median_log[i] - lower_log[i],
            "plus": upper_log[i] - lower_log[i],
        }
        for i, name in enumerate(config["names"])
    }

    results = {
        "samples": flat_samples,
        "samples_log": flat_samples_log,
        "logp": flat_logp,
        "loglike": flat_loglike,
        "parameter_names": list(config["names"]),
        "all_parameter_names": all_parameter_names,
        "map": flat_samples[map_idx],
        "map_log": flat_samples_log[map_idx],
        "mle": flat_samples[mle_idx],
        "mle_log": flat_samples_log[mle_idx],
        "max_loglike": max_loglike,
        "bic": bic,
        "n_parameters": n_parameters,
        "n_observations": n_observations,
        "sampler": sampler,
        "thin": thin,
        "acceptance_fraction": acceptance_fraction,
        "fixed_params": dict(config.get("fixed_params", {})),
        "runtime_seconds": runtime_seconds,
        "posterior_std": posterior_std,
        "posterior_std_log": posterior_std_log,
        "uncertainty_scale": scales,
        "posterior_std_scaled": posterior_std * scales,
        "posterior_std_log_scaled": posterior_std_log * scales,
        "prior": prior,
        "parameter_uncertainty": param_uncertainty,
        "parameter_uncertainty_log": parameter_uncertainty_log,
    }

    return results
