"""Prior terms for Bayesian parameter inference.

Each prior evaluates a vectorised log-prior contribution for an ensemble of
walkers, on parameters in linear space. Parameter bounds and physical constraints
are NOT checked here: the MCMC engine (BAPAO.mcmc) applies the uniform prior
inside the bounds and adds these terms on top.

Key classes:
    PriorTerm: Protocol for prior evaluation.
    UniformPrior: Flat prior (zero for every walker).
    GaussianPrior: Independent Gaussian prior on one or more parameters.
    DoubleExpPrior: Physics-informed prior from the double-exponential fit
        (paper Eq. 7).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from BAPAO.parameters import S0_SLOPE_FACTOR

ParameterBatch = dict[str, np.ndarray]


class PriorTerm(Protocol):
    """Protocol for vectorised prior evaluation.

    Any object with these two methods can be passed as the prior to run_mcmc.
    """

    def log_prior_vectorized(
        self,
        params: ParameterBatch,
    ) -> np.ndarray:
        """Evaluate the log-prior contribution for every walker.

        Args:
            params (dict[str, np.ndarray]): Parameter name (active and fixed) to
                (n_walkers,) array in linear space.

        Returns:
            np.ndarray: Log-prior contribution per walker, shape (n_walkers,).
        """
        ...

    def summary(self) -> dict[str, object]:
        """Describe the prior.

        Returns:
            dict[str, object]: The prior's 'kind' and its settings.
        """
        ...


@dataclass
class UniformPrior:
    """Flat prior.

    Returns zero for every walker, so it adds nothing to the uniform prior that
    the MCMC engine already applies inside the parameter bounds.
    """

    def log_prior_vectorized(
        self,
        params: ParameterBatch,
    ) -> np.ndarray:
        """Return a zero log-prior for every walker.

        Args:
            params (dict[str, np.ndarray]): Parameter name to (n_walkers,) array;
                only the length of the first array is used.

        Returns:
            np.ndarray: Zeros, shape (n_walkers,).
        """

        n = next(iter(params.values())).shape[0]
        return np.zeros(n)

    def summary(self) -> dict[str, object]:
        """Describe the prior.

        Returns:
            dict[str, object]: {"kind": "uniform"}.
        """

        return {
            "kind": "uniform",
        }


@dataclass
class GaussianPrior:
    """Independent, normalised Gaussian prior on parameters in linear space.

    Only parameters listed in means are constrained; a listed parameter that is
    missing from the batch is skipped.

    Attributes:
        means (dict[str, float]): Prior mean per parameter, in linear space.
        sigmas (dict[str, float]): Prior standard deviation per parameter, in
            linear space; same keys as means.

    Examples:
        >>> prior = GaussianPrior(
        ...     means={"s0": 0.02},
        ...     sigmas={"s0": 0.005},
        ... )
    """

    means: dict[str, float]
    sigmas: dict[str, float]

    def __post_init__(self):
        """Check that means and sigmas match and every sigma is positive.

        Raises:
            ValueError: If means and sigmas have different keys or a sigma is not
                positive.
        """

        if set(self.means) != set(self.sigmas):
            raise ValueError(
                "'means' and 'sigmas' must contain identical parameter names."
            )

        for sigma in self.sigmas.values():
            if sigma <= 0:
                raise ValueError("Gaussian prior sigma must be positive.")

    def log_prior_vectorized(
        self,
        params: ParameterBatch,
    ) -> np.ndarray:
        """Evaluate the summed Gaussian log-density for every walker.

        Args:
            params (dict[str, np.ndarray]): Parameter name to (n_walkers,) array in
                linear space.

        Returns:
            np.ndarray: Sum of the normalised log-densities of the listed
                parameters present in params, shape (n_walkers,).
        """

        n = next(iter(params.values())).shape[0]

        lp = np.zeros(n)

        for name in self.means:
            if name not in params:
                continue

            mean = self.means[name]
            sigma = self.sigmas[name]

            x = params[name]

            lp += -0.5 * (((x - mean) / sigma) ** 2 + np.log(2.0 * np.pi * sigma**2))

        return lp

    def summary(self) -> dict[str, object]:
        """Describe the prior.

        Returns:
            dict[str, object]: The kind ("gaussian"), means and sigmas.
        """

        return {
            "kind": "gaussian",
            "means": self.means,
            "sigmas": self.sigmas,
        }


@dataclass
class DoubleExpPrior:
    """Physics-informed prior derived from the double-exponential fit.

    Implements Eq. (7) of the paper as an unnormalised Gaussian on the combination
    that sets the slope c of the double-exponential front (paper Eq. 3):

        ln p(s0, r) = -(S0_SLOPE_FACTOR * s0 + r - D)^2 / (2 sigma_D^2)

    with D = (4/3) c^2 / AR^2 and S0_SLOPE_FACTOR = 0.8 (from BAPAO.parameters).
    The term needs both 's0' and 'r' (sampled or fixed): when either is missing
    from the batch it returns 0, i.e. it is flat and has no effect for thermal ALD.
    The uniform part of the prior is handled separately by the parameter bounds
    in the MCMC engine.

    Attributes:
        c (float): Slope parameter of the double-exponential fit.
        aspect_ratio (float): Aspect ratio AR of the feature.
        sigma_D (float | None): Prior standard deviation of the combination; if
            None, half of D is used.
    """

    c: float

    aspect_ratio: float = 1000.0

    sigma_D: float | None = None

    def _D(self) -> float:
        """Return the target value D = (4/3) c^2 / AR^2.

        Returns:
            float: The value that S0_SLOPE_FACTOR * s0 + r is pulled towards.
        """

        return (4.0 / 3.0) * self.c**2 * self.aspect_ratio**-2

    def log_prior_vectorized(
        self,
        params: ParameterBatch,
    ) -> np.ndarray:
        """Evaluate the Eq. 7 log-prior for every walker.

        Args:
            params (dict[str, np.ndarray]): Parameter name to (n_walkers,) array in
                linear space.

        Returns:
            np.ndarray: Log-prior per walker, shape (n_walkers,); zeros when 's0'
                or 'r' is missing from params.
        """

        s0 = params.get("s0")
        r = params.get("r")

        if s0 is None or r is None:
            n = next(iter(params.values())).shape[0]
            return np.zeros(n)

        D = self._D()

        sigma = self.sigma_D

        if sigma is None:
            sigma = 0.5 * D

        combination = S0_SLOPE_FACTOR * s0 + r

        return -((combination - D) ** 2) / (2.0 * sigma**2)

    def summary(self) -> dict[str, object]:
        """Describe the prior.

        Returns:
            dict[str, object]: The kind ("double_exp"), c, aspect_ratio, D and
                sigma_D as given (None when the default of D / 2 is used).
        """

        return {
            "kind": "double_exp",
            "c": self.c,
            "aspect_ratio": self.aspect_ratio,
            "D": self._D(),
            "sigma_D": self.sigma_D,
        }
