"""Parameter names, their canonical order and validation of MCMC configs.

The model parameters are s0 (sticking probability), k (dimensionless dose), r
(recombination probability), d0 (desorption probability) and s_CVD (CVD sticking
probability); s0 and k are always required. A config is a mapping with 'names'
(sampled parameters), 'bounds' (linear-space (lo, hi) per sampled parameter) and
optional 'fixed_params' and 'constraint'.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

# surrogate input column order, depth xi first
PARAM_ORDER = ["xi", "k", "s0", "r", "d0", "s_CVD"]
# canonical order, used to name parameter combinations (e.g. UNCERTAINTY_SCALES keys)
USER_PARAM_ORDER = ["s0", "k", "r", "d0", "s_CVD"]
REQUIRED_PARAMS = ("s0", "k")
# weight of s0 in the double-exponential front slope, c = AR * sqrt(3/4 * (0.8 s0 + r))
# (paper Eq. 3); 0.8 approximates the ln(2) correction of Appendix A
S0_SLOPE_FACTOR = 0.8
PARAM_INDEX = {name: idx for idx, name in enumerate(PARAM_ORDER)}


def canonicalize_param_names(names: Sequence[str]) -> tuple[str, ...]:
    """Deduplicate parameter names and sort them into USER_PARAM_ORDER.

    Args:
        names (Sequence[str]): Parameter names, in any order, repeats allowed.

    Returns:
        tuple[str, ...]: The unique names in USER_PARAM_ORDER.

    Raises:
        ValueError: If a name is unknown or a required parameter (s0, k) is
            missing.
    """
    unique_names = list(dict.fromkeys(names))
    unknown = sorted(set(unique_names) - set(USER_PARAM_ORDER))
    if unknown:
        raise ValueError(f"Unknown parameters: {unknown}")

    missing = [name for name in REQUIRED_PARAMS if name not in unique_names]
    if missing:
        raise ValueError(f"Missing required parameters: {missing}")

    return tuple(name for name in USER_PARAM_ORDER if name in unique_names)


def model_columns_for(names: Sequence[str]) -> tuple[str, ...]:
    """Return the surrogate input columns for a parameter combination.

    Args:
        names (Sequence[str]): Parameter names of the model.

    Returns:
        tuple[str, ...]: The names in PARAM_ORDER (surrogate input) order, xi
            excluded.

    Raises:
        ValueError: If a name is unknown or a required parameter is missing.
    """
    canonical_names = canonicalize_param_names(names)
    return tuple(name for name in PARAM_ORDER[1:] if name in canonical_names)


def resolve_config_param_names(config: Mapping[str, object]) -> tuple[str, ...]:
    """Return all parameters of a config, sampled and fixed, in canonical order.

    Args:
        config (Mapping[str, object]): Configuration with optional 'names' and
            'fixed_params'.

    Returns:
        tuple[str, ...]: The sampled and fixed parameter names in USER_PARAM_ORDER.

    Raises:
        TypeError: If 'fixed_params' is not a mapping.
        ValueError: If a name is unknown or a required parameter is missing.
    """
    names = list(config.get("names", ()))  # type: ignore[arg-type]
    fixed_params = config.get("fixed_params", {})
    if not isinstance(fixed_params, Mapping):
        raise TypeError("Config 'fixed_params' must be a mapping when provided.")
    return canonicalize_param_names([*names, *fixed_params.keys()])


def _validate_positive_parameter(name: str, value: Any):
    """Check that a fixed parameter value, or every entry of a sequence, is positive.

    Args:
        name (str): Parameter name, used in the error message.
        value (Any): A number or a (nested) sequence of numbers; strings and bytes
            are treated as single values.

    Raises:
        ValueError: If the value or an entry is None or not strictly positive.
    """
    if value is None:
        raise ValueError(f"Fixed parameter '{name}' cannot be None.")

    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for entry in value:
            _validate_positive_parameter(name, entry)
        return

    if float(value) <= 0:
        raise ValueError(f"Fixed parameter '{name}' must be strictly positive.")


def validate_config(config: Mapping[str, object]) -> dict[str, object]:
    """Validate an MCMC configuration and return a normalised copy.

    Args:
        config (Mapping[str, object]): Configuration with 'names' (sampled
            parameters), 'bounds' (linear-space (lo, hi) per sampled parameter) and
            optional 'fixed_params' (per fixed parameter a linear-space number, or
            a list with one value per walker) and 'constraint'.

    Returns:
        dict[str, object]: Shallow copy of config with 'names' as a list and
            'bounds' and 'fixed_params' as dicts ('fixed_params' empty when
            absent); other entries are kept as they are.

    Raises:
        ValueError: If 'names' or 'bounds' is missing, a parameter is both sampled
            and fixed, a name is unknown, a required parameter is missing, a
            sampled parameter has no bounds or bounds that are not
            0 < lo < hi, or a fixed value is None or not strictly positive.
        TypeError: If 'fixed_params' or 'bounds' is not a mapping.
    """
    if "names" not in config:
        raise ValueError("Config must contain a 'names' entry.")
    if "bounds" not in config:
        raise ValueError("Config must contain a 'bounds' entry.")

    param_names = list(config["names"])  # type: ignore[arg-type]
    fixed_params = config.get("fixed_params", {})
    if not isinstance(fixed_params, Mapping):
        raise TypeError("Config 'fixed_params' must be a mapping when provided.")
    overlap = sorted(set(param_names) & set(fixed_params))
    if overlap:
        raise ValueError(f"Parameters cannot be both sampled and fixed: {overlap}")

    resolve_config_param_names({"names": param_names, "fixed_params": fixed_params})

    bounds = config["bounds"]
    if not isinstance(bounds, Mapping):
        raise TypeError(
            "Config 'bounds' must be a mapping of parameter names to tuples."
        )

    for name in param_names:
        if name not in bounds:
            raise ValueError(f"Missing bounds for parameter '{name}'.")
        lo, hi = bounds[name]  # type: ignore[index]
        if lo <= 0 or hi <= 0:
            raise ValueError(f"Bounds for '{name}' must be strictly positive.")
        if lo >= hi:
            raise ValueError(f"Bounds for '{name}' must satisfy lo < hi.")

    for name, value in fixed_params.items():
        _validate_positive_parameter(name, value)

    normalized = dict(config)
    normalized["names"] = param_names
    normalized["bounds"] = dict(bounds)
    normalized["fixed_params"] = dict(fixed_params)
    return normalized
