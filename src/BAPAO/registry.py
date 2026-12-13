"""Registry and factory for neural network surrogate models.

MODEL_REGISTRY maps a canonical parameter-name tuple (e.g. ("s0", "k", "r")) to
a ModelSpec. The bundled thermal, desorption, plasma and CVD surrogates are
registered on import; their weight files are looked up lazily, on the first
build_surrogate call, in the package and repository models/ folders and in any
folders listed in the BAPAO_MODEL_DIRS environment variable.

Functions:
    available_models: List the registered parameter sets.
    build_surrogate: Build a SurrogateModel for a parameter set or config.
    default_model_directories: Folders searched for weight files.
    register_model_instance: Register an in-memory model.
    register_model_spec: Register a model to be loaded from a weight file.

Classes:
    ModelSpec: How to build and load one registered model.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from BAPAO.architectures import build_parameterized_dnn
from BAPAO.parameters import (
    canonicalize_param_names,
    model_columns_for,
    resolve_config_param_names,
)
from BAPAO.surrogates import SurrogateModel

ModelBuilder = Callable[[tuple[str, ...]], object]


@dataclass
class ModelSpec:
    """How to build and load one registered surrogate model.

    Attributes:
        active_param_names (tuple[str, ...]): Canonical parameter names the model
            handles, e.g. ("s0", "k").
        model_columns (tuple[str, ...]): Parameter columns fed to the network
            after xi, in network order, e.g. ("k", "s0"). xi is always the first
            input and is not listed here.
        builder (ModelBuilder): Called as builder(model_columns) to create the
            network before its weights are loaded.
        weight_filename (str | None): Name of the weight file, looked up in
            default_model_directories(). None if the model is in-memory only.
        description (str): Human-readable description.
        model_instance (object | None): The built model; set on first load and
            reused afterwards, or given up front by register_model_instance.
        search_paths (list[Path]): Extra candidate weight files, tried before the
            default folders. Each entry is used as a full file path (not a
            folder) and is only searched when weight_filename is set.

    Examples:
        >>> spec = ModelSpec(
        ...     active_param_names=("s0", "k"),
        ...     model_columns=("k", "s0"),
        ...     weight_filename="model_final_lbfgs_dnn_thermal.weights.h5",
        ...     description="Thermal ALD surrogate",
        ... )
    """

    active_param_names: tuple[str, ...]
    model_columns: tuple[str, ...]
    builder: ModelBuilder = build_parameterized_dnn
    weight_filename: str | None = None
    description: str = ""
    model_instance: object | None = None
    search_paths: list[Path] = field(default_factory=list)

    def candidate_paths(self) -> list[Path]:
        """List the weight-file paths to try, in order.

        Returns:
            list[Path]: The search_paths entries as given, followed by
                weight_filename inside each folder of default_model_directories().
                Only search_paths if weight_filename is None.
        """
        paths = list(self.search_paths)
        if self.weight_filename is None:
            return paths

        for model_dir in default_model_directories():
            paths.append(model_dir / self.weight_filename)

        return paths


def default_model_directories() -> list[Path]:
    """List the folders searched for surrogate weight files, in order.

    The order is: the package's models/ folder (src/BAPAO/models), the repository's
    models/ folder (two levels above the package), then the entries of the
    BAPAO_MODEL_DIRS environment variable. That variable is split on os.pathsep
    (";" on Windows, ":" elsewhere) and empty entries are skipped. The folders
    need not exist, and duplicates are dropped, keeping the first occurrence.

    Returns:
        list[Path]: Unique folders, in search order.
    """
    package_root = Path(__file__).resolve().parent
    repo_root = package_root.parents[1]

    directories = [
        package_root / "models",
        repo_root / "models",
    ]

    extra_dirs = os.environ.get("BAPAO_MODEL_DIRS")
    if extra_dirs:
        directories.extend(Path(item) for item in extra_dirs.split(os.pathsep) if item)

    unique_directories: list[Path] = []
    seen = set()
    for directory in directories:
        if directory in seen:
            continue
        seen.add(directory)
        unique_directories.append(directory)
    return unique_directories


MODEL_REGISTRY: dict[tuple[str, ...], ModelSpec] = {}


def register_model_spec(
    param_names,
    *,
    model_columns: tuple[str, ...] | None = None,
    weight_filename: str | None = None,
    builder: ModelBuilder = build_parameterized_dnn,
    description: str = "",
    search_paths: list[Path] | None = None,
):
    """Register a surrogate whose weights are loaded from a file on first use.

    Replaces any existing entry for the same canonical parameter set. Nothing is
    built or loaded here; build_surrogate does that.

    Args:
        param_names (Sequence[str]): Parameter names, e.g. ("s0", "k", "d0").
            Must include "s0" and "k"; stored in canonical order.
        model_columns (tuple[str, ...] | None): Parameter columns fed to the
            network after xi. None (or empty) uses model_columns_for(param_names).
        weight_filename (str | None): Name of the weight file, searched for in
            search_paths and default_model_directories(). With None the entry
            cannot be loaded, and build_surrogate raises FileNotFoundError.
        builder (ModelBuilder): Called as builder(model_columns) to create the
            network.
        description (str): Human-readable description for available_models().
        search_paths (list[Path] | None): Full paths of candidate weight files,
            tried before the default folders.

    Raises:
        ValueError: If param_names has unknown names or lacks "s0" or "k".

    Examples:
        >>> register_model_spec(
        ...     ("s0", "k", "d0"),
        ...     model_columns=("k", "s0", "d0"),
        ...     weight_filename="desorption_model.weights.h5",
        ...     description="Desorption surrogate",
        ... )
    """
    key = canonicalize_param_names(param_names)
    MODEL_REGISTRY[key] = ModelSpec(
        active_param_names=key,
        model_columns=tuple(model_columns or model_columns_for(key)),
        builder=builder,
        weight_filename=weight_filename,
        description=description,
        search_paths=list(search_paths or []),
    )


def register_model_instance(
    param_names,
    model,
    *,
    model_columns: tuple[str, ...] | None = None,
    description: str = "",
):
    """Register an in-memory model, e.g. for testing without weight files.

    Replaces any existing entry for the same canonical parameter set. Every
    build_surrogate call for this set wraps the same model object.

    Args:
        param_names (Sequence[str]): Parameter names; must include "s0" and "k".
        model (object): Callable as model(inputs, training=False), where inputs
            is a float32 array of shape (n, 1 + len(model_columns)) with xi in
            column 0, then model_columns in order (k as log10 k). It must return
            an array-like (or tensor with .numpy()) whose first column, or only
            axis, is the predicted thickness.
        model_columns (tuple[str, ...] | None): Parameter columns fed to the
            model after xi. None (or empty) uses model_columns_for(param_names).
        description (str): Human-readable description for available_models().

    Raises:
        ValueError: If param_names has unknown names or lacks "s0" or "k".

    Examples:
        >>> nn = build_parameterized_dnn(("k", "s0"))
        >>> register_model_instance(
        ...     ("s0", "k"),
        ...     model=nn,
        ...     description="Custom thermal model",
        ... )
    """
    key = canonicalize_param_names(param_names)
    MODEL_REGISTRY[key] = ModelSpec(
        active_param_names=key,
        model_columns=tuple(model_columns or model_columns_for(key)),
        description=description,
        model_instance=model,
    )


def _load_model(spec: ModelSpec):
    """Return the spec's model, building it and loading its weights if needed.

    Returns spec.model_instance if set. Otherwise builds the network with
    spec.builder, loads the weights from the first existing path in
    spec.candidate_paths() and caches the model on spec.model_instance.

    Args:
        spec (ModelSpec): Specification of the model to load.

    Returns:
        object: The model, callable on an input array.

    Raises:
        FileNotFoundError: If the spec has neither a model instance nor a
            weight_filename, or if none of its candidate paths exists.
    """
    if spec.model_instance is not None:
        return spec.model_instance

    if spec.weight_filename is None:
        raise FileNotFoundError(
            "No weight file is configured for parameter set "
            f"{spec.active_param_names}. "
            "Register a trained model or add a matching weight file."
        )

    for candidate in spec.candidate_paths():
        if candidate.exists():
            model = spec.builder(spec.model_columns)
            # a forward pass builds the weights, which load_weights needs; the default
            # builder already does this, but a registered custom builder may not
            model(np.zeros((1, len(spec.model_columns) + 1), dtype=np.float32))
            model.load_weights(candidate)
            spec.model_instance = model
            return model

    raise FileNotFoundError(
        f"No weights found for parameter set {spec.active_param_names}. "
        f"Looked for '{spec.weight_filename}' in "
        f"{[str(path.parent) for path in spec.candidate_paths()]}"
    )


def build_surrogate(
    param_names, fixed_params: dict[str, float] | None = None
) -> SurrogateModel:
    """Build a SurrogateModel for a parameter set from the registry.

    The registry key is the canonical union of the sampled and fixed parameter
    names. The model is built and its weights loaded on first use, then reused.

    Args:
        param_names (Sequence[str] | dict): Sampled parameter names, or a config
            dict whose "names" and "fixed_params" keys give the names. With a
            dict the fixed_params argument is ignored.
        fixed_params (dict[str, float] | None): Fixed parameters. Only their
            names are used, for the lookup; the values are not stored.

    Returns:
        SurrogateModel: Wrapper around the registered model, ready for
            evaluate(xi, **params).

    Raises:
        ValueError: If the parameter set has unknown names, lacks "s0" or "k",
            or is not registered (the message lists the registered sets).
        TypeError: If a config's "fixed_params" is not a mapping.
        FileNotFoundError: If the registered model has no instance and its
            weight file cannot be found.

    Examples:
        >>> config = {"names": ["s0", "k"], "bounds": {"s0": (1e-5, 1.0)}}
        >>> surrogate = build_surrogate(config)  # doctest: +SKIP
        >>> xi, theta = surrogate.evaluate(xi=[0.5], s0=0.8, k=50)  # doctest: +SKIP
    """
    if isinstance(param_names, dict):
        key = resolve_config_param_names(param_names)
    else:
        key = canonicalize_param_names([*param_names, *(fixed_params or {}).keys()])

    if key not in MODEL_REGISTRY:
        available = ", ".join(str(entry) for entry in sorted(MODEL_REGISTRY))
        raise ValueError(
            f"No surrogate model is registered for {key}. Available: {available}"
        )

    spec = MODEL_REGISTRY[key]
    model = _load_model(spec)
    return SurrogateModel(
        model=model,
        active_param_names=key,
        model_columns=spec.model_columns,
    )


def available_models() -> dict[tuple[str, ...], str]:
    """List the registered parameter sets with their descriptions.

    A set being listed does not mean its weight file exists.

    Returns:
        dict[tuple[str, ...], str]: Canonical parameter names mapped to the
            description, or "registered" if the description is empty.

    Examples:
        >>> available_models()[("s0", "k")]
        'Bundled thermal surrogate'
    """
    return {
        key: spec.description or "registered" for key, spec in MODEL_REGISTRY.items()
    }


register_model_spec(
    ("s0", "k"),
    weight_filename="model_final_lbfgs_dnn_thermal.weights.h5",
    description="Bundled thermal surrogate",
)
register_model_spec(
    ("s0", "k", "d0"),
    model_columns=("k", "s0", "d0"),
    weight_filename="model_final_lbfgs_dnn_desorp.weights.h5",
    description="Bundled desorption surrogate",
)
register_model_spec(
    ("s0", "k", "r"),
    weight_filename="model_final_lbfgs_dnn_plasma.weights.h5",
    description="Bundled plasma surrogate",
)
register_model_spec(
    ("s0", "k", "r", "d0"),
    model_columns=("k", "s0", "r", "d0"),
    weight_filename="model_final_lbfgs_dnn_desorp_recomb.weights.h5",
    description="Bundled plasma+desorption surrogate",
)
register_model_spec(
    ("s0", "k", "s_CVD"),
    model_columns=("k", "s0", "s_CVD"),
    weight_filename="model_final_lbfgs_dnn_thermal_cvd.weights.h5",
    description="Bundled thermal+CVD surrogate",
)
register_model_spec(
    ("s0", "k", "r", "s_CVD"),
    model_columns=("k", "s0", "r", "s_CVD"),
    weight_filename="model_final_lbfgs_dnn_plasma_cvd.weights.h5",
    description="Bundled plasma+CVD surrogate",
)
register_model_spec(
    ("s0", "k", "d0", "s_CVD"),
    model_columns=("k", "s0", "d0", "s_CVD"),
    weight_filename="model_final_lbfgs_dnn_desorp_cvd.weights.h5",
    description="Bundled desorption+CVD surrogate",
)
register_model_spec(
    ("s0", "k", "r", "d0", "s_CVD"),
    model_columns=("k", "s0", "r", "d0", "s_CVD"),
    weight_filename="model_final_lbfgs_dnn_desorp_recomb_cvd.weights.h5",
    description="Bundled plasma+desorption+CVD surrogate",
)
