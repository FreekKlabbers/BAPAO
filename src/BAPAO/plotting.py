"""Plotting functions for MCMC results, profile fits and model comparisons.

Every public function returns its matplotlib figure, saves it when given a
save_path and either shows it or closes it. The module does not choose a
matplotlib backend.

Key functions:
    plot_pairwise_posteriors: Posterior plot picked by the number of parameters.
    plot_posterior_2d: Joint KDE density with marginals for two parameters.
    plot_posterior_3d_fancy: Grid of HPD density panels for 2 or more parameters.
    plot_chain_traces: MCMC walker traces per parameter.
    plot_double_exponential_fit: Profile with a fitted double exponential.
    plot_profile_observations: Observed profiles with optional predictions.
    plot_prediction_comparison: Model predictions against observed profiles.
    plot_profile_fit: One profile with optional prediction curves.
    plot_truth_vs_estimate: True against estimated parameters.
    plot_bic_comparison: Bar chart of BIC values per model.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec
from scipy.stats import gaussian_kde

from BAPAO.fitter import FitModule
from BAPAO.likelihoods import ProfileObservation, coerce_likelihood_term


def _finish_figure(fig, *, save_path=None, show_plot=True):
    """Save a figure if asked, then show or close it.

    Args:
        fig (matplotlib.figure.Figure): The figure to finish.
        save_path (str | PathLike | None): File to save to at 300 dpi with a
            tight bounding box; the file format follows the extension. None
            skips saving.
        show_plot (bool): If True, call plt.show(); otherwise close the figure.

    Returns:
        matplotlib.figure.Figure: The same figure.
    """
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    if show_plot:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_pairwise_posteriors(
    results: Mapping[str, object] | None = None,
    *,
    samples: np.ndarray | None = None,
    parameter_names: Sequence[str] | None = None,
    truths: Mapping[str, float] | None = None,
    bins: int = 50,
    save_path=None,
    show_plot: bool = False,
):
    """Plot MCMC posterior samples, choosing the plot by the number of parameters.

    All axes are in log10 space. With one parameter this draws a histogram of
    log10 samples. With two it calls plot_posterior_2d, passing results["map"]
    as the MAP when results is given; without results no MAP is passed and
    plot_posterior_2d estimates one from a KDE. With three or more it calls
    plot_posterior_3d_fancy (whose title reads "3D Inference" whatever the
    number of parameters); no MAP is shown there.

    Pass either results, or both samples and parameter_names. When results is
    given, samples and parameter_names are ignored.

    Args:
        results (Mapping[str, object] | None): MCMC results as returned by
            run_mcmc, with 'samples' (linear space), optional 'parameter_names'
            (default p0, p1, ...) and optional 'map'.
        samples (np.ndarray | None): Posterior samples in linear space, shape
            (n_samples, n_params). Used only if results is None.
        parameter_names (Sequence[str] | None): Parameter names, one per column
            of samples. Used only if results is None.
        truths (Mapping[str, float] | None): True parameter values in linear
            space, keyed by parameter name, drawn as red reference marks.
        bins (int): Number of histogram bins, passed on to the 2D and 3+D plots.
        save_path (str | PathLike | None): File to save the figure to.
        show_plot (bool): If True, show the figure; otherwise close it.

    Returns:
        matplotlib.figure.Figure: The posterior plot.

    Raises:
        ValueError: If results is None and samples or parameter_names is missing.
    """
    # Extract samples and names from either input format
    if results is not None:
        samples = np.asarray(results["samples"], dtype=float)
        parameter_names = list(
            results.get("parameter_names", [f"p{i}" for i in range(samples.shape[1])])
        )
    else:
        if samples is None or parameter_names is None:
            raise ValueError(
                "Must provide either results dict OR (samples, parameter_names) tuple"
            )
        samples = np.asarray(samples, dtype=float)
        parameter_names = list(parameter_names)

    n_params = samples.shape[1]

    # without a results dict there is no MAP; plot_posterior_2d then estimates
    # one from a KDE
    map_array = results.get("map") if results is not None else None

    # Adaptive visualization based on parameter count
    if n_params == 1:
        # Single parameter: histogram
        fig, ax = plt.subplots(figsize=(6, 4))
        values = np.log10(np.maximum(samples[:, 0], 1e-12))
        ax.hist(values, bins=bins, color="steelblue", edgecolor="black")
        ax.set_xlabel(f"log10({parameter_names[0]})")
        ax.set_ylabel("Count")
        if truths and parameter_names[0] in truths:
            ax.axvline(
                np.log10(truths[parameter_names[0]]), color="red", linestyle="--"
            )
        return _finish_figure(fig, save_path=save_path, show_plot=show_plot)

    elif n_params == 2:
        # Two parameters: fancy KDE with marginals
        return plot_posterior_2d(
            samples,
            parameter_names,
            truths=truths,
            map_array=map_array,
            bins=bins,
            save_path=save_path,
            show_plot=show_plot,
        )

    elif n_params >= 3:
        # three or more parameters: grid of HPD density panels
        return plot_posterior_3d_fancy(
            samples,
            parameter_names,
            truths=truths,
            bins=bins,
            save_path=save_path,
            show_plot=show_plot,
        )


def plot_double_exponential_fit(
    xi_obs,
    theta_obs,
    popt,
    *,
    save_path=None,
    show_plot: bool = False,
):
    """Plot an observed profile with its fitted double exponential.

    The curve is FitModule.double_exponential(xi_obs, *popt), evaluated at the
    observed depths only.

    Args:
        xi_obs (np.ndarray): Normalised depths, shape (n_points,).
        theta_obs (np.ndarray): Observed normalised thickness, shape (n_points,).
        popt (Sequence[float]): Fitted parameters (A, B) of
            FitModule.double_exponential.
        save_path (str | PathLike | None): File to save the figure to.
        show_plot (bool): If True, show the figure; otherwise close it.

    Returns:
        matplotlib.figure.Figure: The profile and fit.
    """

    fitter = FitModule()

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.scatter(xi_obs, theta_obs, label="Observed Data", s=20)
    ax.plot(
        xi_obs,
        fitter.double_exponential(xi_obs, *popt),
        label="Double Exp Fit",
        color="red",
    )

    ax.set_xlabel("Xi depth (-)")
    ax.set_ylabel("Profile thickness normalised (-)")
    ax.legend()
    ax.grid(True)

    return _finish_figure(fig, save_path=save_path, show_plot=show_plot)


def plot_profile_observations(
    observations: Sequence[object],
    *,
    truth_profiles: Sequence[Mapping[str, object]] | None = None,
    predicted_profiles: Sequence[Mapping[str, object]] | None = None,
    save_path=None,
    show_plot: bool = True,
):
    """Plot observed profiles side by side, with optional prediction curves.

    Each observation is passed through coerce_likelihood_term; only the
    resulting ProfileObservation terms are plotted, one panel each, titled with
    the term name (or profile_1, profile_2, ...). Prediction i is drawn on the
    panel of profile term i.

    Args:
        observations (Sequence[object]): Likelihood terms, or mappings that
            coerce_likelihood_term turns into ProfileObservation terms.
        truth_profiles (Sequence[Mapping[str, object]] | None): Accepted but
            currently not drawn (the truth overlay is commented out).
        predicted_profiles (Sequence[Mapping[str, object]] | None): One mapping
            per profile term, with 'xi_obs', 'theta_pred' and optional 'label'
            (default "Prediction").
        save_path (str | PathLike | None): File to save the figure to.
        show_plot (bool): If True, show the figure; otherwise close it.

    Returns:
        matplotlib.figure.Figure: One row of profile panels.

    Raises:
        ValueError: If observations contain no ProfileObservation terms.
    """
    profile_terms = []
    for observation in observations:
        term = coerce_likelihood_term(observation)
        if isinstance(term, ProfileObservation):
            profile_terms.append(term)
    if not profile_terms:
        raise ValueError("No profile observations were provided.")

    fig, axes = plt.subplots(
        1, len(profile_terms), figsize=(6 * len(profile_terms), 4), squeeze=False
    )

    for idx, term in enumerate(profile_terms):
        ax = axes[0, idx]
        ax.scatter(term.xi_obs, term.theta_obs, label="Observed", alpha=0.7)

        # if truth_profiles is not None and idx < len(truth_profiles):
        #     truth = truth_profiles[idx]
        #     ax.plot(
        #         truth["xi_obs"],
        #         truth["theta_true"],
        #         label="Physics truth",
        #         color="black",
        #     )

        if predicted_profiles is not None and idx < len(predicted_profiles):
            pred = predicted_profiles[idx]
            ax.plot(
                pred["xi_obs"],
                pred["theta_pred"],
                label=pred.get("label", "Prediction"),
                color="tab:red",
            )

        ax.set_xlabel("normalised depth")
        ax.set_ylabel("normalised thickness")
        ax.set_title(term.name or f"profile_{idx + 1}")
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.tight_layout()
    return _finish_figure(fig, save_path=save_path, show_plot=show_plot)


def plot_prediction_comparison(
    model,
    *,
    observations: Sequence[object],
    params: Mapping[str, float],
    save_path=None,
    show_plot: bool = False,
):
    """Plot model predictions at one parameter set against the observed profiles.

    For every ProfileObservation term (after coerce_likelihood_term; other terms
    are skipped) the term's parameter transform, if any, is applied to params,
    and the model is evaluated at the term's depths. The result is drawn by
    plot_profile_observations, which raises ValueError if there are no profile
    terms.

    Args:
        model (object): Physics or surrogate model whose evaluate(xi, **params)
            takes one-element parameter arrays and returns (xi, theta).
        observations (Sequence[object]): Likelihood terms, or mappings that
            coerce_likelihood_term turns into ProfileObservation terms.
        params (Mapping[str, float]): Parameter values in linear space, e.g.
            {"s0": 0.01, "k": 100.0}.
        save_path (str | PathLike | None): File to save the figure to.
        show_plot (bool): If True, show the figure; otherwise close it.

    Returns:
        matplotlib.figure.Figure: One row of profile panels with predictions.
    """
    predicted_profiles = []
    truth_profiles = []

    for observation in observations:
        term = coerce_likelihood_term(observation)
        if not isinstance(term, ProfileObservation):
            continue

        active_params = dict(params)
        if term.transform is not None:
            active_params.update(
                term.transform(
                    {name: np.asarray([value]) for name, value in params.items()}
                )
            )
            active_params = {
                name: float(np.asarray(value).ravel()[0])
                for name, value in active_params.items()
            }

        _, theta_pred = model.evaluate(
            term.xi_obs,
            **{name: np.asarray([value]) for name, value in active_params.items()},
        )
        predicted_profiles.append(
            {
                "xi_obs": term.xi_obs,
                "theta_pred": np.asarray(theta_pred, dtype=float).reshape(-1),
                "label": "Prediction",
            }
        )
        truth_profiles.append({"xi_obs": term.xi_obs, "theta_true": term.theta_obs})

    return plot_profile_observations(
        observations,
        truth_profiles=truth_profiles,
        predicted_profiles=predicted_profiles,
        save_path=save_path,
        show_plot=show_plot,
    )


def plot_truth_vs_estimate(
    rows: Sequence[Mapping[str, object]],
    *,
    parameter_names: Sequence[str],
    save_path=None,
    show_plot: bool = True,
):
    """Plot true against estimated parameter values, one panel per parameter.

    Each panel is a log-log scatter of the true value (x) against the MAP
    estimate (y), with a red dashed diagonal for perfect agreement. Values
    must be positive.

    Args:
        rows (Sequence[Mapping[str, object]]): One mapping per run, with keys
            '{name}_true' and '{name}_map' for every name in parameter_names.
        parameter_names (Sequence[str]): Parameters to plot.
        save_path (str | PathLike | None): File to save the figure to.
        show_plot (bool): If True, show the figure; otherwise close it.

    Returns:
        matplotlib.figure.Figure: One row of truth-against-estimate panels.

    Examples:
        >>> rows = [
        ...     {"d0_true": 1.0, "d0_map": 1.05, "s0_true": 0.8, "s0_map": 0.78},
        ...     {"d0_true": 2.0, "d0_map": 1.95, "s0_true": 0.6, "s0_map": 0.62},
        ... ]
        >>> fig = plot_truth_vs_estimate(
        ...     rows, parameter_names=["d0", "s0"]
        ... )  # doctest: +SKIP
    """
    fig, axes = plt.subplots(
        1, len(parameter_names), figsize=(6 * len(parameter_names), 5), squeeze=False
    )

    for idx, name in enumerate(parameter_names):
        ax = axes[0, idx]
        x = np.asarray([row[f"{name}_true"] for row in rows], dtype=float)
        y = np.asarray([row[f"{name}_map"] for row in rows], dtype=float)
        ax.scatter(x, y, alpha=0.6)
        limits = [min(x.min(), y.min()), max(x.max(), y.max())]
        ax.plot(limits, limits, "r--")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(f"True {name}")
        ax.set_ylabel(f"Predicted {name}")
        ax.set_title(f"{name}: truth vs estimate")
        ax.grid(True, which="both", alpha=0.2)

    fig.tight_layout()
    return _finish_figure(fig, save_path=save_path, show_plot=show_plot)


def plot_chain_traces(
    results: Mapping[str, object],
    *,
    save_path=None,
    show_plot: bool = False,
):
    """Plot the MCMC walker traces of every parameter over the sampler steps.

    Draws one panel per parameter with all walkers, including the burn-in
    steps, to check mixing and convergence. The chain is plotted as stored,
    which run_mcmc keeps in log10 space; the y labels say log10.

    Args:
        results (Mapping[str, object]): MCMC results as returned by run_mcmc,
            with 'sampler' (an emcee sampler, or any object whose get_chain()
            returns shape (n_steps, n_walkers, n_params)) and optional
            'parameter_names' (default p0, p1, ...).
        save_path (str | PathLike | None): File to save the figure to.
        show_plot (bool): If True, show the figure; otherwise close it.

    Returns:
        matplotlib.figure.Figure: One column of trace panels.

    Raises:
        ValueError: If results has no 'sampler' (or it is None).
    """
    sampler = results.get("sampler")
    if sampler is None:
        raise ValueError("Results do not include a sampler object for trace plotting.")

    chain = np.asarray(sampler.get_chain(), dtype=float)
    param_names = list(
        results.get("parameter_names", [f"p{i}" for i in range(chain.shape[-1])])
    )
    n_params = chain.shape[-1]

    fig, axes = plt.subplots(
        n_params, 1, figsize=(10, 3 * n_params), squeeze=False, sharex=True
    )
    steps = np.arange(chain.shape[0])

    for index, name in enumerate(param_names):
        ax = axes[index, 0]
        ax.plot(steps, chain[:, :, index], alpha=0.2, linewidth=0.7)
        ax.set_ylabel(f"log10({name})")
        ax.grid(True, alpha=0.2)

    axes[-1, 0].set_xlabel("Step")
    fig.tight_layout()
    return _finish_figure(fig, save_path=save_path, show_plot=show_plot)


def plot_bic_comparison(
    rows: Sequence[Mapping[str, object]],
    *,
    save_path=None,
    show_plot: bool = True,
):
    """Plot a bar chart of the Bayesian Information Criterion (BIC) per model.

    Each bar is labelled with its BIC and, when given, its delta BIC. Lower BIC
    is better. Bars are coloured steelblue, indianred and darkseagreen, cycling
    after three models.

    Args:
        rows (Sequence[Mapping[str, object]]): One mapping per model, with
            'bic' and optional 'label' (else 'name', else model_1, model_2,
            ...) and 'delta_bic'.
        save_path (str | PathLike | None): File to save the figure to.
        show_plot (bool): If True, show the figure; otherwise close it.

    Returns:
        matplotlib.figure.Figure: The BIC bar chart.

    Raises:
        ValueError: If rows is empty.
    """
    if not rows:
        raise ValueError("At least one comparison row is required.")

    labels = [
        str(row.get("label", row.get("name", f"model_{index + 1}")))
        for index, row in enumerate(rows)
    ]
    bic_values = np.asarray([float(row["bic"]) for row in rows], dtype=float)
    delta_values = [row.get("delta_bic") for row in rows]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(
        labels,
        bic_values,
        color=["steelblue", "indianred", "darkseagreen"][: len(labels)],
    )
    ax.set_ylabel("BIC")
    ax.set_title("Model Comparison by BIC")
    ax.grid(True, axis="y", alpha=0.2)

    for bar, bic_value, delta in zip(bars, bic_values, delta_values, strict=True):
        label = f"{bic_value:.2f}"
        if delta is not None:
            label = f"{label}\nΔ={float(delta):.2f}"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            label,
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    return _finish_figure(fig, save_path=save_path, show_plot=show_plot)


def plot_profile_fit(
    xi_obs,
    theta_obs,
    *,
    predictions: Sequence[Mapping[str, object]] | None = None,
    title: str | None = None,
    save_path=None,
    show_plot: bool = True,
):
    """Plot one observed profile with optional prediction curves.

    Args:
        xi_obs (np.ndarray): Normalised depths, shape (n_points,).
        theta_obs (np.ndarray): Observed normalised thickness, shape (n_points,).
        predictions (Sequence[Mapping[str, object]] | None): Curves to overlay,
            each with 'xi_obs' and 'theta_pred', plus optional 'label' (default
            "Prediction"), 'linewidth' (default 2.0), 'linestyle' (default "-")
            and 'color' (default: the next colour in the cycle).
        title (str | None): Plot title; None or an empty string gives no title.
        save_path (str | PathLike | None): File to save the figure to.
        show_plot (bool): If True, show the figure; otherwise close it.

    Returns:
        matplotlib.figure.Figure: The profile figure.

    Examples:
        >>> xi = np.linspace(0, 1, 100)
        >>> theta = 0.5 * xi
        >>> predictions = [{"xi_obs": xi, "theta_pred": 0.48 * xi, "label": "Model"}]
        >>> fig = plot_profile_fit(xi, theta, predictions=predictions)  # doctest: +SKIP
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(xi_obs, theta_obs, label="Observed", color="black", s=18, alpha=0.8)

    for prediction in predictions or []:
        ax.plot(
            prediction["xi_obs"],
            prediction["theta_pred"],
            label=str(prediction.get("label", "Prediction")),
            linewidth=float(prediction.get("linewidth", 2.0)),
            linestyle=str(prediction.get("linestyle", "-")),
            color=prediction.get("color"),
        )

    ax.set_xlabel("normalised depth")
    ax.set_ylabel("normalised thickness")
    if title:
        ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend()

    fig.tight_layout()
    return _finish_figure(fig, save_path=save_path, show_plot=show_plot)


def plot_posterior_2d(
    samples: np.ndarray,
    parameter_names: Sequence[str],
    *,
    truths: Mapping[str, float] | None = None,
    map_array: np.ndarray | None = None,
    bins: int = 120,
    save_path=None,
    show_plot: bool = True,
):
    """Plot a two-parameter posterior as a joint KDE density with marginals.

    Everything is drawn in log10 space: filled KDE contours of the joint
    density, with histograms of each marginal above and to the right. The MAP
    is marked with an orange dot: map_array if given, otherwise the sample with
    the highest KDE density (the median if the KDE fails, e.g. for identical
    samples).

    Args:
        samples (np.ndarray): Posterior samples in linear space, shape
            (n_samples, 2).
        parameter_names (Sequence[str]): Names of the two parameters.
        truths (Mapping[str, float] | None): True values in linear space, keyed
            by parameter name; a red star is drawn only if both are present.
        map_array (np.ndarray | None): MAP estimate in linear space; its first
            two entries are used.
        bins (int): Number of bins in each marginal histogram.
        save_path (str | PathLike | None): File to save the figure to.
        show_plot (bool): If True, show the figure; otherwise close it.

    Returns:
        matplotlib.figure.Figure: The joint and marginal posterior plot.

    Raises:
        ValueError: If samples does not have exactly two columns.
    """
    samples = np.asarray(samples, dtype=float)
    if samples.shape[1] != 2:
        raise ValueError(f"samples must have shape (n_samples, 2), got {samples.shape}")

    # Convert to log10 space for plotting
    log_samples = np.log10(np.maximum(samples, 1e-12))
    log_x = log_samples[:, 0]
    log_y = log_samples[:, 1]

    # MAP: the given one, else the sample with the highest KDE density
    if map_array is not None:
        map_log_x, map_log_y = (
            np.log10(np.maximum(map_array[0], 1e-12)),
            np.log10(np.maximum(map_array[1], 1e-12)),
        )
    else:
        try:
            kde = gaussian_kde(np.vstack([log_x, log_y]))
            sample_points = np.vstack([log_x, log_y])
            density_at_samples = kde(sample_points)
            map_idx = np.argmax(density_at_samples)
            map_log_x, map_log_y = log_x[map_idx], log_y[map_idx]
        # a singular covariance (e.g. identical samples) makes the KDE fail
        except (np.linalg.LinAlgError, ValueError):
            # Fallback if KDE fails
            map_log_x, map_log_y = np.median(log_x), np.median(log_y)

    # Construct grid for KDE visualization
    def get_padded_lims(data):
        """Return axis limits padded by 10% of the data range on each side.

        Args:
            data (np.ndarray): Values to span.

        Returns:
            list[float]: The lower and upper limit.
        """
        vmin, vmax = np.min(data), np.max(data)
        rng = vmax - vmin
        return [vmin - 0.1 * rng, vmax + 0.1 * rng]

    xlim = get_padded_lims(log_x)
    ylim = get_padded_lims(log_y)

    xgrid = np.linspace(xlim[0], xlim[1], 100)
    ygrid = np.linspace(ylim[0], ylim[1], 100)
    X, Y = np.meshgrid(xgrid, ygrid)

    try:
        kde = gaussian_kde(np.vstack([log_x, log_y]))
        Z = kde(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
    except (np.linalg.LinAlgError, ValueError):
        Z = np.ones_like(X)  # Fallback uniform contours

    # Create figure with GridSpec layout
    fig = plt.figure(figsize=(7, 7))
    gs = gridspec.GridSpec(
        2, 2, width_ratios=[3, 1], height_ratios=[1, 3], hspace=0.05, wspace=0.05
    )

    ax_joint = fig.add_subplot(gs[1, 0])
    ax_hist_x = fig.add_subplot(gs[0, 0], sharex=ax_joint)
    ax_hist_y = fig.add_subplot(gs[1, 1], sharey=ax_joint)

    # Joint density
    ax_joint.contourf(X, Y, Z, levels=20, cmap="Blues")
    ax_joint.set_xlabel(f"log₁₀({parameter_names[0]})")
    ax_joint.set_ylabel(f"log₁₀({parameter_names[1]})")
    ax_joint.set_xlim(xlim)
    ax_joint.set_ylim(ylim)

    # MAP marker
    ax_joint.plot(map_log_x, map_log_y, "o", color="orange", markersize=8, label="MAP")

    # True values if provided
    if truths is not None and len(parameter_names) >= 2:
        p0_true = truths.get(parameter_names[0])
        p1_true = truths.get(parameter_names[1])
        if p0_true is not None and p1_true is not None:
            ax_joint.plot(
                np.log10(p0_true), np.log10(p1_true), "r*", markersize=12, label="True"
            )

    ax_joint.legend(loc="upper right")

    # Marginal histograms
    ax_hist_x.hist(log_x, bins=bins, color="gray", edgecolor="black", density=True)
    ax_hist_y.hist(
        log_y,
        bins=bins,
        orientation="horizontal",
        color="gray",
        edgecolor="black",
        density=True,
    )

    # Hide redundant labels
    plt.setp(ax_hist_x.get_xticklabels(), visible=False)
    plt.setp(ax_hist_y.get_yticklabels(), visible=False)
    ax_hist_x.tick_params(left=False, labelleft=False)
    ax_hist_y.tick_params(bottom=False, labelbottom=False)

    fig.tight_layout()
    return _finish_figure(fig, save_path=save_path, show_plot=show_plot)


def plot_posterior_3d_fancy(
    samples: np.ndarray,
    parameter_names: Sequence[str],
    *,
    truths: Mapping[str, float] | None = None,
    bins: int = 60,
    save_path=None,
    show_plot: bool = True,
):
    """Plot a posterior as a grid of 2D density panels with HPD contours.

    Draws an n_params x n_params grid in log10 space. The diagonal holds the
    marginal histograms. Every off-diagonal panel (both triangles, so each pair
    appears twice, mirrored) shows the 2D histogram density with its 68% and 95%
    highest posterior density (HPD) contours. Used by plot_pairwise_posteriors
    for three or more parameters; it also works for two. The title reads
    "Joint Posterior: 3D Inference" whatever the number of parameters.

    Args:
        samples (np.ndarray): Posterior samples in linear space, shape
            (n_samples, n_params) with n_params >= 2.
        parameter_names (Sequence[str]): Parameter names, one per column.
        truths (Mapping[str, float] | None): True values in linear space, keyed
            by parameter name, drawn as red lines on the diagonal and red dots
            on panels where both values are present.
        bins (int): Number of bins per axis, for both the marginal histograms
            and the 2D histograms.
        save_path (str | PathLike | None): File to save the figure to.
        show_plot (bool): If True, show the figure; otherwise close it.

    Returns:
        matplotlib.figure.Figure: The grid of posterior panels.
    """
    samples = np.asarray(samples, dtype=float)
    dimensions = samples.shape[1]

    # Work in log10 space
    log_samples = np.log10(np.maximum(samples, 1e-12))
    log_params = [log_samples[:, i] for i in range(dimensions)]
    param_labels = [f"log₁₀({name})" for name in parameter_names]

    fig, axes = plt.subplots(dimensions, dimensions, figsize=(14, 13))
    fig.suptitle("Joint Posterior: 3D Inference", fontsize=16, fontweight="bold")

    def plot_2d_density(ax, xlog, ylog):
        """Draw a 2D histogram density with 68% and 95% HPD contours.

        The 68% contour is solid navy, the 95% contour dashed black. Nothing is
        drawn if the histogram is empty.

        Args:
            ax (matplotlib.axes.Axes): Panel to draw on.
            xlog (np.ndarray): log10 values for the x axis.
            ylog (np.ndarray): log10 values for the y axis.
        """
        H, xedges, yedges = np.histogram2d(xlog, ylog, bins=bins)
        H = H.T

        if H.sum() == 0:
            return

        H_norm = H / H.sum()

        xcent = 0.5 * (xedges[:-1] + xedges[1:])
        ycent = 0.5 * (yedges[:-1] + yedges[1:])
        X, Y = np.meshgrid(xcent, ycent)

        # HPD computation
        Hflat = H_norm.flatten()
        idx = np.argsort(Hflat)[::-1]
        Hsorted = Hflat[idx]
        cumsum = np.cumsum(Hsorted)

        level_68 = Hsorted[np.searchsorted(cumsum, 0.68)] if len(Hsorted) > 0 else 0
        level_95 = Hsorted[np.searchsorted(cumsum, 0.95)] if len(Hsorted) > 0 else 0

        # Density shading
        ax.contourf(X, Y, H_norm, levels=40, cmap="Blues")

        # HPD contours
        ax.contour(
            X,
            Y,
            H_norm,
            levels=[level_95],
            colors="black",
            linewidths=2.0,
            linestyles="--",
        )
        ax.contour(X, Y, H_norm, levels=[level_68], colors="navy", linewidths=3.0)

        ax.set_xlim(xlog.min(), xlog.max())
        ax.set_ylim(ylog.min(), ylog.max())

    # Diagonal: marginal histograms
    for i in range(dimensions):
        ax = axes[i, i]
        ax.hist(
            log_params[i],
            bins=bins,
            color="blue" if i == 0 else ("green" if i == 1 else "purple"),
            edgecolor="black",
        )
        ax.set_xlabel(param_labels[i])
        ax.set_ylabel("Count")

        # True lines
        if truths is not None and parameter_names[i] in truths:
            ax.axvline(
                np.log10(truths[parameter_names[i]]),
                color="red",
                linestyle="--",
                linewidth=2,
            )

    # Off-diagonal: 2D density plots
    for i in range(dimensions):
        for j in range(dimensions):
            if i != j:
                ax = axes[i, j]
                plot_2d_density(ax, log_params[j], log_params[i])
                ax.set_xlabel(param_labels[j])
                ax.set_ylabel(param_labels[i])

                # True values
                if (
                    truths is not None
                    and parameter_names[j] in truths
                    and parameter_names[i] in truths
                ):
                    ax.plot(
                        np.log10(truths[parameter_names[j]]),
                        np.log10(truths[parameter_names[i]]),
                        "o",
                        color="red",
                        markersize=6,
                    )

    # Legend
    from matplotlib.lines import Line2D

    legend_elements = [
        Line2D([0], [0], color="navy", lw=3, label="68% HPD"),
        Line2D([0], [0], color="black", lw=2, linestyle="--", label="95% HPD"),
    ]
    if truths is not None:
        legend_elements.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor="red",
                markersize=6,
                label="True",
            )
        )

    fig.legend(handles=legend_elements, loc="upper right", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.98])

    return _finish_figure(fig, save_path=save_path, show_plot=show_plot)
