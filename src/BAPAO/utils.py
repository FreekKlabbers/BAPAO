"""Helpers for loading experimental profile data."""

import csv
from pathlib import Path

import numpy as np


def load_experimental_profile_csv(path) -> dict[str, object]:
    """Load a measured profile from a CSV file.

    Reads the 'Distance' and 'Normalized signal' columns (other columns are
    ignored) into float arrays for use as observations in MCMC inference. A
    UTF-8 byte-order mark at the start of the file is tolerated.

    Args:
        path (str | PathLike): Path to the CSV file.

    Returns:
        dict[str, object]: The profile, with keys:
            - 'dataset_name' (str): File name without extension.
            - 'source_path' (str): Absolute path to the CSV file.
            - 'xi_obs' (np.ndarray): Values of the 'Distance' column.
            - 'theta_obs' (np.ndarray): Values of the 'Normalized signal' column.
            - 'num_points' (int): Number of rows read.

    Raises:
        ValueError: If the file has no header, lacks the 'Distance' or
            'Normalized signal' column, or has no data rows.

    Examples:
        >>> data = load_experimental_profile_csv("profile_data.csv")  # doctest: +SKIP
        >>> data["num_points"]  # doctest: +SKIP
        42
    """
    csv_path = Path(path)
    xi_obs = []
    theta_obs = []

    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"No CSV header found in {csv_path}.")
        if (
            "Distance" not in reader.fieldnames
            or "Normalized signal" not in reader.fieldnames
        ):
            raise ValueError(
                f"{csv_path} must contain 'Distance' and 'Normalized signal' columns. "
                f"Found {reader.fieldnames}."
            )

        for row in reader:
            xi_obs.append(float(row["Distance"]))
            theta_obs.append(float(row["Normalized signal"]))

    xi = np.asarray(xi_obs, dtype=float)
    theta = np.asarray(theta_obs, dtype=float)

    if xi.size == 0:
        raise ValueError(f"{csv_path} did not contain any observations.")

    return {
        "dataset_name": csv_path.stem,
        "source_path": str(csv_path.resolve()),
        "xi_obs": xi,
        "theta_obs": theta,
        "num_points": int(xi.size),
    }
