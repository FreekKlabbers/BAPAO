"""Fit double-exponential and sigmoid curves to ALD thickness profiles.

The fitted curve parameters are converted to estimates of the physical
parameters (sticking probability, dimensionless dose) of the continuum model.

Example:
    ```python
    fitter = FitModule()
    popt, results = fitter.fit_profile(
        xi_obs,
        theta_obs,
        model_type=ModelType.DOUBLE_EXP_STABLE,
        ald_type=ALDType.THERMAL,
    )
    ```
"""

from enum import Enum

import numpy as np
from scipy.optimize import curve_fit

from BAPAO.parameters import S0_SLOPE_FACTOR


class ModelType(Enum):
    """Curve families that FitModule.fit_profile can fit.

    Each member's value is a (label, style) pair for plotting.

    Attributes:
        DOUBLE_EXP: 1 - exp(-A exp(-B x)), fitted in A and B.
        DOUBLE_EXP_STABLE: The same curve fitted in the front position x50 and B,
            which is better conditioned than fitting A.
        SIGMOID: Empirical Boltzmann sigmoid in d_top, d_base, x50 and w.
        label (str): Human-readable name for plot legends.
        style (str): matplotlib format string for the fitted curve.
    """

    DOUBLE_EXP = ("Physical (Double Exp)", "g-")
    DOUBLE_EXP_STABLE = ("Physical (Stable x50)", "b-")  # New Stable Option
    SIGMOID = ("Empirical (Sigmoid)", "r--")

    def __init__(self, label, style):
        """Unpack the member value into its label and plot style.

        Args:
            label (str): Human-readable name for plot legends.
            style (str): matplotlib format string for the fitted curve.
        """
        self.label = label
        self.style = style

    @property
    def func(self):
        """The FitModule curve function for this model type.

        Returns:
            Callable[..., float | np.ndarray]: f(x, *params), as passed to
                scipy.optimize.curve_fit.
        """
        mapping = {
            ModelType.DOUBLE_EXP: FitModule.double_exponential,
            ModelType.DOUBLE_EXP_STABLE: FitModule.double_exponential_stable,
            ModelType.SIGMOID: FitModule.boltzmann_sigmoid,
        }
        return mapping[self]

    @property
    def initial_guess(self):
        """Starting values for curve_fit, in the order of the curve's parameters.

        Returns:
            list[float]: [A, B] = [1, 50] for DOUBLE_EXP, [x50, B] = [0.2, 50] for
                DOUBLE_EXP_STABLE and [d_top, d_base, x50, w] = [1, 0, 0.5, 0.1]
                for SIGMOID.
        """
        mapping = {
            ModelType.DOUBLE_EXP: [1.0, 50.0],
            ModelType.DOUBLE_EXP_STABLE: [0.2, 50.0],  # x50 = 0.2, B = 50
            ModelType.SIGMOID: [1, 0, 0.5, 0.1],
        }
        return mapping[self]


class ALDType(Enum):
    """ALD process type, which selects the parameter extraction.

    Attributes:
        THERMAL: Thermal ALD; extracts sticking probability and dose.
        PLASMA: Plasma ALD; extracts combined sticking/recombination and the
            sticking-dose product.
    """

    THERMAL = 1
    PLASMA = 2


class FitModule:
    """Fits profile curves and converts the fit to physical parameters.

    Attributes:
        AR (int): Aspect ratio of the feature used in the conversion (1000).
    """

    AR = 1000

    @staticmethod
    def double_exponential(
        x: float | np.ndarray, A: float, B: float
    ) -> float | np.ndarray:
        """Double exponential 1 - exp(-A exp(-B x)).

        This original form is badly conditioned: A grows as exp(B * x50), so it
        can explode during the fit.

        Args:
            x (float | np.ndarray): Position xi along the feature.
            A (float): Amplitude, linked to the dose.
            B (float): Front steepness.

        Returns:
            float | np.ndarray: Normalised thickness at x.
        """
        return 1 - np.exp(-A * np.exp(-B * x))

    @staticmethod
    def double_exponential_stable(x: float | np.ndarray, x50: float, B: float):
        """Double exponential parametrised by its front position x50.

        Equals double_exponential with A = ln(2) * exp(B * x50), so the curve
        passes through 0.5 at x = x50.

        Args:
            x (float | np.ndarray): Position xi along the feature.
            x50 (float): Position where the curve equals 0.5.
            B (float): Front steepness.

        Returns:
            float | np.ndarray: Normalised thickness at x.
        """
        return 1 - np.exp(-np.log(2) * np.exp(-B * (x - x50)))

    @staticmethod
    def boltzmann_sigmoid(x, d_top, d_base, x50, w):
        """Boltzmann sigmoid d_base + (d_top - d_base) / (1 + exp((x - x50) / w)).

        Args:
            x (float | np.ndarray): Position xi along the feature.
            d_top (float): Plateau value for x well below x50.
            d_base (float): Plateau value for x well above x50.
            x50 (float): Midpoint of the transition.
            w (float): Width of the transition.

        Returns:
            float | np.ndarray: Thickness at x.
        """
        return d_base + (d_top - d_base) / (1 + np.exp((x - x50) / w))

    def _determine_values_thermal(self, A, B):
        """Convert double-exponential A and B to thermal ALD parameters.

        Inverts B = AR * sqrt(3/4 * S0_SLOPE_FACTOR * s0) (paper Eq. 3, with
        S0_SLOPE_FACTOR = 0.8) for s0, and applies the same factor to the dose,
        k = S0_SLOPE_FACTOR * A / B^2.

        Args:
            A (float): Fitted amplitude.
            B (float): Fitted front steepness.

        Returns:
            tuple[float, float]: Sticking probability s0 and dimensionless dose k.
        """
        sticking_prob = (4 / 3) * (1 / S0_SLOPE_FACTOR) * (B / self.AR) ** 2
        # apply the slope correction to k as well, for consistency with s0
        dim_dose = (A * S0_SLOPE_FACTOR) / (B**2)
        return sticking_prob, dim_dose

    def _determine_values_plasma(self, A, B):
        """Convert double-exponential A and B to plasma ALD parameters.

        No S0_SLOPE_FACTOR correction is applied here.

        Args:
            A (float): Fitted amplitude.
            B (float): Fitted front steepness.

        Returns:
            tuple[float, float]: The combined sticking/recombination term
                (4/3) * (B / AR)^2 and the sticking-dose product
                4 A / (3 AR^2).
        """
        stick_recomb = (4 / 3) * (B / self.AR) ** 2
        stick_dose = (4 * A) / (3 * self.AR**2)
        return stick_recomb, stick_dose

    def _determine_value_from_sigmoid_fit(self, popt):
        """Estimate the sticking/recombination term from a sigmoid fit.

        Uses the slope at the midpoint, |d_top - d_base| / (4 w), scaled by
        1 / AR, squared and multiplied by 13.9 (K. Arts approximation).

        Args:
            popt (np.ndarray): Fitted [d_top, d_base, x50, w].

        Returns:
            float: Estimated sticking (or sticking plus recombination)
                probability.
        """
        d_top, d_base, _x50, w = popt
        slope_at_50 = abs((d_top - d_base) / (4 * w))
        slope = slope_at_50 / self.AR
        return slope**2 * 13.9  # K. Arts approximation

    def fit_profile(
        self,
        depth,
        thickness,
        model_type: ModelType = ModelType.DOUBLE_EXP_STABLE,
        ald_type: ALDType = ALDType.THERMAL,
    ):
        """Fit a curve to a thickness profile and extract physical parameters.

        Runs scipy.optimize.curve_fit from model_type.initial_guess with every
        parameter bounded below by 0 (B by 0.1 for DOUBLE_EXP_STABLE) and no
        upper bound. Only RuntimeError from curve_fit (no convergence) is
        caught; any other error propagates. For DOUBLE_EXP_STABLE the fitted
        x50 and B are printed and popt is converted back to (A, B).

        Args:
            depth (np.ndarray): Positions xi of the measurements.
            thickness (np.ndarray): Normalised thickness at depth.
            model_type (ModelType): Curve family to fit.
            ald_type (ALDType): Selects the thermal or plasma extraction for the
                double-exponential models; ignored for SIGMOID.

        Returns:
            tuple[np.ndarray | tuple[float, float] | None, dict[str, float]]: The
                fitted parameters and the extracted physical parameters. popt is
                an array for DOUBLE_EXP ([A, B]) and SIGMOID ([d_top, d_base,
                x50, w]) and a tuple (A, B) for DOUBLE_EXP_STABLE. The dict has
                keys "sticking_prob" and "dim_dose" (double exponential,
                THERMAL), "stick_recomb" and "stick_dose" (double exponential,
                PLASMA) or "est_s0_r" (SIGMOID). (None, {}) if curve_fit raised
                RuntimeError.
        """
        try:
            # keep the fit physical: no negative parameters, and for the stable form
            # B >= 0.1 so the front keeps a slope; x50 may exceed 1 (no upper bound)
            lower_bounds = [0] * len(model_type.initial_guess)
            if model_type == ModelType.DOUBLE_EXP_STABLE:
                lower_bounds = [
                    0.0,
                    0.1,
                ]  # x50 >= 0, B >= 0.1

            popt, _ = curve_fit(
                model_type.func,
                depth,
                thickness,
                p0=model_type.initial_guess,
                bounds=(lower_bounds, np.inf),
            )
        except RuntimeError:
            return None, {}

        physical_results = {}

        # Determine A and B for physical extraction
        if model_type == ModelType.DOUBLE_EXP_STABLE:
            x50, B = popt[0], popt[1]
            print(f"Fitted x50: {x50}, B: {B}")
            # Convert back to A: A = ln(2) * exp(B * x50)
            A = np.log(2) * np.exp(B * x50)
            popt = A, B  # bring back in expected format
        elif model_type == ModelType.DOUBLE_EXP:
            A, B = popt[0], popt[1]
        else:
            A, B = None, None

        if A is not None:
            if ald_type == ALDType.THERMAL:
                s, dose = self._determine_values_thermal(A, B)
                physical_results = {"sticking_prob": s, "dim_dose": dose}
            else:
                sr, sd = self._determine_values_plasma(A, B)
                physical_results = {"stick_recomb": sr, "stick_dose": sd}
        elif model_type == ModelType.SIGMOID:
            s0_r = self._determine_value_from_sigmoid_fit(popt)
            physical_results = {"est_s0_r": s0_r}

        return popt, physical_results
