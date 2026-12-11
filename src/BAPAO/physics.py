"""Physics-based continuum model for dose-dependent film growth in a feature.

A finite-difference solver for the transient, dose-based continuum model of
conformality in a high-aspect-ratio feature. One solver covers every combination
of thermal ALD sticking (s0), CVD sticking (s_CVD), recombination (r) and
desorption (d0); a process is switched off by setting its probability to zero.
The precursor transport is solved with sparse linear algebra at every dose step.

Importing this module sets OMP_NUM_THREADS, MKL_NUM_THREADS, OPENBLAS_NUM_THREADS
and NUMEXPR_NUM_THREADS to "1" unless they are already set. numpy and scipy are
imported first, so this only reaches libraries that read the variables later.

Classes:
    DoseBasedContinuumUnified: The finite-difference solver.
    PhysicsModel: Wrapper with the same evaluate(xi, **params) interface as
        SurrogateModel.
"""

from __future__ import annotations

import os

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


class DoseBasedContinuumUnified:
    """Dose-based continuum model for every ALD/CVD process combination.

    Solves the transient continuum equations with thermal ALD sticking (s0), CVD
    sticking (s_CVD), recombination (r) and desorption (d0) all active at once.
    A process with probability zero simply drops out. ALD coverage is kept in
    [0, 1], while CVD thickness is non-negative and unbounded; the reported
    profile is their sum. The probabilities are not validated.

    Attributes:
        sticking_prob (float): Thermal ALD sticking probability s0.
        sticking_prob_cvd (float): CVD sticking probability s_CVD.
        recombination_prob (float): Recombination probability r.
        desorption_prob (float): Desorption probability d0.
        dim_dose (float): Dimensionless dose k. Stored only: solve_transient
            integrates to its own target_dose argument.
        AR (int): Aspect ratio of the feature.
        xi (np.ndarray | None): Spatial grid, shape (N,), set by solve_transient.
        theta_ald (np.ndarray | None): ALD coverage in [0, 1], shape (N,), set by
            solve_transient.
        h_cvd (np.ndarray | None): CVD thickness (>= 0), shape (N,), set by
            solve_transient.
        theta_total (np.ndarray | None): Total thickness theta_ald + h_cvd,
            shape (N,), set by solve_transient.
    """

    def __init__(
        self,
        sticking_prob: float = 0.0,
        sticking_prob_cvd: float = 0.0,
        recombination_prob: float = 0.0,
        desorption_prob: float = 0.0,
        dim_dose: float = 100.0,
        AR: int = 1000,
    ):
        """Store the process probabilities and geometry; nothing is solved yet.

        Args:
            sticking_prob (float): Thermal ALD sticking probability s0.
            sticking_prob_cvd (float): CVD sticking probability s_CVD.
            recombination_prob (float): Recombination probability r.
            desorption_prob (float): Desorption probability d0.
            dim_dose (float): Dimensionless dose k (stored, not used by the
                solver).
            AR (int): Aspect ratio of the feature.
        """
        self.sticking_prob = sticking_prob
        self.sticking_prob_cvd = sticking_prob_cvd
        self.recombination_prob = recombination_prob
        self.desorption_prob = desorption_prob
        self.dim_dose = dim_dose
        self.AR = AR

        self.xi: NDArray[np.float64] | None = None
        self.theta_ald: NDArray[np.float64] | None = None
        self.h_cvd: NDArray[np.float64] | None = None
        self.theta_total: NDArray[np.float64] | None = None

    def _build_transport_matrix_sparse(self, N, dx, free_sites, alpha, beta, nu, AR):
        """Build the sparse linear system for the quasi-steady precursor transport.

        Discretises n'' = (alpha * free_sites + beta + nu) * n with central
        differences, a Dirichlet condition n = 1 at the entrance (xi = 0) and a
        one-sided Robin condition n' + (alpha * free_sites[-1] + beta) / (2 AR) * n
        = 0 at the bottom (xi = 1).

        Args:
            N (int): Number of spatial grid points.
            dx (float): Grid spacing.
            free_sites (np.ndarray): Free-site fraction 1 - theta_ald, shape (N,).
            alpha (float): ALD loss coefficient, (3/4) AR^2 s0.
            beta (float): CVD loss coefficient, (3/4) AR^2 s_CVD.
            nu (float): Recombination loss coefficient, (3/4) AR^2 r.
            AR (int): Aspect ratio, used in the bottom boundary condition.

        Returns:
            tuple[scipy.sparse.csr_matrix, np.ndarray]: The (N, N) system matrix and
                the right-hand side, shape (N,), which is 1 at the entrance and 0
                elsewhere.
        """
        inv_dx2 = 1.0 / dx**2
        loss = alpha * free_sites + beta + nu

        lower = np.full(N - 1, inv_dx2)
        main = -2.0 * inv_dx2 - loss
        upper = np.full(N - 1, inv_dx2)

        main[0] = 1.0
        upper[0] = 0.0

        bc_coeff = (alpha * free_sites[-1] + beta) / (2.0 * AR)
        lower[-1] = -1.0 / dx
        main[-1] = 1.0 / dx + bc_coeff

        A = diags([lower, main, upper], [-1, 0, 1], format="csr")
        b = np.zeros(N)
        b[0] = 1.0
        return A, b

    def solve_transient(
        self,
        target_dose: float,
        N: int = 1000,
        num_time_steps: int = 1000,
    ) -> dict[str, NDArray[np.float64]]:
        """Integrate the model from zero coverage up to target_dose.

        Takes num_time_steps equal dose steps on a uniform grid of N points in
        [0, 1]. Each step first solves the quasi-steady precursor concentration n
        for the current free-site fraction, then advances ALD coverage
        (d theta / dk = alpha n (1 - theta) - delta theta) and CVD thickness
        (dh / dk = beta n - delta h) with an implicit Euler step, where
        delta = (3/4) AR^2 d0. Both are clipped to their physical range. The
        results are also stored on xi, theta_ald, h_cvd and theta_total.

        Args:
            target_dose (float): Dimensionless dose k to integrate to.
            N (int): Number of spatial grid points.
            num_time_steps (int): Number of dose steps.

        Returns:
            dict[str, np.ndarray]: "xi", the grid, and "theta", the total
                thickness theta_ald + h_cvd, both of shape (N,).
        """
        s0 = self.sticking_prob
        s0_cvd = self.sticking_prob_cvd
        r = self.recombination_prob
        d0 = self.desorption_prob
        ar = self.AR

        alpha = (3 / 4) * ar**2 * s0
        beta = (3 / 4) * ar**2 * s0_cvd
        nu = (3 / 4) * ar**2 * r
        delta = (3 / 4) * ar**2 * d0

        xi = np.linspace(0, 1, N)
        dx = xi[1] - xi[0]
        dose_step = target_dose / num_time_steps

        # State variables: separate ALD and CVD
        theta_ald = np.zeros(N)
        h_cvd = np.zeros(N)
        n = np.ones(N)

        # fixed step count: accumulating dose_step in a float can overshoot by one step
        for _ in range(num_time_steps):
            # Smooth free-site fraction (only ALD sites are "occupied")
            free_sites = 1.0 - theta_ald

            # Transport solve for precursor concentration
            A_mat, b = self._build_transport_matrix_sparse(
                N, dx, free_sites, alpha, beta, nu, ar
            )
            n = spsolve(A_mat, b)

            # ALD (Implicit Euler - unconditionally stable, naturally bounded [0, 1])
            theta_ald = (theta_ald + dose_step * alpha * n) / (
                1.0 + dose_step * alpha * n + dose_step * delta
            )

            # CVD (Implicit Euler - prevents negative oscillation on desorption)
            h_cvd = (h_cvd + dose_step * beta * n) / (1.0 + dose_step * delta)

            # keep both in the physically meaningful range.
            theta_ald = np.clip(theta_ald, 0.0, 1.0)
            h_cvd = np.clip(h_cvd, 0.0, np.inf)

        # Store results
        self.xi = xi
        self.theta_ald = theta_ald
        self.h_cvd = h_cvd
        self.theta_total = theta_ald + h_cvd

        result_dict = {
            "xi": self.xi,
            "theta": self.theta_total,
        }

        return result_dict

    def evaluate_at(self, query_points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Linearly interpolate the solved total thickness at the given points.

        Points outside [0, 1] get the value at the nearest end of the grid.

        Args:
            query_points (np.ndarray): Positions xi, shape (M,).

        Returns:
            np.ndarray: Total thickness at query_points, shape (M,).

        Raises:
            ValueError: If solve_transient has not been run yet.
        """
        if self.theta_total is None or self.xi is None:
            raise ValueError("No profile solved yet. Run solve_transient first.")
        return np.interp(query_points, self.xi, self.theta_total)


class PhysicsModel:
    """Physics-based profile model with the same interface as SurrogateModel.

    Each evaluate call runs a fresh DoseBasedContinuumUnified simulation, so it
    takes scalar parameters only (one parameter set per call).

    Attributes:
        AR (int): Aspect ratio of the feature.
        N (int): Number of spatial grid points of the solver.

    Examples:
        >>> model = PhysicsModel(AR=10, N=500)
        >>> xi, theta = model.evaluate(
        ...     xi=np.linspace(0, 1, 100),
        ...     s0=0.8,
        ...     k=100.0,
        ... )
        >>> theta.shape
        (100,)
    """

    def __init__(self, AR: int, N: int = 1000):
        """Store the geometry and grid size.

        Args:
            AR (int): Aspect ratio of the feature.
            N (int): Number of spatial grid points of the solver.
        """
        self.AR = AR
        self.N = N

    def evaluate(self, xi, **params):
        """Simulate the profile for one parameter set and sample it at xi.

        Solves the continuum model on N grid points up to dose k and linearly
        interpolates the total thickness (ALD + CVD) at xi. Keyword arguments
        other than s0, k, r, d0 and s_CVD are ignored.

        Args:
            xi (ArrayLike): Positions to evaluate, shape (M,), normally in [0, 1].
            **params (float): Model parameters. "s0" (ALD sticking probability)
                and "k" (dimensionless dose) are required; "r" (recombination),
                "d0" (desorption) and "s_CVD" (CVD sticking) default to 0.

        Returns:
            tuple[np.ndarray, np.ndarray]: xi as a float array, and the total
                thickness at xi, shape (M,).

        Raises:
            KeyError: If "s0" or "k" is missing from params.

        Examples:
            >>> model = PhysicsModel(AR=10)
            >>> xi, theta = model.evaluate(
            ...     xi=np.array([0.0, 0.5, 1.0]),
            ...     s0=0.8,
            ...     d0=0.01,
            ...     s_CVD=0.05,
            ...     k=50.0,
            ... )
            >>> theta.shape
            (3,)
        """
        xi = np.asarray(xi, dtype=float)

        # Use unified model for all cases
        sim = DoseBasedContinuumUnified(
            dim_dose=params["k"],
            sticking_prob=params["s0"],
            # both s0 and k should fail if not applied. We can do withouth the others.
            sticking_prob_cvd=params.get("s_CVD", 0.0),
            recombination_prob=params.get("r", 0.0),
            desorption_prob=params.get("d0", 0.0),
            AR=self.AR,
        )

        sim.solve_transient(target_dose=params["k"], N=self.N)
        return xi, sim.evaluate_at(xi)
