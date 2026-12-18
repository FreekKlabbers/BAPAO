# BAPAO

[![CI](https://github.com/FreekKlabbers/BAPAO/actions/workflows/ci.yml/badge.svg)](https://github.com/FreekKlabbers/BAPAO/actions/workflows/ci.yml)
<!-- TODO: replace XXXXXXX with the Zenodo DOI after the v1.0.0 release -->
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE.txt)
[![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)

<p align="center">
  <img src="assets/BAPAO%20Logo.png" width="300" alt="BAPAO logo">
</p>

**Bayesian ALD Parameter Assessment & Optimisation (BAPAO)** is an open-source Python package for extracting physical parameters of Atomic Layer Deposition (ALD) processes from growth profiles measured in Lateral High Aspect Ratio (LHAR) structures.

BAPAO implements the physics-informed Bayesian inference framework presented in:

> F.A.E.M. Klabbers, M.C. van Gurp, J. Lee and W.M.M. Kessels, *Physics-Informed Bayesian Inference for Conformality Studies of Atomic Layer Deposition* (submitted, 2026).

Using experimental growth profiles, BAPAO can estimate:

* Sticking probability (*s₀*)
* Recombination probability (*r*)
* Dimensionless reactant dose (*k*)
* Optional non-ideal ALD parameters, including desorption and non-self-limiting (CVD-like) growth

The package combines a fast analytical double-exponential fit with Bayesian Markov Chain Monte Carlo (MCMC) inference to obtain parameter estimates together with calibrated uncertainty intervals.

---

## Features

* Bayesian inference of ALD process parameters
* Physics-informed MCMC sampling
* Double-exponential fitting of LHAR saturation profiles
* Simultaneous fitting of multiple experimental observations
* Support for thermal ALD and Plasma-Enhanced ALD
* Support for non-ideal ALD; CVD-like growth and desorption
* Uncertainty quantification through posterior distributions, with calibrated uncertainty scaling
* Extensible framework for additional ALD process models

---

## Installation

BAPAO needs Python 3.11 or 3.12.

### With uv (recommended)

[uv](https://docs.astral.sh/uv/) installs a suitable Python if you don't have one, and reproduces the exact environment the package was tested with. Clone the repository and create the environment:

```bash
git clone https://github.com/FreekKlabbers/BAPAO.git
cd BAPAO
uv sync
```

This creates a `.venv` with BAPAO installed in editable mode, all dependencies pinned in `uv.lock`, and `ipykernel` so the example notebooks run (select the `.venv` kernel).

### With pip

Install a tagged release straight from GitHub into an existing Python 3.11 or 3.12 environment:

```bash
pip install "git+https://github.com/FreekKlabbers/BAPAO.git@v1.0.0"
```

This resolves the dependencies from the version ranges in `pyproject.toml` rather than the pinned `uv.lock`. To also run the example notebooks, clone the repository and use `pip install -e .` from its root instead.

### Dependencies

* `numpy`, `scipy`: numerics and the finite-difference physics solver
* `emcee` (with `tqdm` for progress bars): ensemble MCMC sampling
* `tensorflow`, `keras`, `h5py`: loading and evaluating the bundled surrogate networks (`tensorflow-intel` on Windows)
* `matplotlib`: plotting

### Running the tests

```bash
uv run python -m unittest discover -s tests -v
```

The same tests run on GitHub Actions for every push and pull request (Linux, Windows and macOS), together with a ruff lint and format check (`uvx ruff check src tests`, `uvx ruff format --check src tests`).

---

## Quick start

Estimate the sticking probability *s₀* and dose *k* of a thermal ALD process from one measured profile, using the double-exponential fit as prior for MCMC:

```python
from BAPAO import (
    ALDType,
    FitModule,
    GaussianPrior,
    ModelType,
    build_surrogate,
    load_experimental_profile_csv,
    plot_pairwise_posteriors,
    run_mcmc,
    single_profile_observation,
    thermal_config,
)

data = load_experimental_profile_csv("examples/example_data/TMA_Puurunen_1.csv")
xi, theta = data["xi_obs"], data["theta_obs"]

# fast estimate of s0 from the double exponential, used as prior for MCMC
_, fit = FitModule().fit_profile(
    xi, theta, model_type=ModelType.DOUBLE_EXP_STABLE, ald_type=ALDType.THERMAL
)
s0_fit = fit["sticking_prob"]
prior = GaussianPrior(means={"s0": s0_fit}, sigmas={"s0": 0.2 * s0_fit})

config = thermal_config(bounds={"s0": (1e-5, 1e-1), "k": (1e-2, 1e1)})
results = run_mcmc(
    model=build_surrogate(config["names"]),
    config=config,
    observations=[single_profile_observation(xi, theta, theta_sigma=0.03)],
    nwalkers=32,
    nsteps=5000,
    prior=prior,
    random_state=42,
)

for name, value, std in zip(
    results["parameter_names"], results["map"], results["posterior_std_scaled"]
):
    print(f"{name} = {value:.3g} ± {std:.2g}")
plot_pairwise_posteriors(results, show_plot=True)
```

This takes a few minutes on a laptop. The reported uncertainty is the calibrated standard deviation (see [Uncertainty scaling](#uncertainty-scaling)). For plasma ALD (*r*), non-ideal growth and multiple profiles, see the [examples](#examples).

### Input data format

Profiles are CSV files with two columns, `Distance` and `Normalized signal` (other columns are ignored):

* **`Distance`** is the dimensionless depth ξ = z / (1000 · H), with z the distance from the channel opening and H the channel height. ξ = 0 is the opening and ξ = 1 is the end of the modelled channel. The bundled surrogates were trained for an aspect ratio of 1000, so for a PillarHall chip with a 500 nm gap, ξ = 1 corresponds to 500 µm. Profiles must reach θ ≈ 0 before ξ = 1.
* **`Normalized signal`** is the coverage θ: the film thickness (or measured signal) divided by its saturated value near the opening, so θ ≈ 1 at the opening and θ ≈ 0 where there is no growth.

`theta_sigma` is the standard deviation of the measurement noise in θ. The paper uses 0.03; for new data it can be estimated from the residuals of the double-exponential fit. See [examples/example_data/README.md](examples/example_data/README.md) for the bundled profiles and their sources.

---

## Uncertainty scaling

Raw MCMC posteriors are overconfident, because the surrogate is treated as exact and the noise as Gaussian. `run_mcmc` therefore also reports each posterior standard deviation multiplied by a factor λ (`results["posterior_std_scaled"]`). λ is calibrated per parameter combination on synthetic profiles, so that 95% of the errors fall within two scaled standard deviations; `calibrate_uncertainty_scale` computes it from such a validation run. The calibrated values live in `BAPAO.UNCERTAINTY_SCALES`, or can be passed per run with `run_mcmc(..., uncertainty_scale={"s0": lambda_s0, "k": lambda_k})`. Without a calibration λ is 1 and `run_mcmc` says so. The shipped values cover the five combinations evaluated in the paper; (s0, k, r, d0), (s0, k, r, s_CVD) and (s0, k, r, d0, s_CVD) are unidentifiable, get no λ, and `run_mcmc` warns when they are used.

---

## Examples

The notebooks in [`examples/`](examples/) are stored with their outputs, so they can be read without running them. Run them from the `examples/` folder.

| Notebook | What it shows | Paper |
|---|---|---|
| [`double_exponential_fit.ipynb`](examples/double_exponential_fit.ipynb) | Estimating *s₀* from one thermal ALD profile with the double-exponential fit alone | Table III, double-exponential column (Puurunen et al. & Yim et al.) |
| [`thermal_ald_experimental_data.ipynb`](examples/thermal_ald_experimental_data.ipynb) | Full thermal ALD workflow, step by step: double-exponential fit, prior, MCMC for *s₀* and *k*, diagnostics | Table III, MCMC column (Puurunen et al. & Yim et al.) |
| [`plasma_ald_4_experimental_data.ipynb`](examples/plasma_ald_4_experimental_data.ipynb) | Plasma ALD: joint inference of *s₀*, *k* and *r* from four SiO₂ profiles with known dose ratios | Sec. III B, PEALD result (data of Fig. 5) |
| [`Physics_model_only.ipynb`](examples/Physics_model_only.ipynb) | Solving the continuum physics model directly, without surrogate or MCMC | – |

---

## Reproducibility

* The data supporting the paper are on Zenodo: [doi:10.5281/zenodo.20558613](https://doi.org/10.5281/zenodo.20558613).
* BAPAO is a user-facing package: things that are not of direct use to a day-to-day user have been left out to keep it light. The scripts used to generate the training data, train the surrogate networks (the bundled `.weights.h5` files) and run the large validation studies are in a separate repository: [BAPAO Supporting Scripts](https://github.com/FreekKlabbers/BAPAO-supporting-scripts).

---

## Citation

If you use BAPAO in your research, please cite the software version you used and the accompanying paper. GitHub's "Cite this repository" button gives both, from [`CITATION.cff`](CITATION.cff).

<!-- TODO: fill in the Zenodo version DOI after the v1.0.0 release, and the journal and DOI of the paper after acceptance -->

```bibtex
@software{klabbers_bapao_2026,
    author    = {Klabbers, F.A.E.M.},
    title     = {{BAPAO: Bayesian ALD Parameter Assessment \& Optimisation}},
    version   = {1.0.0},
    year      = {2026},
    publisher = {Zenodo},
    doi       = {10.5281/zenodo.XXXXXXX},
    url       = {https://github.com/FreekKlabbers/BAPAO}
}

@article{klabbers_bayesian_2026,
    author = {Klabbers, F.A.E.M. and van Gurp, M.C. and Lee, J. and Kessels, W.M.M.},
    title  = {Physics-Informed Bayesian Inference for Conformality Studies of Atomic Layer Deposition},
    year   = {2026},
    note   = {Submitted}
}
```

---

## Contributing

Contributions are very welcome.

Whether you would like to:

* report a bug,
* request a feature,
* improve the documentation,
* contribute code, or
* discuss new ideas,

please open an issue or submit a pull request.

---

## License

BAPAO is released under the MIT licence; see [`LICENSE.txt`](LICENSE.txt). The example data come from the publications listed in [examples/example_data/README.md](examples/example_data/README.md), which also gives their licences.
