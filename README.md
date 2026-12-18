# BAPAO

**Bayesian ALD Parameter Assessment & Optimisation (BAPAO)** is an open-source Python package for extracting physical parameters of Atomic Layer Deposition (ALD) processes from growth profiles measured in Lateral High Aspect Ratio (LHAR) structures.

BAPAO implements the physics-informed Bayesian inference framework presented in:

> Physics-Informed Bayesian Inference for Conformality Studies of Atomic Layer Deposition

Using experimental growth profiles, BAPAO can estimate:

* Sticking probability (*s₀*)
* Recombination probability (*r*)
* Dimensionless reactant dose (*k*)
* Optional non-ideal ALD parameters, including desorption and non-self-limiting (CVD-like) growth

The package combines a fast analytical double-exponential fit with Bayesian Markov Chain Monte Carlo (MCMC) inference to obtain parameter estimates together with calibrated uncertainty intervals.

<!-- <p align="center">
  <img src="https://github.com/FreekKlabbers/BAPAO/blob/main/assets/BAPAO%20Logo.png" width="600" alt="BAPAO Logo">
</p> -->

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

BAPAO uses [uv](https://docs.astral.sh/uv/) and needs Python 3.11 or 3.12 (uv installs a suitable Python if you don't have one). Clone the repository and create the environment:

```bash
git clone https://github.com/FreekKlabbers/BAPAO.git
cd BAPAO
uv sync
```

This creates a `.venv` with BAPAO installed in editable mode, all dependencies pinned in `uv.lock`, and `ipykernel` so the example notebooks run (select the `.venv` kernel).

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

### Uncertainty scaling

Raw MCMC posteriors are overconfident, because the surrogate is treated as exact and the noise as Gaussian. `run_mcmc` therefore also reports each posterior standard deviation multiplied by a factor λ (`results["posterior_std_scaled"]`). λ is calibrated per parameter combination on synthetic profiles, so that 95% of the errors fall within two scaled standard deviations; `calibrate_uncertainty_scale` computes it from such a validation run. The calibrated values live in `BAPAO.UNCERTAINTY_SCALES`, or can be passed per run with `run_mcmc(..., uncertainty_scale={"s0": lambda_s0, "k": lambda_k})`. Without a calibration λ is 1 and `run_mcmc` says so. The shipped values cover the five combinations evaluated in the paper; (s0, k, r, d0), (s0, k, r, s_CVD) and (s0, k, r, d0, s_CVD) are unidentifiable, get no λ, and `run_mcmc` warns when they are used.

---

## Examples

The `examples/` directory contains example workflows demonstrating:

* Double-exponential fitting
* Bayesian parameter estimation with MCMC
* Analysis of experimental growth profiles
* Joint fitting of multiple observations
* Advanced inference examples

These examples provide a good starting point for applying BAPAO to your own ALD data.

---

## Citation

If you use BAPAO in your research, please cite the accompanying publication:

Paper: [Publication link coming soon]

@article{placeholder,
    title = {},
    author = {},
    journal = {},
    year = {},
    doi = {},
    url = {}
}

---

## Supporting Scripts
BAPAO is intended as a user-facing repository. Things that are not of direct use to a day-to-day user have been left out to simplify things and keep the library light.
However, for scientific details the information contained here might be insufficient. If one would like to know more about the training procedure of the Neural Networks, the data generation, the validation of large runs etc.
For this we have a repository with all the supporting scripts from which BAPAO was distilled.
This repository can be found here: [BAPAO Supporting Scripts](https://github.com/FreekKlabbers/BAPAO-supporting-scripts)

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

See the `LICENSE.txt` file for licensing information.
