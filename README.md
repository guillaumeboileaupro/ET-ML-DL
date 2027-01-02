# ET-ML-DL

**Data qualification:** previous experiments are numerical synthetic fixtures, not scientific validation or calibrated detector data. Scientific training is blocked until [data qualification](docs/DATA_QUALIFICATION.md) is satisfied. Synthetic training commands require explicit opt-in.

Public machine learning and deep learning experiments for Einstein Telescope gravitational-wave science.

## Scope

Reproducible ET datasets, framework-specific models, quantitative evaluation, uncertainty diagnostics and computational benchmarks.

## Development status

An executable correlation experiment compares Ridge and a two-hidden-layer (32, 16) MLP on independent simulated triangular-network realizations, with a Gaussian gravitational-wave nuisance signal and an admissible equicorrelated noise covariance.

## Technology

Rust-first production on Linux; independent C++20 scientific and CUDA/ROCm backends where justified. Python is a reference, notebook/CLI interface or framework-specific adapter, not the sole production engine. PyO3 binds Rust and pybind11 binds C++; common versioned data contracts, parallel CPU and distributed Slurm/HTCondor task design are required from the start. No unconditional CUDA dependency or silent backend fallback.

Retain framework-specific training and experiments in Python; use native Rust/C++ ET covariance, network projection and feature kernels for production; maintain independent signal/noise and null-invariance checks.

## Dependencies

| Repository | Integration role |
| --- | --- |
| [GW-Core](https://github.com/guillaumeboileaupro/GW-Core) | Spectral integration (schema 1) |
| [GW-ML-DL](https://github.com/guillaumeboileaupro/GW-ML-DL) | Planned required integration dependency |
| [ET-Instrument](https://github.com/guillaumeboileaupro/ET-Instrument) | Triangular network basis and covariance |
| [ET-Source](https://github.com/guillaumeboileaupro/ET-Source) | Planned required integration dependency |
| [ET-Cosmology](https://github.com/guillaumeboileaupro/ET-Cosmology) | Planned required integration dependency |
| [GW-Compute](https://github.com/guillaumeboileaupro/GW-Compute) | Optional adapter or integration |
| [GW-Rust](https://github.com/guillaumeboileaupro/GW-Rust) | Optional adapter or integration |
| [GW-CPP](https://github.com/guillaumeboileaupro/GW-CPP) | Optional adapter or integration |

## Development

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-experiment.txt -e .
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m et_ml_dl.correlation_learning --synthetic-fixture --seed 2026
```

- [Requirements](SPECIFICATIONS.md)
- [Architecture](ARCHITECTURE.md)
- [Development plan](DEV_PLAN.md)
- [Tasks](TODO.md)
- [Validation](docs/VALIDATION.md)
- [User workflows](docs/USER_EXPERIENCE.md)
- [Notebook interface](docs/NOTEBOOK_INTERFACE.md)

## Licence

GPL-3.0-only. See [LICENSE](LICENSE).

### Held-out noise configurations

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m et_ml_dl.network_transfer --synthetic-fixture --seed 2026
```

This experiment compares Ridge and MLP in two ET channel bases against
an analytic null-channel estimator, including unseen relative channel
noise scales. It reports correlation and null variance RMSE, invalid
correlation predictions and optimizer warnings. See [validation](docs/VALIDATION.md)
for the reference results and limitations.

### Physics-conditioned correlation learning

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m et_ml_dl.null_invariant_learning --synthetic-fixture --seed 2026
```

A dimensionless null moment provides the reference for Ridge and MLP
residual corrections. Independent held-out scale configurations and a
paired biased-scale-metadata stress test distinguish correlation recovery
from reconstruction of the projected null variance.

### Correlated background benchmark

Run `python -m et_ml_dl.correlated_background --synthetic-fixture --seed 2026` after installing the pinned experiment requirements. The benchmark compares five-component covariance mixtures in D12/D123/N, bounded least squares, Ridge and MLP, with full complex CSD versus auto-only ablations. The independent calibration and transfer-shift tests report component recovery, noise and signal covariance errors, null-channel residuals and marginal coverage. See [validation](docs/VALIDATION.md) and [full metrics](docs/results/correlated_background_seed2026.json).

### Learned estimators against classical references

Two opt-in experiments on short disturbances and on inspirals in the triangle:

```bash
for name in transient_learning signal_learning; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m et_ml_dl.$name --synthetic-fixture --seed 2026
done
```

Each one prints its results and exits with status 1 if its classical reference fails a check. In short, trained detectors stay behind matched filtering and lose control of false alarms when the noise changes. See [validation](docs/VALIDATION.md#learned-estimators-against-classical-references).
