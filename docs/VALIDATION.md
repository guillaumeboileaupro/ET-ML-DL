# Validation

The scientific requirements and interface design are defined. Model implementations and physical validation are planned.

| Qualification | Evidence |
| --- | --- |
| Contract tests | Valid and invalid inputs, units, dimensions and schema compatibility. |
| Numerical checks | Explicit reference equations or calculations, independent fixtures and tolerances. |
| Integration | Versioned dependencies and reproducible end-to-end examples. |
| Performance | Input size, CPU/GPU model, wall time, peak memory, precision and scaling. |
| Release | Linux installation, artifact integrity and documented limitations. |

## Domain-specific checks

- EML-01: Build versioned data manifests and independent train, validation and test groups covering instrument, signal and background configurations.
- EML-02: Investigate noise estimation, anomaly detection and time-frequency representations using documented simulated scenarios.
- EML-03: Compare learned channel representations and noise characterization under controlled correlation and nonstationarity scenarios.
- EML-04: Evaluate detection models and false-alarm control across signal strengths and independent simulated observations.
- EML-05: Investigate regression and uncertainty-aware models with parameter recovery and calibration checks.
- EML-06: Investigate learned spectral separation and inference under documented instrument noise, astrophysical foreground and cosmological assumptions.
- EML-07: Compare independently implemented PyTorch, JAX, TensorFlow and scikit-learn approaches using common dataset and metric contracts.
- EML-08: Measure peak memory, throughput, data movement, numerical accuracy and parallel scaling on available CPU, CUDA, ROCm and HPC resources.
- EML-09: Provide model cards, reference configurations, data provenance, CLI and notebooks with explicitly documented validation limits.

Scientific results and performance targets are not established by documentation or contract tests alone.

## Executed scikit-learn experiment

An executable correlation experiment compares Ridge and a two-hidden-layer (32, 16) MLP on independent simulated triangular-network realizations, with a Gaussian gravitational-wave nuisance signal and an admissible equicorrelated noise covariance.

Seed 2026; 512 training, 128 validation and 128 held-out test realizations, generated with separate spawned random streams. Scaling is fitted on training inputs only. NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, Linux CPU, one BLAS/OpenMP thread. Test RMSE from the reference run:

| Model | Correlation coefficient RMSE |
| --- | ---: |
| Ridge | 0.127734 |
| MLP | 0.061692 |

The optimizer reached its iteration limit in the MLP run; output reports the convergence warning. The measurements are specific to this generated dataset and seed, not proof of neural-model superiority. Automated tests train both models on smaller independent realizations and check finite errors.

Equicorrelation is a controlled positive-definite covariance, not a measured seismic or Newtonian-noise model. Only normal-incidence Gaussian signal nuisance and stationary co-located geometry are included. No uncertainty calibration, distribution-shift validation, GPU benchmark, real-data qualification or independent PyTorch/JAX/TensorFlow models yet.
