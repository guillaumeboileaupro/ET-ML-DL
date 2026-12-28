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

Equicorrelation is a controlled positive-definite covariance, not a measured seismic or Newtonian-noise model. Only normal-incidence Gaussian signal nuisance and stationary co-located geometry are included. This first experiment has no uncertainty calibration, configuration-shift validation, GPU benchmark, real-data qualification or independent PyTorch/JAX/TensorFlow models.

## Held-out network configurations (EML-03.1, partial)

A second experiment, `network_transfer`, uses GW-Core one-sided
spectral estimates and the ET-Instrument D12, D123, N basis to recover
the latent correlation coefficient rho. Independent Gaussian noise
has covariance D[(1-rho)I+rho11^T]D, with D independently specified
and available as known calibration/noise scales to every estimator.
The simulated signal is a stationary normal-incidence Gaussian tensor
nuisance. Integrated rectangular-window CSDs yield sample covariance.
The analytic benchmark estimates rho from the measured null variance
V_N and known scales: (3 V_N - sum(d_i^2))/(2 sum_{i<j} d_i d_j).

Seed 2026; 512 training, 128 validation, 128 independent test
realizations on configurations (1,1,1), (0.8,1.2,1), (1.3,0.9,0.7);
128 independent shifted realizations on configurations (0.5,1.8,1.1)
and (2,0.6,1.4). Each observation has 256 real samples, 64 Hz,
with rho uniform in [-0.35,0.8] and independent nuisance scale.
The two ML representations contain the same covariance information
in different bases, plus known noise scales. All model fitting and
feature scaling use training data only. The analytic estimate is
unclipped, as are the learned predictions.

CPU reference results (NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0,
one BLAS/OpenMP thread):

| Estimator | Test rho RMSE | Shift rho RMSE | Shift null variance RMSE | Shift inadmissible fraction |
| --- | ---: | ---: | ---: | ---: |
| Analytic null | 0.067636 | 0.074178 | 0.217072 | 0 |
| Detector basis Ridge | 0.067828 | 0.601175 | 1.909356 | 0.234375 |
| Detector basis MLP | 0.064844 | 0.242369 | 0.736555 | 0.0390625 |
| D12/D123/N Ridge | 0.064870 | 0.642565 | 2.043198 | 0.2734375 |
| D12/D123/N MLP | 0.066212 | 0.239256 | 0.753599 | 0.0234375 |

The detector-basis MLP reaches its iteration limit. Null variance
RMSE is measured against the true noise-only null variance, in
normalized squared-amplitude units. Neither learned regression nor
the basis change alone is robust to the held-out scale configurations.
The analytic estimator is substantially better in this controlled
domain. This is a useful negative result, not a physical seismic or
Newtonian model, site transfer demonstration, or demonstration of
neural superiority. Physical site spectra, frequency-dependent
correlations, nonstationarity, known-scale assumption removal and
calibration remain open.

Reproduce with
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m et_ml_dl.network_transfer --seed 2026`.

## Physics-conditioned residual learning (EML-03.1, partial)

`null_invariant_learning` uses the independent simulations in
`network_transfer`. For the calibrated co-located triangle, write the
expected null variance as q+k rho, with q=sum(d_i^2)/3 and
k=2 sum_{i<j}(d_i d_j)/3 for positive reported channel noise scales.
The dimensionless input features are the moment (V_N-q)/k, q/k and a
plug-in finite-sample uncertainty sqrt(2/n)*V_N/k for n independent
real Gaussian samples. They are invariant under a common amplitude
gain and permutation of channel labels. Ridge and a two-hidden-layer
MLP (16,8) learn residual corrections to the raw moment rather than
relearning these scale factors from scratch. Fitting and normalization
use only training observations. Raw predictions are evaluated separately;
PSD-admissible predictions project rho to [-0.5,1]. This does not imply
calibration or establish positive definiteness at the boundaries.

Seed 2026, 768 training, 128 validation, 128 independent test
realizations and 128 independent shifted realizations. Each has 256
independent real samples. Train and shifted scale configurations are
the same as in the previous benchmark. The paired scale-metadata stress
case reuses the shifted observations and reports the true scales
multiplied by (1.15,0.85,1.10). The observation and target truth are
unchanged. This is noise-scale metadata bias, not strain calibration
error or a new site simulation.

CPU reference run, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0,
one BLAS/OpenMP thread:

| Estimator | Test rho RMSE | Shift rho RMSE | Biased scales rho RMSE | Biased scales implied null variance RMSE |
| --- | ---: | ---: | ---: | ---: |
| Analytic moment | 0.06764 | 0.07418 | 0.15473 | 0.21707 |
| Residual Ridge | 0.06761 | 0.07405 | 0.16263 | 0.21522 |
| Residual MLP | 0.06223 | 0.07629 | 0.16932 | 0.21762 |

No convergence warnings or raw inadmissible predictions in these
cases. The residual MLP modestly improves the in-distribution RMSE
but not the held-out scale configurations or biased reported scales.
Near-agreement of the implied null variance despite a substantially
incorrect rho highlights the degeneracy between noise scale metadata
and correlation. The measured null variance alone cannot resolve it.
The simulator uses known scale configurations, stationary Gaussian
noise and the co-located tensor null; no physical seismic spectra,
independent scale inference, nonstationarity, coverage or real-data
performance is established.

Reproduce with
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m et_ml_dl.null_invariant_learning --seed 2026`.
