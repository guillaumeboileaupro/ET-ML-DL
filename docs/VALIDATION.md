# Validation

**Data qualification:** previous experiments are numerical synthetic fixtures, not scientific validation or calibrated detector data. Scientific training is blocked until [data qualification](DATA_QUALIFICATION.md) is satisfied. Synthetic training commands require explicit opt-in.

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
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m et_ml_dl.network_transfer --synthetic-fixture --seed 2026`.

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
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m et_ml_dl.null_invariant_learning --synthetic-fixture --seed 2026`.

## Complex covariance mixed-background experiment

EML-03.1 / EML-06.1: 24 positive frequencies span 5-100 Hz. Unequal independent strain noise and two independent displacement fields with complex supplied transfer functions use ET-Instrument's covariance and triangular basis. The power-law astrophysical and double-break phase-transition shapes are taken from GW-Sources and GW-Cosmology; their observable powers are normalized to 3e-47 strain^2/Hz at 25 Hz and 4e-47 at 40 Hz, respectively. Signal power is equal in the two long-wavelength tensor channels, with zero N response. These levels and site couplings are synthetic and not a normalized ET overlap or sensitivity forecast. The shifted configuration changes both field couplings and relative phase.

Common protocol: 512 training, 128 independent calibration, 128 test and 128 transfer-shift realizations, 48 independent proper complex draws per frequency, seed 2026, component multipliers independently uniform on [0.25, 2.5]. Calibrated 90% intervals are marginal split-conformal residual intervals; transfer coverage is not presumed. Fixed nominal whitening preserves relative complex cross powers. Full features include both quadratures; auto-only features discard them. Candidate models produce nonnegative combinations of PSD basis matrices; the baseline is bounded least squares in whitened feature space, not maximum Wishart likelihood.

| Features | Evaluation | Method | Noise CSD RMSE | Signal CSD RMSE | Last-channel noise PSD RMSE |
| --- | --- | --- | ---: | ---: | ---: |
| full | test | bounded_ls | 0.0344 | 0.0192 | 0.0557 |
| full | test | ridge | 0.0433 | 0.0230 | 0.0703 |
| full | test | mlp | 0.0780 | 0.0392 | 0.1347 |
| full | transfer_shift | bounded_ls | 0.3629 | 0.1077 | 0.3332 |
| full | transfer_shift | ridge | 0.3756 | 0.1400 | 0.2488 |
| full | transfer_shift | mlp | 0.3825 | 0.1469 | 0.3528 |
| diagonal | test | bounded_ls | 0.0402 | 0.0212 | 0.0601 |
| diagonal | test | ridge | 0.0416 | 0.0217 | 0.0633 |
| diagonal | test | mlp | 0.0530 | 0.0317 | 0.0835 |
| diagonal | transfer_shift | bounded_ls | 0.3818 | 0.1051 | 0.1804 |
| diagonal | transfer_shift | ridge | 0.3830 | 0.1022 | 0.2365 |
| diagonal | transfer_shift | mlp | 0.4038 | 0.1004 | 0.1775 |

All RMSE columns are dimensionless powers normalized by the fixed nominal reference auto scales; last channel is T or N and is not assumed noise-free. Full details (all coefficient biases, RMSEs, marginal coverages, interval widths, clipping rates and convergence flags): [machine-readable results](results/correlated_background_seed2026.json).

Full-feature condition number is 5.30 (rank 5), versus 7.92 for autos only. In the nominal test the full-feature bounded LS environmental-a coefficient RMSE is 0.130 versus 0.163 with autos alone. Under unseen transfer the full-feature RMSE rises to 1.250 and 90% marginal coverage falls from 0.883 to 0.055. Full-feature null noise PSD RMSE rises from 0.0557 to 0.3332. The nominal full-feature MLP converged but was less accurate than bounded LS; the diagonal MLP did not converge within 500 iterations. Shifted background errors and coverage degradation demonstrate that a nominally valid covariance model need not identify the signal under unknown couplings.

Reproduction: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m et_ml_dl.correlated_background --synthetic-fixture --seed 2026`. Observed end-to-end subprocess wall time 4.793 s and peak RSS 157756 KiB on Linux x86_64, AMD EPYC 9V74, nine visible logical CPUs, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, single-thread numerical libraries. Includes imports, simulation, model training and scoring; no isolated training speed or GPU claim.

The controlled synthetic comparison is numerical evidence only; the scientific checkpoint remains open. Site-specific seismic/Newtonian physics, nonstationarity, finite-arm and physically normalized SGWB response, broader populations and joint predictive calibration remain open.

## Learned estimators against classical references

Two opt-in experiments compare trained models with a classical method whose behaviour is known. Each one trains, calibrates and tests on independent realizations. Detection thresholds are set on separate noise, for 1 % of false alarms. Network penalties are chosen by cross-validation inside the training data. The `reference_checks` of each result have limits set in advance; the scores of trained models have none.

All reference checks pass with seeds 2026, 1 and 2. Values below are for seed 2026. Full results: [disturbances](results/transient_learning_seed2026.json), [inspirals](results/signal_learning_seed2026.json).

### Noise spectrum and short disturbances (EML-02.1)

`et_ml_dl.transient_learning`, 3 min and 1.2 GB. One channel of coloured Gaussian noise with an invented two-parameter shape, and sine-Gaussian disturbances.

| Estimate of the noise spectrum | Error, noise only [dex] | Error, with a disturbance [dex] |
| --- | --- | --- |
| Mean of the periodograms | 0.057 | 0.096 |
| Median of the periodograms | 0.081 | 0.080 |
| Ridge on mean and median | 0.026 | 0.027 |
| Network on mean and median | 0.024 | 0.024 |

The trained models gain by learning the smooth two-parameter family; a real spectrum with lines would not belong to it.

| Detected, by SNR | 4–6 | 6–8 | 8–11 | 11–15 | 15–20 | False alarms when the noise drifts |
| --- | --- | --- | --- | --- | --- | --- |
| Matched filter, known spectrum | 44 % | 96 % | 100 % | 100 % | 100 % | 25 % |
| Matched filter, median spectrum | 32 % | 89 % | 100 % | 100 % | 100 % | 23 % |
| Loudest spectrogram tile | 14 % | 51 % | 87 % | 100 % | 100 % | 16 % |
| Network on the 64 loudest tiles | 14 % | 50 % | 85 % | 100 % | 100 % | 10 % |
| Isolation forest on the same tiles | 3 % | 3 % | 8 % | 11 % | 25 % | 57 % |
| PCA residual | 0 % | 1 % | 2 % | 3 % | 7 % | 20 % |

- **No useful detector controls its false alarms** when the noise amplitude drifts by up to a factor of two inside a segment. The value of the network depends strongly on the run: 10, 41 and 25 % for the three seeds. The matched filters stay between 23 and 29 %.
- The anomaly detectors, which never see a disturbance in training, are far weaker than the loudest tile. Logistic regression on all tiles detects nothing, because a disturbance can occur at any time.

### Inspirals in the triangle (EML-04.1, EML-05.1)

`et_ml_dl.signal_learning`, 8 min and 1.3 GB. Leading-order inspirals, chirp mass 26 to 45 solar masses, in the co-located triangle with an invented noise shape. The reference is a template search over mass and time, maximized over both complex amplitudes. Above SNR 11 its mass errors agree with the Cramér-Rao limit. The phase is checked against the frequency evolution of GW-Sources.

| SNR | 4–6 | 6–8 | 8–11 | 11–15 | 15–20 |
| --- | --- | --- | --- | --- | --- |
| Detected, template search | 37 % | 97 % | 100 % | 100 % | 100 % |
| Detected, network on template outputs | 33 % | 87 % | 99 % | 100 % | 100 % |
| Detected, network on a time-frequency map | 7 % | 23 % | 52 % | 90 % | 99 % |
| Median error of ln(chirp mass), search | 0.010 | 0.004 | 0.002 | 0.002 | 0.001 |
| Same, network on template outputs | 0.060 | 0.028 | 0.015 | 0.009 | 0.006 |
| Same, network on the map | 0.13 | 0.10 | 0.10 | 0.08 | 0.07 |
| Same, constant prediction | 0.14 | 0.13 | 0.13 | 0.15 | 0.14 |

The map gives almost no mass information below SNR 11: its error is close to that of a constant.

Noise that differs from the training assumption:

| False alarms (1 % intended) and detections at SNR 8–11 | Equal noise | Amplitudes 0.6, 1, 1.6 | Correlation 0.6 |
| --- | --- | --- | --- |
| Search that assumes equal noise | 1.2 %, 100 % | 65 %, 100 % | 0 %, 68 % |
| Search with the true covariance | 1.2 %, 100 % | 0.9 %, 100 % | 0.9 %, 100 % |
| Network on template outputs | 1.2 %, 99 % | 72 %, 99 % | 0 %, 58 % |
| Network on the map | 1.0 %, 52 % | 53 %, 90 % | 0 %, 0 % |

A common positive correlation lowers the noise of the two signal channels, so a fixed threshold becomes too strict. Only the search with the right covariance keeps its false alarms and its efficiency. With correlated noise the efficiency of the network on template outputs varies from 24 to 58 % between seeds.

Limits: invented noise shapes, amplitudes scaled to an SNR, no merger, spin or Earth rotation, one signal at a time. These numbers say nothing about the sensitivity of the Einstein Telescope.
