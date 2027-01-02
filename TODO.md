# ET-ML-DL - Backlog

- [ ] **EML-01 - Define ET simulation and dataset interfaces**: Build versioned data manifests and independent train, validation and test groups covering instrument, signal and background configurations.
- [ ] **EML-02 - Learn detector noise and transient characterization**: Investigate noise estimation, anomaly detection and time-frequency representations using documented simulated scenarios.
- [ ] **EML-03 - Investigate multichannel and correlated-noise learning**: Compare learned channel representations and noise characterization under controlled correlation and nonstationarity scenarios.
- [ ] **EML-04 - Develop gravitational-wave signal detection**: Evaluate detection models and false-alarm control across signal strengths and independent simulated observations.
- [ ] **EML-05 - Develop probabilistic source parameter inference**: Investigate regression and uncertainty-aware models with parameter recovery and calibration checks.
- [ ] **EML-06 - Infer stochastic-background spectra**: Investigate learned spectral separation and inference under documented instrument noise, astrophysical foreground and cosmological assumptions.
- [ ] **EML-07 - Evaluate ML/DL framework implementations**: Compare independently implemented PyTorch, JAX, TensorFlow and scikit-learn approaches using common dataset and metric contracts.
- [ ] **EML-08 - Qualify computational performance**: Measure peak memory, throughput, data movement, numerical accuracy and parallel scaling on available CPU, CUDA, ROCm and HPC resources.
- [ ] **EML-09 - Release reproducible scientific experiments**: Provide model cards, reference configurations, data provenance, CLI and notebooks with explicitly documented validation limits.

## Implementation checkpoints

Complete these checkpoints within their parent tasks; keep the parent open until its acceptance checks are satisfied.

- [ ] **EML-02.1 - Learn constituent noise and transient features**: Control training noise scenarios, stationarity and injected disturbances; report spectral reconstruction, sensitivity to shifts and anomaly false-alarm rates.
- [ ] **EML-03.1 - Learn correlated seismic and Newtonian noise**: Construct synthetic network correlations with valid covariance; evaluate multichannel prediction, null-channel residuals and transfer across unseen site/configuration scenarios.
- [ ] **EML-04.1 - Evaluate network signal detection**: Measure operating curves at fixed false-alarm levels on independent injections, with unequal noise and correlated-noise stress tests.
- [ ] **EML-05.1 - Evaluate BBH/BNS parameter estimates**: Compare direct regression and probabilistic models with common data, truth and parameter bounds; measure bias, coverage and out-of-distribution behavior.
- [ ] **EML-06.1 - Learn stochastic-background separation**: Test known astrophysical/cosmological mixtures and correlated noise using frequency- and channel-aware models. Report recovery, identifiability and uncertainty.
- [ ] **EML-07.1 - Evaluate independent framework implementations**: Use matched dataset manifests and metrics across appropriate frameworks without enforcing identical model architectures.

## Current implementation evidence

- EML-03.1: An executable correlation experiment compares Ridge and a two-hidden-layer (32, 16) MLP on independent simulated triangular-network realizations, with a Gaussian gravitational-wave nuisance signal and an admissible equicorrelated noise covariance. See [validation](docs/VALIDATION.md). Physical qualification, predictive calibration and independent framework comparisons remain open.

- EML-03.1: Added independent held-out noise scale configurations, shared
  spectral and triangular channel contracts, Ridge/MLP baseline
  comparisons and analytic null estimator. Transfer failures and
  inadmissible predictions are quantified in [validation](docs/VALIDATION.md).
  Physical site models and nonstationary tests remain open.

- EML-03.1 (partial): Added dimensionless null-moment features invariant
  to common gain and channel permutation, PSD-admissible correlation
  predictions, Ridge/MLP residual learning and independent scale-shift
  evaluation. A paired reported-scale bias test distinguishes latent
  rho error from projected null variance agreement. Physical site noise
  and nonstationarity remain open.

- EML-03.1: Complex two-driver displacement-to-strain noise, unequal autos and a separately generated stochastic tensor-channel mixture now support full versus diagonal covariance prediction, null PSD residual evaluation, independent transfer shifts and marginal calibration. EML-06.1 remains open for physically normalized SGWB response, expanded populations and external calibration.

- Numerical fixtures with classical references, see [validation](docs/VALIDATION.md#learned-estimators-against-classical-references):
  - EML-02.1: `transient_learning`, noise spectrum and sine-Gaussian disturbances against a matched filter, with drifting noise. Open: constituent noise, measured disturbances, control of false alarms in drifting noise.
  - EML-04.1 / EML-05.1: `signal_learning`, inspirals in the triangle against a template search, with unequal and correlated noise. Open: neutron star binaries, full waveforms, Earth rotation, full parameter inference.

- Scientific qualification reopened: the existing synthetic experiments establish numerical behavior only. See [data qualification](docs/DATA_QUALIFICATION.md). No scientific training until independently qualified data are available.

## Observation and spectral qualification checkpoints

- [ ] Ingest a short, qualified ET strain ensemble from a specific design curve and geometry; validate independent noise and normalized triangle null covariance before correlated noise, backgrounds or transients. Environmental velocity remains a separate auxiliary observable.
- [ ] Compare classical estimators and independent framework-specific models on the same realization-group splits and uncertainty metrics; existing dimensionless covariance fixtures remain numerical only.

## Next integrated scientific milestones (2026-12-29)

- [ ] **EML-03.2 / EML-06.2**: Use the ET-Classical correlated-SGWB pilot only as an explicitly labeled numerical interface fixture. Compare full-covariance and diagonal classical targets on identical samples; require independent ET-Instrument site-coupling and geometry qualification before training scientific estimators.
- [ ] **EML-06.3**: Include the exact SGWB/noise covariance degeneracy as an identifiability negative control. A learned model must not report tight recovery of an unidentifiable amplitude without an explicit prior/constraint; test coverage, conditional shift and held-out correlations.

## Native-first architecture correction

- [ ] **Native production gate**: Retain framework-specific training and experiments in Python; use native Rust/C++ ET covariance, network projection and feature kernels for production; maintain independent signal/noise and null-invariance checks. Record owned native API, shared data schema, independent scientific parity, Linux build, parallel CPU and bounded-memory measurements. Qualify CUDA/ROCm and distributed execution by workload; do not close this gate on documentation or Python-only tests.
- [ ] **Constants and configuration gate**: Audit all physical literals and consume versioned GW-Constants where applicable; retain explicit configuration, reference fixtures and historical parameter sets; test unit and binary64 parity.
