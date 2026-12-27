# ET-ML-DL - Requirements

## Purpose

Public machine learning and deep learning experiments for Einstein Telescope gravitational-wave science.

## Deliverables

Reproducible ET datasets, framework-specific models, quantitative evaluation, uncertainty diagnostics and computational benchmarks.

## Functional requirements

### EML-01 - Define ET simulation and dataset interfaces

Build versioned data manifests and independent train, validation and test groups covering instrument, signal and background configurations.

### EML-02 - Learn detector noise and transient characterization

Investigate noise estimation, anomaly detection and time-frequency representations using documented simulated scenarios.

### EML-03 - Investigate multichannel and correlated-noise learning

Compare learned channel representations and noise characterization under controlled correlation and nonstationarity scenarios.

### EML-04 - Develop gravitational-wave signal detection

Evaluate detection models and false-alarm control across signal strengths and independent simulated observations.

### EML-05 - Develop probabilistic source parameter inference

Investigate regression and uncertainty-aware models with parameter recovery and calibration checks.

### EML-06 - Infer stochastic-background spectra

Investigate learned spectral separation and inference under documented instrument noise, astrophysical foreground and cosmological assumptions.

### EML-07 - Evaluate ML/DL framework implementations

Compare independently implemented PyTorch, JAX, TensorFlow and scikit-learn approaches using common dataset and metric contracts.

### EML-08 - Qualify computational performance

Measure peak memory, throughput, data movement, numerical accuracy and parallel scaling on available CPU, CUDA, ROCm and HPC resources.

### EML-09 - Release reproducible scientific experiments

Provide model cards, reference configurations, data provenance, CLI and notebooks with explicitly documented validation limits.

## Quality requirements

- Inputs, units, conventions and supported parameter domains are documented.
- Invalid inputs fail explicitly rather than producing ambiguous results.
- Public interfaces, configuration schemas and release compatibility are tested.
- Numerical claims require reproducible reference calculations and documented tolerances.
- Performance evidence includes elapsed time, memory use, data size and numerical agreement.
- Linux releases include installation and direct-use examples.

## Operational acceptance

The [implementation sequence](DEV_PLAN.md#implementation-sequence-and-acceptance) defines concrete, independently testable checkpoints for the functional requirements. The [backlog](TODO.md#implementation-checkpoints) tracks the corresponding implementation status.
