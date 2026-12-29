# ET-ML-DL - Development plan

## 1. EML-01 - Define ET simulation and dataset interfaces

Build versioned data manifests and independent train, validation and test groups covering instrument, signal and background configurations.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 2. EML-02 - Learn detector noise and transient characterization

Investigate noise estimation, anomaly detection and time-frequency representations using documented simulated scenarios.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 3. EML-03 - Investigate multichannel and correlated-noise learning

Compare learned channel representations and noise characterization under controlled correlation and nonstationarity scenarios.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 4. EML-04 - Develop gravitational-wave signal detection

Evaluate detection models and false-alarm control across signal strengths and independent simulated observations.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 5. EML-05 - Develop probabilistic source parameter inference

Investigate regression and uncertainty-aware models with parameter recovery and calibration checks.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 6. EML-06 - Infer stochastic-background spectra

Investigate learned spectral separation and inference under documented instrument noise, astrophysical foreground and cosmological assumptions.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 7. EML-07 - Evaluate ML/DL framework implementations

Compare independently implemented PyTorch, JAX, TensorFlow and scikit-learn approaches using common dataset and metric contracts.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 8. EML-08 - Qualify computational performance

Measure peak memory, throughput, data movement, numerical accuracy and parallel scaling on available CPU, CUDA, ROCm and HPC resources.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 9. EML-09 - Release reproducible scientific experiments

Provide model cards, reference configurations, data provenance, CLI and notebooks with explicitly documented validation limits.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## Release sequence

1. Qualify the initial interface and independent synthetic fixtures.
2. Implement the domain-specific functionality and compare against documented references.
3. Integrate compatible dependency releases with contract tests.
4. Qualify Linux distribution artifacts and document limitations.

## Implementation sequence and acceptance

Own learning experiments for ET network data, using independently defined instrument/source/background simulations and GW-ML-DL evaluation contracts.

Start with contracts and independently runnable synthetic fixtures. Implement model families in isolation; integrate only compatible interfaces. Run scientific reference comparisons separately from software checks.

| Checkpoint | Parent | Work | Acceptance evidence |
| --- | --- | --- | --- |
| EML-02.1 | EML-02 | Learn constituent noise and transient features | Control training noise scenarios, stationarity and injected disturbances; report spectral reconstruction, sensitivity to shifts and anomaly false-alarm rates. |
| EML-03.1 | EML-03 | Learn correlated seismic and Newtonian noise | Construct synthetic network correlations with valid covariance; evaluate multichannel prediction, null-channel residuals and transfer across unseen site/configuration scenarios. |
| EML-04.1 | EML-04 | Evaluate network signal detection | Measure operating curves at fixed false-alarm levels on independent injections, with unequal noise and correlated-noise stress tests. |
| EML-05.1 | EML-05 | Evaluate BBH/BNS parameter estimates | Compare direct regression and probabilistic models with common data, truth and parameter bounds; measure bias, coverage and out-of-distribution behavior. |
| EML-06.1 | EML-06 | Learn stochastic-background separation | Test known astrophysical/cosmological mixtures and correlated noise using frequency- and channel-aware models. Report recovery, identifiability and uncertainty. |
| EML-07.1 | EML-07 | Evaluate independent framework implementations | Use matched dataset manifests and metrics across appropriate frameworks without enforcing identical model architectures. |

Record the exact test command, input/model versions, expected quantities and tolerance rationale in the validation documentation. Mark a checkpoint complete only when its required evidence exists.

## Native production gate

Rust-first production on Linux; independent C++20 scientific and CUDA/ROCm backends where justified. Python is a reference, notebook/CLI interface or framework-specific adapter, not the sole production engine. PyO3 binds Rust and pybind11 binds C++; common versioned data contracts, parallel CPU and distributed Slurm/HTCondor task design are required from the start. No unconditional CUDA dependency or silent backend fallback.

Retain framework-specific training and experiments in Python; use native Rust/C++ ET covariance, network projection and feature kernels for production; maintain independent signal/noise and null-invariance checks.

1. Inventory validated reference kernels and boundary contracts.
2. Implement independent Rust production libraries and C++ scientific/GPU kernels by demonstrated need; expose safe PyO3/pybind11 adapters.
3. Compare against Python/reference physics using versioned constants, data, seeds and tolerances.
4. Measure parallel scaling, memory, deterministic CPU behavior and supported GPU/HPC execution through GW-Compute; preserve Linux-only qualification.

Python-only implementation is not production completion.
