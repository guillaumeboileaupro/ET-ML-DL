# ET-ML-DL - Development guide

## Scope

Public machine learning and deep learning experiments for Einstein Telescope gravitational-wave science.

## Ownership and interface boundaries

Own learning experiments for ET network data, using independently defined instrument/source/background simulations and GW-ML-DL evaluation contracts.

## Working on this repository

- Keep domain responsibilities and interface contracts explicit.
- Maintain documented units, parameter conventions, error handling and validation fixtures.
- Add tests for changed behavior and boundary conditions.
- For numerical changes, record reference comparisons and tolerances.
- For optimization changes, compare elapsed time, peak memory and numerical agreement.
- Keep dependency releases and contracts compatible with their documented versions.

## Development sequence

1. Select a task and checkpoint in [TODO.md](TODO.md); read its acceptance criteria in [DEV_PLAN.md](DEV_PLAN.md).
2. Define input/output contracts, units, supported domain, failure states and the smallest independent fixture before implementing behavior.
3. Keep optional backends independently installable. Compare scientifically meaningful outputs using an independently justified tolerance; record runtime and peak memory for performance changes.
4. Extend tests for normal, boundary and invalid cases. Distinguish contract fixtures from physical reference results. Update the matching task only when evidence exists.

## Domain priorities

- EML-02.1: Learn constituent noise and transient features.
- EML-03.1: Learn correlated seismic and Newtonian noise.
- EML-04.1: Evaluate network signal detection.
- EML-05.1: Evaluate BBH/BNS parameter estimates.
- EML-06.1: Learn stochastic-background separation.
- EML-07.1: Evaluate independent framework implementations.

## Scientific input acceptance

Use the [data qualification requirements](docs/DATA_QUALIFICATION.md) before scientific model training. Numerical fixtures must remain explicitly identified and opt-in; verified file identity and finite samples do not imply physical calibration or independent realizations. Keep scientific checkpoints open until the reference comparisons pass.

## Checks

```bash
python3 scripts/check_specification.py
.venv/bin/python -m unittest discover -s tests -v
```

See [requirements](SPECIFICATIONS.md), [architecture](ARCHITECTURE.md) and [validation](docs/VALIDATION.md).

## Native production and shared constants (architecture decision 2026-12-27)

Rust-first production on Linux; independent C++20 scientific and CUDA/ROCm backends where justified. Python is a reference, notebook/CLI interface or framework-specific adapter, not the sole production engine. PyO3 binds Rust and pybind11 binds C++; common versioned data contracts, parallel CPU and distributed Slurm/HTCondor task design are required from the start. No unconditional CUDA dependency or silent backend fallback.

Retain framework-specific training and experiments in Python; use native Rust/C++ ET covariance, network projection and feature kernels for production; maintain independent signal/noise and null-invariance checks.

Use a pinned GW-Constants catalog for production physical literals; do not replace independent reference tests, versioned historical inputs or adjustable model parameters. New numerical production work must include a native path and independent equivalence, resource and deployment checks. Existing Python implementations remain references until corresponding native gates pass.
