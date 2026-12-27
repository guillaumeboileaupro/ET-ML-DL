# ET-ML-DL - Architecture

## Responsibilities

Public machine learning and deep learning experiments for Einstein Telescope gravitational-wave science.

Reproducible ET datasets, framework-specific models, quantitative evaluation, uncertainty diagnostics and computational benchmarks.

## Component boundary

Own learning experiments for ET network data, using independently defined instrument/source/background simulations and GW-ML-DL evaluation contracts.

The implementation owns domain interfaces and scientific validation. Data formats may vary by workload but shared schema versions, units, axes and provenance remain explicit. Native implementations use stable data interfaces and are independently validated. Release dependencies are versioned only when compatible artifacts exist; the initial integration contracts do not imply that dependencies have already been released.

## Dependencies

| Repository | Integration role |
| --- | --- |
| [GW-Core](https://github.com/guillaumeboileaupro/GW-Core) | Planned required integration dependency |
| [GW-ML-DL](https://github.com/guillaumeboileaupro/GW-ML-DL) | Planned required integration dependency |
| [ET-Instrument](https://github.com/guillaumeboileaupro/ET-Instrument) | Planned required integration dependency |
| [ET-Source](https://github.com/guillaumeboileaupro/ET-Source) | Planned required integration dependency |
| [ET-Cosmology](https://github.com/guillaumeboileaupro/ET-Cosmology) | Planned required integration dependency |
| [GW-Compute](https://github.com/guillaumeboileaupro/GW-Compute) | Optional adapter or integration |
| [GW-Rust](https://github.com/guillaumeboileaupro/GW-Rust) | Optional adapter or integration |
| [GW-CPP](https://github.com/guillaumeboileaupro/GW-CPP) | Optional adapter or integration |

```mermaid
flowchart TD
  USER[User workflow] --> API[Public interface]
  API --> IMPL[ET-ML-DL implementation]
  IMPL --> OUT[ET-ML-DL results and diagnostics]
  IMPL --> DEP0[GW-Core]
  IMPL --> DEP1[GW-ML-DL]
  IMPL --> DEP2[ET-Instrument]
  IMPL --> DEP3[ET-Source]
  IMPL --> DEP4[ET-Cosmology]
  IMPL -. optional .-> OPT0[GW-Compute]
  IMPL -. optional .-> OPT1[GW-Rust]
  IMPL -. optional .-> OPT2[GW-CPP]
```

## Execution

Python; PyTorch, JAX, TensorFlow and scikit-learn as independent framework adapters; optional native kernels. CPU execution is the reference path when applicable. Accelerator and distributed execution are tested independently when implemented. Lightweight fixtures support independent development and avoid unnecessary runtime coupling.

## Versioning

- Independent semantic-versioned releases.
- Version constraints and schema compatibility tests before adding runtime dependencies.
- Native bindings are optional until their platform builds and numerical checks pass.
- No circular dependency between implementation packages.
