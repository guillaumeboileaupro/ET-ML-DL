# Dependency contracts

| Repository | Integration role |
| --- | --- |
| [GW-Core](https://github.com/guillaumeboileaupro/GW-Core) | Spectral integration (schema 1) |
| [GW-ML-DL](https://github.com/guillaumeboileaupro/GW-ML-DL) | Shared covariance experiment and calibration |
| [ET-Instrument](https://github.com/guillaumeboileaupro/ET-Instrument) | Triangular network basis and covariance |
| [ET-Source](https://github.com/guillaumeboileaupro/ET-Source) | Planned required integration dependency |
| [ET-Cosmology](https://github.com/guillaumeboileaupro/ET-Cosmology) | Planned required integration dependency |
| [GW-Compute](https://github.com/guillaumeboileaupro/GW-Compute) | Optional adapter or integration |
| [GW-Rust](https://github.com/guillaumeboileaupro/GW-Rust) | Optional adapter or integration |
| [GW-CPP](https://github.com/guillaumeboileaupro/GW-CPP) | Optional adapter or integration |

Each integration records the compatible release and shared schema version in its manifest. Package dependency constraints are added only after the referenced artifacts and their interfaces are available. Optional GPU, scheduler, model and framework adapters do not prevent basic independent installation.

The experiment dependency revisions and tested numerical backend versions are pinned in [requirements-experiment.txt](../requirements-experiment.txt). Install only for the scikit-learn experiment; future framework adapters are separate.

The correlated-background benchmark consumes the pinned GW-Cosmology and GW-Sources spectral shape APIs, using explicit synthetic ET signal-channel normalization rather than an absolute overlap calculation.
