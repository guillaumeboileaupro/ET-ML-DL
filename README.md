# ET-ML-DL

Public machine learning and deep learning experiments for Einstein Telescope gravitational-wave science.

## Scope

Reproducible ET datasets, framework-specific models, quantitative evaluation, uncertainty diagnostics and computational benchmarks.

## Development status

The scientific requirements and interface design are defined. Model implementations and physical validation are planned.

## Technology

Python; PyTorch, JAX, TensorFlow and scikit-learn as independent framework adapters; optional native kernels. Linux is the target platform. Releases are distributed through GitHub Releases and applicable Python and Conda package channels.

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

## Development

```bash
python3 scripts/check_specification.py
```

- [Requirements](SPECIFICATIONS.md)
- [Architecture](ARCHITECTURE.md)
- [Development plan](DEV_PLAN.md)
- [Tasks](TODO.md)
- [Validation](docs/VALIDATION.md)
- [User workflows](docs/USER_EXPERIENCE.md)

## Licence

GPL-3.0-only. See [LICENSE](LICENSE).
