# Notebook interface

This page lists the ET-ML-DL interfaces that scientific notebooks can use, the evidence available for them and what remains unqualified. Notebooks call these functions; they do not reimplement them.

**Scientific training is blocked.** No data set has passed [data qualification](DATA_QUALIFICATION.md). Everything below is a numerical fixture with assumed component shapes, couplings and amplitudes.

## Installation

ET-ML-DL has no published release. Pin a full commit SHA and record it with the notebook output:

```bash
git clone https://github.com/guillaumeboileaupro/ET-ML-DL.git && cd ET-ML-DL
git checkout <commit>
python -m pip install -r requirements-experiment.txt .
```

Python 3.11 or later is required. `requirements-experiment.txt` pins every detector and source package to a commit.

## Reproducible evidence

```bash
python -m et_ml_dl.separation_evidence results/et-ml-dl --seed 20270101
```

The command creates a new directory, prints the evidence and exits with status 1 if a check fails. It needs no network and about one second. **It trains no model.** It evaluates a linear least-squares baseline on averaged complex CSDs of five components in the channels D12, D123, N.

| File | Content |
| --- | --- |
| `evidence.json` | Configuration, seed, software versions, training status, check values with limits, baseline metrics, file digests; schema `et-ml-dl/separation-evidence/1` |
| `split.json` | GW-ML-DL split manifest: 128 training, 64 validation (calibration) and 256 test samples, one independent realization each |
| `separation.npz` | `nominal_basis`, `shifted_basis` (component, frequency, channel, channel); true coefficients of each case; `test_measured`, `shift_measured` CSDs; `estimate_<features>_<case>` |

CSDs are dimensionless: they are divided by the nominal total ASD of each channel. Coefficients multiply the nominal component powers and are uniform in [0.25, 2.5].

| Case | Data | Model used by the baseline |
| --- | --- | --- |
| `test` | Nominal couplings | Nominal |
| `shift_matched` | Changed gains and delays of two environmental fields | The same changed couplings |
| `shift_misspecified` | Changed gains and delays of two environmental fields | Nominal, therefore wrong |

Each case is evaluated with `full` features (auto and complex cross spectra) and `diagonal` features (auto spectra only).

| Check | Limit | Meaning |
| --- | --- | --- |
| Measured CSD | 5 standard errors | Simulated CSDs, whitened by their own truth, average to the identity |
| Exact recovery | 1e-9 | The baseline recovers the coefficients from exact CSDs |
| Bias, `test` and `shift_matched` | 5 standard errors | The baseline is unbiased when its model is right |
| Coverage | 5 standard errors | 90% split-conformal intervals have the stated coverage on independent nominal data |

`measurements` reports bias, RMSE and coverage for every component and case. The misspecified case is a measurement, not a check: its bias is large by design.

Repeated runs in the same environment give identical files. Other NumPy or CPU versions can change the last digits, so compare values with tolerances and digests only within one environment.

### How to read the baseline

With the right model all five components are measurable; the condition number of the full design is about 5. Full features reduce the RMSE of the astrophysical coefficient from about 0.14 to 0.12 compared with auto spectra only.

With wrong couplings both versions fail: the astrophysical coefficient is biased by more than 1, and its 90% intervals cover about 5% or less. Calibration on nominal data does not protect against a changed environment. Null-channel information and cross spectra are only useful with a correct noise model.

### Optional training fixture

```bash
python -m et_ml_dl.separation_evidence results/et-ml-dl-trained --synthetic-fixture
```

This also trains the existing ridge and neural-network models on the same split and writes `trained_fixture.json`. It is off by default and in CI. Its scores have no acceptance limit and must be presented as numerical development, never as detector performance.

## Supported interfaces

| Interface | Result |
| --- | --- |
| `correlated_background.mixture(shifted=)` | Nominal or shifted component CSDs |
| `correlated_background.evaluate(seed, counts, averages, synthetic_fixture=True)` | Bounded least squares, ridge and neural network on full and diagonal features, with calibration and shift metrics |
| `correlation_learning.evaluate`, `network_transfer.evaluate`, `null_invariant_learning.evaluate` | Correlation, transfer and null-channel fixtures; same opt-in |
| `transient_learning.evaluate`, `signal_learning.evaluate` | Trained models against a classical reference, with reference checks ([validation](VALIDATION.md#learned-estimators-against-classical-references)); same opt-in |
| `transient_learning.matched_filter`, `signal_learning.search` | The references alone; they train nothing and need no opt-in |
| `gw_ml_dl.splits.SplitManifest` | Group-aware split; rejects a realization, catalogue or universe shared between partitions |

Every `evaluate` function raises `ValueError` unless `synthetic_fixture=True` is given, and every command line requires `--synthetic-fixture`. There is no automatic fallback to synthetic data.

## Qualification status and blockers

The evidence level is **numerical fixture**. All content is generated under GPL-3.0-only; no external or private data are used.

| Open item | Consequence for notebooks |
| --- | --- |
| Data qualification gate | No seismic campaign, ET curve or network covariance is qualified for training |
| EML-03.1, EML-03.2, correlated noise | The two environmental fields are assumed; they are not seismic or Newtonian noise measurements |
| EML-06.1, EML-06.2, background separation | Signal powers are benchmark choices without a calibrated overlap or sensitivity |
| EML-06.3, degeneracy control | Exact signal and noise degeneracy is not yet tested as a negative control |
| EML-09, release | No model card or trained model is published; pin commits |
