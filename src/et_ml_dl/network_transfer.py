# SPDX-License-Identifier: GPL-3.0-only
"""Controlled ET correlation learning under held-out noise scale configurations."""
from dataclasses import dataclass
import argparse
import json
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from et_instrument.geometry import triangle_tensors
from et_instrument.network_basis import triangle_basis_spectrum
from gw_core.contracts import SampleAxis
from gw_core.spectral_matrix import welch_matrix
from gw_ml_dl.contracts import DatasetSplit
from gw_ml_dl.metrics import regression_metrics


TRAIN_CONFIGURATIONS = ((1., 1., 1.), (0.8, 1.2, 1.), (1.3, 0.9, 0.7))
SHIFT_CONFIGURATIONS = ((0.5, 1.8, 1.1), (2., 0.6, 1.4))


@dataclass(frozen=True)
class TransferDataset:
    detector_features: np.ndarray
    basis_features: np.ndarray
    scales: np.ndarray
    rho: np.ndarray
    observed_null_variance: np.ndarray
    identifiers: tuple[str, ...]


def expected_null_variance(scales: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Noise-only N-channel variance in the equicorrelation model."""
    pair_sum = (scales[:, 0]*scales[:, 1]+scales[:, 0]*scales[:, 2]
                +scales[:, 1]*scales[:, 2])
    return ((scales**2).sum(axis=1)+2*rho*pair_sum)/3


def analytic_null_estimate(data: TransferDataset) -> np.ndarray:
    """Unclipped moment estimator given independently known channel scales."""
    pair_sum = (data.scales[:, 0]*data.scales[:, 1]
                +data.scales[:, 0]*data.scales[:, 2]
                +data.scales[:, 1]*data.scales[:, 2])
    return (3*data.observed_null_variance-(data.scales**2).sum(axis=1))/(2*pair_sum)


def simulate(count: int, stream: np.random.SeedSequence,
             configurations: tuple[tuple[float, float, float], ...],
             samples: int = 256) -> TransferDataset:
    """Generate independent normalized stationary observations.

    Noise has covariance D[(1-rho)I+rho11^T]D, with known positive
    channel scales D; rho varies independently from those scales.
    The nuisance signal is a normal-incidence Gaussian tensor signal.
    The model is not a geological site simulation or a physical ET forecast.
    Features integrate boxcar one-sided CSDs to zero-lag covariance.
    """
    scales_table = np.asarray(configurations, dtype=float)
    if (type(count) is not int or count < 1 or type(samples) is not int or samples < 2
            or scales_table.ndim != 2 or scales_table.shape[1] != 3
            or not len(scales_table) or not np.isfinite(scales_table).all()
            or np.any(scales_table <= 0)):
        raise ValueError("invalid realization count, sample count or noise scales")
    rng = np.random.default_rng(stream)
    scales = scales_table[rng.integers(len(scales_table), size=count)]
    rho = rng.uniform(-0.35, 0.8, count)
    signal_scale = 10**rng.uniform(-1, 0.7, count)
    tensors = np.array(triangle_tensors())
    polarization = np.array([[[1., 0., 0.], [0., -1., 0.], [0., 0., 0.]],
                             [[0., 1., 0.], [1., 0., 0.], [0., 0., 0.]]])
    response = np.einsum("kij,pij->kp", tensors, polarization)
    axis = SampleAxis(64., samples)
    upper = np.triu_indices(3)
    xyz = np.empty((count, 9))
    basis = np.empty_like(xyz)
    null = np.empty(count)
    for i, (r, d) in enumerate(zip(rho, scales, strict=True)):
        correlation = (1-r)*np.eye(3)+r*np.ones((3, 3))
        noise = rng.multivariate_normal(np.zeros(3), correlation, samples)*d
        signal = rng.normal(size=(samples, 2))@response.T*signal_scale[i]
        spectrum = welch_matrix(noise+signal, axis, ("ET1", "ET2", "ET3"),
                                "normalized_strain", segment_samples=samples,
                                window="boxcar").spectrum
        transformed = triangle_basis_spectrum(spectrum)
        df = axis.sample_rate_hz/samples
        covariance = spectrum.values.sum(axis=0).real*df
        projected = transformed.values.sum(axis=0).real*df
        # Both representations contain identical information and known scales.
        xyz[i] = np.concatenate((covariance[upper], d))
        basis[i] = np.concatenate((projected[upper], d))
        null[i] = projected[2, 2]
    ident = f"{stream.entropy}:{stream.spawn_key}"
    return TransferDataset(xyz, basis, scales, rho, null,
                           tuple(f"{ident}:{i}" for i in range(count)))


def _scores(data: TransferDataset, predictions: np.ndarray) -> dict:
    truth_null = expected_null_variance(data.scales, data.rho)
    predicted_null = expected_null_variance(data.scales, predictions)
    return {
        "correlation": vars(regression_metrics(data.rho, predictions)),
        "null_variance": vars(regression_metrics(truth_null, predicted_null)),
        "inadmissible_fraction": float(np.mean((predictions < -0.5) | (predictions > 1))),
    }


def evaluate(seed: int = 2026, counts: tuple[int, int, int, int] = (512, 128, 128, 128), *, synthetic_fixture: bool = False) -> dict:
    """Fit on known scale configurations and evaluate independent shifted draws."""
    if synthetic_fixture is not True:
        raise ValueError("unqualified numerical fixture; explicit synthetic_fixture=True required")
    if len(counts) != 4:
        raise ValueError("expected train, validation, test and shift counts")
    streams = np.random.SeedSequence(seed).spawn(4)
    train, validation, test, shift = [
        simulate(n, s, config)
        for n, s, config in zip(counts, streams,
                                (TRAIN_CONFIGURATIONS,)*3+(SHIFT_CONFIGURATIONS,),
                                strict=True)
    ]
    DatasetSplit(train.identifiers, validation.identifiers,
                 test.identifiers+shift.identifiers)
    splits = (("validation", validation), ("test", test), ("shift", shift))
    results = {"analytic_null": {name: _scores(data, analytic_null_estimate(data))
                                 for name, data in splits}}
    for representation in ("detector_features", "basis_features"):
        models = {
            "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.)),
            "mlp": make_pipeline(StandardScaler(), MLPRegressor(
                hidden_layer_sizes=(32, 16), solver="lbfgs", alpha=0.1,
                max_iter=400, tol=1e-4, random_state=seed)),
        }
        for name, model in models.items():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(getattr(train, representation), train.rho)
            scores = {split: _scores(data, model.predict(getattr(data, representation)))
                      for split, data in splits}
            scores["convergence_warning"] = any(
                issubclass(w.category, ConvergenceWarning) for w in caught)
            for w in caught:
                if not issubclass(w.category, ConvergenceWarning):
                    warnings.warn(str(w.message), w.category, stacklevel=2)
            results[f"{representation.removesuffix('_features')}_{name}"] = scores
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--synthetic-fixture", action="store_true",
                        help="run an unqualified numerical training fixture")
    args = parser.parse_args()
    if not args.synthetic_fixture:
        parser.error("scientific training is blocked pending DATA_QUALIFICATION.md; use --synthetic-fixture only for numerical development")
    print(json.dumps(evaluate(args.seed, synthetic_fixture=True), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
