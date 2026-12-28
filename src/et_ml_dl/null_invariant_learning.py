# SPDX-License-Identifier: GPL-3.0-only
"""Physics-conditioned ET correlation regression and noise-scale mismatch tests."""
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

from gw_ml_dl.contracts import DatasetSplit
from gw_ml_dl.metrics import regression_metrics
from et_ml_dl.network_transfer import (
    TRAIN_CONFIGURATIONS, SHIFT_CONFIGURATIONS, expected_null_variance, simulate,
)

# Positive-semidefinite range of a three-dimensional equicorrelation matrix.
RHO_MIN, RHO_MAX = -0.5, 1.0


@dataclass(frozen=True)
class NullFeatures:
    moment: np.ndarray
    inputs: np.ndarray


def invariant_null_features(null_variance: np.ndarray, reported_scales: np.ndarray,
                            samples: int) -> NullFeatures:
    """Dimensionless features invariant to common gain and channel permutation.

    For the co-located triangle, N contains no modeled tensor signal.
    E[V_N] = q + k rho, where q = sum(d_i^2)/3,
    k = 2 sum_{i<j} d_i d_j/3. A Gaussian finite-sample variance has
    relative standard deviation sqrt(2/n) for n independent real samples.
    The input moment and plug-in uncertainty use *reported*, not true, scales.
    """
    variance = np.asarray(null_variance, dtype=float)
    d = np.asarray(reported_scales, dtype=float)
    if (variance.ndim != 1 or d.shape != (len(variance), 3) or not len(variance)
            or not np.isfinite(variance).all() or np.any(variance < 0)
            or not np.isfinite(d).all() or np.any(d <= 0)
            or type(samples) is not int or samples < 2):
        raise ValueError("invalid null variance, channel scales or sample count")
    # Normalize before computing squared scales; this also makes common
    # gain cancellation explicit and avoids avoidable overflow.
    scale = d.max(axis=1)
    normalized = d/scale[:, None]
    v = (variance/scale)/scale
    q = np.sum(normalized**2, axis=1)/3
    k = 2*(normalized[:, 0]*normalized[:, 1]+normalized[:, 0]*normalized[:, 2]
           +normalized[:, 1]*normalized[:, 2])/3
    with np.errstate(divide="ignore", invalid="ignore"):
        moment = (v-q)/k
        uncertainty = np.sqrt(2/samples)*v/k
        inputs = np.column_stack((moment, q/k, uncertainty))
    if not np.isfinite(inputs).all():
        raise ValueError("noise scale ratios outside numerical domain")
    return NullFeatures(moment, inputs)


def admissible_rho(predictions: np.ndarray) -> np.ndarray:
    """Project onto the PSD interval; this is not uncertainty calibration."""
    if not np.isfinite(predictions).all():
        raise ValueError("predictions must be finite")
    return np.clip(predictions, RHO_MIN, RHO_MAX)


def _score(data, raw: np.ndarray) -> dict:
    constrained = admissible_rho(raw)
    true_variance = expected_null_variance(data.scales, data.rho)
    # Use true scales only to evaluate the effect of rho prediction error.
    # A separate metric below measures the actual reported-scale PSD mismatch.
    rho_only = expected_null_variance(data.scales, constrained)
    return {
        "raw_rho": vars(regression_metrics(data.rho, raw)),
        "rho": vars(regression_metrics(data.rho, constrained)),
        "null_variance_rho_only": vars(regression_metrics(true_variance, rho_only)),
        "raw_inadmissible_fraction": float(np.mean((raw < RHO_MIN) | (raw > RHO_MAX))),
    }


def evaluate(seed: int = 2026, counts: tuple[int, int, int, int] = (768, 128, 128, 128),
             samples: int = 256, *, synthetic_fixture: bool = False) -> dict:
    """Learn a residual correction to the normalized moment on independent draws."""
    if synthetic_fixture is not True:
        raise ValueError("unqualified numerical fixture; explicit synthetic_fixture=True required")
    if len(counts) != 4:
        raise ValueError("expected separate train, validation, test and shift counts")
    streams = np.random.SeedSequence(seed).spawn(4)
    train, validation, test, shift = [
        simulate(n, s, config, samples=samples)
        for n, s, config in zip(counts, streams,
                                (TRAIN_CONFIGURATIONS,)*3+(SHIFT_CONFIGURATIONS,), strict=True)
    ]
    DatasetSplit(train.identifiers, validation.identifiers, test.identifiers+shift.identifiers)
    features = invariant_null_features(train.observed_null_variance, train.scales, samples)
    # Correct only the residual of the mechanistic moment; the geometry and
    # dependence on known scales are not learned from scratch.
    target = train.rho-features.moment
    models = {
        "residual_ridge": make_pipeline(StandardScaler(), Ridge(alpha=2.)),
        "residual_mlp": make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(16, 8), solver="lbfgs", alpha=0.1,
            max_iter=400, tol=1e-5, random_state=seed)),
    }
    warning_flags = {}
    for name, model in models.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(features.inputs, target)
        warning_flags[name] = any(issubclass(w.category, ConvergenceWarning) for w in caught)
        for w in caught:
            if not issubclass(w.category, ConvergenceWarning):
                warnings.warn(str(w.message), w.category, stacklevel=2)

    cases = (("validation", validation, validation.scales),
             ("test", test, test.scales),
             ("shift", shift, shift.scales),
             # Paired scale-metadata stress, not a resimulation or change of truth.
             ("shift_scale_bias", shift, shift.scales*np.array([1.15, 0.85, 1.10])))
    results = {}
    for name, data, reported in cases:
        f = invariant_null_features(data.observed_null_variance, reported, samples)
        candidates = {"analytic_null": f.moment,
                      **{key: f.moment+model.predict(f.inputs) for key, model in models.items()}}
        true_null = expected_null_variance(data.scales, data.rho)
        case = {}
        for key, raw in candidates.items():
            score = _score(data, raw)
            implied_null = expected_null_variance(reported, admissible_rho(raw))
            score["null_variance_reported_scales"] = vars(regression_metrics(true_null, implied_null))
            case[key] = score
        results[name] = case
    return {"convergence_warning": warning_flags, "cases": results}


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
