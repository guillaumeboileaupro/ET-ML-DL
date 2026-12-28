# SPDX-License-Identifier: GPL-3.0-only
"""ET triangular correlation-learning experiment in a controlled Gaussian model."""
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

from et_instrument.geometry import contract_response, triangle_tensors
from gw_ml_dl.contracts import DatasetSplit
from gw_ml_dl.metrics import regression_metrics


@dataclass(frozen=True)
class NetworkDataset:
    features: np.ndarray
    targets: np.ndarray
    identifiers: tuple[str, ...]


def simulate_network_dataset(count: int, stream: np.random.SeedSequence,
                             samples: int = 256) -> NetworkDataset:
    """Learn a common correlation coefficient from independent network draws.

    Instrument covariance is (1-rho)*I + rho*11^T in normalized arbitrary
    units. Independent Gaussian plus/cross nuisance signals arrive normally
    to the plane in the co-located approximation. This is not a site noise
    model, waveform injection, seismic model or rate of real disturbances.
    """
    if count < 1 or samples < 2:
        raise ValueError("positive count and at least two samples required")
    rng = np.random.default_rng(stream)
    tensors = triangle_tensors()
    plus = ((1.,0.,0.),(0.,-1.,0.),(0.,0.,0.))
    cross = ((0.,1.,0.),(1.,0.,0.),(0.,0.,0.))
    response = np.array([[contract_response(t,e) for e in (plus,cross)] for t in tensors])
    rho = rng.uniform(-0.35,0.8,count)
    signal_scale = 10**rng.uniform(-1,1,count)
    features = np.empty((count,6))
    ij = np.triu_indices(3)
    for i,r in enumerate(rho):
        covariance = (1-r)*np.eye(3)+r*np.ones((3,3))
        noise = rng.multivariate_normal(np.zeros(3),covariance,samples)
        signal = rng.normal(size=(samples,2))@response.T*signal_scale[i]
        observation = noise+signal
        empirical = observation.T@observation/samples
        features[i] = empirical[ij]
    stream_id = f"{stream.entropy}:{stream.spawn_key}"
    return NetworkDataset(features,rho,tuple(f"{stream_id}:{i}" for i in range(count)))


def evaluate(seed: int = 2026, counts: tuple[int,int,int] = (512,128,128), *, synthetic_fixture: bool = False) -> dict:
    """Run independent train/validation/test draws with shared metrics."""
    if synthetic_fixture is not True:
        raise ValueError("unqualified numerical fixture; explicit synthetic_fixture=True required")
    streams = np.random.SeedSequence(seed).spawn(3)
    train, validation, test = [simulate_network_dataset(n,s) for n,s in zip(counts,streams)]
    DatasetSplit(train.identifiers,validation.identifiers,test.identifiers)
    models = {
        "ridge": make_pipeline(StandardScaler(),Ridge(alpha=1.0)),
        "mlp": make_pipeline(StandardScaler(),MLPRegressor(
            hidden_layer_sizes=(32,16),solver="lbfgs",alpha=0.1,
            max_iter=400,tol=1e-4,random_state=seed)),
    }
    result = {}
    for name,model in models.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(train.features,train.targets)
        scores = {"convergence_warning": any(
            issubclass(w.category, ConvergenceWarning) for w in caught)}
        for w in caught:
            if not issubclass(w.category, ConvergenceWarning):
                warnings.warn(str(w.message), w.category, stacklevel=2)
        for split,data in (("validation",validation),("test",test)):
            predictions = model.predict(data.features)
            scores[split] = vars(regression_metrics(data.targets,predictions))
        result[name] = scores
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=2026)
    parser.add_argument("--synthetic-fixture", action="store_true",
                        help="run an unqualified numerical training fixture")
    args = parser.parse_args()
    if not args.synthetic_fixture:
        parser.error("scientific training is blocked pending DATA_QUALIFICATION.md; use --synthetic-fixture only for numerical development")
    print(json.dumps(evaluate(args.seed, synthetic_fixture=True),indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
