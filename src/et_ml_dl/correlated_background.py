# SPDX-License-Identifier: GPL-3.0-only
"""Synthetic triangular ET background separation under complex noise coupling."""

import argparse
import json

import numpy as np

from et_instrument.environmental_noise import DisplacementDriver, environmental_covariance
from et_instrument.network_basis import triangle_basis_spectrum
from gw_core.contracts import FrequencyAxis
from gw_core.spectral_matrix import SpectralMatrix
from gw_cosmology.spectra import omega_to_strain_psd, phase_transition_omega
from gw_ml_dl.covariance import Mixture
from gw_ml_dl.sklearn_covariance import evaluate_mixtures
from gw_sources.background import power_law_omega


COMPONENTS = ("independent", "environmental_a", "environmental_b",
              "astrophysical", "phase_transition")
SIGNALS = COMPONENTS[-2:]
AXIS = FrequencyAxis(tuple(np.geomspace(5., 100., 24)))
HUBBLE_S_INV = 2.2e-18


def _signal_spectrum(shape: np.ndarray) -> SpectralMatrix:
    # Equal signal power in the two co-located long-wavelength tensor
    # channels, zero in N. The overall scale is a benchmark choice, not
    # an absolutely calibrated overlap or sensitivity forecast.
    values = np.asarray([np.diag((p, p, 0.)) for p in shape])
    return SpectralMatrix(AXIS, ("D12", "D123", "N"), "strain", values)


def mixture(*, shifted: bool = False) -> Mixture:
    """Independent noise and two displacement fields with supplied couplings.

    Shift changes both field couplings and relative phase, not target labels.
    All strain auto powers and field levels are illustrative. No site,
    seismic/Newtonian prediction, finite-arm response or absolute SGWB
    overlap normalization is implied.
    """
    f = np.asarray(AXIS.frequencies_hz)
    psd = 1e-46 * (1 + (8./f)**4 + (f/80.)**2)
    independent = psd[:, None] * np.array([1., 1.4, 0.7])
    zeros = np.zeros_like(independent)
    if shifted:
        gains = ([0.9, -1.5, 0.6], [1., 0.4, 1.7])
        delays = ([0., 0.028, -0.015], [0., -0.012, 0.009])
    else:
        gains = ([1., 1.6, -0.6], [0.8, 1.1, 1.4])
        delays = ([0., 0.012, 0.024], [0., 0.004, -0.008])
    drivers = []
    for name, gain, delay, power in zip(
            ("field_a", "field_b"), gains, delays,
            (1e-38 * (f/10.)**-4, 4e-39 * (f/10.)**-1), strict=True):
        transfer = 1e-4 * np.asarray(gain)[None, :] * np.exp(
            -2j * np.pi * f[:, None] * np.asarray(delay)[None, :])
        drivers.append(DisplacementDriver(name, AXIS, power, transfer))

    noise = [triangle_basis_spectrum(environmental_covariance(AXIS, independent, ()))]
    noise += [triangle_basis_spectrum(environmental_covariance(AXIS, zeros, (d,)))
              for d in drivers]
    # Shared physical spectral shapes, normalized to explicit observable
    # reference powers to define the controlled injection strength.
    def astro(freq):
        return omega_to_strain_psd(freq, power_law_omega(freq, 25., 2e-9, 2/3),
                                   HUBBLE_S_INV)

    def phase(freq):
        return omega_to_strain_psd(
            freq, phase_transition_omega(freq, 40., 1e-9, 0.4, 1.), HUBBLE_S_INV)

    foreground = np.array([astro(x) for x in f]) * (3e-47 / astro(25.))
    cosmological = np.array([phase(x) for x in f]) * (4e-47 / phase(40.))
    return Mixture(COMPONENTS, (*noise, _signal_spectrum(foreground),
                                _signal_spectrum(cosmological)))


def evaluate(seed: int = 2026, counts: tuple[int, ...] = (512, 128, 128, 128),
             averages: int = 48, *, synthetic_fixture: bool = False) -> dict:
    if synthetic_fixture is not True:
        raise ValueError("unqualified numerical fixture; explicit synthetic_fixture=True required")
    return evaluate_mixtures(mixture(), mixture(shifted=True), SIGNALS,
                             seed=seed, counts=counts, averages=averages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--synthetic-fixture", action="store_true",
                        help="run an unqualified numerical training fixture")
    args = parser.parse_args()
    if not args.synthetic_fixture:
        parser.error("scientific training is blocked pending DATA_QUALIFICATION.md; use --synthetic-fixture only for numerical development")
    print(json.dumps(evaluate(seed=args.seed, synthetic_fixture=True), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
