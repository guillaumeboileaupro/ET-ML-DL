# SPDX-License-Identifier: GPL-3.0-only
"""Inspiral detection and chirp mass in the ET triangle (EML-04.1, EML-05.1).

Leading-order inspirals of equal masses, cut at the last stable circular orbit,
in the co-located long-wavelength triangle response with random sky position,
inclination and polarization. The noise has the dimensionless one-sided shape
1 + (15 Hz/f)^4 in every interferometer, which is not an ET design curve. No
merger, spin, higher order or Earth rotation. Amplitudes are scaled to a network
SNR, so no distance or rate can be read from these results.

In the stress cases the noise of the three interferometers is unequal or
correlated, while every trained model and the plain search still assume equal
independent noise. One more search is given the true covariance.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import scipy.fft
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from et_instrument.geometry import triangle_tensors
from et_instrument.network_basis import triangle_basis_matrix
from gw_ml_dl.contracts import DatasetSplit
from gw_ml_dl.covariance import calibration_radius

from .fixture_tools import (FALSE_ALARM, STANDARD_ERRORS, checks, command, detection, fit,
                            log_odds, network, per_bin, require_opt_in, rms, threshold)

SUN_S = 4.925490947e-6  # G M_sun / c^3 (IAU nominal solar mass parameter)
DURATION_S, LOW_HZ, HIGH_HZ = 8., 10., 80.
FREQUENCY = np.arange(int(LOW_HZ*DURATION_S), int(HIGH_HZ*DURATION_S))/DURATION_S
CHIRP_POWER, AMPLITUDE = FREQUENCY**(-5/3), FREQUENCY**(-7/6)
MASS, TIME_S = (26., 45.), (6.3, 7.8)  # detector-frame chirp mass [M_sun], coalescence time
SNR, EDGES = (4., 20.), (4., 6., 8., 11., 15., 20.)
TEMPLATES, PADDED = 120, 1024
COVERAGE, TIME_CELLS = .9, 16
# Relative noise amplitudes of ET1, ET2, ET3 and their common correlation.
CASES = {"equal": ((1., 1., 1.), 0.), "unequal": ((.6, 1., 1.6), 0.), "correlated": ((1., 1., 1.), .6)}


@dataclass(frozen=True)
class Network:
    data: np.ndarray    # (realization, interferometer, frequency), noise E|n|^2 = PSD shape
    signal: np.ndarray
    mass: np.ndarray
    time_s: np.ndarray
    snr: np.ndarray
    identifiers: tuple[str, ...]


def noise_shape(frequency):
    return 1+(15/np.asarray(frequency))**4


def phase(mass):
    """Leading stationary phase on FREQUENCY, without time and constant phase [rad]."""
    return 3/128*(np.pi*SUN_S*np.asarray(mass)[..., None])**(-5/3)*CHIRP_POWER


def waveform(mass, time_s):
    """f^(-7/6) inspiral up to f = 1/(6^1.5 pi M), equal masses: M = 2^(6/5) Mc."""
    mass, time_s = np.asarray(mass, float), np.asarray(time_s, float)
    last = 1/(6**1.5*np.pi*SUN_S*2**1.2*mass)
    return (AMPLITUDE*(FREQUENCY <= last[..., None])
            * np.exp(-1j*(2*np.pi*FREQUENCY*time_s[..., None]-phase(mass))))


def covariance(case: str):
    amplitude, rho = CASES[case]
    return np.outer(amplitude, amplitude)*((1-rho)*np.eye(3)+rho)


def responses(rng, count):
    """Complex response of each interferometer for random sky, inclination, polarization."""
    cosine, azimuth = rng.uniform(-1, 1, count), rng.uniform(0, 2*np.pi, count)
    psi, inclination = rng.uniform(0, np.pi, count), rng.uniform(-1, 1, count)
    sine = np.sqrt(1-cosine**2)
    theta = np.stack([cosine*np.cos(azimuth), cosine*np.sin(azimuth), -sine], axis=1)
    phi = np.stack([-np.sin(azimuth), np.cos(azimuth), np.zeros(count)], axis=1)
    u = np.cos(psi)[:, None]*theta+np.sin(psi)[:, None]*phi
    v = -np.sin(psi)[:, None]*theta+np.cos(psi)[:, None]*phi
    tensors = np.asarray(triangle_tensors())
    plus = np.einsum("dij,ni,nj->nd", tensors, u, u)-np.einsum("dij,ni,nj->nd", tensors, v, v)
    cross = 2*np.einsum("dij,ni,nj->nd", tensors, u, v)
    return (1+inclination[:, None]**2)/2*plus+1j*inclination[:, None]*cross


def draw(count: int, stream: np.random.SeedSequence, case: str = "equal", *, with_signal: bool) -> Network:
    if type(count) is not int or count < 1 or case not in CASES:
        raise ValueError("positive count and a known noise case required")
    rng, matrix = np.random.default_rng(stream), covariance(case)
    mass, time_s, snr = (rng.uniform(*b, count) for b in (MASS, TIME_S, SNR))
    signal = responses(rng, count)[..., None]*waveform(mass, time_s)[:, None]
    inverse = np.linalg.inv(matrix)
    norm = 2*np.einsum("nif,ij,njf,f->n", signal.conj(), inverse, signal, 1/noise_shape(FREQUENCY)).real
    signal *= (snr/np.sqrt(norm))[:, None, None]
    if not with_signal:
        signal, snr = np.zeros_like(signal), np.zeros(count)
    white = (rng.standard_normal(signal.shape)+1j*rng.standard_normal(signal.shape))/np.sqrt(2)
    noise = np.einsum("ij,njf->nif", np.linalg.cholesky(matrix), white)*np.sqrt(noise_shape(FREQUENCY))
    group = f"{stream.entropy}:{stream.spawn_key}"
    return Network(signal+noise, signal, mass, time_s, snr, tuple(f"{group}:{i}" for i in range(count)))


def signal_channels(data, matrix):
    """Two white channels that contain every signal allowed by the triangle response.

    The co-located triangle has two independent responses; the third combination
    is the null stream when the noise is equal and independent.
    """
    lower = np.linalg.cholesky(matrix)
    allowed = np.linalg.solve(lower, triangle_basis_matrix()[:2].T)
    basis = np.linalg.qr(allowed)[0]
    white = np.linalg.solve(lower, data)/np.sqrt(noise_shape(FREQUENCY))
    return np.einsum("ik,nif->nkf", basis, white)


@lru_cache(maxsize=1)
def _bank():
    """Chirp masses equally spaced in the time spent above 10 Hz."""
    tau = np.linspace(*(np.array(MASS[::-1])**(-5/3)), TEMPLATES)
    mass = tau**(-3/5)
    template = waveform(mass, np.zeros(TEMPLATES))/np.sqrt(noise_shape(FREQUENCY))
    return mass, template/np.linalg.norm(template, axis=1, keepdims=True)


def _statistic(channels, mass, time_s):
    """2F for one (mass, time) per row; chi-squared, 4 degrees of freedom in noise."""
    template = waveform(mass, time_s)/np.sqrt(noise_shape(FREQUENCY))
    template /= np.linalg.norm(template, axis=1, keepdims=True)
    return 2*np.sum(np.abs(np.einsum("nkf,nf->nk", channels, template.conj()))**2, axis=1)


def search(channels):
    """Maximum of 2F over mass and time. Returns 2F, mass, time and the largest 2F per template."""
    mass, template = _bank()
    # The band starts at bin 0: this changes the phase of the output, not its modulus.
    conjugate = template.conj().astype(np.complex64)
    inside = np.arange(PADDED)*DURATION_S/PADDED
    window = np.flatnonzero((inside >= TIME_S[0]-.05) & (inside <= TIME_S[1]+.05))
    per_template, arrival = np.empty((len(channels), TEMPLATES)), np.empty((len(channels), TEMPLATES))
    padded = np.zeros((2, TEMPLATES, PADDED), np.complex64)
    for i, x in enumerate(channels):
        padded[:, :, :len(FREQUENCY)] = x[:, None].astype(np.complex64)*conjugate
        value = 2*np.sum(np.abs(scipy.fft.ifft(padded, axis=-1, norm="forward")[..., window])**2, axis=0)
        k = value.argmax(axis=1)
        per_template[i], arrival[i] = value[np.arange(TEMPLATES), k], inside[window[k]]
    k = per_template.argmax(axis=1)
    rows = np.arange(len(channels))
    best = np.column_stack([mass[k]**(-5/3), arrival[rows, k]])
    step = np.array([abs(mass[0]**(-5/3)-mass[1]**(-5/3)), DURATION_S/PADDED])
    value = _statistic(channels, best[:, 0]**(-3/5), best[:, 1])
    # Pattern search; mass and time are strongly correlated, so diagonals are included.
    moves = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)]
    for _ in range(40):
        moved = np.zeros(len(best), bool)
        for move in moves:
            trial = best+step*np.array(move)
            new = _statistic(channels, trial[:, 0]**(-3/5), trial[:, 1])
            better = new > value
            best[better], value[better] = trial[better], new[better]
            moved |= better
        if not moved.any():
            step = step/2
            if step[1] < 1e-4:
                break
    return value, best[:, 0]**(-3/5), best[:, 1], per_template


def mass_error(mass, snr):
    """Cramer-Rao error of ln(Mc), with time and both complex amplitudes unknown."""
    result = []
    for m, rho in zip(np.atleast_1d(mass), np.broadcast_to(snr, np.shape(np.atleast_1d(mass)))):
        h = waveform(m, 0.)/np.sqrt(noise_shape(FREQUENCY))
        weight = np.abs(h)**2/np.sum(np.abs(h)**2)
        slopes = np.stack([-5/3*phase(m), -2*np.pi*FREQUENCY])
        slopes = slopes-(slopes@weight)[:, None]
        result.append(np.sqrt(np.linalg.inv(rho**2*(slopes*weight)@slopes.T)[0, 0]))
    return np.array(result)


def power_map(channels):
    """Log power in 16 time cells and 17 bands of 4 Hz, summed over the two channels."""
    padded = np.zeros((*channels.shape[:2], PADDED), complex)
    padded[..., int(LOW_HZ*DURATION_S):int(LOW_HZ*DURATION_S)+len(FREQUENCY)] = channels
    series = np.fft.ifft(padded, axis=-1, norm="ortho").reshape(*channels.shape[:2], TIME_CELLS, -1)
    cells = np.sum(np.abs(np.fft.fft(series, axis=-1, norm="ortho"))**2, axis=1)[..., 5:39]
    return np.log1p(cells[..., ::2]+cells[..., 1::2]).reshape(len(channels), -1)


def evaluate(seed: int = 2026, counts=(1000, 2000, 800), *, synthetic_fixture: bool = False) -> dict:
    require_opt_in(synthetic_fixture)
    n_train, n_noise, n_signal = counts
    s = iter(np.random.SeedSequence(seed).spawn(4+2*len(CASES)))
    data = {"train_noise": draw(n_train, next(s), with_signal=False),
            "train_signal": draw(n_train, next(s), with_signal=True),
            "calibration_noise": draw(n_noise, next(s), with_signal=False),
            "calibration_signal": draw(n_signal, next(s), with_signal=True)}
    for case in CASES:
        data[f"{case}_noise"] = draw(n_noise, next(s), case, with_signal=False)
        data[f"{case}_signal"] = draw(n_signal, next(s), case, with_signal=True)
    DatasetSplit(*(sum((d.identifiers for c, d in data.items() if c.startswith(p)), ())
                   for p in ("train", "calibration", tuple(CASES))))
    plain = {c: signal_channels(d.data, covariance("equal")) for c, d in data.items()}
    found = {c: search(x) for c, x in plain.items()}
    known = {c: (found[c] if c.startswith("equal") else search(signal_channels(data[c].data, covariance(c.split("_")[0]))))
             for c in data if c.startswith(tuple(CASES))}
    known["calibration_noise"], known["calibration_signal"] = (
        found[f"calibration_{k}"] for k in ("noise", "signal"))

    views = {"power_map": {c: power_map(x) for c, x in plain.items()},
             "template_outputs": {c: np.log1p(f[3]) for c, f in found.items()}}
    scores = {"search_equal_noise": {c: f[0] for c, f in found.items()},
              "search_known_covariance": {c: f[0] for c, f in known.items()}}
    detectors = {name: {} for name in scores}
    labels = np.repeat([0, 1], n_train)
    for view, x in views.items():
        for kind, model in (("logistic", make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=2000))),
                            ("mlp", network(seed, classifier=True))):
            model, warned = fit(model, np.concatenate([x["train_noise"], x["train_signal"]]), labels)
            detectors[f"{kind}_{view}"] = {"convergence_warning": warned}
            scores[f"{kind}_{view}"] = {c: log_odds(model, x[c]) for c in data if not c.startswith("train")}
    for name, score in scores.items():
        limit = threshold(score["calibration_noise"])
        for case in CASES:
            detectors[name][case] = detection(limit, score[f"{case}_noise"], score[f"{case}_signal"],
                                              data[f"{case}_signal"].snr, EDGES)

    estimates = {"search_equal_noise": {c: np.log(f[1]) for c, f in found.items()},
                 "search_known_covariance": {c: np.log(f[1]) for c, f in known.items()}}
    target, mass = np.log(data["train_signal"].mass), {name: {} for name in estimates}
    for view, x in views.items():
        for kind, model in (("ridge", make_pipeline(StandardScaler(), Ridge(alpha=100.))), ("mlp", network(seed))):
            model, warned = fit(model, x["train_signal"], target)
            mass[f"{kind}_{view}"] = {"convergence_warning": warned}
            estimates[f"{kind}_{view}"] = {c: model.predict(x[c]) for c in data if c.endswith("signal")}
    constant = np.full(n_signal, target.mean())
    mass["constant"], estimates["constant"] = {}, {c: constant for c in data if c.endswith("signal")}
    for name, value in estimates.items():
        radius = calibration_radius(np.log(data["calibration_signal"].mass)[:, None],
                                    value["calibration_signal"][:, None], COVERAGE)[0]
        mass[name]["interval_half_width"] = float(radius)
        for case in CASES:
            d = data[f"{case}_signal"]
            error = value[f"{case}_signal"]-np.log(d.mass)
            mass[name][case] = {"rmse": per_bin(d.snr, EDGES, lambda b: rms(error[b])),
                                "median_error": per_bin(d.snr, EDGES, lambda b: np.median(np.abs(error[b]))),
                                "coverage_90": per_bin(d.snr, EDGES, lambda b: np.mean(np.abs(error[b]) <= radius)),
                                "coverage_90_all": float(np.mean(np.abs(error) <= radius))}

    d = data["equal_signal"]
    # Away from the prior edges, where the search cannot leave the template range.
    strong = (d.snr >= 11) & (d.mass > 28) & (d.mass < 42)
    pull = ((estimates["search_equal_noise"]["equal_signal"]-np.log(d.mass))/mass_error(d.mass, d.snr))[strong]
    clean = search(signal_channels(d.signal, covariance("equal")))
    null = triangle_basis_matrix()[2]@d.signal
    single = _statistic(plain["equal_noise"], np.full(n_noise, 35.), np.full(n_noise, 7.))
    limits = {"null_stream_signal_fraction": (np.max(np.abs(null))/np.max(np.abs(d.signal)), 1e-12),
              "noiseless_2f_relative_error": (np.max(np.abs(clean[0]/d.snr**2-1)), 1e-3),
              "noise_2f_mean_standard_errors": (abs(single.mean()-4)*np.sqrt(n_noise/8), STANDARD_ERRORS),
              "mass_mean_pull_standard_errors": (abs(pull.mean())*np.sqrt(len(pull)), STANDARD_ERRORS),
              "mass_pull_scatter_standard_errors": (abs(pull.std(ddof=1)-1)*np.sqrt(2*len(pull)), STANDARD_ERRORS),
              "search_false_alarm_standard_errors": (
                  abs(detectors["search_equal_noise"]["equal"]["false_alarm_fraction"]-FALSE_ALARM)
                  / np.sqrt(2*FALSE_ALARM*(1-FALSE_ALARM)/n_noise), STANDARD_ERRORS)}
    return {"qualification": "numerical fixture", "seed": seed, "counts": list(counts),
            "snr_edges": list(EDGES), "false_alarm_fraction": FALSE_ALARM,
            "noise_cases": {k: {"relative_amplitudes": list(a), "correlation": r} for k, (a, r) in CASES.items()},
            "reference_checks": checks(limits), "detection": detectors, "log_chirp_mass": mass}


if __name__ == "__main__":
    raise SystemExit(command(evaluate, __doc__))
