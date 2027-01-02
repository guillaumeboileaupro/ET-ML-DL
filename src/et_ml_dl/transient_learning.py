# SPDX-License-Identifier: GPL-3.0-only
"""Noise spectra and short disturbances in one ET channel (EML-02.1).

Coloured Gaussian noise of dimensionless one-sided shape A (1 + (f_k/f)^4), with
random A and f_k, and sine-Gaussian disturbances. Nothing here is a measured
or predicted ET noise. In the shifted case the noise amplitude drifts by a
factor of up to two inside a segment. Disturbances are scaled to an optimal SNR
for the stationary noise. Frequencies are in cycles per sample.
"""
from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from gw_ml_dl.contracts import DatasetSplit

from .fixture_tools import (FALSE_ALARM, STANDARD_ERRORS, checks, command, detection, fit,
                            log_odds, network, require_opt_in, rms, threshold)

SAMPLES, WINDOW = 2048, 64
FREQUENCIES = np.fft.rfftfreq(WINDOW)[1:-1]
SNR, EDGES = (4., 20.), (4., 6., 8., 11., 15., 20.)
BANK_FREQUENCIES, BANK_QUALITIES = np.geomspace(.045, .42, 40), (3., 6., 12.)
# Median of a unit-mean exponential variable, the power of one Fourier bin.
MEDIAN_BIAS = np.log(2)


@dataclass(frozen=True)
class Segments:
    data: np.ndarray
    disturbance: np.ndarray
    parameters: np.ndarray  # log10 A, log10 f_k
    snr: np.ndarray
    identifiers: tuple[str, ...]


def psd(frequency, parameters):
    """One-sided PSD; frequencies below 0.02 keep the value at 0.02."""
    f = np.maximum(frequency, .02)
    a, knee = 10.**np.asarray(parameters)[..., 0, None], 10.**np.asarray(parameters)[..., 1, None]
    return a*(1+(knee/f)**4)


def sine_gaussian(frequency, quality, phase, time):
    """Unnormalized waveform; the Gaussian width is Q/(2 pi f) samples."""
    t = np.arange(SAMPLES)-np.asarray(time)[..., None]
    f = np.asarray(frequency)[..., None]
    return (np.exp(-.5*(2*np.pi*f*t/np.asarray(quality)[..., None])**2)
            * np.cos(2*np.pi*f*t+np.asarray(phase)[..., None]))


def _whiten(x, spectrum):
    """Divide by the PSD in the Fourier domain: unit-variance samples for that PSD."""
    return np.fft.irfft(np.fft.rfft(x)/np.sqrt(spectrum/2), SAMPLES)


def draw(count: int, stream: np.random.SeedSequence, *, disturbed: bool, drifting: bool = False) -> Segments:
    if type(count) is not int or count < 1:
        raise ValueError("positive count required")
    rng = np.random.default_rng(stream)
    parameters = np.column_stack([rng.uniform(-.5, .5, count), rng.uniform(np.log10(.03), np.log10(.12), count)])
    spectrum = psd(np.fft.rfftfreq(SAMPLES), parameters)
    noise = np.fft.irfft(np.fft.rfft(rng.standard_normal((count, SAMPLES)))*np.sqrt(spectrum/2), SAMPLES)
    if drifting:
        depth, phase = rng.uniform(.3, 1, count), rng.uniform(0, 2*np.pi, count)
        drift = np.sin(2*np.pi*np.arange(SAMPLES)/SAMPLES+phase[:, None])
        noise *= 2.**(depth[:, None]*drift/2)
    snr = rng.uniform(*SNR, count)
    wave = sine_gaussian(np.exp(rng.uniform(np.log(.05), np.log(.4), count)), rng.uniform(3, 12, count),
                         rng.uniform(0, 2*np.pi, count), rng.uniform(256, SAMPLES-256, count))
    wave *= (snr/np.linalg.norm(_whiten(wave, spectrum), axis=1))[:, None]
    if not disturbed:
        wave, snr = np.zeros_like(wave), np.zeros(count)
    group = f"{stream.entropy}:{stream.spawn_key}"
    return Segments(noise+wave, wave, parameters, snr, tuple(f"{group}:{i}" for i in range(count)))


def spectrogram(data):
    """One-sided power (segment, time, frequency), Hann windows with half overlap."""
    frames = np.lib.stride_tricks.sliding_window_view(data, WINDOW, axis=1)[:, ::WINDOW//2]
    window = np.hanning(WINDOW+1)[:-1]
    return 2*np.abs(np.fft.rfft(frames*window)[..., 1:-1])**2/np.sum(window**2)


def expected_power(parameters):
    """Mean spectrogram power: the PSD smoothed by the window."""
    window = np.hanning(WINDOW+1)[:-1]
    kernel = np.abs(np.fft.fft(window, SAMPLES))**2/np.sum(window**2)/SAMPLES
    full = psd(np.abs(np.fft.fftfreq(SAMPLES)), parameters)
    smooth = np.fft.ifft(np.fft.fft(full, axis=-1)*np.fft.fft(kernel), axis=-1).real
    return smooth[..., np.rint(FREQUENCIES*SAMPLES).astype(int)]


def matched_filter(data, spectrum):
    """Largest SNR over a bank of sine-Gaussians, all phases and times."""
    f = np.fft.rfftfreq(SAMPLES)
    q, f0 = (g.ravel() for g in np.meshgrid(BANK_QUALITIES, BANK_FREQUENCIES, indexing="ij"))
    envelope = np.exp(-.5*((f-f0[:, None])*q[:, None]/f0[:, None])**2)
    best = np.zeros(len(data))
    for i, (x, s) in enumerate(zip(np.fft.rfft(data), spectrum, strict=True)):
        template = envelope/np.sqrt(s/2)
        # Unit norm for a real template; the analytic signal maximizes the phase.
        template /= np.sqrt(2*np.sum(template**2, axis=1)/SAMPLES)[:, None]
        padded = np.zeros((len(template), SAMPLES), complex)
        padded[:, :len(f)] = 2*template*(x/np.sqrt(s/2))
        best[i] = np.abs(np.fft.ifft(padded, axis=1)).max()
    return best


def interpolate_psd(estimate):
    """Log-log interpolation of a PSD given at the spectrogram frequencies."""
    f = np.maximum(np.fft.rfftfreq(SAMPLES), FREQUENCIES[0])
    return np.exp(np.array([np.interp(np.log(f), np.log(FREQUENCIES), np.log(row)) for row in estimate]))


def evaluate(seed: int = 2026, counts=(2000, 2000, 1000), *, synthetic_fixture: bool = False) -> dict:
    require_opt_in(synthetic_fixture)
    n_train, n_noise, n_signal = counts
    s = np.random.SeedSequence(seed).spawn(7)
    data = {"train_noise": draw(n_train, s[0], disturbed=False),
            "train_disturbed": draw(n_train, s[1], disturbed=True),
            "calibration_noise": draw(n_noise, s[2], disturbed=False),
            "stationary_noise": draw(n_noise, s[3], disturbed=False),
            "stationary_disturbed": draw(n_signal, s[4], disturbed=True),
            "drifting_noise": draw(n_noise, s[5], disturbed=False, drifting=True),
            "drifting_disturbed": draw(n_signal, s[6], disturbed=True, drifting=True)}
    names = list(data)
    DatasetSplit(*(sum((data[c].identifiers for c in names if c.startswith(p)), ())
                   for p in ("train", "calibration", ("stationary", "drifting"))))
    power = {c: spectrogram(d.data) for c, d in data.items()}
    truth = {c: expected_power(d.parameters) for c, d in data.items()}
    mean = {c: p.mean(axis=1) for c, p in power.items()}
    median = {c: np.median(p, axis=1)/MEDIAN_BIAS for c, p in power.items()}

    # Noise spectrum, for the stationary case only: a drifting PSD has no single truth.
    def levels(c):
        return np.log10(np.concatenate([mean[c], median[c]], axis=1))

    both = ("train_noise", "train_disturbed")
    inputs, targets = np.concatenate([levels(c) for c in both]), np.log10(np.concatenate([truth[c] for c in both]))
    spectra = {"mean": {c: np.log10(mean[c]) for c in names}, "median": {c: np.log10(median[c]) for c in names}}
    report, warnings = {}, {}
    for name, model in {"ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.)), "mlp": network(seed)}.items():
        model, warnings[name] = fit(model, inputs, targets)
        spectra[name] = {c: model.predict(levels(c)) for c in names if c.startswith("stationary")}
    for name, value in spectra.items():
        report[name] = {"psd_rmse_dex": {c: rms(value[c]-np.log10(truth[c]))
                                         for c in ("stationary_noise", "stationary_disturbed")}}
        if name in warnings:
            report[name]["convergence_warning"] = warnings[name]

    # Every learned detector sees the spectrogram divided by the segment median.
    tiles = {c: np.log(power[c]/median[c][:, None]).reshape(len(power[c]), -1) for c in names}
    scores = {"matched_filter_known_psd": {c: matched_filter(
                  data[c].data, psd(np.fft.rfftfreq(SAMPLES), data[c].parameters)) for c in names[2:]},
              "matched_filter_median_psd": {c: matched_filter(
                  data[c].data, interpolate_psd(median[c])) for c in names[2:]},
              "loudest_tile": {c: tiles[c].max(axis=1) for c in names[2:]}}
    detectors = {name: {} for name in scores}
    pca = PCA(20, random_state=seed % 2**32).fit(tiles["train_noise"])
    scores["pca_residual"] = {c: np.sum(
        (tiles[c]-pca.inverse_transform(pca.transform(tiles[c])))**2, axis=1) for c in names[2:]}
    # Order statistics of the tiles: a disturbance can occur at any time and frequency.
    ordered = {c: np.sort(tiles[c], axis=1)[:, ::-1][:, :64] for c in names}
    forest = IsolationForest(n_estimators=200, random_state=seed % 2**32, n_jobs=1).fit(ordered["train_noise"])
    scores["isolation_forest"] = {c: -forest.score_samples(ordered[c]) for c in names[2:]}
    detectors["pca_residual"], detectors["isolation_forest"] = {}, {}
    labels = np.repeat([0, 1], n_train)
    for name, view, model in (
            ("logistic_tiles", tiles, make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=2000))),
            ("mlp_ordered_tiles", ordered, network(seed, classifier=True))):
        model, warned = fit(model, np.concatenate([view[c] for c in both]), labels)
        scores[name] = {c: log_odds(model, view[c]) for c in names[2:]}
        detectors[name] = {"convergence_warning": warned}
    for name, score in scores.items():
        limit = threshold(score["calibration_noise"])
        for case in ("stationary", "drifting"):
            detectors[name][case] = detection(limit, score[f"{case}_noise"], score[f"{case}_disturbed"],
                                              data[f"{case}_disturbed"].snr, EDGES)

    ratio = mean["stationary_noise"]/truth["stationary_noise"]
    d = data["stationary_disturbed"]
    found = matched_filter(d.disturbance, psd(np.fft.rfftfreq(SAMPLES), d.parameters))/d.snr
    limits = {"mean_psd_bias_standard_errors": (
                  np.max(np.abs(ratio.mean(axis=0)-1)/(ratio.std(axis=0, ddof=1)/np.sqrt(n_noise))), STANDARD_ERRORS),
              "bank_largest_snr_loss": (1-found.min(), .1),
              "bank_snr_excess": (found.max()-1, 1e-3),
              "matched_filter_false_alarm_standard_errors": (
                  abs(detectors["matched_filter_known_psd"]["stationary"]["false_alarm_fraction"]-FALSE_ALARM)
                  / np.sqrt(2*FALSE_ALARM*(1-FALSE_ALARM)/n_noise), STANDARD_ERRORS)}
    return {"qualification": "numerical fixture", "seed": seed, "counts": list(counts),
            "samples": SAMPLES, "snr_edges": list(EDGES), "false_alarm_fraction": FALSE_ALARM,
            "reference_checks": checks(limits), "noise_spectrum": report, "detection": detectors}


if __name__ == "__main__":
    raise SystemExit(command(evaluate, __doc__))
