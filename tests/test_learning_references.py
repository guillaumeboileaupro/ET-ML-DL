# SPDX-License-Identifier: GPL-3.0-only
"""Simulators and classical references of the learning experiments; nothing is trained."""
import unittest

import numpy as np

from et_ml_dl import signal_learning as signal
from et_ml_dl import transient_learning as transient
from et_ml_dl.fixture_tools import detection, threshold
from gw_sources.circular_binary import C_SI, G_SI, source_frequency_derivative_hz_s


def stream(seed):
    return np.random.SeedSequence(seed)


class ToolTests(unittest.TestCase):
    def test_threshold_and_efficiency(self):
        limit = threshold(np.arange(199.), .01)
        self.assertEqual(limit, 197.)
        report = detection(limit, [0., 198.], [200., 0., 300.], [1., 1., 2.], (0., 1.5, 3., 4.))
        self.assertEqual(report, {"false_alarm_fraction": .5, "efficiency": [.5, 1., None]})
        for bad in (([1.], .01), ([np.nan]*200, .01), (np.arange(200.), 1.)):
            with self.assertRaises(ValueError):
                threshold(*bad)


class TransientReferenceTests(unittest.TestCase):
    def test_noise_power(self):
        d = transient.draw(300, stream(1), disturbed=False)
        ratio = transient.spectrogram(d.data).mean(axis=1)/transient.expected_power(d.parameters)
        error = ratio.std(axis=0, ddof=1)/np.sqrt(len(ratio))
        self.assertLess(np.max(np.abs(ratio.mean(axis=0)-1)/error), 5)
        # White noise of variance s^2 has the one-sided PSD 2 s^2 per cycle/sample.
        x = 3*np.random.default_rng(2).standard_normal((200, transient.SAMPLES))
        self.assertAlmostEqual(transient.spectrogram(x).mean()/18, 1, delta=.01)

    def test_bank_recovers_the_injected_snr(self):
        d = transient.draw(30, stream(3), disturbed=True)
        spectrum = transient.psd(np.fft.rfftfreq(transient.SAMPLES), d.parameters)
        ratio = transient.matched_filter(d.disturbance, spectrum)/d.snr
        self.assertGreater(ratio.min(), .9)
        self.assertLess(ratio.max(), 1+1e-3)

    def test_drift_keeps_the_disturbance(self):
        a, b = (transient.draw(5, stream(4), disturbed=x, drifting=True) for x in (True, False))
        np.testing.assert_allclose(a.data-a.disturbance, b.data)
        self.assertEqual(b.snr.tolist(), [0.]*5)
        with self.assertRaises(ValueError):
            transient.draw(0, stream(4), disturbed=True)


class SignalReferenceTests(unittest.TestCase):
    def test_phase_follows_the_quadrupole_frequency_evolution(self):
        # For a stationary phase Psi, d^2 Psi/df^2 = 2 pi / (df/dt); df/dt is from GW-Sources.
        mass, f = 30., signal.FREQUENCY
        second = signal.phase(mass)*(5/3)*(8/3)/f**2
        kilograms = mass*signal.SUN_S*C_SI**3/G_SI
        rate = np.array([source_frequency_derivative_hz_s(kilograms, x) for x in f])
        np.testing.assert_allclose(second, 2*np.pi/rate, rtol=1e-9)

    def test_signal_fits_in_the_segment(self):
        kilograms = signal.MASS[0]*signal.SUN_S*C_SI**3/G_SI
        rate = source_frequency_derivative_hz_s(kilograms, signal.LOW_HZ)
        self.assertLess(3/8*signal.LOW_HZ/rate, signal.TIME_S[0])
        self.assertLess(signal.TIME_S[1], signal.DURATION_S)

    def test_noiseless_search_for_every_noise_case(self):
        for case in signal.CASES:
            with self.subTest(case=case):
                d = signal.draw(6, stream(5), case, with_signal=True)
                np.testing.assert_allclose(d.signal.sum(axis=1), 0, atol=1e-12*np.abs(d.signal).max())
                found = signal.search(signal.signal_channels(d.signal, signal.covariance(case)))
                np.testing.assert_allclose(found[0], d.snr**2, rtol=1e-3)
                np.testing.assert_allclose(found[1], d.mass, rtol=1e-3)
                np.testing.assert_allclose(found[2], d.time_s, atol=2e-3)

    def test_noise_covariance_and_white_channels(self):
        for case in signal.CASES:
            matrix = signal.covariance(case)
            d = signal.draw(200, stream(6), case, with_signal=False)
            x = d.data/np.sqrt(signal.noise_shape(signal.FREQUENCY))
            samples = x.shape[0]*x.shape[2]
            found = np.einsum("nif,njf->ij", x, x.conj())/samples
            np.testing.assert_allclose(found, matrix, atol=5*matrix.max()/np.sqrt(samples))
            y = signal.signal_channels(d.data, matrix)
            found = np.einsum("nif,njf->ij", y, y.conj())/samples
            np.testing.assert_allclose(found, np.eye(2), atol=5/np.sqrt(samples))

    def test_mass_error(self):
        weak, strong = signal.mass_error([30., 30.], [5., 10.])
        self.assertAlmostEqual(weak/strong, 2)
        with self.assertRaises(ValueError):
            signal.draw(1, stream(1), "unknown", with_signal=True)


if __name__ == "__main__":
    unittest.main()
