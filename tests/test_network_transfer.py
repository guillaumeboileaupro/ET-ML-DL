# SPDX-License-Identifier: GPL-3.0-only
import os
import unittest

import numpy as np

from et_ml_dl.network_transfer import (
    TRAIN_CONFIGURATIONS, SHIFT_CONFIGURATIONS, analytic_null_estimate,
    evaluate, expected_null_variance, simulate,
)


class NetworkTransferTests(unittest.TestCase):
    def test_covariance_formula(self):
        scales = np.array([[1., 2., 3.]])
        rho = np.array([0.3])
        covariance = np.outer(scales[0], scales[0])*(
            (1-rho[0])*np.eye(3)+rho[0]*np.ones((3, 3)))
        np.testing.assert_allclose(expected_null_variance(scales, rho), covariance.sum()/3)

    def test_split_reproducibility_and_shift(self):
        a,b = np.random.SeedSequence(8).spawn(2)
        train = simulate(12, a, TRAIN_CONFIGURATIONS)
        repeat = simulate(12, a, TRAIN_CONFIGURATIONS)
        shift = simulate(12, b, SHIFT_CONFIGURATIONS)
        np.testing.assert_array_equal(train.detector_features, repeat.detector_features)
        np.testing.assert_array_equal(train.basis_features[:, 5], train.observed_null_variance)
        self.assertTrue(set(train.identifiers).isdisjoint(shift.identifiers))
        self.assertTrue(set(map(tuple, train.scales)).isdisjoint(map(tuple, shift.scales)))
        self.assertTrue(np.isfinite(analytic_null_estimate(shift)).all())

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            simulate(5, np.random.SeedSequence(1), ((1., 0., 1.),))

    @unittest.skipUnless(os.environ.get("GW_RUN_SYNTHETIC_TRAINING") == "1",
                         "synthetic training fixture is opt-in; not scientifically qualified")
    def test_independent_trained_models_and_baseline(self):
        result = evaluate(2026, (128, 32, 32, 32), synthetic_fixture=True)
        self.assertEqual(len(result), 5)
        for name, scores in result.items():
            for split in ("test", "shift"):
                self.assertEqual(scores[split]["correlation"]["count"], 32)
                self.assertTrue(np.isfinite(scores[split]["null_variance"]["rmse"]))
                self.assertGreaterEqual(scores[split]["inadmissible_fraction"], 0.)
                self.assertLessEqual(scores[split]["inadmissible_fraction"], 1.)
        self.assertLess(result["analytic_null"]["shift"]["correlation"]["rmse"], 0.15)
