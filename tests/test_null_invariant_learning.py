# SPDX-License-Identifier: GPL-3.0-only
import os
import unittest

import numpy as np

from et_ml_dl.network_transfer import expected_null_variance
from et_ml_dl.null_invariant_learning import admissible_rho, evaluate, invariant_null_features


class NullInvariantTests(unittest.TestCase):
    def test_exact_moment_and_invariance(self):
        scales = np.array([[0.7, 1.1, 2.], [1., 1., 1.]])
        rho = np.array([0.3, -0.25])
        variance = expected_null_variance(scales, rho)
        result = invariant_null_features(variance, scales, 256)
        np.testing.assert_allclose(result.moment, rho, atol=1e-14)
        transformed = invariant_null_features(variance*49., scales[:, [2, 0, 1]]*7., 256)
        np.testing.assert_allclose(result.inputs, transformed.inputs, rtol=1e-14, atol=1e-14)

    def test_admissible_covariance(self):
        constrained = admissible_rho(np.array([-0.9, -0.5, 0.2, 1., 1.1]))
        np.testing.assert_array_equal(constrained, [-0.5, -0.5, 0.2, 1., 1.])
        for r in constrained:
            covariance = (1-r)*np.eye(3)+r*np.ones((3, 3))
            self.assertGreaterEqual(np.linalg.eigvalsh(covariance).min(), -1e-14)

    def test_reject_invalid_metadata(self):
        for scales in (np.array([[1., 0., 2.]]), np.array([[1., np.nan, 2.]])):
            with self.assertRaises(ValueError):
                invariant_null_features(np.array([1.]), scales, 256)
        with self.assertRaises(ValueError):
            invariant_null_features(np.array([-1.]), np.ones((1, 3)), 256)

    @unittest.skipUnless(os.environ.get("GW_RUN_SYNTHETIC_TRAINING") == "1",
                         "synthetic training fixture is opt-in; not scientifically qualified")
    def test_actual_fit_and_shift(self):
        result = evaluate(2026, (128, 32, 32, 32), synthetic_fixture=True)
        for case in ("test", "shift", "shift_scale_bias"):
            for name in ("analytic_null", "residual_ridge", "residual_mlp"):
                scores = result["cases"][case][name]
                self.assertEqual(scores["rho"]["count"], 32)
                self.assertTrue(np.isfinite(scores["rho"]["rmse"]))
                self.assertTrue(np.isfinite(scores["null_variance_reported_scales"]["rmse"]))
        error = result["cases"]["shift"]["analytic_null"]["rho"]["rmse"]
        self.assertLess(error, 0.15)
