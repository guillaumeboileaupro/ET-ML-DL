# SPDX-License-Identifier: GPL-3.0-only
import os
import unittest
import numpy as np

from et_ml_dl.correlation_learning import evaluate, simulate_network_dataset


class NetworkLearningTests(unittest.TestCase):
    def test_independent_repeatable_realizations(self):
        a,b = np.random.SeedSequence(8).spawn(2)
        first,second,repeat = (simulate_network_dataset(16,s) for s in (a,b,a))
        self.assertEqual(first.features.shape,(16,6))
        self.assertEqual(first.targets.shape,(16,))
        np.testing.assert_array_equal(first.features,repeat.features)
        self.assertTrue(set(first.identifiers).isdisjoint(second.identifiers))
        self.assertTrue(np.all(np.isfinite(first.features)))

    @unittest.skipUnless(os.environ.get("GW_RUN_SYNTHETIC_TRAINING") == "1",
                         "synthetic training fixture is opt-in; not scientifically qualified")
    def test_actual_fit_and_evaluation(self):
        result = evaluate(2026,(128,32,32), synthetic_fixture=True)
        for model in ("ridge","mlp"):
            metrics = result[model]["test"]
            self.assertEqual(metrics["count"],32)
            self.assertTrue(np.isfinite(metrics["rmse"]))
            self.assertLess(metrics["rmse"],0.5)
