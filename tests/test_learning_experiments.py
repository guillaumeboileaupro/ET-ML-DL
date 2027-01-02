# SPDX-License-Identifier: GPL-3.0-only
import json
import os
import unittest

from et_ml_dl import signal_learning, transient_learning


@unittest.skipUnless(os.environ.get("GW_RUN_SYNTHETIC_TRAINING") == "1",
                     "synthetic training fixture is opt-in; not scientifically qualified")
class LearningExperimentTests(unittest.TestCase):
    def test_small_runs(self):
        for module, size in ((transient_learning, (200, 300, 150)), (signal_learning, (150, 200, 100))):
            with self.subTest(module=module.__name__):
                result = module.evaluate(3, size, synthetic_fixture=True)
                json.dumps(result, allow_nan=False)
                self.assertEqual(result["qualification"], "numerical fixture")
                self.assertEqual([k for k, c in result["reference_checks"].items() if not c["passed"]], [])


if __name__ == "__main__":
    unittest.main()
