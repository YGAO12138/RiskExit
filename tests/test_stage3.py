"""Conditional calibration must exclude early exits and non-genuine face targets."""

import unittest

import numpy as np

from scripts.calibrate_stage3 import calibrate_deferred, deferred_to_stage3


class Stage3Tests(unittest.TestCase):
    def test_stage2_deferral(self):
        keep = deferred_to_stage3(
            np.array([1, 1, 0, 0]),
            np.array([0.2, 0.5, 0.1, 0.1]),
            np.array([0.9, 0.1, 0.5, 0.2]),
            0.5,
            0.5,
        )
        np.testing.assert_array_equal(keep, [False, True, True, False])

    def test_auth_ties_and_live_eligibility(self):
        auth, face = calibrate_deferred(
            label=np.array([1, 1, 0, 0, 0, 0]),
            pred3=np.array([0, 0, 0, 0, 1, 0]),
            auth3=np.array([0.6, 0.7, 0.6, 0.1, 0.1, 0.2]),
            face3=np.array([0.1, 0.2, 0.3, 0.8, 0.7, 0.2]),
            true_risk=np.array([np.nan, np.nan, 0.8, 0.6, 0.7, 0.1]),
            train_q90=0.6,
        )
        self.assertEqual(auth["selected_tau3_auth"], 0.6)
        self.assertEqual(auth["spoof_to_live_recall"], 1.0)
        self.assertEqual(face["eligible_samples"], 2)
        self.assertEqual(face["selected_tau3_face"], 0.8)
        self.assertEqual(face["high_risk_recall"], 1.0)

    def test_no_high_risk_genuine_rows_fails_closed(self):
        with self.assertRaisesRegex(RuntimeError, "No high-risk"):
            calibrate_deferred(
                label=np.array([1, 0]),
                pred3=np.array([0, 0]),
                auth3=np.array([0.7, 0.2]),
                face3=np.array([0.1, 0.2]),
                true_risk=np.array([np.nan, 0.1]),
                train_q90=0.6,
            )

    def test_no_spoof_errors_cannot_calibrate(self):
        with self.assertRaisesRegex(RuntimeError, "no Spoof"):
            calibrate_deferred(
                label=np.array([1, 0]),
                pred3=np.array([1, 0]),
                auth3=np.array([0.7, 0.2]),
                face3=np.array([0.1, 0.2]),
                true_risk=np.array([np.nan, 0.8]),
                train_q90=0.6,
            )
