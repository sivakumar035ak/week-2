import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from study_statistics import mean_squared_error, run_gradient_descent, safe_pearson_correlation


class StatisticsAndGradientDescentTests(unittest.TestCase):
    def test_normal_statistics(self):
        study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
        quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88])

        self.assertAlmostEqual(np.mean(study_hours), 2.8125)
        self.assertAlmostEqual(np.median(study_hours), 2.75)
        self.assertAlmostEqual(np.var(study_hours, ddof=0), 1.55859375)
        self.assertGreater(np.std(study_hours, ddof=0), 0)
        self.assertAlmostEqual(np.dot(study_hours, quiz_marks), 1606.0)
        self.assertGreater(np.corrcoef(study_hours, quiz_marks)[0, 1], 0.99)

    def test_outlier_effect(self):
        original = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
        modified = original.copy()
        modified[-1] = 25.0

        self.assertGreater(np.mean(modified), np.mean(original))
        self.assertEqual(np.median(modified), np.median(original))
        self.assertGreater(np.var(modified, ddof=0), np.var(original, ddof=0))

    def test_constant_vector(self):
        constant = np.array([5, 5, 5, 5, 5, 5, 5, 5], dtype=float)
        quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88])

        self.assertEqual(np.std(constant, ddof=0), 0.0)
        self.assertIsNone(safe_pearson_correlation(constant, quiz_marks))

    def test_gradient_descent_convergence_and_instability(self):
        study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
        quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88])

        converged_w, converged_losses, _ = run_gradient_descent(study_hours, quiz_marks, 0.05)
        stable_w, stable_losses, _ = run_gradient_descent(study_hours, quiz_marks, 0.1)

        self.assertLess(mean_squared_error(study_hours, quiz_marks, converged_w), converged_losses[0])
        self.assertLess(mean_squared_error(study_hours, quiz_marks, stable_w), stable_losses[0])
        self.assertTrue(np.isfinite(stable_w))

        unstable_w, unstable_losses, _ = run_gradient_descent(study_hours, quiz_marks, 0.3)
        self.assertEqual(len(unstable_losses), 100)
        self.assertTrue(np.isfinite(unstable_w))


if __name__ == "__main__":
    unittest.main(verbosity=2)
