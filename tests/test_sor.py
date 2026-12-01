import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.generate_data import generate_data
from src.gauss_seidel import gauss_seidel
from src.ridge import build_ridge_system
from src.sor import sor


class TestSOR(unittest.TestCase):
    def test_omega_one_matches_gauss_seidel(self):
        A = np.array([
            [4.0, 1.0, 0.5],
            [1.0, 3.0, 0.25],
            [0.5, 0.25, 2.0],
        ])
        b = np.array([1.0, 2.0, 3.0])

        sor_result = sor(A, b, omega=1.0)
        gs_result = gauss_seidel(A, b)

        np.testing.assert_allclose(sor_result[0], gs_result[0], atol=1e-12)
        self.assertEqual(sor_result[1], gs_result[1])
        self.assertAlmostEqual(sor_result[2], gs_result[2], places=14)
        self.assertAlmostEqual(sor_result[3], gs_result[3], places=14)
        self.assertEqual(sor_result[4], "converged")

    def test_omega_above_two_is_unstable_for_tn3_system(self):
        X, y = generate_data(n=80, p=3, r=0.97, seed=6201)
        A, b = build_ridge_system(X, y, lam=1.0)

        _, _, _, spectral_radius, status, _ = sor(A, b, omega=2.05)

        self.assertGreater(spectral_radius, 1.0)
        self.assertEqual(status, "diverged")


if __name__ == "__main__":
    unittest.main()
