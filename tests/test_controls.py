"""sbev.controls: phi definition and the exclusion gap (amendment section 5). Pure numpy."""
import unittest

import numpy as np

from sbev.controls import phi_stats


class Phi(unittest.TestCase):
    def test_follows_better_and_worse(self):
        e_c = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
        e_r = np.array([3.0, 3.0, 3.0, 3.0, 3.0])
        e_f = np.array([1.0, 3.0, 2.0, 0.5, 4.0])           # better, worse, midway, below both, above both
        s = phi_stats(e_c, e_r, e_f)
        np.testing.assert_allclose(s["phi"], [0.0, 1.0, 0.5, 0.0, 1.0])
        np.testing.assert_array_equal(s["above"], [0, 0, 0, 0, 1])
        self.assertEqual(s["keep"].sum(), 5)

    def test_gap_excludes(self):
        s = phi_stats(np.array([1.0, 1.0]), np.array([1.1, 2.0]), np.array([5.0, 2.0]))
        np.testing.assert_array_equal(s["keep"], [0, 1])
        self.assertEqual(s["phi"][0], 0.0)            # excluded frames contribute nothing to num or den
        self.assertEqual(s["above"][0], 0.0)

    def test_symmetric_in_c_and_r(self):
        a = phi_stats(np.array([1.0]), np.array([3.0]), np.array([2.5]))
        b = phi_stats(np.array([3.0]), np.array([1.0]), np.array([2.5]))
        self.assertEqual(a["phi"][0], b["phi"][0])


if __name__ == "__main__":
    unittest.main()
