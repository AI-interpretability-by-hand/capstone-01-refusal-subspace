"""Independent checks for the reference implementation or a student submission."""
import unittest
import numpy as np
from numpy.testing import assert_allclose
try:
    import solution as lab
except ModuleNotFoundError as exc:
    if exc.name != "solution":
        raise
    import starter as lab


class Checks(unittest.TestCase):
    def test_data(self):
        x = lab.load()
        self.assertTrue(np.isfinite(x).all())
        assert_allclose(x, lab.generate(), rtol=1.e-9, atol=1.e-10)

    def test_matched(self):
        x = lab.load()
        train = x[x[:,1]==0]
        self.assertFalse(set(train[:,0]) & set(x[x[:,1]==1,0]))
        d = lab.contrasts(train)
        self.assertEqual(d.shape, (2,4))
        assert_allclose(d, lab.contrasts(train[::-1]), atol=1.e-11)
        shifted = train.copy()
        shifted[:,4:] += shifted[:,:1]
        assert_allclose(d, lab.contrasts(shifted), atol=1.e-10)

    def test_rank_deficiency(self):
        P = lab.projector(np.array([[1.,2.,0.],[2.,4.,0.]]))
        assert_allclose(P, [[.2,.4,0.],[.4,.8,0.],[0.,0.,0.]])
        assert_allclose(P @ P, P)
        assert_allclose(lab.projector(np.zeros((2,3))), np.zeros((3,3)))

    def test_subspace_invariance(self):
        d = np.array([[3.,1.,0.],[1.,0.,1.]])
        P = lab.projector(d)
        assert_allclose(P.T, P)
        assert_allclose(P, lab.projector(np.array([[2,1],[1,3]]) @ d))
        assert_allclose(d @ P, d, atol=1.e-10)

    def test_threshold(self):
        table = lab.run(lab.load())
        self.assertGreater(table["scores"]["two"]["accuracy"], .95)
        self.assertGreater(table["calibrated_pooled"]["accuracy"], .95)
        self.assertGreater(table["calibrated_pooled"]["false_refusal"], 0)
        self.assertAlmostEqual(table["scores"]["pooled"]["missed_single"], 50/96)


if __name__ == "__main__":
    unittest.main(verbosity=2)
