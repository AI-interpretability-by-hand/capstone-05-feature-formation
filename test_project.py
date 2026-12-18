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

    def test_update(self):
        data=lab.load()[:24]
        x,y=data[:,1:-1],data[:,-1]
        p=lab.init(3)
        before=[a.copy() for a in p]
        updated=lab.step(x,y,p,lr=.1)
        eps=1.e-6
        def loss():
            return .5*np.mean((lab.forward(x,p)[1]-y)**2)
        for a,old,b in zip(p,before,updated):
            assert_allclose(a,old)
            for idx in np.ndindex(a.shape):
                a[idx]=old[idx]+eps
                pos=loss()
                a[idx]=old[idx]-eps
                neg=loss()
                a[idx]=old[idx]
                self.assertAlmostEqual(b[idx],old[idx]-.1*(pos-neg)/(2*eps),places=7)

    def test_probe_intercept_and_holdout(self):
        h=np.array([[0.],[1.],[2.]])
        train=np.array([0.,2.,4.])
        test=np.array([[2.],[8.]])
        assert_allclose(lab.probe(h,train,test,penalty=2.),[3.,9.])
        assert_allclose(lab.probe(h+17,train,test+17,penalty=2.),[3.,9.])

    def test_rerun(self):
        t=lab.trajectory(lab.load(),3)
        self.assertEqual([x["step"] for x in t],list(lab.STEPS))
        self.assertAlmostEqual(t[0]["net"], t[0]["frozen"])
        self.assertLess(t[-1]["net"], .05)
        self.assertGreater(t[-1]["frozen"],.7)
        self.assertLess(t[5]["probe"], t[5]["net"])
        self.assertEqual(t,lab.trajectory(lab.load(),3))


if __name__ == "__main__":
    unittest.main(verbosity=2)
