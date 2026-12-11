import unittest
import numpy as np
from measured_flight_model import first_entry

class FirstContactTests(unittest.TestCase):
    def test_straight_entry(self):
        p=np.array([[0.,0.,0.],[0.,0.,10.]])
        s=np.array([[[-5.,0.,5.],[5.,0.,5.]]])
        t,j=first_entry(p,1.,s,.1);self.assertAlmostEqual(t,.49);self.assertEqual(j,0)
    def test_first_member_order(self):
        p=np.array([[0.,0.,0.],[0.,0.,10.]])
        s=np.array([[[-5.,0.,5.],[5.,0.,5.]],[[-5.,0.,4.],[5.,0.,4.]]])
        t,j=first_entry(p,1.,s,.1);self.assertAlmostEqual(t,.39);self.assertEqual(j,1)
    def test_finite_endpoint_nonhit(self):
        p=np.array([[9.,0.,0.],[9.,0.,10.]])
        s=np.array([[[-5.,0.,5.],[5.,0.,5.]]]);t,j=first_entry(p,1.,s,.1);self.assertEqual(j,-1)
    def test_subdivision(self):
        p=np.c_[np.zeros(101),np.zeros(101),np.linspace(0,10,101)]
        s=np.array([[[-5.,0.,5.],[5.,0.,5.]]]);t,j=first_entry(p,.01,s,.1);self.assertAlmostEqual(t,.49)
    def test_rotation(self):
        from scipy.spatial.transform import Rotation
        R=Rotation.from_rotvec([.2,.3,.5]).as_matrix();p=np.array([[0.,0.,0.],[0.,0.,10.]])@R.T
        s=np.array([[[-5.,0.,5.],[5.,0.,5.]]])@R.T;t,j=first_entry(p,1.,s,.1);self.assertAlmostEqual(t,.49)

if __name__=='__main__':unittest.main()
