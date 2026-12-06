import unittest
import numpy as np
from metrics import dice_score

class DiceTests(unittest.TestCase):
    def test_empty_and_overlap(self):
        self.assertEqual(dice_score([0,0],[0,0]),1.)
        self.assertEqual(dice_score([1,0],[0,0]),0.)
        self.assertEqual(dice_score([0,0],[1,0]),0.)
        self.assertEqual(dice_score([1,0],[1,0]),1.)
        self.assertAlmostEqual(dice_score([1,1,0],[0,1,1]),.5)
    def test_shapes(self):
        with self.assertRaises(ValueError):dice_score(np.zeros((2,2)),np.zeros((4,)))

if __name__=='__main__':unittest.main()
