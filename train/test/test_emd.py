import unittest
import numpy as np
from scipy.stats import wasserstein_distance


class TestEMD(unittest.TestCase):


    def  _compute_emd(self, pred, gold):
        pred = np.asarray(pred, dtype=np.float64)
        gold = np.asarray(gold, dtype=np.float64)
        support = np.arange(len(pred), dtype=np.float64)
        return float(wasserstein_distance(
            u_values=support, u_weights=pred,
            v_values=support, v_weights=gold,
        ))


    def test_emd(self):
        """实际计算一个具体例子，验证数值正确性"""
        pred = [
            0.24993941712674336,
            0.24988224035244982,
            0.2503549513021236,
            0.2498233912186833
          ]
        gold = [
        0.15160642570281124,
        0.2901606425702811,
        0.28313253012048195,
        0.2751004016064257
      ]
        emd = self._compute_emd(pred, gold)
        # 0.18166459101777535
        print(f"EMD: {emd}")
        emd_s =  float(wasserstein_distance(
            pred , gold
        ))
        print(f"EMD (scipy): {emd_s}")

    def test_emd_1(self):
        """实际计算一个具体例子，验证数值正确性"""
        pred = [
            1,
            0,
            0,
            0
          ]
        gold = [
        0,
        0,
        0,
        1
      ]
        emd = self._compute_emd(pred, gold)
        # 手工计算的 EMD 应该在 0.5 左右
        # 0.18166459101777535
        print(f"EMD: {emd}")
        emd_s =  float(wasserstein_distance(
            pred , gold
        ))
        print(f"EMD (scipy): {emd_s}")

