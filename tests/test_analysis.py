# -*- coding: utf-8 -*-
"""analysis.py 的单元测试。需要 pandas / numpy。"""
import importlib.util
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("analysis", ROOT / "analysis.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)


class TestCreditAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = A.load()
        cls.d = A.clean(cls.raw)

    def test_shape_and_default_rate(self):
        self.assertEqual(self.raw.shape, (30000, 25))
        self.assertAlmostEqual(float(self.raw[A.TARGET].mean()), 0.2212, places=4)

    def test_clean_category_values(self):
        self.assertTrue(set(self.d["EDUCATION"]).issubset({1, 2, 3, 4}))
        self.assertTrue(set(self.d["MARRIAGE"]).issubset({1, 2, 3}))

    def test_derived_columns(self):
        self.assertTrue(self.d["delinq_months"].between(0, 6).all())
        self.assertIn("3+", set(self.d["pay0_group"]))
        self.assertTrue(self.d["utilization"].notna().all())

    def test_default_rate_table(self):
        t = A.default_rate_table(self.d, "pay0_group", order=["-2", "-1", "0", "1", "2", "3+"])
        self.assertEqual(len(t), 6)
        self.assertTrue((t["mean"] > 0).all())
        self.assertEqual(int(t["count"].sum()), len(self.d))

    def test_decile_table(self):
        prob = np.linspace(0.95, 0.05, 100)
        y = (prob > 0.5).astype(int)
        t = A.decile_table(y, prob)
        self.assertEqual(len(t), 10)
        self.assertEqual(int(t["count"].sum()), 100)
        self.assertEqual(int(t["bad"].sum()), int(y.sum()))
        self.assertAlmostEqual(float(t["capture"].iloc[-1]), 100.0, places=1)
        self.assertGreaterEqual(float(t["bad_rate"].iloc[0]), float(t["bad_rate"].iloc[-1]))


if __name__ == "__main__":
    unittest.main()
