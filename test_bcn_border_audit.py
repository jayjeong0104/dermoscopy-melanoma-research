"""Conservative boundary and fitting-evidence regressions."""
import unittest
import numpy as np
from bcn_border_audit import geometry, associations
import pandas as pd


class BorderAuditTests(unittest.TestCase):
    def test_bright_edge_blocks_all_symmetric_trimming(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        image[30:70, 30:70] = 180
        image[0, 0, 0] = 21
        result = geometry(image)
        self.assertFalse(result["changed"])
        self.assertEqual(result["bright_pixels_removed"], 0)

    def test_exact20_is_dark_but21_support_is_preserved(self):
        image = np.full((100, 100, 3), 20, dtype=np.uint8)
        image[20:80, 20:80, 2] = 21
        result = geometry(image)
        self.assertEqual((result["trim_x"], result["trim_y"]), (10, 10))
        self.assertEqual(result["maximum_removed_channel"], 20)
        self.assertEqual(result["bright_pixels_removed"], 0)

    def test_asymmetric_bbox_uses_smallest_margin_and_padding(self):
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        image[8:75, 40:160] = 150
        result = geometry(image)
        self.assertEqual((result["trim_x"], result["trim_y"]), (12, 6))
        self.assertEqual(result["bright_pixels_removed"], 0)

    def test_entirely_dark_image_is_unchanged(self):
        result = geometry(np.zeros((40, 60, 3), dtype=np.uint8))
        self.assertTrue(result["all_dark_fallback"])
        self.assertFalse(result["changed"])

    def test_random_bright_support_cannot_be_removed(self):
        rng = np.random.default_rng(42)
        for height, width in ((31, 47), (100, 200), (1024, 1024)):
            for _ in range(4):
                image = np.zeros((height, width, 3), dtype=np.uint8)
                y = rng.integers(0, height, 10); x = rng.integers(0, width, 10)
                image[y, x] = 21
                result = geometry(image)
                self.assertEqual(result["bright_pixels_removed"], 0)
                self.assertLessEqual(result["trim_x"], np.floor(.1*width))
                self.assertLessEqual(result["trim_y"], np.floor(.1*height))

    def test_non_rgb_or_float_pixels_rejected(self):
        for image in (np.zeros((10,10),dtype=np.uint8),np.zeros((10,10,3),dtype=float)):
            with self.assertRaises(ValueError): geometry(image)


if __name__ == "__main__":
    unittest.main()
