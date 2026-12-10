"""Regression checks for the muscular arc and the protected pulmonary sleeve."""

import unittest
import numpy as np
from auditar_techo_central import muscle_arc
from techo_central import verify_material


class RoofTests(unittest.TestCase):
    def test_echogenic_wall_and_open_inlet(self):
        yy, xx = np.indices((100, 100))
        r = np.hypot(yy - 48, xx - 51)
        tissue = np.zeros(r.shape, np.uint8)
        tissue[r < 28] = 10
        tissue[r < 25] = 9
        tissue[(yy > 66) & (xx < 42) & (r < 29) & (r >= 25)] = 38
        gray = np.where(tissue == 10, 134, 35).astype(np.uint8)
        strong, _ = muscle_arc(gray, tissue, 0.65)
        self.assertGreater(strong["ostio_excluido_mm"], 0)
        self.assertEqual(strong["tramo_tenue_max_mm"], 0)
        weak, _ = muscle_arc(np.full_like(gray, 35), tissue, 0.65)
        self.assertGreater(weak["tramo_tenue_max_mm"], 5)

    def test_all_four_veins_must_still_join_the_main_body(self):
        before = np.zeros((22, 22, 22), np.uint8)
        before[4:16, 4:16, 4:16] = 33
        for k, code in enumerate((12, 13, 14, 15)):
            before[6 + 2 * k, 6:9, 16:20] = code
        self.assertEqual(verify_material(before, before)["14"], [3, 3])
        after = before.copy()
        after[10, 6:9, 16] = 3
        with self.assertRaises(ValueError):
            verify_material(before, after)


if __name__ == "__main__":
    unittest.main()
