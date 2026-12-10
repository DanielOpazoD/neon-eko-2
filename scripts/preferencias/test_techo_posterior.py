"""Regression checks on the previous geometry and the off-axis roof measurement."""

import base64
import unittest

try:
    import numpy as np
    from auditar_techo import roof_to_base
    from techo_posterior import apply_delta, delta
except ModuleNotFoundError as err:
    if err.name not in ("numpy", "scipy", "PIL", "matplotlib"):
        raise
    np = None


@unittest.skipIf(np is None, "Estas pruebas requieren las dependencias de captura.")
class PosteriorVaultTests(unittest.TestCase):
    def test_native_septum_survives_sparse_round_trip(self):
        original = np.zeros((7, 8, 12), dtype=np.uint8)
        original[:, 2, :] = 4
        candidate = original.copy()
        candidate[0, 0, 0] = 33
        candidate[6, 7, 11] = 3
        np.testing.assert_array_equal(
            apply_delta(original, delta(original, candidate)), candidate
        )
        candidate[4, 2, 4] = 3
        with self.assertRaises(ValueError):
            apply_delta(original, delta(original, candidate))

    def test_corrupt_table_cannot_relabel_other_material(self):
        for data in (bytes([0, 33]), bytes([1, 7]), bytes([128]), bytes([1])):
            with self.subTest(data=data), self.assertRaises(ValueError):
                apply_delta(np.zeros(2, dtype=np.uint8), base64.b64encode(data))

    def test_equal_body_widths_do_not_hide_a_triangular_roof(self):
        body = np.full((50, 50), True)
        wedge = body.copy()
        for y in range(20, 50):
            wedge[y, 49 - (y - 20) :] = False
        self.assertEqual(roof_to_base(body), 1)
        self.assertLess(roof_to_base(wedge), 0.7)
        self.assertIsNone(roof_to_base(np.zeros_like(body)))
