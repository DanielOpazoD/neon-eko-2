"""A vein can still touch blood in a pocket after losing its connection to the chamber."""

import unittest

try:
    import numpy as np
    from superficies_ai import verify_junctions
except ModuleNotFoundError as err:
    if err.name not in ("numpy", "scipy"):
        raise
    np = None


@unittest.skipIf(np is None, "La comprobación 3D requiere NumPy y SciPy.")
class NativeInletTest(unittest.TestCase):
    def setUp(self):
        self.native = np.full((20, 20, 24), 3, dtype=np.uint8)
        self.native[3:16, 3:16, 2:12] = 33
        self.native[8:11, 8:11, 12:20] = 33
        self.native[8:11, 8:11, 20:22] = 12

    def test_the_ostium_must_reach_the_main_connected_blood_pool(self):
        candidate = self.native.copy()
        candidate[8:11, 8:11, 15] = 3
        self.assertTrue(
            np.array_equal(candidate[:, :, 19:22], self.native[:, :, 19:22])
        )
        with self.assertRaisesRegex(ValueError, "conexión"):
            verify_junctions(self.native, candidate)

    def test_rounding_an_unrelated_corner_preserves_the_inlet(self):
        candidate = self.native.copy()
        candidate[3:5, 3:5, 2:4] = 3
        verify_junctions(self.native, candidate)


if __name__ == "__main__":
    unittest.main()
