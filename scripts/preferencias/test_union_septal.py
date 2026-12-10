import unittest

try:
    import numpy as np
    from scipy import ndimage as ndi
    from techo_posterior import apply_delta, delta
    from union_septal import MATERIALS, pullback, return_flow
except ImportError:
    np = None


@unittest.skipIf(np is None, "Se requieren las dependencias de captura 3D")
class SeptalMaterialTest(unittest.TestCase):
    def test_local_motion_has_a_return_path_and_fixed_collar(self):
        grid = np.indices((29, 31, 33), dtype=np.float32)
        z, y, x = grid
        inside = (x > 4) & (x < 28) & (y > 4) & (y < 26) & (z > 4) & (z < 24)
        gate = np.minimum(ndi.distance_transform_edt(inside) / 5, 1)
        vectors = (np.ones_like(x), .3 * np.sin(z / 8), -.5 * np.cos(x / 7))
        v = return_flow(vectors, gate, (y - 15) / 3, (x - 16) / 3, np.eye(3), 1)
        divergence = sum(np.gradient(v[i], axis=i) for i in range(3))
        self.assertLess(np.max(np.abs(divergence)), 1e-5)
        moved = pullback(grid, v) - grid
        self.assertGreater(np.max(np.abs(moved)), .2)
        self.assertEqual(np.count_nonzero(moved[:, :3]), 0)

    def test_shared_wall_edits_require_explicit_material_set(self):
        old = np.array([0, 3, 4, 33, 34, 7], dtype=np.uint8)
        new = np.array([3, 4, 34, 33, 4, 7], dtype=np.uint8)
        packed = delta(old, new)
        self.assertTrue(np.array_equal(apply_delta(old, packed, MATERIALS), new))
        with self.assertRaises(ValueError):
            apply_delta(old, packed)
        bad = new.copy()
        bad[-1] = 33
        with self.assertRaises(ValueError):
            apply_delta(old, delta(old, bad), MATERIALS)
