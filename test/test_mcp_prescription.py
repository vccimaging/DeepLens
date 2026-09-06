"""Checks for the JSON boundary before loading DeepLens optical objects."""

import copy
import json
import unittest

from deeplens_mcp.prescription import MAX_PRESCRIPTION_BYTES, validate_prescription


class PrescriptionValidationTests(unittest.TestCase):
    """Exercise normalization, input bounds, and native-loader conventions."""

    def setUp(self):
        self.data = {
            "r_sensor": 3,
            "sensor_res": [2000, 2000],
            "surfaces": [
                {"type": "Spheric", "r": 4, "roc": 20, "d_next": 5, "mat2": "N-BK7"},
                {"type": "Spheric", "r": 4, "roc": -20, "d_next": 20, "mat2": "air"},
            ],
        }

    def test_normalization_preserves_native_precedence(self):
        self.data.update({"(sensor_size)": [99, 99], "(d_sensor)": 25, "fnum": 2})
        self.data["surfaces"][0].update({"c": 77, "(d)": 0, "pos_xy": [0, 0]})
        parsed = validate_prescription(json.dumps(self.data).encode())
        self.assertEqual(parsed["surfaces"][0]["c"], 0.05)
        self.assertNotIn("(sensor_size)", parsed)
        self.assertNotIn("(d)", parsed["surfaces"][0])

    def test_legacy_plane_sensor_and_aspheric_coefficients(self):
        self.data.pop("r_sensor")
        self.data.update({"(sensor_size)": [6, 4], "sensor_res": [600, 400]})
        self.data["surfaces"][0].update(
            {"type": "Aspheric", "k": -1, "ai": [0.01, 0.02], "ai2": 0.01}
        )
        self.data["surfaces"][1] = {
            "type": "Plane",
            "l": 4,
            "d_next": 20,
            "mat2": "1.5/60",
        }
        parsed = validate_prescription(json.dumps(self.data).encode())
        self.assertEqual(parsed["sensor_size"], [6, 4])
        self.assertEqual(parsed["surfaces"][1]["r"], 4)
        self.assertTrue(parsed["surfaces"][0]["use_ai2"])
        self.assertEqual(parsed["surfaces"][0]["ai"], [0.01, 0.02])

    def test_legacy_nondiffracting_aperture(self):
        self.data["surfaces"].insert(
            0, {"type": "Aperture", "r": 3, "d_next": 0, "diffraction": False}
        )
        parsed = validate_prescription(json.dumps(self.data).encode())
        self.assertNotIn("diffraction", parsed["surfaces"][0])
        self.data["surfaces"][0]["diffraction"] = True
        with self.assertRaises(ValueError):
            validate_prescription(json.dumps(self.data).encode())

    def test_invalid_shapes_controls_numbers_and_bounds(self):
        invalid_root = [
            {"surfaces": []},
            {"surfaces": self.data["surfaces"] * 33},
            {"sensor_res": [True, 2000]},
            {"sensor_res": [8193, 2]},
            {"sensor_size": [20, 4]},
            {"r_sensor": 0},
            {"r_sensor": float("nan")},
            {"r_sensor": "3"},
            {"primary_wvln": [0.55]},
            {"primary_wvln": 0.1},
            {"wvln_rgb": [[0.6], [0.5], [0.4]]},
            {"obj_depth": 0},
            {"enpd": -1},
            {"unrecognized": {"nested": "payload"}},
        ]
        invalid_surface = [
            {"type": "ThinLens"},
            {"device": "cuda"},
            {"r": 0},
            {"d_next": -1},
            {"d_next": [1]},
            {"c": float("inf")},
            {"roc": 1e-320},
            {"mat2": {"path": "private-file"}},
            {"mat2": "1.5/0"},
            {"mat2": "nan/50"},
            {"is_aperture": "true"},
            {"is_square": True},
            {"pos_xy": [1, 0]},
            {"vec_local": [0, 1, 0]},
            {"type": "Aspheric", "k": 0, "ai": [0] * 17},
            {"type": "Aspheric", "k": 0, "ai": [[0]]},
        ]
        for patch in invalid_root:
            with self.subTest(root=patch):
                data = copy.deepcopy(self.data)
                data.update(patch)
                with self.assertRaises(ValueError):
                    validate_prescription(json.dumps(data).encode())
        for patch in invalid_surface:
            with self.subTest(surface=patch):
                data = copy.deepcopy(self.data)
                data["surfaces"][0].update(patch)
                with self.assertRaises(ValueError):
                    validate_prescription(json.dumps(data).encode())

    def test_json_errors_do_not_expose_contents(self):
        for raw in (
            b"private-file",
            b'{"surfaces": [], "surfaces": []}',
            b"[" * 2000,
            b" " * (MAX_PRESCRIPTION_BYTES + 1),
            b"\xff",
        ):
            with self.subTest(size=len(raw)):
                with self.assertRaises(ValueError) as error:
                    validate_prescription(raw)
                self.assertNotIn("private-file", str(error.exception))


if __name__ == "__main__":
    unittest.main()
