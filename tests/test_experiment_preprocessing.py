"""I test representations and provenance using temporary synthetic images."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.experiment_preprocessing import (preprocess, load_canonical, geometry_image,
                                           contrast_image, read_grayscale)
from src.phase2_pipeline import preprocess_image, AugmentationConfig


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/"synthetic.png"
        Image.fromarray(np.arange(301*101, dtype=np.uint8).reshape(101, 301)).save(self.path)

    def test_g1_exact_baseline_with_and_without_a1(self):
        for shape in [(301,101),(101,301),(224,224),(17,29)]:
            Image.fromarray(np.arange(shape[0]*shape[1], dtype=np.uint8)
                            .reshape(shape[1],shape[0])).save(self.path)
            for aug in [None, "A1"]:
                result = preprocess(self.path, augmentation=aug, seed=42, role="train")
                reference = preprocess_image(self.path, augmentation=AugmentationConfig() if aug else None,
                                             seed=42, role="train")
                np.testing.assert_array_equal(result.pixels, reference)
                self.assertEqual(result.pixels.dtype, np.float32)

    def test_all_geometries_deterministic_shape_and_source_unchanged(self):
        original = self.path.read_bytes()
        for strategy in ["G1", "G2", "G3"]:
            a, b = preprocess(self.path, geometry=strategy), preprocess(self.path, geometry=strategy)
            self.assertEqual(a.pixels.shape, (224,224))
            np.testing.assert_array_equal(a.pixels, b.pixels)
            self.assertTrue(0 <= a.pixels.min() <= a.pixels.max() <= 1)
            self.assertEqual(a.geometry.original, (301,101))
            self.assertEqual(original, self.path.read_bytes())

    def test_geometry_metadata_reconstructs_layout_and_crop(self):
        image = read_grayscale(self.path)
        for strategy in ["G1", "G2", "G3"]:
            output, m, mask = geometry_image(image, strategy)
            scaled = image.resize(m.resized, Image.Resampling.BILINEAR)
            if strategy == "G1":
                recreated = Image.new("L", (224,224), 0); recreated.paste(scaled, m.padding[:2])
                self.assertEqual(m.resized[0]+m.padding[0]+m.padding[2], 224)
                self.assertIn(m.padding[3]-m.padding[1], (0,1))
                self.assertAlmostEqual(m.padding_fraction, mask.mean())
            else:
                recreated = scaled.crop(m.crop)
                self.assertFalse(mask.any())
            self.assertEqual(output.tobytes(), recreated.tobytes())
            self.assertAlmostEqual(m.crop_retention_fraction,
                224**2/np.prod(m.resized) if strategy == "G3" else 1)

    def test_rgb_guard_and_natural_black_not_padding(self):
        Image.new("RGB", (224,224), (0,0,0)).save(self.path)
        result = preprocess(self.path)
        self.assertFalse(result.synthetic_padding.any())
        self.assertFalse(result.augmentation_fill.any())
        self.assertFalse(result.pixels.any())
        Image.new("RGB", (224,224), (1,2,1)).save(self.path)
        with self.assertRaises(ValueError): preprocess(self.path)

    def test_invalid_policy_size_and_canonical_hash_guard(self):
        for kwargs in [{"geometry":"wrong"},{"contrast":"wrong"},{"size":0}]:
            with self.assertRaises(ValueError): preprocess(self.path, **kwargs)
        with self.assertRaises(ValueError):
            load_canonical(self.path.parent, {"filepath":self.path.name,"sha256_hash":"wrong"})
        with self.assertRaises(ValueError):
            load_canonical(self.path.parent, {"filepath":"../outside.png","sha256_hash":"wrong"})

    def test_contrast_called_at_native_resolution_before_geometry(self):
        calls = []
        def contrast(image, *args):
            calls.append(image.size)
            return image.copy()
        with patch("src.experiment_preprocessing.contrast_image", side_effect=contrast):
            result = preprocess(self.path, contrast="C2", geometry="G3")
        self.assertEqual(calls, [(301,101)])
        self.assertEqual(result.pixels.shape,(224,224))

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "OpenCV unavailable; real CLAHE integration deferred")
    def test_real_clahe_repeatability_and_input_preserved(self):
        image = read_grayscale(self.path); original = image.tobytes()
        a, b = contrast_image(image,"C2"), contrast_image(image,"C2")
        self.assertEqual(a.tobytes(), b.tobytes())
        self.assertEqual(a.mode, "L"); self.assertEqual(image.tobytes(), original)
        self.assertNotEqual(a.tobytes(), original)

    def test_clahe_parameter_guard_without_backend(self):
        image = read_grayscale(self.path)
        for kwargs in [{"clip_limit":0},{"clip_limit":float("nan")},{"tile_grid":(0,8)}]:
            with self.assertRaises(ValueError): contrast_image(image,"C2",**kwargs)
        np.testing.assert_array_equal(np.asarray(contrast_image(image,"C1")),np.asarray(image))

    def test_a2_seed_bounds_masks_and_source_preservation(self):
        original = self.path.read_bytes()
        for seed in range(12):
            a = preprocess(self.path, augmentation="A2", seed=seed, role="train")
            b = preprocess(self.path, augmentation="A2", seed=seed, role="train")
            np.testing.assert_array_equal(a.pixels,b.pixels)
            self.assertFalse((a.synthetic_padding & a.augmentation_fill).any())
            p = a.augmentation_parameters
            self.assertTrue(.8 <= p["gamma"] <= 1.2)
            self.assertTrue(.9 <= p["scale"] <= 1.1)
            self.assertLessEqual(abs(p["rotation_degrees"]),5)
            self.assertLessEqual(abs(p["shear_degrees"]),5)
            self.assertLessEqual(max(map(abs,p["translation_pixels"])),.02*224)
            self.assertTrue(np.all(a.pixels[a.augmentation_fill] == 0))
        self.assertEqual(original,self.path.read_bytes())
        self.assertNotEqual(preprocess(self.path,augmentation="A2",seed=0,role="train").pixels.tobytes(),
                            preprocess(self.path,augmentation="A2",seed=1,role="train").pixels.tobytes())

    def test_stochastic_validation_evaluation_rejected_before_io(self):
        for role in ["validation","evaluation"]:
            for augmentation in ["A1","A2"]:
                with self.assertRaises(ValueError):
                    preprocess("does_not_exist",augmentation=augmentation,role=role,seed=1)
        for seed in [None,-1]:
            with self.assertRaises(ValueError): preprocess(self.path,augmentation="A2",role="train",seed=seed)


if __name__ == "__main__": unittest.main()
