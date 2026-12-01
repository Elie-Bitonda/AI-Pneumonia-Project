"""I test attribution regions independently of pretrained model downloads."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from src.experiment_preprocessing import preprocess
from src.experiment_xai import border_mask, region_attribution, shortcut_regions, hirescam


class XAITests(unittest.TestCase):
    def test_border_geometry(self):
        mask=border_mask((20,30),2)
        self.assertEqual(mask.sum(),600-16*26)
        self.assertFalse(mask[2:-2,2:-2].any())
        for width in [0,-1,11]:
            with self.assertRaises(ValueError): border_mask((20,30),width)

    def test_mass_area_adjustment_and_undefined_cases(self):
        mask=np.array([[True,False],[False,False]])
        result=region_attribution([[2,1],[-1,1]],mask)
        self.assertEqual(result["mass_fraction"],.5)
        self.assertEqual(result["area_adjusted_concentration"],2)
        self.assertIsNone(region_attribution(np.zeros((2,2)),mask)["mass_fraction"])
        self.assertIsNone(region_attribution(np.ones((2,2)),np.zeros((2,2),bool))["mass_fraction"])
        with self.assertRaises(ValueError): region_attribution([[float("nan")]],np.ones((1,1),bool))
        with self.assertRaises(ValueError): region_attribution([[1]],[[1]])

    def test_natural_black_and_separate_transformed_regions(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"black.png";Image.new("L",(224,224),0).save(path)
            a=preprocess(path)
            self.assertIsNone(shortcut_regions(a,np.ones((224,224)))["synthetic_padding"]["mass_fraction"])
            Image.new("L",(300,100),0).save(path)
            a=preprocess(path,augmentation="A2",role="train",seed=42)
            result=shortcut_regions(a,np.ones((224,224)))
            self.assertGreater(result["synthetic_padding"]["area_fraction"],0)
            self.assertGreater(result["augmentation_fill"]["area_fraction"],0)
            self.assertFalse((a.synthetic_padding & a.augmentation_fill).any())

    def test_outer_xai_rejected_before_import(self):
        with self.assertRaises(PermissionError): hirescam(None,None,None,0,role="evaluation")

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("pytorch_grad_cam"),
                         "Torch/grad-cam unavailable; real HiResCAM integration deferred")
    def test_hirescam_tiny_untrained_network_no_download(self):
        import torch
        model=torch.nn.Sequential(torch.nn.Conv2d(3,4,3,padding=1),torch.nn.ReLU(),
                                  torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten(),torch.nn.Linear(4,3))
        model.train()
        result=hirescam(model,model[0],torch.rand(1,3,16,16),0)
        self.assertEqual(result.shape,(1,16,16));self.assertTrue(np.isfinite(result).all())
        self.assertTrue(model.training)


if __name__ == "__main__": unittest.main()
