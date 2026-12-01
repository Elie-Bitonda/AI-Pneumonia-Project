"""I test C2 ordering, exact epoch-core parity, and contrast-only selection."""

import ast
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

from experiments.contrast_ablation import native_statistics, comparison_row, LOCKED_GEOMETRY

PROJECT = Path(__file__).resolve().parents[1]
AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ('torch', 'cv2'))


class ContrastTests(unittest.TestCase):
    def test_native_statistics_known_histogram_and_domain(self):
        values = np.array([[0,255],[0,255]],dtype=np.uint8)
        result = native_statistics(values)
        self.assertEqual(result['mean_intensity'],127.5)
        self.assertEqual(result['intensity_sd'],127.5)
        self.assertEqual(result['histogram_entropy_bits'],1.)
        self.assertEqual(result['p95_minus_p05'],255.)
        with self.assertRaises(ValueError): native_statistics(values.astype(float))

    def test_entire_epoch_body_matches_accepted_geometry_implementation(self):
        def epoch_body(name, function):
            tree = ast.parse((PROJECT/name).read_text())
            fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name==function)
            self.assertIsInstance(fn.body[-1],ast.Try)
            return ast.dump(fn.body[-1],include_attributes=False)
        self.assertEqual(epoch_body('src/experiment_runtime.py','train_internal_epochs'),
                         epoch_body('src/experiment_contrast.py','train_c2_epochs'))

    def test_fold_local_selection_and_exact_c1_tie(self):
        def record(score):
            return {'validation_metrics':{'macro_f1':score,'balanced_accuracy':.8,
                'per_class':{c:{'recall':.7} for c in ['NORMAL','BACTERIAL_PNEUMONIA','VIRAL_PNEUMONIA']}}}
        for score, expected in [(.8,'C1'),(.81,'C2'),(.79,'C1')]:
            c2=dict(record(score),fold=1,geometry='G3')
            row=comparison_row(record(.8),c2)
            self.assertEqual(row['selected_contrast'],expected)
            self.assertAlmostEqual(row['delta_C2_minus_C1'],score-.8)
        self.assertEqual(LOCKED_GEOMETRY,{1:'G3',2:'G2',3:'G2',4:'G1',5:'G1'})

    @unittest.skipUnless(AVAILABLE,'Isolated torch/OpenCV dependencies required')
    def test_c2_native_before_geometry_and_validation_padding_stays_black(self):
        from src.experiment_preprocessing import preprocess, contrast_image
        original=contrast_image
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'synthetic.png'
            Image.fromarray(np.arange(1200,dtype=np.uint32).reshape(30,40).astype(np.uint8)).save(path)
            before=path.read_bytes()
            with patch('src.experiment_preprocessing.contrast_image',wraps=original) as spy:
                result=preprocess(path,geometry='G1',contrast='C2',role='validation')
                self.assertEqual(spy.call_args.args[0].size,(40,30))
            self.assertTrue(np.all(result.pixels[result.synthetic_padding]==0))
            np.testing.assert_array_equal(result.pixels,preprocess(path,geometry='G1',contrast='C2',role='validation').pixels)
            self.assertEqual(path.read_bytes(),before)

    @unittest.skipUnless(AVAILABLE,'Isolated torch/OpenCV dependencies required')
    def test_dataset_routes_c2_with_fixed_parameters_and_train_only_a1(self):
        from src.experiment_contrast import CLAHEImages
        record=pd.DataFrame([dict(filepath='synthetic.png',sha256_hash='hash',target_label='NORMAL')])
        for role in ['train','validation']:
            for geometry in ['G1','G2','G3']:
                data=CLAHEImages(PROJECT,record,role,geometry=geometry)
                with patch('src.experiment_preprocessing.load_canonical') as mocked:
                    mocked.return_value.pixels=np.zeros((224,224),dtype=np.float32)
                    x,y,sha=data[(2,0)]
                    kwargs=mocked.call_args.kwargs
                    self.assertEqual(kwargs['contrast'],'C2');self.assertEqual(kwargs['geometry'],geometry)
                    self.assertEqual(kwargs['clip_limit'],2.0);self.assertEqual(kwargs['tile_grid'],(8,8))
                    self.assertEqual(kwargs['augmentation'],'A1' if role=='train' else None)
                    self.assertEqual(tuple(x.shape),(3,224,224))
        with self.assertRaises(PermissionError): CLAHEImages(PROJECT,record,'evaluation')

    @unittest.skipUnless(AVAILABLE,'Isolated torch/OpenCV dependencies required')
    def test_clahe_thread_setting_does_not_change_transform(self):
        import cv2
        original=cv2.getNumThreads()
        values=np.random.default_rng(42).integers(0,256,(137,211),dtype=np.uint8)
        try:
            cv2.setNumThreads(1);a=cv2.createCLAHE(2.,(8,8)).apply(values)
            cv2.setNumThreads(2);b=cv2.createCLAHE(2.,(8,8)).apply(values)
            np.testing.assert_array_equal(a,b)
        finally:cv2.setNumThreads(original)


if __name__=='__main__':unittest.main()
