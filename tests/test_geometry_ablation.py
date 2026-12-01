"""I test geometry routing and the frozen scientific selection contract."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from experiments.geometry_ablation import geometry_details, sample_records, GEOMETRIES
from src.experiment_preprocessing import geometry_image


class GeometryAblationTests(unittest.TestCase):
    def test_geometry_statistics_match_actual_transform(self):
        for w, h in [(311, 170), (170, 311), (224, 224), (101, 200), (2000, 673)]:
            source = Image.fromarray(np.arange(w*h, dtype=np.uint32).reshape(h, w).astype(np.uint8))
            for g in GEOMETRIES:
                _, actual, padding = geometry_image(source, g)
                expected = geometry_details(w, h, g)
                self.assertEqual(actual.resized, (expected['resized_width'], expected['resized_height']))
                self.assertEqual(actual.padding, tuple(expected['padding_'+s] for s in ['left','top','right','bottom']))
                self.assertEqual(actual.crop, tuple(expected['crop_'+s] for s in ['left','top','right','bottom']))
                self.assertAlmostEqual(float(padding.mean()), expected['padding_fraction'])
                self.assertAlmostEqual(actual.crop_retention_fraction, expected['crop_retention_fraction'])

    def test_sample_rule_is_class_stratified_and_order_independent(self):
        import pandas as pd
        frame = pd.DataFrame([dict(target_label=c, sha256_hash=f'{i:03d}') for c in
                              ['NORMAL','BACTERIAL_PNEUMONIA','VIRAL_PNEUMONIA'] for i in [5,1,3]])
        a = sample_records(frame)
        b = sample_records(frame.sample(frac=1, random_state=9))
        self.assertEqual(a.to_dict('records'), b.to_dict('records'))
        self.assertEqual(a.groupby('target_label').size().tolist(), [2,2,2])

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'Optional isolated torch dependency')
    def test_dataset_routes_all_geometries_and_keeps_outer_guard(self):
        from unittest.mock import patch
        from src.experiment_runtime import CanonicalImages
        import pandas as pd
        record = pd.DataFrame([dict(filepath='synthetic.png', sha256_hash='hash', target_label='NORMAL')])
        for g in GEOMETRIES:
            data = CanonicalImages(Path('.'), record, 'train', geometry=g)
            with patch('src.experiment_preprocessing.load_canonical') as mocked:
                mocked.return_value.pixels = np.zeros((224,224),dtype=np.float32)
                x, y, sha = data[(2,0)]
                self.assertEqual(mocked.call_args.kwargs['geometry'],g)
                self.assertEqual(mocked.call_args.kwargs['augmentation'],'A1')
                self.assertEqual(tuple(x.shape),(3,224,224))
            with self.assertRaises(PermissionError): CanonicalImages(Path('.'), record, 'evaluation', geometry=g)


if __name__ == '__main__':
    unittest.main()
