"""I test approved A2, consumed-transform auditing, and fold-local locking."""

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

from src.experiment_augmentation import audit_vector, validate_audit_vectors, AUDIT_FIELDS
from src.experiment_preprocessing import preprocess
from src.experiment_training import sample_seed
from experiments.augmentation_ablation import comparison_row, LOCKED

PROJECT = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec('torch') is not None


class AugmentationTests(unittest.TestCase):
    def test_epoch_body_matches_accepted_optimization_and_stopping(self):
        bodies=[]
        for name,function in [('src/experiment_runtime.py','train_internal_epochs'),
                              ('src/experiment_augmentation.py','train_a2_epochs')]:
            fn=next(n for n in ast.parse((PROJECT/name).read_text()).body
                    if isinstance(n,ast.FunctionDef) and n.name==function)
            self.assertIsInstance(fn.body[-1],ast.Try)
            bodies.append(ast.dump(fn.body[-1],include_attributes=False))
        self.assertEqual(*bodies)

    def test_actual_a2_bounds_seed_replay_affine_and_source_preservation(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'synthetic.png'
            Image.fromarray(np.random.default_rng(7).integers(0,256,(107,151),dtype=np.uint8)).save(path)
            before=path.read_bytes(); sha=hashlib.sha256(before).hexdigest()
            for epoch in range(1,31):
                seed=sample_seed(42,1,epoch,sha)
                result=preprocess(path,geometry='G1',contrast='C1',augmentation='A2',role='train',seed=seed)
                vector=audit_vector(result);validate_audit_vectors(vector[None,:])
                repeated=preprocess(path,geometry='G1',contrast='C1',augmentation='A2',role='train',seed=seed)
                np.testing.assert_array_equal(result.pixels,repeated.pixels)
                self.assertEqual(result.augmentation_parameters,repeated.augmentation_parameters)
                inverse=np.array(result.augmentation_parameters['inverse_affine']).reshape(2,3)
                self.assertAlmostEqual(np.linalg.det(inverse[:,:2]),1/result.augmentation_parameters['scale']**2)
            self.assertEqual(path.read_bytes(),before)

    def test_gamma_only_receives_normalized_nonnegative_intensity(self):
        original=np.power
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'synthetic.png';Image.fromarray(np.arange(1200).reshape(30,40).astype(np.uint8)).save(path)
            calls=[]
            def checked(values,gamma):
                self.assertTrue(np.isfinite(values).all());self.assertGreaterEqual(values.min(),0)
                self.assertLessEqual(values.max(),1);self.assertGreaterEqual(gamma,.8);self.assertLessEqual(gamma,1.2)
                calls.append(gamma);return original(values,gamma)
            with patch('src.experiment_preprocessing.np.power',side_effect=checked):
                preprocess(path,augmentation='A2',role='train',seed=42)
            self.assertEqual(len(calls),1)

    def test_stochastic_validation_outer_and_xai_rejected_before_decode(self):
        for role in ['validation','evaluation','xai']:
            with self.assertRaises(ValueError):preprocess('does-not-exist.png',augmentation='A2',role=role,seed=42)

    def test_invalid_audit_vector_refused(self):
        good=np.array([[0,0,0,1,0,1,.1,0,1,.2]],dtype=float)
        validate_audit_vectors(good)
        for column,value in [(0,6),(1,.021),(3,.89),(4,-6),(5,-1),(7,-.01),(8,1.01),(9,float('nan'))]:
            bad=good.copy();bad[0,column]=value
            with self.assertRaises(ValueError):validate_audit_vectors(bad)

    def test_selection_exact_a1_tie_no_minimum_improvement(self):
        def metrics(score):
            return {'validation_metrics':{'macro_f1':score,'balanced_accuracy':.8,
                'per_class':{c:{'recall':.7,'f1':.7} for c in ['NORMAL','BACTERIAL_PNEUMONIA','VIRAL_PNEUMONIA']}}}
        for score,expected in [(.8,'A1'),(.8000000001,'A2'),(.79,'A1')]:
            result=comparison_row(metrics(.8),dict(metrics(score),fold=1,geometry='G3',contrast='C2'))
            self.assertEqual(result['selected_augmentation'],expected)
        self.assertEqual(LOCKED,{1:('G3','C2'),2:('G2','C2'),3:('G2','C1'),4:('G1','C1'),5:('G1','C2')})

    @unittest.skipUnless(HAS_TORCH,'Optional isolated torch dependency')
    def test_consumed_audit_resets_on_epoch_replay_and_does_not_change_pixels(self):
        import torch
        from src.experiment_augmentation import A2Images,AuditedTrainingLoader
        from src.experiment_runtime import EpochOrder,CanonicalImages
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);rows=[]
            for i,label in enumerate(['NORMAL','BACTERIAL_PNEUMONIA','VIRAL_PNEUMONIA']):
                path=root/f'{i}.png';Image.fromarray((np.arange(1500).reshape(30,50)%(201+i)).astype(np.uint8)).save(path)
                rows.append(dict(filepath=path.name,sha256_hash=hashlib.sha256(path.read_bytes()).hexdigest(),target_label=label))
            frame=pd.DataFrame(rows);data=A2Images(root,frame,'train',geometry='G1',contrast='C1')
            loader=torch.utils.data.DataLoader(data,batch_size=2,num_workers=0,sampler=EpochOrder(len(data),'train'))
            wrapped=AuditedTrainingLoader(loader,root/'audit')
            first=list(wrapped);replay=list(wrapped)
            for a,b in zip(first,replay):self.assertTrue(torch.equal(a[0],b[0]))
            record=json.loads((root/'audit/epoch_001_augmentation_audit.json').read_text())
            self.assertEqual(record['samples'],3);self.assertEqual(record['rejected_or_invalid_transformations'],0)
            validation=A2Images(root,frame,'validation',geometry='G1',contrast='C1')
            baseline=CanonicalImages(root,frame,'validation',geometry='G1')
            for i in range(3):self.assertTrue(torch.equal(validation[(1,i)][0],baseline[(1,i)][0]))
            with self.assertRaises(PermissionError):A2Images(root,frame,'evaluation')

    @unittest.skipUnless(HAS_TORCH and importlib.util.find_spec('cv2'),'Isolated torch/OpenCV required')
    def test_validation_c2_exactly_matches_accepted_unaugmented_adapter(self):
        import torch
        from src.experiment_augmentation import A2Images
        from src.experiment_contrast import CLAHEImages
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'x.png';Image.fromarray(np.arange(1500).reshape(30,50).astype(np.uint8)).save(path)
            frame=pd.DataFrame([dict(filepath=path.name,sha256_hash=hashlib.sha256(path.read_bytes()).hexdigest(),target_label='NORMAL')])
            for g in ['G1','G2','G3']:
                a=A2Images(Path(folder),frame,'validation',geometry=g,contrast='C2')[(7,0)]
                b=CLAHEImages(Path(folder),frame,'validation',geometry=g)[(1,0)]
                self.assertTrue(torch.equal(a[0],b[0]))


if __name__=='__main__':unittest.main()
