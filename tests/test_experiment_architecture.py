"""I test official architecture adapters, immutable preprocessing and safe recovery."""

import ast
import hashlib
import json
import importlib.util
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

from src.experiment_architecture import (ARCHITECTURES, LOCKED_GCA, MEAN, STD, official_spec,
    verify_weight_file, replace_head, ArchitectureImages, verified_class_weights,
    select_architecture, train_architecture_epochs, image_contract)
from src.experiment_training import LABELS, training_weights

PROJECT = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec("torch") is not None


class ArchitectureLogicTests(unittest.TestCase):
    def test_epoch_history_writer_dependency_is_bound(self):
        from src.experiment_runtime import atomic_json
        self.assertIs(train_architecture_epochs.__globals__["atomic_json"], atomic_json)

    def test_input_contract_survives_exact_json_round_trip(self):
        contract = image_contract()
        self.assertEqual(json.loads(json.dumps(contract)), contract)
        self.assertEqual(contract["class_order"], list(LABELS))

    def test_epoch_body_preserves_accepted_optimization_stopping_and_recovery(self):
        blocks = []
        for file, name in [("src/experiment_runtime.py", "train_internal_epochs"),
                           ("src/experiment_architecture.py", "train_architecture_epochs")]:
            function = next(n for n in ast.parse((PROJECT / file).read_text()).body
                            if isinstance(n, ast.FunctionDef) and n.name == name)
            blocks.append(ast.dump(function.body[-1], include_attributes=False))
        self.assertEqual(*blocks)

    def test_selection_uses_only_macro_f1_and_prespecified_exact_ties(self):
        for scores, selected in [([.8, .8, .8], ARCHITECTURES[0]),
                                  ([.7, .8, .8], ARCHITECTURES[1]),
                                  ([.8, .8, .80000000001], ARCHITECTURES[2])]:
            self.assertEqual(select_architecture(dict(zip(reversed(ARCHITECTURES), reversed(scores)))), selected)
        for scores in [{}, dict(zip(ARCHITECTURES, [.8, float("nan"), .9]))]:
            with self.assertRaises(ValueError): select_architecture(scores)

    def test_class_weights_reuse_only_actual_training_membership(self):
        labels = [LABELS[0], LABELS[1], LABELS[1], LABELS[2], LABELS[2], LABELS[2]]
        calls = []
        def records(fold, role):
            calls.append((fold, role)); return pd.DataFrame({"target_label": labels})
        roles = types.SimpleNamespace(records=records)
        expected = training_weights(labels)
        self.assertEqual(verified_class_weights(roles, 2, expected), expected)
        with self.assertRaises(ValueError): verified_class_weights(roles, 2, dict.fromkeys(LABELS, 1.))
        self.assertEqual(calls, [(2, "train"), (2, "train")])


@unittest.skipUnless(HAS_TORCH, "Optional isolated experiment torch dependency")
class ArchitectureTensorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(1)

    def check_head(self, name):
        import torch
        from torchvision import models
        spec = official_spec(name)
        model = getattr(models, spec["builder"])(weights=None)
        trunk = {k: v.data_ptr() for k, v in model.named_parameters() if not k.startswith(spec["head"] + ".")}
        retained = model.classifier[0] if name != "DenseNet-121" else None
        replace_head(model, name)
        for k, v in model.named_parameters():
            if k in trunk: self.assertEqual(v.data_ptr(), trunk[k])
        if retained is not None: self.assertIs(model.classifier[0], retained)
        with torch.no_grad(): output = model.eval()(torch.ones(2, 3, 224, 224))
        self.assertEqual(tuple(output.shape), (2, 3))
        self.assertTrue(torch.isfinite(output).all())

    def test_efficientnet_replaces_only_final_linear_and_outputs_three_logits(self):
        self.check_head("EfficientNet-B0")

    def test_convnext_preserves_norm_flatten_and_outputs_three_logits(self):
        self.check_head("ConvNeXt-Tiny")

    def test_official_enum_identity_normalization_and_weight_hash_guard(self):
        from torchvision import models
        for name, enumeration in zip(ARCHITECTURES, [models.DenseNet121_Weights,
                                    models.EfficientNet_B0_Weights, models.ConvNeXt_Tiny_Weights]):
            spec = official_spec(name)
            self.assertEqual(spec["url"], enumeration.IMAGENET1K_V1.url)
            self.assertTrue(spec["weight_enum"].endswith(".IMAGENET1K_V1"))
            self.assertEqual(tuple(spec["mean"]), MEAN); self.assertEqual(tuple(spec["std"]), STD)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / official_spec("EfficientNet-B0")["url"].rsplit("/", 1)[1]
            path.write_bytes(b"not official weights")
            with self.assertRaises(ValueError): verify_weight_file("EfficientNet-B0", path)
        with self.assertRaises(ValueError): official_spec("unapproved model")

    def test_no_second_resize_crop_and_exact_locked_normalization_all_folds(self):
        import torch
        from src.experiment_preprocessing import load_canonical
        from src.phase2_pipeline import pretrained_representation
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic.png"
            Image.fromarray(np.random.default_rng(8).integers(0, 256, (139, 311), dtype=np.uint8)).save(path)
            before = path.read_bytes()
            records = pd.DataFrame([dict(filepath=path.name, sha256_hash=hashlib.sha256(before).hexdigest(), target_label=LABELS[0])])
            with patch("torchvision.transforms._presets.ImageClassification.forward", side_effect=AssertionError("Default resize/crop forbidden")):
                for fold, (g, c, a) in LOCKED_GCA.items():
                    data = ArchitectureImages(folder, records, "validation", fold, g, c, a)
                    first = data[(1, 0)][0]; second = data[(9, 0)][0]
                    reference = load_canonical(folder, records.iloc[0], geometry=g, contrast=c, role="validation")
                    expected = pretrained_representation(reference.pixels, published_mean=MEAN, published_std=STD)
                    self.assertTrue(torch.equal(first, torch.from_numpy(expected)))
                    self.assertTrue(torch.equal(first, second))
                    self.assertEqual(first.dtype, torch.float32); self.assertEqual(tuple(first.shape), (3,224,224))
            self.assertEqual(path.read_bytes(), before)

    def test_training_reuses_accepted_a1_and_a2_pixels_with_same_seed(self):
        import torch
        from src.experiment_contrast import CLAHEImages
        from src.experiment_augmentation import A2Images
        from src.experiment_runtime import CanonicalImages
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic.png"
            Image.fromarray(np.random.default_rng(9).integers(0, 256, (73, 121), dtype=np.uint8)).save(path)
            records = pd.DataFrame([dict(filepath=path.name,sha256_hash=hashlib.sha256(path.read_bytes()).hexdigest(),target_label=LABELS[1])])
            for fold,(g,c,a) in LOCKED_GCA.items():
                data=ArchitectureImages(folder,records,"train",fold,g,c,a)
                if a=="A2": reference=A2Images(folder,records,"train",fold=fold,geometry=g,contrast=c)
                else: reference=(CLAHEImages if c=="C2" else CanonicalImages)(folder,records,"train",fold=fold,geometry=g)
                self.assertTrue(torch.equal(data[(3,0)][0],reference[(3,0)][0]))

    def test_outer_access_and_changed_gca_refused_before_image_loading(self):
        for role in ["outer", "evaluation", "xai"]:
            with self.assertRaises(PermissionError): ArchitectureImages("missing", pd.DataFrame(), role, 1, "G3", "C2", "A1")
        with self.assertRaises(ValueError): ArchitectureImages("missing", pd.DataFrame(), "train", 1, "G1", "C2", "A1")
        with self.assertRaises(PermissionError): train_architecture_epochs(None,None,None,{},None)

    def test_architecture_recovery_preserves_identity_optimizer_and_best_tie(self):
        import torch
        from experiments.architecture_comparison import ArchitectureRecovery
        config=dict(fold=1,stage="ENGINEERING_SYNTHETIC",architecture="EfficientNet-B0",geometry="G3",contrast="C2",augmentation="A1",seed=42,
                    class_weights=dict.fromkeys(LABELS,1.),precision="fp32",maximum_epochs=25,patience=5,batch_size=8,
                    optimizer="AdamW",learning_rate=1e-4,weight_decay=1e-4,scheduler="none",fine_tuning="full",workers=4,
                    image_size=[224,224],baseline_sha256={},pretrained_weights_sha256="synthetic")
        with tempfile.TemporaryDirectory() as folder:
            model=torch.nn.Linear(3,3); optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
            run=ArchitectureRecovery(folder,config,{"fingerprint":"synthetic"});run.start()
            model(torch.ones(8,3)).square().mean().backward();optimizer.step()
            run.save_epoch(model,optimizer,None,1,.8);run.save_epoch(model,optimizer,None,2,.8)
            replacement=torch.nn.Linear(3,3); new_optimizer=torch.optim.AdamW(replacement.parameters(),lr=1e-4,weight_decay=1e-4)
            resumed=ArchitectureRecovery(folder,config,{"fingerprint":"synthetic"})
            self.assertEqual(resumed.resume(replacement,new_optimizer),3)
            self.assertEqual(resumed.registry.run_id,run.registry.run_id);self.assertEqual(resumed.best_epoch,1)
            self.assertEqual(resumed.bad_epochs,1);self.assertTrue(new_optimizer.state_dict()["state"])
            for key,value in model.state_dict().items():self.assertTrue(torch.equal(value,replacement.state_dict()[key]))

    def test_source_only_logging_repair_preserves_identity_and_rejects_recipe_change(self):
        from experiments.architecture_comparison import existing_run_config
        from src.experiment_runtime import fingerprint
        original={"fold":1,"architecture":"EfficientNet-B0","learning_rate":1e-4,"source_sha256":{"module":"before"}}
        expected=dict(original,source_sha256={"module":"after"})
        run_id=fingerprint(original)
        bridge={"original_run_id":run_id,"original_config_fingerprint":run_id,
                "original_source_sha256":original["source_sha256"],"repaired_source_sha256":expected["source_sha256"]}
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/run_id).mkdir()
            (root/run_id/'registry.json').write_text(json.dumps({"run_id":run_id,"config":original}))
            (root/'bridge.json').write_text(json.dumps(bridge))
            self.assertEqual(existing_run_config(expected,root,root/'bridge.json'),original)
            with self.assertRaises(ValueError):existing_run_config(dict(expected,learning_rate=.001),root,root/'bridge.json')


if __name__ == "__main__": unittest.main()
