"""I test epoch-boundary recovery with synthetic models, never outer images."""

import copy
import importlib.util
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.experiment_runtime import (atomic_checkpoint, EpochRecovery, RunRegistry,
                                    fingerprint, EpochOrder, CanonicalImages, saved_loaders,
                                    train_internal_epochs)

HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "Optional isolated experiment torch dependency")
class RecoveryTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = dict(fold=1, stage="ENGINEERING_SYNTHETIC", architecture="linear",
                           geometry="G1", contrast="C1", augmentation="A1", seed=42,
                           class_weights={"a": 1., "b": 1.}, precision="fp32",
                           maximum_epochs=25, patience=5, batch_size=8,
                           optimizer="AdamW", learning_rate=1e-4, weight_decay=1e-4,
                           scheduler="none", fine_tuning="full", workers=0,
                           image_size=[224, 224], baseline_sha256={"synthetic": "test"},
                           pretrained_weights_sha256="synthetic-initialization")
        self.env = {"fingerprint": "synthetic-test-environment"}

    def objects(self):
        model = self.torch.nn.Sequential(self.torch.nn.Linear(3, 4),
                                        self.torch.nn.Dropout(.2), self.torch.nn.Linear(4, 2))
        optimizer = self.torch.optim.AdamW(model.parameters(), lr=1e-4)
        return model, optimizer

    def step(self, model, optimizer):
        x = self.torch.randn(8, 3) + random.random() + float(np.random.random())
        optimizer.zero_grad()
        model(x).square().mean().backward()
        optimizer.step()

    def recovery(self, config=None):
        return EpochRecovery(self.root, config or self.config, self.env)

    def test_atomic_failure_preserves_previous_checkpoint_and_cleans_temp(self):
        p = self.root / "LAST.pt"
        atomic_checkpoint(p, {"config_fingerprint": "first", "value": 1})
        initial = p.read_bytes()
        with patch("src.experiment_runtime.os.replace", side_effect=OSError("simulated interruption")):
            with self.assertRaises(OSError):
                atomic_checkpoint(p, {"config_fingerprint": "second", "value": 2})
        self.assertEqual(p.read_bytes(), initial)
        self.assertFalse(list(self.root.glob("*.tmp")))
        with patch("torch.save", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                atomic_checkpoint(p, {"config_fingerprint": "third"})
        self.assertEqual(p.read_bytes(), initial)

    def test_last_resume_optimizer_rng_and_early_stop_match_uninterrupted(self):
        random.seed(42); np.random.seed(42); self.torch.manual_seed(42)
        model, optimizer = self.objects()
        run = self.recovery(); run.start()
        self.step(model, optimizer)
        run.save_epoch(model, optimizer, None, 1, .7)
        self.step(model, optimizer)
        run.save_epoch(model, optimizer, None, 2, .7)
        self.assertEqual(run.best_epoch, 1)
        self.assertEqual(run.bad_epochs, 1)
        self.step(model, optimizer)
        expected = copy.deepcopy(model.state_dict())
        expected_optimizer = copy.deepcopy(optimizer.state_dict())
        expected_random = (random.random(), np.random.random(), self.torch.rand(3))
        resumed = self.recovery()
        new_model, new_optimizer = self.objects()
        next_epoch = resumed.resume(new_model, new_optimizer)
        self.assertEqual(next_epoch, 3)
        self.assertEqual(resumed.registry.run_id, run.registry.run_id)
        self.assertEqual(resumed.bad_epochs, 1)
        self.assertEqual(resumed.best_epoch, 1)
        self.step(new_model, new_optimizer)
        for name, value in expected.items():
            self.assertTrue(self.torch.equal(value, new_model.state_dict()[name]))
        self.assertEqual(new_optimizer.param_groups[0]["lr"], 1e-4)
        for key, values in expected_optimizer["state"].items():
            for name, value in values.items():
                self.assertTrue(self.torch.equal(value, new_optimizer.state_dict()["state"][key][name]))
        actual = (random.random(), np.random.random(), self.torch.rand(3))
        self.assertEqual(actual[:2], expected_random[:2])
        self.assertTrue(self.torch.equal(actual[2], expected_random[2]))

    def test_fingerprint_mismatch_refused_before_model_mutation(self):
        model, optimizer = self.objects(); run = self.recovery(); run.start()
        run.save_epoch(model, optimizer, None, 1, .7)
        changed = dict(self.config, batch_size=4)
        other = self.recovery(changed)
        original = copy.deepcopy(model.state_dict())
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            other.resume(model, optimizer, checkpoint=run.registry.directory / "LAST.pt")
        for k, v in original.items():
            self.assertTrue(self.torch.equal(v, model.state_dict()[k]))

    def test_scaler_state_round_trip(self):
        config = dict(self.config, precision="amp")
        model, optimizer = self.objects()
        scaler = self.torch.amp.GradScaler("cpu", init_scale=128., growth_interval=3)
        optimizer.zero_grad()
        scaler.scale(model(self.torch.randn(8, 3)).square().mean()).backward()
        scaler.step(optimizer); scaler.update()
        expected = copy.deepcopy(scaler.state_dict())
        run = self.recovery(config); run.start(); run.save_epoch(model, optimizer, scaler, 1, .6)
        new_scaler = self.torch.amp.GradScaler("cpu", init_scale=1.)
        resumed = self.recovery(config)
        resumed.resume(model, optimizer, new_scaler)
        self.assertEqual(new_scaler.state_dict(), expected)

    def test_registry_transitions_and_terminal_refusal(self):
        registry = RunRegistry(self.root, self.config, self.env)
        original = registry.run_id
        registry.transition("RUNNING"); registry.transition("INTERRUPTED")
        second = RunRegistry(self.root, self.config, self.env)
        self.assertEqual(second.run_id, original)
        second.transition("RUNNING"); second.transition("COMPLETED")
        with self.assertRaises(ValueError): second.transition("RUNNING")
        self.assertIsNotNone(second.record["start_time"])

    def test_failed_registry_and_environment_mismatch(self):
        model, optimizer = self.objects(); run = self.recovery(); run.start()
        run.save_epoch(model, optimizer, None, 1, .4)
        other = EpochRecovery(self.root, self.config, {"fingerprint": "different"})
        with self.assertRaisesRegex(ValueError, "environment"):
            other.resume(model, optimizer)
        run.registry.transition("FAILED")
        with self.assertRaises(ValueError): self.recovery().resume(model, optimizer)

    def test_failed_last_commit_recovers_previous_best_pointer(self):
        model, optimizer = self.objects(); run = self.recovery(); run.start()
        run.save_epoch(model, optimizer, None, 1, .4)
        original_replace = __import__("os").replace
        def crash_last(src, dst):
            if Path(dst).name == "LAST.pt": raise OSError("power loss before LAST commit")
            return original_replace(src, dst)
        with patch("src.experiment_runtime.os.replace", side_effect=crash_last):
            with self.assertRaises(OSError): run.save_epoch(model, optimizer, None, 2, .9)
        recovered = self.recovery(); self.assertEqual(recovered.resume(model, optimizer), 2)
        self.assertEqual(recovered.best, .4)
        self.assertEqual(recovered.best_epoch, 1)

    def test_epoch_order_survives_new_loader_and_updates_epoch(self):
        first = EpochOrder(100, "train"); repeat = EpochOrder(100, "train")
        self.assertEqual(list(first), list(repeat))
        first.epoch = repeat.epoch = 2
        self.assertEqual(list(first), list(repeat))
        self.assertNotEqual([i for e, i in first], [i for e, i in EpochOrder(100, "train")])
        validation = EpochOrder(10, "validation")
        self.assertEqual([i for e, i in validation], list(range(10)))

    def test_persistent_workers_receive_epoch_and_replay_exact_pixels(self):
        import hashlib
        import pandas as pd
        from PIL import Image
        from src.experiment_runtime import shutdown_loaders
        raw = self.root / "chest_xray"; raw.mkdir()
        records = []
        labels = ["NORMAL", "BACTERIAL_PNEUMONIA", "VIRAL_PNEUMONIA"]
        for i, label in enumerate(labels):
            path = raw / f"synthetic_{i}.png"
            Image.fromarray((np.arange(1200).reshape(30, 40) % (200+i)).astype(np.uint8)).save(path)
            records.append(dict(filepath=path.name, sha256_hash=hashlib.sha256(path.read_bytes()).hexdigest(), target_label=label))
        class SyntheticRoles:
            project = self.root
            checks = {"synthetic_guard": True}
            def records(self, fold, role):
                if role not in {"train", "validation"}: raise PermissionError()
                return pd.DataFrame(records)
        loaders = saved_loaders(SyntheticRoles(), workers=2)
        reference = saved_loaders(SyntheticRoles(), workers=0)
        try:
            epochs = []
            for epoch in [1, 2, 1]:
                outputs = []
                for pair in [loaders, reference]:
                    pair["train"].sampler.epoch = epoch
                    x, y, hashes = next(iter(pair["train"]))
                    outputs.append((x.clone(), tuple(hashes)))
                self.assertTrue(self.torch.equal(outputs[0][0], outputs[1][0]))
                self.assertEqual(outputs[0][1], outputs[1][1])
                epochs.append(outputs[0])
            self.assertTrue(self.torch.equal(epochs[0][0], epochs[2][0]))
            self.assertFalse(self.torch.equal(epochs[0][0], epochs[1][0]))
        finally:
            shutdown_loaders(loaders); shutdown_loaders(reference)

    def test_outer_role_rejected_before_image_access(self):
        with self.assertRaises(PermissionError): CanonicalImages(self.root, None, "evaluation")
        with self.assertRaises(ValueError): self.recovery(dict(self.config, outer_access=True))
        with self.assertRaises(PermissionError):
            train_internal_epochs(None, None, None, {}, None)
        with self.assertRaises(PermissionError):
            train_internal_epochs(None, None, None, {"evaluation": None}, None, authorized=True)

    def test_early_stopping_counter_restores_until_patience(self):
        model, optimizer = self.objects(); run = self.recovery(); run.start()
        run.save_epoch(model, optimizer, None, 1, .7)
        run.save_epoch(model, optimizer, None, 2, .7)
        resumed = self.recovery(); resumed.resume(model, optimizer)
        for epoch in range(3, 7):
            _, stop = resumed.save_epoch(model, optimizer, None, epoch, .6)
            self.assertEqual(stop, epoch == 6)
        self.assertEqual(resumed.best_epoch, 1)
        self.assertEqual(resumed.bad_epochs, 5)

    @unittest.skipUnless(__import__("torch").cuda.is_available() if HAS_TORCH else False, "CUDA required")
    def test_cuda_rng_state_restoration(self):
        from src.experiment_runtime import rng_state, restore_rng
        self.torch.cuda.manual_seed_all(42)
        state = rng_state(); expected = self.torch.rand(8, device="cuda")
        restore_rng(state)
        self.assertTrue(self.torch.equal(expected, self.torch.rand(8, device="cuda")))

    @unittest.skipUnless(__import__("torch").cuda.is_available() if HAS_TORCH else False, "CUDA required")
    def test_cuda_optimizer_and_scaler_restore(self):
        config = dict(self.config, precision="amp")
        model, optimizer = self.objects(); model.cuda()
        scaler = self.torch.amp.GradScaler("cuda", init_scale=128.)
        optimizer.zero_grad()
        with self.torch.autocast("cuda", dtype=self.torch.float16):
            loss = model(self.torch.randn(8, 3, device="cuda")).square().mean()
        scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
        expected = copy.deepcopy(scaler.state_dict())
        run = self.recovery(config); run.start(); run.save_epoch(model, optimizer, scaler, 1, .5)
        new_model, new_optimizer = self.objects(); new_model.cuda()
        new_scaler = self.torch.amp.GradScaler("cuda", init_scale=1.)
        self.recovery(config).resume(new_model, new_optimizer, new_scaler)
        self.assertEqual(new_scaler.state_dict(), expected)
        for k, state in optimizer.state_dict()["state"].items():
            for name, value in state.items():
                self.assertTrue(self.torch.equal(value.cpu(), new_optimizer.state_dict()["state"][k][name].cpu()))


if __name__ == "__main__":
    unittest.main()
