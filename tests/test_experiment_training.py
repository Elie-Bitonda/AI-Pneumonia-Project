"""I test frozen partitions, validation-only selection, and benchmark gates."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.experiment_training import (SavedRoles, ARCHITECTURES, ValidationCandidate,
    select_candidate, CheckpointSelector, training_weights, require_image_predictors,
    sample_seed, benchmark, validate_training_decisions, pneumonia_records, SAVED_FILES)

PROJECT = Path(__file__).resolve().parents[1]


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.roles = SavedRoles(PROJECT)

    def test_all_saved_role_guards_without_regeneration(self):
        with patch("src.phase2_grouping.make_partitions", side_effect=AssertionError("No regeneration")):
            roles = SavedRoles(PROJECT)
        self.assertTrue(all(roles.checks.values()))
        for fold in range(1,6):
            train, val = roles.records(fold,"train"), roles.records(fold,"validation")
            self.assertFalse(set(train.sha256_hash) & set(val.sha256_hash))
            self.assertEqual(set(train.columns),{"filepath","sha256_hash","target_label"})
            with self.assertRaises(PermissionError): roles.records(fold,"evaluation")
        with self.assertRaises(ValueError): roles.records(0,"train")

    def test_pinned_assignment_tampering_fails_before_load(self):
        with patch("src.experiment_training.digest",return_value="changed"):
            with self.assertRaises(ValueError): SavedRoles(PROJECT)

    def test_predictor_allowlist(self):
        require_image_predictors()
        for name in ["target_label","filepath","filename","sha256_hash","original_split",
                     "base_relation_group","leakage_control_group","patient_id_if_parseable","width"]:
            with self.assertRaises(ValueError): require_image_predictors(["pixels",name])

    def test_train_only_weights_change_with_active_counts(self):
        self.assertEqual(training_weights(["a","a","b"],("a","b")),{"a":.75,"b":1.5})
        train = self.roles.records(1,"train")
        weights = training_weights(train.target_label)
        for label in weights:
            self.assertAlmostEqual(weights[label],len(train)/(3*(train.target_label==label).sum()))
        self.assertNotEqual(training_weights(["a","b"],("a","b")),training_weights(["a","a","b"],("a","b")))
        with self.assertRaises(ValueError): training_weights(["a"],("a","b"))

    def test_hierarchical_stage2_subset_retains_records(self):
        frame = self.roles.records(1,"train")
        sub = pneumonia_records(frame)
        self.assertNotIn("NORMAL",set(sub.target_label))
        self.assertTrue(set(sub.sha256_hash) <= set(frame.sha256_hash))
        self.assertEqual(len(sub),int((frame.target_label!="NORMAL").sum()))

    def test_validation_only_ties_fixed_architecture_order(self):
        candidates = [ValidationCandidate(n,.7,1) for n in reversed(ARCHITECTURES)]
        self.assertEqual(select_candidate(candidates,list(ARCHITECTURES)).name,"DenseNet-121")
        for role in ["train","evaluation"]:
            with self.assertRaises(ValueError):
                select_candidate([ValidationCandidate("G1",.9,1,role)],["G1","G2","G3"])
        for names in [["G1","G2","G3"],["C1","C2"],["A1","A2"]]:
            self.assertEqual(select_candidate([ValidationCandidate(n,.5,1) for n in names[::-1]],names).name,names[0])

    def test_earlier_checkpoint_tie_and_early_stopping(self):
        selector = CheckpointSelector(patience=2)
        self.assertEqual(selector.update(.7,1),(True,False))
        self.assertEqual(selector.update(.7,2),(False,False))
        self.assertEqual(selector.update(.6,3),(False,True))
        self.assertEqual(selector.best.epoch,1)
        with self.assertRaises(ValueError): selector.update(.9,4,"evaluation")
        with self.assertRaises(ValueError): selector.update(.9,3)

    def test_protocol_and_seeds(self):
        protocol=json.loads((PROJECT/"experiments/configs/staged_protocol.json").read_text())
        self.assertEqual(protocol["ties"]["architecture"],list(ARCHITECTURES))
        self.assertTrue(all(v is None for v in protocol["training_decisions"].values()))
        self.assertEqual(protocol["maximum_epochs"],25)
        self.assertEqual(protocol["early_stopping_patience"],5)
        a=sample_seed(42,1,1,"hash")
        self.assertEqual(a,sample_seed(42,1,1,"hash"))
        self.assertNotEqual(a,sample_seed(42,1,2,"hash"))
        for filename in SAVED_FILES:
            self.assertEqual(hashlib.sha256((PROJECT/filename).read_bytes()).hexdigest(),protocol["baseline_sha256"][filename])

    def test_benchmark_cannot_start_without_authorization_and_decisions(self):
        with patch.dict("sys.modules",{"torch":None}):
            with self.assertRaises(PermissionError): benchmark(PROJECT)
            with self.assertRaises(ValueError): benchmark(PROJECT,authorized=True,epochs=2)
            with self.assertRaises(ValueError): benchmark(PROJECT,authorized=True,decisions={})
        with self.assertRaises(ValueError): validate_training_decisions({})

    def test_explicit_benchmark_decisions_and_untrusted_weights_fail_closed(self):
        decisions = {"optimizer":"AdamW", "learning_rate":1e-4, "weight_decay":1e-4,
                     "scheduler":"none", "batch_size":8, "fine_tuning":"full",
                     "workers":0, "precision":"fp32"}
        self.assertEqual(validate_training_decisions(decisions), decisions)
        for update in [{"learning_rate":0},{"weight_decay":float("nan")},
                       {"batch_size":0},{"fine_tuning":"undecided"}]:
            with self.assertRaises(ValueError): validate_training_decisions(dict(decisions,**update))
        with tempfile.TemporaryDirectory() as folder:
            weights = Path(folder)/"not_pretrained.pth"
            weights.write_bytes(b"synthetic not pretrained weights")
            with patch.dict("sys.modules",{"torch":None}):
                with self.assertRaises(ValueError):
                    benchmark(PROJECT,authorized=True,decisions=decisions,weights_path=weights)

    def test_benchmark_cli_rejects_grid_outer_access_and_missing_decisions(self):
        from experiments.run_experiments import parser
        import contextlib
        import io
        with contextlib.redirect_stderr(io.StringIO()):
            for arguments in [["full-grid"],["outer-evaluation"],["benchmark","--fold","1"]]:
                with self.assertRaises(SystemExit): parser().parse_args(arguments)


if __name__ == "__main__": unittest.main()
