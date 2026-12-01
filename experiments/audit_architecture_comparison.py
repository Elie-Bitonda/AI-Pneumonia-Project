"""I verify completed architecture evidence and record the final flat-model interface."""

import json
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np
import pandas as pd
from src.experiment_architecture import ARCHITECTURES, LOCKED_GCA, select_architecture
from src.experiment_training import SavedRoles, LABELS, digest
from src.experiment_runtime import atomic_json

ROOT = PROJECT / "experiments/architecture_comparison_v1"


def verify_metrics(metrics, validation_count):
    counts = np.asarray(metrics["confusion_count"], dtype=int)
    assert counts.shape == (3, 3) and (counts >= 0).all() and counts.sum() == validation_count
    support = counts.sum(axis=1)
    assert (support > 0).all() and metrics["labels"] == list(LABELS)
    recall = np.diag(counts) / support
    precision = np.divide(np.diag(counts), counts.sum(axis=0), out=np.zeros(3), where=counts.sum(axis=0) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(3), where=precision + recall > 0)
    assert np.allclose(counts / support[:, None], metrics["confusion_row_normalized"], atol=1e-14, rtol=0)
    assert abs(f1.mean() - metrics["macro_f1"]) < 1e-14
    assert abs(recall.mean() - metrics["balanced_accuracy"]) < 1e-14
    assert metrics["macro_recall"] == metrics["balanced_accuracy"]
    for i, label in enumerate(LABELS):
        values = metrics["per_class"][label]
        assert values["support"] == support[i]
        assert np.allclose([values["precision"], values["recall"], values["f1"]],
                           [precision[i], recall[i], f1[i]], atol=1e-14, rtol=0)


def main():
    spec = json.loads((ROOT / "prespecified_protocol.json").read_text())
    results = json.loads((ROOT / "candidate_results.json").read_text())
    assert len(results) == 15
    assert {(r["fold"], r["architecture"]) for r in results} == {(f, a) for f in range(1, 6) for a in ARCHITECTURES}
    new = [r for r in results if r["architecture"] != "DenseNet-121"]
    assert len(new) == len({r["run_id"] for r in new}) == 10
    assert [[r["fold"], r["architecture"]] for r in new] == spec["order"]
    assert all(digest(PROJECT / n) == h for n, h in spec["source_sha256"].items())
    assert all(digest(entry["cached_weight_path"]) == entry["weight_sha256"]
               for entry in spec["architecture_metadata"].values())
    roles = SavedRoles(PROJECT)
    locks = pd.read_csv(ROOT / "final_flat_model_lock.csv")
    comparison = pd.read_csv(ROOT / "architecture_comparison.csv")
    selections = pd.read_csv(ROOT / "architecture_selection.csv")
    assert len(locks) == len(selections) == 5 and locks.fold.is_unique and len(comparison) == 15
    secondary, changes, deployment, computational = [], [], [], []
    preprocessing = json.loads((PROJECT / "experiments/configs/staged_protocol.json").read_text())
    for r in results:
        fold, name = r["fold"], r["architecture"]
        assert (r["geometry"], r["contrast"], r["augmentation"]) == LOCKED_GCA[fold]
        assert digest(r["best_checkpoint"]) == r["best_checkpoint_sha256"]
        registry = json.loads((Path(r["directory"]) / "registry.json").read_text())
        assert registry["status"] == "COMPLETED" and not registry["config"].get("outer_access", False)
        history = json.loads((Path(r["directory"]) / "epoch_history.json").read_text())
        assert len(history) == r["epochs_completed"]
        best = max(range(len(history)), key=lambda i: history[i]["validation_metrics"]["macro_f1"])
        assert best + 1 == r["best_epoch"]
        assert r["validation_metrics"] == history[best]["validation_metrics"]
        if name != "DenseNet-121":
            if registry["config"]["source_sha256"] != spec["source_sha256"]:
                bridge = json.loads((ROOT / "epoch1_logging_repair.json").read_text())
                assert r["run_id"] == bridge["original_run_id"]
                assert registry["config"]["source_sha256"] == bridge["original_source_sha256"]
                assert spec["source_sha256"] == bridge["repaired_source_sha256"]
                assert digest(bridge["preserved_LAST_epoch001_path"]) == bridge["preserved_LAST_epoch001_sha256"]
                assert digest(bridge["BEST_epoch001_path"]) == bridge["BEST_epoch001_sha256"]
                assert registry.get("resume_events", [])[0]["from_completed_epoch"] == 1
            assert len(history) <= 25
            maximum, stale = -1., 0
            for e in history:
                score = e["validation_metrics"]["macro_f1"]
                stale = 0 if score > maximum else stale + 1; maximum = max(maximum, score)
                if e["epoch"] < len(history): assert stale < 5
                assert e["learning_rate"] == 1e-4
            assert len(history) == 25 or stale == 5
            assert registry["config"]["initial_model_sha256"] == spec["architecture_metadata"][name]["initial_model_sha256"]
        verify_metrics(r["validation_metrics"], len(roles.records(fold, "validation")))
        dense = spec["DenseNet_references"][str(fold)]["validation_metrics"]
        for label, values in r["validation_metrics"]["per_class"].items():
            secondary.append({"fold": fold, "architecture": name, "target_label": label,
                              "macro_f1": r["validation_metrics"]["macro_f1"],
                              "balanced_accuracy": r["validation_metrics"]["balanced_accuracy"],
                              "macro_recall": r["validation_metrics"]["macro_recall"], **values})
            changes.append({"fold": fold, "architecture": name, "target_label": label,
                            "delta_recall_vs_DenseNet": values["recall"] - dense["per_class"][label]["recall"],
                            "delta_f1_vs_DenseNet": values["f1"] - dense["per_class"][label]["f1"]})
        counts = r["validation_metrics"]["confusion_count"]
        computational.append({"fold": fold, "architecture": name, "parameter_count": r["parameter_count"],
                    "checkpoint_size_bytes": r["checkpoint_size_bytes"],
                    "peak_allocated_bytes": r["peak_allocated_bytes"], "peak_reserved_bytes": r["peak_reserved_bytes"],
                    "training_seconds_unadjusted": r["training_seconds"], "validation_seconds": r["validation_seconds"],
                    "median_epoch_seconds": r["median_epoch_seconds"],
                    "validation_pass_seconds_per_image": r["validation_seconds"] / len(history) / len(roles.records(fold, "validation")),
                    "timing_scope": "validation-pass proxy includes loading, transfer, loss and predictions; not isolated inference latency",
                    "bacterial_as_viral_count": counts[1][2], "viral_as_bacterial_count": counts[2][1]})
    for fold in range(1, 6):
        candidates = [r for r in results if r["fold"] == fold]
        selected = select_architecture({r["architecture"]: r["validation_metrics"]["macro_f1"] for r in candidates})
        chosen = next(r for r in candidates if r["architecture"] == selected)
        lock = locks.loc[locks.fold == fold].iloc[0]
        assert lock.architecture == selected
        assert (lock.geometry, lock.contrast, lock.augmentation) == LOCKED_GCA[fold]
        assert lock.checkpoint_path == chosen["best_checkpoint"] and lock.checkpoint_sha256 == chosen["best_checkpoint_sha256"]
        assert lock.best_epoch == chosen["best_epoch"]
        assert abs(lock.validation_macro_f1 - chosen["validation_metrics"]["macro_f1"]) < 1e-14
        assert lock.weight_enum == chosen["weight_enum"] and lock.image_size == "224x224"
        assert lock.class_order == "|".join(LABELS)
        assert selections.loc[selections.fold == fold].iloc[0].selected_architecture == selected
        assert comparison.loc[(comparison.fold == fold) & comparison.selected_for_fold, "architecture"].tolist() == [selected]
        deployment.append(dict(fold=fold, architecture=selected, **spec["architecture_metadata"][selected],
                geometry=lock.geometry, contrast=lock.contrast, augmentation_training_only=lock.augmentation,
                native_grayscale_definition=preprocessing["grayscale"],
                geometry_definition=preprocessing["geometries"][lock.geometry],
                contrast_definition=preprocessing["contrasts"][lock.contrast],
                training_augmentation_definition=preprocessing["augmentations"][lock.augmentation],
                inference_augmentation=None,
                preprocessing_source_sha256=spec["source_sha256"]["src/experiment_preprocessing.py"],
                preprocessing_order=spec["preprocessing_order"], checkpoint_path=lock.checkpoint_path,
                checkpoint_sha256=lock.checkpoint_sha256, production_package_created=False))
    pd.DataFrame(secondary).to_csv(ROOT / "per_class_validation_metrics.csv", index=False)
    pd.DataFrame(changes).to_csv(ROOT / "per_class_changes_vs_DenseNet.csv", index=False)
    pd.DataFrame(computational).to_csv(ROOT / "computational_characteristics.csv", index=False)
    pd.DataFrame(computational)[["fold", "architecture", "bacterial_as_viral_count", "viral_as_bacterial_count"]].to_csv(
        ROOT / "bacterial_viral_confusion.csv", index=False)
    atomic_json(ROOT / "deployment_metadata.json", deployment)
    before = json.loads((ROOT / "preservation_before.json").read_text())
    changed = [n for n, h in before.items() if not (PROJECT / n).is_file() or digest(PROJECT / n) != h]
    assert not changed, changed
    membership = {}
    for previous in ("geometry_ablation_v1", "contrast_ablation_v1", "augmentation_ablation_v1"):
        prefix = f"experiments/{previous}/"
        expected = {n for n in before if n.startswith(prefix)}
        observed = {p.relative_to(PROJECT).as_posix() for p in (PROJECT / "experiments" / previous).rglob("*") if p.is_file()}
        membership[previous] = observed == expected
    assert all(membership.values()), membership
    raw_snapshot = json.loads((PROJECT / ".venv/tmp/checkpoint2_preservation.json").read_text())["raw"]
    raw_root = PROJECT / "chest_xray"
    raw_changed = [n for n, h in raw_snapshot.items() if not (raw_root / n).is_file() or digest(raw_root / n) != h]
    raw_names = {p.relative_to(raw_root).as_posix() for p in raw_root.rglob("*") if p.is_file()}
    assert not raw_changed and raw_names == set(raw_snapshot)
    report = {"new_fits_completed": len(new), "candidate_rows": len(results), "final_lock_rows": len(locks),
              "official_weight_files_verified": len(spec["architecture_metadata"]),
              "DenseNet_retrained": False, "protected_files_checked": len(before), "protected_files_changed": changed,
              "prior_study_membership_identical": membership, "raw_files_checked": len(raw_snapshot),
              "raw_hash_mismatches": raw_changed, "raw_membership_identical": raw_names == set(raw_snapshot),
              "leakage_checks": roles.checks, "outer_model_access": False, "new_XAI": False,
              "new_epochs_completed": sum(r["epochs_completed"] for r in new),
              "resumed_new_runs": [r["run_id"] for r in new if r["resume_events"]]}
    atomic_json(ROOT / "preservation_audit.json", report)
    print(json.dumps(report, indent=2), flush=True)
    for command in [[sys.executable, "-m", "pip", "check"], ["git", "diff", "--check"]]:
        subprocess.run(command, cwd=PROJECT, check=True)
    status = subprocess.check_output(["git", "status", "--short"], cwd=PROJECT).decode()
    (ROOT / "git_status.txt").write_text(status)
    print(status, flush=True)


if __name__ == "__main__": main()
