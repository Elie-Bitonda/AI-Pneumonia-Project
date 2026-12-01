"""I verify the five-fit augmentation result and final fold-local preprocessing lock."""

import json
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import pandas as pd
import numpy as np
from src.experiment_training import SavedRoles, digest
from src.experiment_runtime import atomic_json
from src.experiment_augmentation import AUDIT_FIELDS
from experiments.augmentation_ablation import comparison_row, LOCKED


def aggregate_audits(audits):
    samples = sum(a["samples"] for a in audits)
    filled = sum(a["images_with_affine_fill"] for a in audits)
    return {"consumed_training_transformations": samples,
            "rejected_or_invalid_transformations": sum(a["rejected_or_invalid_transformations"] for a in audits),
            "images_with_affine_fill": filled, "percent_with_affine_fill": 100 * filled / samples,
            "mean_affine_fill_fraction": sum(a["mean_affine_fill_fraction"] * a["samples"] for a in audits) / samples,
            "ranges": {field: {"minimum": min(a["ranges"][field]["minimum"] for a in audits),
                                "maximum": max(a["ranges"][field]["maximum"] for a in audits)} for field in AUDIT_FIELDS},
            "scope": "actual consumed training batches in LAST-committed epochs; panel audited separately",
            "fill_mask": "nearest-neighbor support provenance; fractional bilinear edge mixture not estimated"}


def main():
    root = PROJECT / "experiments/augmentation_ablation_v1"
    spec = json.loads((root / "prespecified_protocol.json").read_text())
    runs = json.loads((root / "completed_A2_runs.json").read_text())
    assert len(runs) == 5 and len({r["run_id"] for r in runs}) == 5
    assert [r["fold"] for r in runs] == [1, 2, 3, 4, 5]
    source_changed = [n for n, h in spec["source_sha256"].items() if digest(PROJECT / n) != h]
    assert not source_changed, source_changed
    roles = SavedRoles(PROJECT)
    locks = pd.read_csv(root / "final_preprocessing_lock.csv")
    assert len(locks) == 5 and locks.fold.is_unique
    comparisons, secondary, changes, metric_pairs, all_audits, audit_rows, history_rows = [], [], [], [], [], [], []
    for run in runs:
        fold = run["fold"]; directory = Path(run["directory"])
        assert (run["geometry"], run["contrast"]) == LOCKED[fold] and run["augmentation"] == "A2"
        registry = json.loads((directory / "registry.json").read_text())
        assert registry["status"] == "COMPLETED"
        history = json.loads((directory / "epoch_history.json").read_text())
        assert len(history) == run["epochs_completed"] <= 25
        best = max(range(len(history)), key=lambda i: history[i]["validation_metrics"]["macro_f1"])
        assert best + 1 == run["best_epoch"]
        score, stale = -1., 0
        committed = json.loads((directory / "committed_augmentation_audits.json").read_text())
        assert len(committed) == len(history)
        for e, audit in zip(history, committed):
            current = e["validation_metrics"]["macro_f1"]
            stale = 0 if current > score else stale + 1; score = max(score, current)
            if e["epoch"] < len(history): assert stale < 5
            assert e["learning_rate"] == 1e-4
            assert audit["epoch"] == e["epoch"] and audit["samples"] == len(roles.records(fold, "train"))
            assert audit["rejected_or_invalid_transformations"] == 0
            history_rows.append(dict(fold=fold, **e))
        assert len(history) == 25 or stale == 5
        overall = aggregate_audits(committed); all_audits.extend(committed)
        atomic_json(directory / "augmentation_audit_summary.json", overall)
        for field, values in overall["ranges"].items():
            audit_rows.append(dict(fold=fold, field=field, **values))
        a1 = spec["A1_references"][str(fold)]
        assert digest(a1["best_checkpoint"]) == a1["best_checkpoint_sha256"]
        assert digest(run["best_checkpoint"]) == run["best_checkpoint_sha256"]
        assert run["initial_model_sha256"] == a1["initial_model_sha256"]
        row = comparison_row(a1, run)
        assert row == json.loads((root / f"fold{fold}_augmentation_selection_locked.json").read_text())
        comparisons.append(row)
        chosen = run if row["selected_augmentation"] == "A2" else a1
        lock = locks.loc[locks.fold == fold].iloc[0]
        assert (lock.geometry, lock.contrast, lock.augmentation) == (*LOCKED[fold], row["selected_augmentation"])
        assert lock.checkpoint_path == chosen["best_checkpoint"]
        assert lock.checkpoint_sha256 == digest(lock.checkpoint_path) == chosen["best_checkpoint_sha256"]
        assert lock.best_epoch == chosen["best_epoch"]
        assert abs(lock.validation_macro_f1 - chosen["validation_metrics"]["macro_f1"]) < 1e-14
        metric_pairs.append({"fold": fold, "geometry": run["geometry"], "contrast": run["contrast"],
                             "A1": a1["validation_metrics"], "A2": run["validation_metrics"]})
        for label in a1["validation_metrics"]["per_class"]:
            first, second = a1["validation_metrics"]["per_class"][label], run["validation_metrics"]["per_class"][label]
            changes.append({"fold": fold, "target_label": label, "delta_recall_A2_minus_A1": second["recall"] - first["recall"],
                            "delta_f1_A2_minus_A1": second["f1"] - first["f1"]})
        for policy, result in [("A1", a1), ("A2", run)]:
            metrics = result["validation_metrics"]
            counts = np.asarray(metrics["confusion_count"], dtype=int)
            assert counts.shape == (3, 3) and (counts >= 0).all()
            labels = metrics["labels"]
            supports = counts.sum(axis=1)
            recalls = np.diag(counts) / supports
            precisions = np.divide(np.diag(counts), counts.sum(axis=0),
                                   out=np.zeros(3, dtype=float), where=counts.sum(axis=0) != 0)
            f1 = np.divide(2 * precisions * recalls, precisions + recalls,
                           out=np.zeros(3, dtype=float), where=precisions + recalls != 0)
            assert counts.sum() == len(roles.records(fold, "validation"))
            assert np.allclose(counts / supports[:, None], metrics["confusion_row_normalized"], rtol=0, atol=1e-14)
            assert abs(f1.mean() - metrics["macro_f1"]) < 1e-14
            assert abs(recalls.mean() - metrics["balanced_accuracy"]) < 1e-14
            assert abs(metrics["macro_recall"] - metrics["balanced_accuracy"]) < 1e-14
            for i, label in enumerate(labels):
                observed = metrics["per_class"][label]
                assert observed["support"] == supports[i]
                assert np.allclose([observed["precision"], observed["recall"], observed["f1"]],
                                   [precisions[i], recalls[i], f1[i]], rtol=0, atol=1e-14)
            for label, values in result["validation_metrics"]["per_class"].items():
                secondary.append({"fold": fold, "geometry": run["geometry"], "contrast": run["contrast"],
                                  "augmentation": policy, "target_label": label, "best_epoch": result["best_epoch"],
                                  "epochs_completed": result["epochs_completed"], "training_seconds": result["training_seconds"],
                                  "macro_f1": result["validation_metrics"]["macro_f1"],
                                  "macro_recall": result["validation_metrics"]["macro_recall"],
                                  "balanced_accuracy": result["validation_metrics"]["balanced_accuracy"], **values})
    pd.DataFrame(comparisons).to_csv(root / "augmentation_comparison.csv", index=False)
    pd.DataFrame(secondary).to_csv(root / "per_class_validation_metrics.csv", index=False)
    pd.DataFrame(changes).to_csv(root / "class_specific_changes.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(root / "augmentation_ranges_by_fold.csv", index=False)
    pd.json_normalize(history_rows).to_csv(root / "all_A2_epoch_history.csv", index=False)
    atomic_json(root / "best_validation_metrics.json", metric_pairs)
    atomic_json(root / "augmentation_audit_summary.json", aggregate_audits(all_audits))
    before = json.loads((root / "preservation_before.json").read_text())
    changed = [n for n, h in before.items() if digest(PROJECT / n) != h]
    membership = {}
    for previous in ["geometry_ablation_v1", "contrast_ablation_v1"]:
        prefix = f"experiments/{previous}/"
        expected = {n for n in before if n.startswith(prefix)}
        current = {p.relative_to(PROJECT).as_posix() for p in (PROJECT / f"experiments/{previous}").rglob("*") if p.is_file()}
        membership[previous] = current == expected
    raw = PROJECT / "chest_xray"
    raw_snapshot = json.loads((PROJECT / ".venv/tmp/checkpoint2_preservation.json").read_text())["raw"]
    changed_raw = [n for n, h in raw_snapshot.items() if not (raw / n).is_file() or digest(raw / n) != h]
    raw_names = {p.relative_to(raw).as_posix() for p in raw.rglob("*") if p.is_file()}
    assert not changed and not changed_raw and all(membership.values()) and raw_names == set(raw_snapshot)
    report = {"new_scientific_A2_fits": 5, "unique_run_ids": 5, "A1_retrained": False,
              "comparison_rows": len(comparisons), "final_preprocessing_lock_rows": len(locks),
              "sources_unchanged_during_training": not source_changed, "protected_files_checked": len(before),
              "protected_files_changed": changed, "prior_evidence_membership_identical": membership,
              "raw_files_checked": len(raw_snapshot), "raw_hash_mismatches": changed_raw,
              "raw_membership_identical": raw_names == set(raw_snapshot), "leakage_checks": roles.checks,
              "outer_inference": False, "resumed_runs": [r["run_id"] for r in runs if r["resume_events"]],
              "completed_A2_epochs": sum(r["epochs_completed"] for r in runs),
              "training_seconds_unadjusted": sum(r["training_seconds"] for r in runs),
              "validation_seconds": sum(r["validation_seconds"] for r in runs),
              "audited_training_transformations": sum(r["audited_training_transformations"] for r in runs)}
    atomic_json(root / "preservation_audit.json", report)
    print(json.dumps(report, indent=2), flush=True)
    for command in [[sys.executable, "-m", "pip", "check"], ["git", "diff", "--check"]]:
        subprocess.run(command, cwd=PROJECT, check=True)
    status = subprocess.check_output(["git", "status", "--short"], cwd=PROJECT).decode()
    (root / "git_status.txt").write_text(status); print(status)


if __name__ == "__main__": main()
