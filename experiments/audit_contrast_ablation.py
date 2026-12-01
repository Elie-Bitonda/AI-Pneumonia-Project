"""I audit five new C2 fits against immutable selected-geometry C1 evidence."""

import json
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import pandas as pd
from src.experiment_training import SavedRoles, digest
from src.experiment_runtime import atomic_json
from experiments.contrast_ablation import LOCKED_GEOMETRY, comparison_row


def main():
    root = PROJECT / "experiments/contrast_ablation_v1"
    spec = json.loads((root / "prespecified_protocol.json").read_text())
    runs = json.loads((root / "completed_C2_runs.json").read_text())
    assert len(runs) == 5 and len({r["run_id"] for r in runs}) == 5
    assert [r["fold"] for r in runs] == [1, 2, 3, 4, 5]
    source_changed = [n for n, h in spec["source_sha256"].items() if digest(PROJECT / n) != h]
    assert not source_changed, source_changed
    summaries, secondary, checkpoints, histories, best_metrics = [], [], [], [], []
    for r in runs:
        fold = r["fold"]
        assert r["geometry"] == LOCKED_GEOMETRY[fold] and r["contrast"] == "C2"
        directory = Path(r["directory"])
        registry = json.loads((directory / "registry.json").read_text())
        assert registry["status"] == "COMPLETED"
        history = json.loads((directory / "epoch_history.json").read_text())
        assert len(history) == r["epochs_completed"] <= 25
        best_index = max(range(len(history)), key=lambda i: history[i]["validation_metrics"]["macro_f1"])
        assert best_index + 1 == r["best_epoch"]
        best_score, stale = -1., 0
        for e in history:
            score = e["validation_metrics"]["macro_f1"]
            stale = 0 if score > best_score else stale + 1
            best_score = max(best_score, score)
            if e["epoch"] < len(history):
                assert stale < 5
            assert e["learning_rate"] == 1e-4
            histories.append(dict(fold=fold, geometry=r["geometry"], contrast="C2", **e))
        assert len(history) == 25 or stale == 5
        c1 = spec["C1_references"][str(fold)]
        assert r["initial_model_sha256"] == c1["initial_model_sha256"]
        assert digest(c1["best_checkpoint"]) == c1["best_checkpoint_sha256"]
        comparison = comparison_row(c1, r)
        assert comparison == json.loads((root / f"fold{fold}_contrast_selection_locked.json").read_text())
        summaries.append(comparison)
        best_metrics.append({"fold": fold, "geometry": r["geometry"],
                             "C1": c1["validation_metrics"], "C2": r["validation_metrics"]})
        for policy, result in [("C1", c1), ("C2", r)]:
            checkpoint = Path(result["best_checkpoint"])
            assert digest(checkpoint) == result["best_checkpoint_sha256"]
            checkpoints.append(dict(fold=fold, geometry=r["geometry"], contrast=policy,
                                    path=str(checkpoint), sha256=result["best_checkpoint_sha256"],
                                    bytes=checkpoint.stat().st_size))
            m = result["validation_metrics"]
            for label, values in m["per_class"].items():
                secondary.append(dict(fold=fold, geometry=r["geometry"], contrast=policy,
                                      target_label=label, best_epoch=result["best_epoch"],
                                      epochs_completed=result["epochs_completed"],
                                      training_seconds=result["training_seconds"], macro_f1=m["macro_f1"],
                                      balanced_accuracy=m["balanced_accuracy"], macro_recall=m["macro_recall"], **values))
    pd.DataFrame(summaries).to_csv(root / "contrast_comparison.csv", index=False)
    pd.DataFrame(secondary).to_csv(root / "per_class_validation_metrics.csv", index=False)
    pd.DataFrame(checkpoints).to_csv(root / "best_checkpoint_inventory.csv", index=False)
    pd.json_normalize(histories).to_csv(root / "all_C2_epoch_history.csv", index=False)
    atomic_json(root / "best_validation_metrics.json", best_metrics)
    diagnostic = pd.concat([pd.read_csv(root / f"fold{f}_native_intensity_diagnostics.csv") for f in range(1, 6)])
    assert len(diagnostic) == 60
    diagnostic.to_csv(root / "native_intensity_diagnostics.csv", index=False)
    measurements = ["mean_intensity", "intensity_sd", "histogram_entropy_bits", "p95_minus_p05"]
    means = diagnostic.groupby(["fold", "contrast"])[measurements].mean()
    means.to_csv(root / "native_intensity_summary.csv")
    before = json.loads((root / "preservation_before.json").read_text())
    changed = [name for name, value in before.items() if digest(PROJECT / name) != value]
    geometry_prefix = "experiments/geometry_ablation_v1/"
    expected_geometry = {n for n in before if n.startswith(geometry_prefix)}
    current_geometry = {p.relative_to(PROJECT).as_posix() for p in
                        (PROJECT / "experiments/geometry_ablation_v1").rglob("*") if p.is_file()}
    assert current_geometry == expected_geometry, "Geometry evidence membership changed."
    raw_snapshot = json.loads((PROJECT / ".venv/tmp/checkpoint2_preservation.json").read_text())["raw"]
    raw = PROJECT / "chest_xray"
    changed_raw = [name for name, value in raw_snapshot.items()
                   if not (raw / name).is_file() or digest(raw / name) != value]
    membership = {p.relative_to(raw).as_posix() for p in raw.rglob("*") if p.is_file()}
    roles = SavedRoles(PROJECT)
    report = {"new_scientific_C2_fits": 5, "unique_C2_run_ids": 5, "C1_retrained": False,
              "comparison_rows": len(summaries), "native_diagnostic_images": 30,
              "source_fingerprints_match": not source_changed, "protected_files_checked": len(before),
              "geometry_evidence_membership_identical": current_geometry == expected_geometry,
              "protected_files_changed": changed, "raw_files_checked": len(raw_snapshot),
              "raw_hash_mismatches": changed_raw, "raw_membership_identical": membership == set(raw_snapshot),
              "selected_geometries_unchanged": True, "leakage_checks": roles.checks,
              "outer_inference": False, "XAI_generated": False,
              "resumed_runs": [r["run_id"] for r in runs if r["resume_events"]],
              "total_C2_epochs": sum(r["epochs_completed"] for r in runs),
              "C2_training_seconds": sum(r["training_seconds"] for r in runs),
              "C2_validation_seconds": sum(r["validation_seconds"] for r in runs)}
    assert not changed and not changed_raw and report["raw_membership_identical"]
    atomic_json(root / "preservation_audit.json", report)
    print(json.dumps(report, indent=2), flush=True)
    for command in [[sys.executable, "-m", "pip", "check"], ["git", "diff", "--check"]]:
        subprocess.run(command, cwd=PROJECT, check=True)
    status = subprocess.check_output(["git", "status", "--short"], cwd=PROJECT).decode()
    (root / "git_status.txt").write_text(status)
    print(status)


if __name__ == "__main__":
    main()
