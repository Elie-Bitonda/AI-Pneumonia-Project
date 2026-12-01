"""I verify completed geometry evidence without opening outer-evaluation images."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import pandas as pd

from src.experiment_training import SavedRoles, digest
from src.experiment_runtime import atomic_json


def main():
    root = PROJECT / "experiments/geometry_ablation_v1"
    completed = json.loads((root / "completed_runs.json").read_text())
    protocol = json.loads((root / "prespecified_protocol.json").read_text())
    source_changed = [name for name, value in protocol["source_sha256"].items() if digest(PROJECT / name) != value]
    assert not source_changed, source_changed
    if len(completed) != 15 or len({r["run_id"] for r in completed}) != 15:
        raise AssertionError("Exactly 15 independent scientific run identities required.")
    expected = [(fold, g) for fold in range(1, 6) for g in ("G1", "G2", "G3")]
    if [(r["fold"], r["geometry"]) for r in completed] != expected:
        raise AssertionError("Completed run order differs from protocol.")
    selections = pd.read_csv(root / "fold_geometry_selection.csv")
    summary = pd.read_csv(root / "validation_summary.csv")
    assert len(summary) == 15 and len(selections) == 5
    padding, associations, xai, checkpoints, geometry = [], [], [], [], []
    for run in completed:
        directory = Path(run["directory"])
        registry = json.loads((directory / "registry.json").read_text())
        assert registry["status"] == "COMPLETED"
        history = json.loads((directory / "epoch_history.json").read_text())
        assert len(history) == run["epochs_completed"]
        best = max(range(len(history)), key=lambda i: history[i]["validation_metrics"]["macro_f1"])
        assert best + 1 == run["best_epoch"]
        assert len(history) <= 25
        best_score, stale = -1., 0
        for epoch in history:
            score = epoch["validation_metrics"]["macro_f1"]
            stale = 0 if score > best_score else stale + 1
            best_score = max(best_score, score)
            if epoch["epoch"] < len(history):
                assert stale < 5
            assert epoch["learning_rate"] == 1e-4
        assert len(history) == 25 or stale == 5
        selected = selections.loc[selections.fold == run["fold"]].iloc[0]
        scores = [float(selected[g + "_macro_f1"]) for g in ("G1", "G2", "G3")]
        assert selected.selected_geometry == ("G1", "G2", "G3")[max(range(3), key=lambda i: scores[i])]
        checkpoint = Path(run["best_checkpoint"])
        checkpoints.append(dict(fold=run["fold"], geometry=run["geometry"], run_id=run["run_id"],
                                path=str(checkpoint), bytes=checkpoint.stat().st_size, sha256=digest(checkpoint)))
        diagnostic = json.loads((directory / "validation_diagnostics.json").read_text())
        if run["geometry"] == "G1":
            padding.append(dict(fold=run["fold"], **diagnostic["sensitivity"]))
            for feature, value in diagnostic["padding_associations"].items():
                associations.append(dict(fold=run["fold"], field=feature, **value))
        for sample in diagnostic["hirescam"]["samples"]:
            for region in ("synthetic_padding", "image_border", "augmentation_fill"):
                xai.append({"fold": run["fold"], "geometry": run["geometry"],
                            "sha256_hash": sample["sha256_hash"], "target_label": sample["target_label"],
                            "attribution_target": sample["attribution_target"], "region": region, **sample[region]})
        frame = pd.read_csv(root / f"fold{run['fold']}_{run['geometry']}_geometry_statistics.csv")
        for (role, label), part in frame.groupby(["role", "target_label"]):
            for field in ("padding_fraction", "crop_retention_fraction", "horizontal_scale", "vertical_scale"):
                geometry.append(dict(fold=run["fold"], geometry=run["geometry"], role=role, target_label=label,
                                     measurement=field, n=len(part), minimum=part[field].min(),
                                     median=part[field].median(), mean=part[field].mean(), maximum=part[field].max()))
    for name, rows in [("padding_sensitivity_summary", padding), ("padding_association_summary", associations),
                       ("hirescam_regions", xai), ("best_checkpoint_inventory", checkpoints),
                       ("geometry_statistics_summary", geometry)]:
        pd.DataFrame(rows).to_csv(root / (name + ".csv"), index=False)
    before = json.loads((root / "preservation_before.json").read_text())
    changed = [p for p, h in before.items() if digest(PROJECT / p) != h]
    raw_snapshot = json.loads((PROJECT / ".venv/tmp/checkpoint2_preservation.json").read_text())["raw"]
    raw = PROJECT / "chest_xray"
    changed_raw = [p for p, h in raw_snapshot.items() if not (raw / p).is_file() or digest(raw / p) != h]
    membership = {p.relative_to(raw).as_posix() for p in raw.rglob("*") if p.is_file()}
    roles = SavedRoles(PROJECT)
    result = {"completed_scientific_fits": 15, "unique_run_ids": 15, "summary_rows": len(summary),
              "selection_rows": len(selections), "existing_files_checked": len(before),
              "existing_files_changed": changed, "raw_files_checked": len(raw_snapshot),
              "raw_files_changed": changed_raw, "raw_membership_identical": membership == set(raw_snapshot),
              "leakage_assertions": roles.checks, "outer_inference": False,
              "all_initializations_identical": len({r["initial_model_sha256"] for r in completed}) == 1,
              "resumed_runs": [r["run_id"] for r in completed if r["resume_events"]]}
    result["prespecified_source_hashes_match"] = not source_changed
    if changed or changed_raw or not result["raw_membership_identical"]:
        raise AssertionError("Preservation mismatch: no repair attempted.")
    atomic_json(root / "preservation_audit.json", result)
    print(json.dumps(result, indent=2), flush=True)
    for command in [[sys.executable, "-m", "pip", "check"], ["git", "diff", "--check"]]:
        subprocess.run(command, cwd=PROJECT, check=True)
    status = subprocess.check_output(["git", "status", "--short"], cwd=PROJECT).decode()
    (root / "git_status.txt").write_text(status)
    print(status)


if __name__ == "__main__":
    main()
