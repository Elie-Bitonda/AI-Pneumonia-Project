"""I train five approved A2 candidates and lock fold-local preprocessing only."""

import argparse
import gc
import json
from pathlib import Path
import shutil
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np
import pandas as pd

from src.experiment_training import SavedRoles, LABELS, SAVED_FILES, training_weights, digest, sample_seed
from src.experiment_runtime import EpochRecovery, atomic_json, environment, reproducibility
from src.experiment_augmentation import (augmentation_loaders, shutdown_augmentation_loaders,
                                          train_a2_epochs, audit_vector, AUDIT_FIELDS)
from src.experiment_preprocessing import load_canonical
from experiments.checkpoint3_engineering import initial_model, model_hash

ROOT = PROJECT / "experiments/augmentation_ablation_v1"
CONTRAST_ROOT = PROJECT / "experiments/contrast_ablation_v1"
WEIGHTS = Path(r"D:\venvs\ai-pneumonia-experiments\cache\torch\hub\checkpoints\densenet121-a639ec97.pth")
LOCKED = {1: ("G3", "C2"), 2: ("G2", "C2"), 3: ("G2", "C1"),
          4: ("G1", "C1"), 5: ("G1", "C2")}


def baseline_references():
    choices = pd.read_csv(CONTRAST_ROOT / "contrast_comparison.csv")
    inventory = pd.read_csv(CONTRAST_ROOT / "best_checkpoint_inventory.csv").set_index(["fold", "contrast"])
    references = {}
    for fold, (geometry, contrast) in LOCKED.items():
        choice = choices.loc[choices.fold == fold].iloc[0]
        if (choice.geometry, choice.selected_contrast) != (geometry, contrast):
            raise ValueError("Accepted fold-local G/C changed.")
        data = json.loads((CONTRAST_ROOT / f"fold{fold}_best_validation_metrics.json").read_text())[contrast]
        expected = inventory.loc[(fold, contrast), "sha256"]
        if digest(data["best_checkpoint"]) != expected or expected != data["best_checkpoint_sha256"]:
            raise ValueError("Accepted A1 BEST checkpoint changed.")
        references[str(fold)] = {"geometry": geometry, "contrast": contrast, "augmentation": "A1",
            **{k: data[k] for k in ("run_id", "best_checkpoint", "best_checkpoint_sha256", "best_epoch",
                                    "epochs_completed", "training_seconds", "validation_metrics", "initial_model_sha256")}}
    return references


def panel_records(roles):
    records = roles.records(1, "train")
    return pd.concat([records.loc[records.target_label == c].sort_values("sha256_hash").head(2)
                      for c in LABELS], ignore_index=True)


def prepare(roles):
    import cv2
    cv2.setNumThreads(1)
    recipe_path = PROJECT / "experiments/configs/common_training_recipe.json"
    recipe = json.loads(recipe_path.read_text())
    expected = {"optimizer": "AdamW", "learning_rate": 1e-4, "weight_decay": 1e-4,
                "fine_tuning": "full", "batch_size": 8, "scheduler": "none", "maximum_epochs": 25,
                "early_stopping_patience": 5, "workers": 4, "precision": "fp32", "seed": 42,
                "pin_memory": True, "persistent_workers": True, "image_size": [224, 224]}
    if any(recipe.get(k) != v for k, v in expected.items()):
        raise ValueError("Frozen common recipe differs.")
    sources = ["src/experiment_augmentation.py", "src/experiment_preprocessing.py",
               "src/experiment_runtime.py", "src/experiment_contrast.py", "src/phase2_pipeline.py",
               "experiments/augmentation_ablation.py", "experiments/checkpoint3_engineering.py"]
    approved = json.loads((PROJECT / "experiments/configs/staged_protocol.json").read_text())["augmentations"]["A2"]
    spec = {"study": "augmentation_ablation_v1", "new_A2_fit_count": 5, "execution_order": [1, 2, 3, 4, 5],
            "locked_GC": {str(k): list(v) for k, v in LOCKED.items()}, "A1_retrained": False,
            "A1_references": baseline_references(), "approved_A2": approved,
            "recipe_sha256": digest(recipe_path), "environment": environment(),
            "source_sha256": {n: digest(PROJECT / n) for n in sources},
            "baseline_sha256": {n: digest(PROJECT / n) for n in SAVED_FILES},
            "pretrained_weights_sha256": digest(WEIGHTS),
            "panel_rule": "Fold-1 actual training; two lowest SHA per class; shared sample/epoch-1 seed for A1/A2",
            "panel_samples": panel_records(roles).sha256_hash.tolist(),
            "training_audit": "consumed batches only; per-epoch ranges/fill/intensity; only LAST-committed epochs aggregated",
            "selection": "fold-local BEST validation macro-F1 only; exact tie A1; no minimum delta",
            "validation": "unaugmented deterministic selected G/C; no stochastic augmentation",
            "next_stage": "architecture comparison only after separate authorization; no additional augmentation hypotheses",
            "outer_access": False, "XAI_generated": False}
    path = ROOT / "prespecified_protocol.json"
    if path.exists():
        if json.loads(path.read_text()) != spec:
            raise ValueError("Prespecified augmentation protocol differs; no duplicate fit allowed.")
    else:
        atomic_json(path, spec)
    if not (ROOT / "training_augmentation_panel.png").exists():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        rows = panel_records(roles)
        figure, axes = plt.subplots(6, 3, figsize=(14, 21))
        metadata = []
        for i, row in rows.iterrows():
            before = digest(PROJECT / "chest_xray" / row.filepath)
            seed = sample_seed(42, 1, 1, row.sha256_hash)
            for j, policy in enumerate((None, "A1", "A2")):
                result = load_canonical(PROJECT / "chest_xray", row, geometry="G3", contrast="C2",
                            augmentation=policy, role="train", seed=seed, clip_limit=2.0, tile_grid=(8, 8))
                assert np.isfinite(result.pixels).all() and result.pixels.dtype == np.float32
                assert result.pixels.min() >= 0 and result.pixels.max() <= 1
                title = f"{policy or 'Unaugmented'} / {row.target_label}\n{row.sha256_hash[:12]}"
                if policy == "A2":
                    values = audit_vector(result); p = result.augmentation_parameters
                    title += (f"\nrot={p['rotation_degrees']:.2f} deg; dx={p['translation_pixels'][0]:.2f}, dy={p['translation_pixels'][1]:.2f} px"
                              f"\nscale={p['scale']:.3f}; shear={p['shear_degrees']:.2f} deg; gamma={p['gamma']:.3f}")
                    metadata.append({"sha256_hash": row.sha256_hash, "target_label": row.target_label,
                                     "parameters": p, "audit": dict(zip(AUDIT_FIELDS, values.tolist()))})
                axes[i, j].imshow(result.pixels, cmap="gray", vmin=0, vmax=1)
                axes[i, j].set_title(title, fontsize=8); axes[i, j].axis("off")
            assert before == digest(PROJECT / "chest_xray" / row.filepath) == row.sha256_hash
        figure.suptitle("Training-only augmentation implementation check; fixed G3/C2; no visual selection")
        figure.tight_layout(rect=(0, 0, 1, .975)); figure.savefig(ROOT / "training_augmentation_panel.png", dpi=180)
        plt.close(figure); atomic_json(ROOT / "training_panel_parameters.json", metadata)
    return spec


def run_config(roles, fold, spec):
    geometry, contrast = LOCKED[fold]
    return {"fold": fold, "stage": "SCIENTIFIC_AUGMENTATION_ABLATION", "architecture": "DenseNet-121",
            "geometry": geometry, "contrast": contrast, "augmentation": "A2", "seed": 42,
            "class_weights": training_weights(roles.records(fold, "train").target_label),
            "precision": "fp32", "maximum_epochs": 25, "patience": 5, "optimizer": "AdamW",
            "learning_rate": 1e-4, "weight_decay": 1e-4, "scheduler": "none", "fine_tuning": "full",
            "batch_size": 8, "workers": 4, "image_size": [224, 224], "pin_memory": True,
            "persistent_workers": True, "A2_parameters": spec["approved_A2"],
            "baseline_sha256": spec["baseline_sha256"], "pretrained_weights_sha256": spec["pretrained_weights_sha256"],
            "source_sha256": spec["source_sha256"], "frozen_recipe_sha256": spec["recipe_sha256"],
            "A1_reference_sha256": spec["A1_references"][str(fold)]["best_checkpoint_sha256"], "outer_access": False}


def fit_a2(roles, fold, spec):
    import torch
    reproducibility(42)
    model = initial_model(WEIGHTS)
    initial_hash = model_hash(model)
    if initial_hash != spec["A1_references"][str(fold)]["initial_model_sha256"]:
        raise ValueError("A2 initialization differs from accepted A1 initial state.")
    model.cuda(); optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    config = run_config(roles, fold, spec); config["initial_model_sha256"] = initial_hash
    recovery = EpochRecovery(ROOT / "runs", config, spec["environment"])
    directory, status = recovery.registry.directory, recovery.registry.record["status"]
    if status == "FAILED":
        raise RuntimeError(f"Failed fit needs diagnosis, not another fit: {directory}")
    if status != "COMPLETED":
        if shutil.disk_usage(ROOT).free < 3 * 1024**3:
            raise RuntimeError("Insufficient checkpoint disk headroom; nothing removed.")
        geometry, contrast = LOCKED[fold]
        atomic_json(ROOT / "progress.json", {"status": "RUNNING", "fold": fold,
                     "geometry": geometry, "contrast": contrast, "augmentation": "A2",
                     "run_id": recovery.registry.run_id, "outer_access": False})
        if status == "PLANNED":
            recovery.start()
        elif (directory / "LAST.pt").exists():
            recovery.resume(model, optimizer)
            print(f"RESUME SAME A2 RUN {recovery.registry.run_id} from completed epoch {recovery.completed_epoch}", flush=True)
        else:
            if status == "RUNNING": recovery.registry.transition("INTERRUPTED")
            recovery.registry.transition("RUNNING", recovery_note="No LAST exists; replay epoch 1 of same fit")
        loaders = augmentation_loaders(roles, fold, geometry, contrast, directory / "augmentation_audits")
        try:
            train_a2_epochs(model, optimizer, None, loaders, recovery, authorized=True)
        finally:
            shutdown_augmentation_loaders(loaders)
    last = torch.load(directory / "LAST.pt", map_location="cpu", weights_only=False)
    history = last["history"]
    atomic_json(directory / "epoch_history.json", history)
    pd.json_normalize(history).to_csv(directory / "epoch_history.csv", index=False)
    audits = []
    for epoch in range(1, last["completed_epoch"] + 1):
        audit = json.loads((directory / "augmentation_audits" / f"epoch_{epoch:03d}_augmentation_audit.json").read_text())
        assert audit["epoch"] == epoch and audit["samples"] == len(roles.records(fold, "train"))
        audits.append(audit)
    atomic_json(directory / "committed_augmentation_audits.json", audits)
    result = {"fold": fold, "geometry": LOCKED[fold][0], "contrast": LOCKED[fold][1], "augmentation": "A2",
              "run_id": recovery.registry.run_id, "directory": str(directory),
              "epochs_completed": last["completed_epoch"], "best_epoch": last["best_epoch"],
              "best_checkpoint": last["best_checkpoint"], "best_checkpoint_sha256": digest(last["best_checkpoint"]),
              "validation_metrics": history[last["best_epoch"] - 1]["validation_metrics"],
              "training_seconds": sum(e["training_seconds"] for e in history),
              "validation_seconds": sum(e["validation_seconds"] for e in history),
              "initial_model_sha256": initial_hash, "resume_events": recovery.registry.record.get("resume_events", []),
              "audited_training_transformations": sum(a["samples"] for a in audits), "outer_access": False}
    atomic_json(directory / "result.json", result)
    del model, optimizer, last
    gc.collect(); torch.cuda.empty_cache()
    return result


def comparison_row(a1, a2):
    first, second = a1["validation_metrics"], a2["validation_metrics"]
    selected = "A2" if second["macro_f1"] > first["macro_f1"] else "A1"
    row = {"fold": a2["fold"], "geometry": a2["geometry"], "contrast": a2["contrast"],
           "A1_macro_f1": first["macro_f1"], "A2_macro_f1": second["macro_f1"],
           "delta_A2_minus_A1": second["macro_f1"] - first["macro_f1"],
           "A1_balanced_accuracy": first["balanced_accuracy"], "A2_balanced_accuracy": second["balanced_accuracy"]}
    for short, label in zip(("normal", "bacterial", "viral"), LABELS):
        row["A1_" + short + "_recall"] = first["per_class"][label]["recall"]
        row["A2_" + short + "_recall"] = second["per_class"][label]["recall"]
    row.update(selected_augmentation=selected, selection_reason="higher fold-local BEST validation macro-F1; exact tie A1; no delta threshold")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-augmentation-ablation", action="store_true", required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not args.authorize_augmentation_ablation: parser.error("Explicit five-fit authorization required.")
    ROOT.mkdir(exist_ok=True)
    roles = SavedRoles(PROJECT); spec = prepare(roles)
    if args.prepare_only:
        print("Training-only safety panel and fixed protocol saved; zero models trained.", flush=True)
        return
    results, comparisons, locks = [], [], []
    for fold in range(1, 6):
        print(f"SCIENTIFIC A2 ONLY fold={fold} G/C={LOCKED[fold]}; A1 reused; outer locked", flush=True)
        result = fit_a2(roles, fold, spec); results.append(result)
        reference = spec["A1_references"][str(fold)]
        row = comparison_row(reference, result); comparisons.append(row)
        chosen = result if row["selected_augmentation"] == "A2" else reference
        if digest(chosen["best_checkpoint"]) != chosen["best_checkpoint_sha256"]:
            raise ValueError("Selected checkpoint hash mismatch; no lock written.")
        lock = {"fold": fold, "geometry": LOCKED[fold][0], "contrast": LOCKED[fold][1],
                "augmentation": row["selected_augmentation"], "validation_macro_f1": chosen["validation_metrics"]["macro_f1"],
                "best_epoch": chosen["best_epoch"], "checkpoint_path": chosen["best_checkpoint"],
                "checkpoint_sha256": chosen["best_checkpoint_sha256"]}
        locks.append(lock)
        atomic_json(ROOT / f"fold{fold}_augmentation_selection_locked.json", row)
        pd.DataFrame(comparisons).to_csv(ROOT / "augmentation_comparison.csv", index=False)
        pd.DataFrame(locks).to_csv(ROOT / "final_preprocessing_lock.csv", index=False)
        atomic_json(ROOT / "completed_A2_runs.json", results)
        atomic_json(ROOT / f"fold{fold}_best_validation_metrics.json", {"A1": reference, "A2": result})
    atomic_json(ROOT / "progress.json", {"status": "COMPLETED", "new_A2_fits": 5, "A1_retrained": False,
                                         "final_GCA_lock_rows": 5, "outer_access": False})
    print("ALL FIVE A2 FITS COMPLETED; FINAL G/C/A LOCKED; NO ARCHITECTURE OR OUTER EXECUTION", flush=True)


if __name__ == "__main__": main()
