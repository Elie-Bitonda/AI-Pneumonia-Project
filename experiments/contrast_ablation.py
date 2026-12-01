"""I reuse accepted C1 evidence and train exactly one C2 fit per outer fold."""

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

from src.experiment_training import SavedRoles, LABELS, SAVED_FILES, training_weights, digest
from src.experiment_runtime import (EpochRecovery, atomic_json, environment, reproducibility,
                                    shutdown_loaders)
from src.experiment_contrast import clahe_loaders, train_c2_epochs
from src.experiment_preprocessing import read_grayscale, contrast_image, geometry_image, load_canonical
from src.experiment_evaluation import classification_metrics
from experiments.checkpoint3_engineering import initial_model, model_hash

ROOT = PROJECT / "experiments/contrast_ablation_v1"
GEOMETRY_ROOT = PROJECT / "experiments/geometry_ablation_v1"
WEIGHTS = Path(r"D:\venvs\ai-pneumonia-experiments\cache\torch\hub\checkpoints\densenet121-a639ec97.pth")
LOCKED_GEOMETRY = {1: "G3", 2: "G2", 3: "G2", 4: "G1", 5: "G1"}


def native_statistics(values):
    values = np.asarray(values)
    if values.dtype != np.uint8 or values.ndim != 2 or values.size == 0:
        raise ValueError("Native nonempty uint8 grayscale required.")
    histogram = np.bincount(values.ravel(), minlength=256).astype(float)
    probabilities = histogram[histogram > 0] / values.size
    p5, p95 = np.percentile(values, [5, 95])
    return {"mean_intensity": float(values.mean()), "intensity_sd": float(values.std(ddof=0)),
            "histogram_entropy_bits": float(-(probabilities * np.log2(probabilities)).sum()),
            "p05": float(p5), "p95": float(p95), "p95_minus_p05": float(p95 - p5)}


def baseline_references():
    selected = pd.read_csv(GEOMETRY_ROOT / "fold_geometry_selection.csv")
    runs = json.loads((GEOMETRY_ROOT / "completed_runs.json").read_text())
    inventory = pd.read_csv(GEOMETRY_ROOT / "best_checkpoint_inventory.csv").set_index("run_id")
    references = {}
    for fold, geometry in LOCKED_GEOMETRY.items():
        row = selected.loc[selected.fold == fold].iloc[0]
        if row.selected_geometry != geometry:
            raise ValueError("Accepted geometry selection changed.")
        r = next(r for r in runs if r["fold"] == fold and r["geometry"] == geometry)
        checkpoint = Path(r["best_checkpoint"])
        if digest(checkpoint) != inventory.loc[r["run_id"], "sha256"]:
            raise ValueError("Accepted C1 BEST bytes differ from verified geometry evidence.")
        registry = json.loads((Path(r["directory"]) / "registry.json").read_text())
        if registry["status"] != "COMPLETED" or registry["config"]["contrast"] != "C1":
            raise ValueError("Completed C1 baseline required.")
        references[str(fold)] = {"geometry": geometry, "run_id": r["run_id"],
            "best_checkpoint": str(checkpoint), "best_checkpoint_sha256": digest(checkpoint),
            "best_epoch": r["best_epoch"], "epochs_completed": r["epochs_completed"],
            "training_seconds": r["training_seconds"], "validation_metrics": r["best_metrics"],
            "initial_model_sha256": r["initial_model_sha256"]}
    return references


def panel_samples(roles):
    train = roles.records(1, "train")
    metadata = pd.read_csv(PROJECT / SAVED_FILES[0])[["sha256_hash", "std_intensity"]]
    joined = train.merge(metadata, on="sha256_hash", validate="one_to_one")
    rows = []
    for label in LABELS:
        group = joined.loc[joined.target_label == label]
        for name, ascending in (("low_SD", True), ("high_SD", False)):
            row = group.sort_values(["std_intensity", "sha256_hash"], ascending=[ascending, True]).iloc[0].to_dict()
            row["example"] = name
            rows.append(row)
    return rows


def validation_samples(roles, fold):
    records = roles.records(fold, "validation")
    return pd.concat([records.loc[records.target_label == c].sort_values("sha256_hash").head(2)
                      for c in LABELS], ignore_index=True).sha256_hash.tolist()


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
    panel = panel_samples(roles)
    source_names = ["src/experiment_contrast.py", "src/experiment_runtime.py",
                    "src/experiment_preprocessing.py", "src/phase2_pipeline.py",
                    "experiments/contrast_ablation.py", "experiments/checkpoint3_engineering.py"]
    spec = {"study": "contrast_ablation_v1", "new_fit_count": 5, "execution_order": [1, 2, 3, 4, 5],
            "locked_geometry": {str(k): v for k, v in LOCKED_GEOMETRY.items()},
            "C1": "reuse accepted selected-geometry BEST; no C1 training or checkpoint modification",
            "C2": {"clipLimit": 2.0, "tileGridSize": [8, 8], "input": "native uint8 grayscale BEFORE geometry",
                   "opencv_threads_per_worker": 1, "opencv_version": cv2.__version__},
            "recipe_sha256": digest(recipe_path), "environment": environment(),
            "source_sha256": {name: digest(PROJECT / name) for name in source_names},
            "baseline_sha256": {name: digest(PROJECT / name) for name in SAVED_FILES},
            "pretrained_weights_sha256": digest(WEIGHTS), "C1_references": baseline_references(),
            "panel_rule": "Fold-1 actual training; lowest/highest native population SD per class; SHA tie order; no augmentation",
            "panel_samples": [{k: r[k] for k in ("sha256_hash", "target_label", "example", "std_intensity")} for r in panel],
            "diagnostic_samples": {str(f): validation_samples(roles, f) for f in range(1, 6)},
            "diagnostic_scope": "native uint8 intensities before geometry; no padding, augmentation or normalization",
            "entropy": "Shannon entropy of 256-bin native uint8 histogram, bits",
            "spread": "native p95 minus p05; NumPy default linear percentile",
            "selection": "fold-local BEST validation macro-F1; exact tie C1",
            "xai": "not generated in this stage", "outer_access": False}
    path = ROOT / "prespecified_protocol.json"
    if path.exists():
        if json.loads(path.read_text()) != spec:
            raise ValueError("Prespecified contrast protocol differs; refusing a duplicate/changed fit.")
    else:
        atomic_json(path, spec)
    if not (ROOT / "training_contrast_panel.png").exists():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figure, axes = plt.subplots(6, 3, figsize=(12, 18))
        details = []
        for i, row in enumerate(panel):
            original = read_grayscale(PROJECT / "chest_xray" / row["filepath"])
            outputs = [np.asarray(original)]
            for policy in ("C1", "C2"):
                transformed = load_canonical(PROJECT / "chest_xray", row, geometry="G3", contrast=policy,
                                               clip_limit=2.0, tile_grid=(8, 8), role="train")
                outputs.append(transformed.pixels * 255)
                assert transformed.pixels.shape == (224, 224)
            for j, values in enumerate(outputs):
                axes[i, j].imshow(values, cmap="gray", vmin=0, vmax=255)
                axes[i, j].axis("off")
                axes[i, j].set_title(f"{['Native grayscale', 'C1 / G3', 'C2 CLAHE / G3'][j]}\n"
                    f"{row['target_label']} / {row['example']}", fontsize=8)
            details.append({k: row[k] for k in ("sha256_hash", "target_label", "example", "std_intensity")})
        figure.suptitle("Training-only contrast implementation check; low/high native SD proxies; no visual selection")
        figure.tight_layout(rect=(0, 0, 1, .975))
        figure.savefig(ROOT / "training_contrast_panel.png", dpi=200)
        plt.close(figure)
        pd.DataFrame(details).to_csv(ROOT / "training_panel_samples.csv", index=False)
    return recipe, spec


def c2_config(fold, roles, spec):
    return {"fold": fold, "stage": "SCIENTIFIC_CONTRAST_ABLATION", "architecture": "DenseNet-121",
            "geometry": LOCKED_GEOMETRY[fold], "contrast": "C2", "augmentation": "A1", "seed": 42,
            "class_weights": training_weights(roles.records(fold, "train").target_label),
            "precision": "fp32", "maximum_epochs": 25, "patience": 5, "optimizer": "AdamW",
            "learning_rate": 1e-4, "weight_decay": 1e-4, "scheduler": "none", "fine_tuning": "full",
            "batch_size": 8, "workers": 4, "image_size": [224, 224], "pin_memory": True,
            "persistent_workers": True, "clahe_clip_limit": 2.0, "clahe_tile_grid": [8, 8],
            "baseline_sha256": spec["baseline_sha256"], "pretrained_weights_sha256": spec["pretrained_weights_sha256"],
            "source_sha256": spec["source_sha256"], "frozen_recipe_sha256": spec["recipe_sha256"],
            "C1_reference_sha256": spec["C1_references"][str(fold)]["best_checkpoint_sha256"], "outer_access": False}


def fit_c2(roles, fold, spec):
    import torch
    reproducibility(42)
    model = initial_model(WEIGHTS)
    initial_hash = model_hash(model)
    if initial_hash != spec["C1_references"][str(fold)]["initial_model_sha256"]:
        raise ValueError("C2 initialization differs from the accepted C1 initial model.")
    model.cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    config = c2_config(fold, roles, spec)
    config["initial_model_sha256"] = initial_hash
    recovery = EpochRecovery(ROOT / "runs", config, spec["environment"])
    directory, status = recovery.registry.directory, recovery.registry.record["status"]
    if status == "FAILED":
        raise RuntimeError(f"Failed fit requires diagnosis, not a duplicate: {directory}")
    if status != "COMPLETED":
        if shutil.disk_usage(ROOT).free < 3 * 1024**3:
            raise RuntimeError("Insufficient checkpoint disk headroom; no files removed.")
        atomic_json(ROOT / "progress.json", {"status": "RUNNING", "fold": fold, "contrast": "C2",
                    "geometry": LOCKED_GEOMETRY[fold], "run_id": recovery.registry.run_id, "outer_access": False})
        if status == "PLANNED":
            recovery.start()
        elif (directory / "LAST.pt").exists():
            recovery.resume(model, optimizer)
            print(f"RESUME SAME C2 RUN {recovery.registry.run_id} from completed epoch {recovery.completed_epoch}", flush=True)
        else:
            if status == "RUNNING":
                recovery.registry.transition("INTERRUPTED")
            recovery.registry.transition("RUNNING", recovery_note="No LAST exists; replay epoch 1 of same fit")
        loaders = clahe_loaders(roles, fold, LOCKED_GEOMETRY[fold])
        try:
            train_c2_epochs(model, optimizer, None, loaders, recovery, authorized=True)
        finally:
            shutdown_loaders(loaders)
    last = torch.load(directory / "LAST.pt", map_location="cpu", weights_only=False)
    history = last["history"]
    atomic_json(directory / "epoch_history.json", history)
    pd.json_normalize(history).to_csv(directory / "epoch_history.csv", index=False)
    metrics = history[last["best_epoch"] - 1]["validation_metrics"]
    result = {"fold": fold, "geometry": LOCKED_GEOMETRY[fold], "contrast": "C2",
              "run_id": recovery.registry.run_id, "directory": str(directory),
              "epochs_completed": last["completed_epoch"], "best_epoch": last["best_epoch"],
              "best_checkpoint": last["best_checkpoint"], "best_checkpoint_sha256": digest(last["best_checkpoint"]),
              "validation_metrics": metrics, "training_seconds": sum(e["training_seconds"] for e in history),
              "validation_seconds": sum(e["validation_seconds"] for e in history),
              "initial_model_sha256": initial_hash, "resume_events": recovery.registry.record.get("resume_events", []),
              "outer_access": False}
    atomic_json(directory / "result.json", result)
    del model, optimizer, last
    gc.collect(); torch.cuda.empty_cache()
    return result


def comparison_row(c1, c2):
    a, b = c1["validation_metrics"], c2["validation_metrics"]
    selected = "C2" if b["macro_f1"] > a["macro_f1"] else "C1"
    row = {"fold": c2["fold"], "geometry": c2["geometry"], "C1_macro_f1": a["macro_f1"],
           "C2_macro_f1": b["macro_f1"], "delta_C2_minus_C1": b["macro_f1"] - a["macro_f1"],
           "C1_balanced_accuracy": a["balanced_accuracy"], "C2_balanced_accuracy": b["balanced_accuracy"]}
    for short, label in zip(("normal", "bacterial", "viral"), LABELS):
        row["C1_" + short + "_recall"] = a["per_class"][label]["recall"]
        row["C2_" + short + "_recall"] = b["per_class"][label]["recall"]
    row.update(selected_contrast=selected, selection_reason="higher fold-local BEST validation macro-F1; exact tie C1")
    return row


def contrast_diagnostics(roles, fold, spec):
    import cv2
    cv2.setNumThreads(1)
    path = ROOT / f"fold{fold}_native_intensity_diagnostics.csv"
    if path.exists():
        return
    records = roles.records(fold, "validation").set_index("sha256_hash")
    rows = []
    for sha in spec["diagnostic_samples"][str(fold)]:
        row = records.loc[sha]
        image_path = PROJECT / "chest_xray" / row.filepath
        if digest(image_path) != sha:
            raise ValueError("Native validation bytes changed.")
        native = read_grayscale(image_path)
        for policy in ("C1", "C2"):
            values = np.asarray(contrast_image(native, policy, 2.0, (8, 8)))
            rows.append({"fold": fold, "sha256_hash": sha, "target_label": row.target_label,
                         "contrast": policy, "scope": "native grayscale before geometry",
                         **native_statistics(values)})
    pd.DataFrame(rows).to_csv(path, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-contrast-ablation", action="store_true", required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not args.authorize_contrast_ablation:
        parser.error("Explicit five-fit authorization required.")
    ROOT.mkdir(exist_ok=True)
    roles = SavedRoles(PROJECT)
    _, spec = prepare(roles)
    if args.prepare_only:
        print("Training-only panel and protocol saved; zero models trained.", flush=True)
        return
    results, comparisons = [], []
    for fold in range(1, 6):
        print(f"SCIENTIFIC C2 ONLY fold={fold} geometry={LOCKED_GEOMETRY[fold]}; C1 reused; outer locked", flush=True)
        r = fit_c2(roles, fold, spec)
        results.append(r)
        comparison = comparison_row(spec["C1_references"][str(fold)], r)
        comparisons.append(comparison)
        # Selection is committed before descriptive intensity diagnostics.
        atomic_json(ROOT / f"fold{fold}_contrast_selection_locked.json", comparison)
        pd.DataFrame(comparisons).to_csv(ROOT / "contrast_comparison.csv", index=False)
        atomic_json(ROOT / "completed_C2_runs.json", results)
        atomic_json(ROOT / f"fold{fold}_best_validation_metrics.json",
                    {"C1": spec["C1_references"][str(fold)], "C2": r})
        contrast_diagnostics(roles, fold, spec)
    atomic_json(ROOT / "progress.json", {"status": "COMPLETED", "new_C2_fits": 5,
                                         "C1_retrained": False, "outer_access": False})
    print("ALL FIVE C2 FITS COMPLETED; C1 NEVER RETRAINED; OUTER LOCKED", flush=True)


if __name__ == "__main__":
    main()
