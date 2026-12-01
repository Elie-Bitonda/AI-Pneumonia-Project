"""I execute only the approved fold-local DenseNet G1/G2/G3 ablation."""

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np
import pandas as pd

from src.experiment_runtime import (EpochRecovery, atomic_json, environment, fingerprint,
    reproducibility, saved_loaders, shutdown_loaders, train_internal_epochs)
from src.experiment_training import SavedRoles, LABELS, digest, training_weights, SAVED_FILES
from src.experiment_evaluation import classification_metrics
from src.experiment_preprocessing import load_canonical
from src.phase2_pipeline import resize_geometry, pretrained_representation
from src.experiment_xai import hirescam, shortcut_regions
from experiments.checkpoint3_engineering import initial_model, model_hash

ROOT = PROJECT / "experiments/geometry_ablation_v1"
WEIGHTS = Path(r"D:\venvs\ai-pneumonia-experiments\cache\torch\hub\checkpoints\densenet121-a639ec97.pth")
GEOMETRIES = ("G1", "G2", "G3")


def geometry_details(width, height, geometry):
    w, h = int(width), int(height)
    if geometry == "G1":
        resized, pad = resize_geometry(w, h, 224)
        crop, retention = (0, 0, *resized), 1.
    elif geometry == "G2":
        resized, pad, crop, retention = (224, 224), (0, 0, 0, 0), (0, 0, 224, 224), 1.
    elif geometry == "G3":
        scale = max(224 / w, 224 / h)
        resized = max(224, round(w * scale)), max(224, round(h * scale))
        left, top = (resized[0] - 224) // 2, (resized[1] - 224) // 2
        pad, crop = (0, 0, 0, 0), (left, top, left + 224, top + 224)
        retention = 224**2 / (resized[0] * resized[1])
    else:
        raise ValueError("Unknown prespecified geometry.")
    return {"original_width": w, "original_height": h, "resized_width": resized[0],
            "resized_height": resized[1], "padding_left": pad[0], "padding_top": pad[1],
            "padding_right": pad[2], "padding_bottom": pad[3], "crop_left": crop[0],
            "crop_top": crop[1], "crop_right": crop[2], "crop_bottom": crop[3],
            "padding_fraction": 1 - resized[0] * resized[1] / 224**2 if geometry == "G1" else 0.,
            "crop_retention_fraction": retention, "horizontal_scale": resized[0] / w,
            "vertical_scale": resized[1] / h}


def sample_records(records, per_class=2):
    return pd.concat([records.loc[records.target_label == c].sort_values("sha256_hash").head(per_class)
                      for c in LABELS], ignore_index=True)


def prepare(roles):
    recipe_path = PROJECT / "experiments/configs/common_training_recipe.json"
    recipe = json.loads(recipe_path.read_text())
    required = {"optimizer": "AdamW", "learning_rate": 1e-4, "weight_decay": 1e-4,
                "fine_tuning": "full", "batch_size": 8, "scheduler": "none", "maximum_epochs": 25,
                "early_stopping_patience": 5, "workers": 4, "precision": "fp32", "seed": 42,
                "pin_memory": True, "persistent_workers": True, "image_size": [224, 224]}
    if any(recipe[k] != v for k, v in required.items()):
        raise ValueError("Frozen recipe does not match geometry authorization.")
    sources = ["src/experiment_runtime.py", "src/experiment_preprocessing.py",
               "src/experiment_training.py", "experiments/geometry_ablation.py"]
    spec = {"study": "geometry_ablation_v1", "execution_order": [[f, g] for f in range(1, 6) for g in GEOMETRIES],
            "recipe_sha256": digest(recipe_path), "source_sha256": {n: digest(PROJECT / n) for n in sources},
            "baseline_sha256": {n: digest(PROJECT / n) for n in SAVED_FILES},
            "pretrained_weights_sha256": digest(WEIGHTS), "environment": environment(),
            "panel_rule": "Fold-1 training; two lowest SHA-256 images per class; no augmentation",
            "panel_samples": sample_records(roles.records(1, "train")).sha256_hash.tolist(),
            "xai_rule": "two lowest validation SHA-256 images per class per fold; predicted-class logit",
            "xai_samples": {str(f): sample_records(roles.records(f, "validation")).sha256_hash.tolist() for f in range(1, 6)},
            "hirescam_target_layer": "features.denseblock4", "border_width": 8,
            "padding_sensitivity_uint8_fill": 128, "sensitivity_scope": "synthetic G1 padding only; resized source unchanged",
            "selection": "fold-local BEST internal-validation macro-F1 only; exact tie order G1,G2,G3",
            "outer_access": False}
    path = ROOT / "prespecified_protocol.json"
    if path.exists():
        if json.loads(path.read_text()) != spec:
            raise ValueError("Prespecified protocol changed; refusing duplicate or altered fits.")
    else:
        atomic_json(path, spec)
    panel = ROOT / "geometry_safety_panel.png"
    if not panel.exists():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        rows = sample_records(roles.records(1, "train"))
        figure, axes = plt.subplots(len(rows), 3, figsize=(12, 3 * len(rows)))
        details = []
        for i, row in rows.iterrows():
            for j, g in enumerate(GEOMETRIES):
                result = load_canonical(PROJECT / "chest_xray", row, geometry=g, contrast="C1", role="train")
                d = asdict(result.geometry)
                expected = geometry_details(*result.geometry.original, g)
                assert tuple(d["resized"]) == (expected["resized_width"], expected["resized_height"])
                assert tuple(d["padding"]) == tuple(expected["padding_" + s] for s in ("left", "top", "right", "bottom"))
                assert tuple(d["crop"]) == tuple(expected["crop_" + s] for s in ("left", "top", "right", "bottom"))
                assert np.isclose(result.synthetic_padding.mean(), expected["padding_fraction"])
                assert result.pixels.shape == (224, 224)
                details.append(dict(sha256_hash=row.sha256_hash, target_label=row.target_label, geometry=g, **expected))
                axes[i, j].imshow(result.pixels, cmap="gray", vmin=0, vmax=1)
                axes[i, j].set_title(f"{g}: {row.target_label}\n{row.sha256_hash[:12]}", fontsize=9)
                axes[i, j].axis("off")
        figure.suptitle("Training-only deterministic geometry implementation check; no visual selection")
        figure.tight_layout(rect=(0, 0, 1, .975))
        figure.savefig(panel, dpi=200)
        plt.close(figure)
        pd.DataFrame(details).to_csv(ROOT / "geometry_safety_metadata.csv", index=False)
    return recipe, spec


def geometry_statistics(roles, fold, geometry):
    path = ROOT / f"fold{fold}_{geometry}_geometry_statistics.csv"
    if path.exists():
        return pd.read_csv(path)
    manifest = pd.read_csv(PROJECT / SAVED_FILES[0]).set_index("sha256_hash")
    rows = []
    for role in ("train", "validation"):
        for row in roles.records(fold, role).itertuples():
            m = manifest.loc[row.sha256_hash]
            rows.append(dict(fold=fold, geometry=geometry, role=role, sha256_hash=row.sha256_hash,
                             target_label=row.target_label, **geometry_details(m.width, m.height, geometry)))
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False)
    return frame


def config_for(roles, fold, geometry, recipe, spec, initial_hash):
    return {"fold": fold, "stage": "SCIENTIFIC_GEOMETRY_ABLATION", "architecture": "DenseNet-121",
            "geometry": geometry, "contrast": "C1", "augmentation": "A1", "seed": 42,
            "class_weights": training_weights(roles.records(fold, "train").target_label),
            "precision": "fp32", "maximum_epochs": 25, "patience": 5, "optimizer": "AdamW",
            "learning_rate": 1e-4, "weight_decay": 1e-4, "scheduler": "none", "fine_tuning": "full",
            "batch_size": 8, "workers": 4, "image_size": [224, 224], "pin_memory": True,
            "persistent_workers": True, "baseline_sha256": spec["baseline_sha256"],
            "pretrained_weights_sha256": spec["pretrained_weights_sha256"],
            "initial_model_sha256": initial_hash, "frozen_recipe_sha256": spec["recipe_sha256"],
            "source_sha256": spec["source_sha256"], "outer_access": False}


def candidate(roles, fold, geometry, recipe, spec):
    import torch
    reproducibility(42)
    model = initial_model(WEIGHTS)
    initial_hash = model_hash(model)
    initialization_path = ROOT / "initialization.json"
    if initialization_path.exists():
        if json.loads(initialization_path.read_text())["model_sha256"] != initial_hash:
            raise AssertionError("Candidate initialization differs from the common reference.")
    else:
        atomic_json(initialization_path, {"model_sha256": initial_hash, "seed": 42,
                                         "weights_enum": "DenseNet121_Weights.IMAGENET1K_V1"})
    model.cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    config = config_for(roles, fold, geometry, recipe, spec, initial_hash)
    recovery = EpochRecovery(ROOT / "runs", config, spec["environment"])
    directory = recovery.registry.directory
    status = recovery.registry.record["status"]
    if status == "FAILED":
        raise RuntimeError(f"Failed run needs diagnosis, never a duplicate fit: {directory}")
    if status != "COMPLETED":
        if shutil.disk_usage(ROOT).free < 3 * 1024**3:
            raise RuntimeError("Insufficient checkpoint disk headroom; no files removed.")
        atomic_json(ROOT / "progress.json", {"status": "RUNNING", "fold": fold, "geometry": geometry,
                                             "run_id": recovery.registry.run_id, "outer_access": False})
        if status == "PLANNED":
            recovery.start()
        elif (directory / "LAST.pt").exists():
            recovery.resume(model, optimizer)
            print(f"RESUME same run_id={recovery.registry.run_id} from completed epoch={recovery.completed_epoch}", flush=True)
        else:
            # No completed epoch exists yet; replay epoch 1 under the same ID.
            if status == "RUNNING":
                recovery.registry.transition("INTERRUPTED")
            recovery.registry.transition("RUNNING", recovery_note="No LAST exists; replay first epoch of same fit")
        loaders = saved_loaders(roles, fold=fold, workers=4, geometry=geometry)
        try:
            train_internal_epochs(model, optimizer, None, loaders, recovery, authorized=True)
        finally:
            shutdown_loaders(loaders)
    # LAST is authoritative even if the auxiliary history file was interrupted.
    last = torch.load(directory / "LAST.pt", map_location="cpu", weights_only=False)
    history = last["history"]
    atomic_json(directory / "epoch_history.json", history)
    pd.json_normalize(history).to_csv(directory / "epoch_history.csv", index=False)
    best = history[last["best_epoch"] - 1]
    result = {"fold": fold, "geometry": geometry, "run_id": recovery.registry.run_id,
              "directory": str(directory), "epochs_completed": last["completed_epoch"],
              "best_epoch": last["best_epoch"], "best_validation_macro_f1": last["validation_best"],
              "best_checkpoint": last["best_checkpoint"], "best_metrics": best["validation_metrics"],
              "training_seconds": sum(e["training_seconds"] for e in history),
              "validation_seconds": sum(e["validation_seconds"] for e in history),
              "resume_events": recovery.registry.record.get("resume_events", []),
              "initial_model_sha256": initial_hash, "outer_access": False}
    atomic_json(directory / "result.json", result)
    del model, optimizer, last
    gc.collect(); torch.cuda.empty_cache()
    return result


def summarize(results, selections):
    rows = []
    for r in results:
        m = r["best_metrics"]
        row = {k: r[k] for k in ("fold", "geometry", "epochs_completed", "best_epoch", "best_validation_macro_f1")}
        row.update(balanced_accuracy=m["balanced_accuracy"], training_time=r["training_seconds"],
                   selected_for_fold=(selections[str(r["fold"])]["selected_geometry"] == r["geometry"]
                                      if str(r["fold"]) in selections else None))
        for short, label in zip(("normal", "bacterial", "viral"), LABELS):
            row[short + "_recall"] = m["per_class"][label]["recall"]
            row[short + "_f1"] = m["per_class"][label]["f1"]
        rows.append(row)
    if rows:
        pd.DataFrame(rows).to_csv(ROOT / "validation_summary.csv", index=False)
    if selections:
        pd.DataFrame(list(selections.values())).to_csv(ROOT / "fold_geometry_selection.csv", index=False)


def validation_diagnostics(roles, result, spec):
    import torch
    from scipy.stats import spearmanr, kruskal
    fold, geometry = result["fold"], result["geometry"]
    directory = Path(result["directory"])
    destination = directory / "validation_diagnostics.json"
    if destination.exists():
        return
    reproducibility(42)
    model = initial_model(WEIGHTS)
    state = torch.load(result["best_checkpoint"], map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"]); del state
    model.cuda().eval()
    loaders = saved_loaders(roles, fold=fold, workers=4, geometry=geometry)
    statistics = geometry_statistics(roles, fold, geometry).set_index("sha256_hash")
    rows, actual, base_predictions, alternative_predictions = [], [], [], []
    mean = torch.tensor([.485, .456, .406], device="cuda").view(3, 1, 1)
    std = torch.tensor([.229, .224, .225], device="cuda").view(3, 1, 1)
    neutral = (128 / 255 - mean) / std
    try:
        with torch.inference_mode():
            for x, y, hashes in loaders["validation"]:
                x = x.cuda(non_blocking=True)
                probabilities = model(x).softmax(1).cpu().numpy()
                alternative = None
                if geometry == "G1":
                    changed = x.clone()
                    for i, sha in enumerate(hashes):
                        s = statistics.loc[sha]
                        mask = torch.ones((224, 224), dtype=torch.bool, device="cuda")
                        left, top = int(s.padding_left), int(s.padding_top)
                        width, height = int(s.resized_width), int(s.resized_height)
                        mask[top:top + height, left:left + width] = False
                        changed[i, :, mask] = neutral.expand(3, 224, 224)[:, mask]
                        assert torch.equal(changed[i, :, ~mask], x[i, :, ~mask])
                    alternative = model(changed).softmax(1).cpu().numpy()
                for i, sha in enumerate(hashes):
                    target = int(y[i]); pred = int(probabilities[i].argmax())
                    row = {"sha256_hash": sha, "target_label": LABELS[target], "prediction": LABELS[pred],
                           "correct": pred == target, "padding_fraction": float(statistics.loc[sha].padding_fraction)}
                    actual.append(LABELS[target]); base_predictions.append(LABELS[pred])
                    for c, label in enumerate(LABELS):
                        row["probability_" + label] = float(probabilities[i, c])
                        if alternative is not None:
                            row["alternative_probability_" + label] = float(alternative[i, c])
                            row["probability_delta_" + label] = float(alternative[i, c] - probabilities[i, c])
                    if alternative is not None:
                        ap = int(alternative[i].argmax()); alternative_predictions.append(LABELS[ap])
                        row["alternative_prediction"] = LABELS[ap]
                        row["class_changed"] = ap != pred
                    rows.append(row)
    finally:
        shutdown_loaders(loaders)
    frame = pd.DataFrame(rows)
    frame.to_csv(directory / "internal_validation_predictions.csv", index=False)
    base_metrics = classification_metrics(actual, base_predictions)
    if not np.isclose(base_metrics["macro_f1"], result["best_validation_macro_f1"], rtol=0, atol=1e-12):
        raise AssertionError("BEST checkpoint inference does not reproduce recorded validation macro-F1.")
    report = {"scope": "internal validation only; descriptive; never selection", "base_metrics": base_metrics}
    if geometry == "G1":
        associations = {}
        for field in ["correct"] + ["probability_" + label for label in LABELS]:
            rho, p = spearmanr(frame.padding_fraction, frame[field].astype(float))
            associations[field] = {"spearman_rho": float(rho) if np.isfinite(rho) else None,
                                   "p_descriptive_unadjusted": float(p) if np.isfinite(p) else None}
        by_class = frame.groupby("target_label").padding_fraction.agg(["count", "mean", "median", "min", "max"])
        by_class.to_csv(directory / "padding_by_true_class.csv")
        h, p = kruskal(*(frame.loc[frame.target_label == label, "padding_fraction"] for label in LABELS))
        alternative_metrics = classification_metrics(actual, alternative_predictions)
        report.update(padding_associations=associations, padding_true_class_kruskal={"H": float(h), "p_descriptive_unadjusted": float(p)},
                      sensitivity={"uint8_fill": 128, "baseline_macro_f1": base_metrics["macro_f1"],
                                   "alternative_macro_f1": alternative_metrics["macro_f1"],
                                   "macro_f1_delta": alternative_metrics["macro_f1"] - base_metrics["macro_f1"],
                                   "class_changes": int(frame.class_changed.sum()), "n": len(frame),
                                   "mean_absolute_probability_change": float(frame[["probability_delta_" + l for l in LABELS]].abs().to_numpy().mean()),
                                   "max_absolute_probability_change": float(frame[["probability_delta_" + l for l in LABELS]].abs().to_numpy().max())})
    xai_records = roles.records(fold, "validation").set_index("sha256_hash")
    xai = []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 3, figsize=(12, 8))
    for i, sha in enumerate(spec["xai_samples"][str(fold)]):
        row = xai_records.loc[sha].to_dict(); row["sha256_hash"] = sha
        transformed = load_canonical(PROJECT / "chest_xray", row, geometry=geometry, contrast="C1", role="validation")
        tensor = torch.from_numpy(pretrained_representation(transformed.pixels,
                    published_mean=(.485, .456, .406), published_std=(.229, .224, .225))).unsqueeze(0).cuda()
        with torch.no_grad():
            target = int(model(tensor).argmax(1).item())
        model.zero_grad(set_to_none=True)
        cam = hirescam(model, model.features.denseblock4, tensor, target, role="validation")[0]
        regions = shortcut_regions(transformed, cam, border_width=8)
        xai.append({"sha256_hash": sha, "target_label": row["target_label"], "attribution_target": LABELS[target], **regions})
        np.save(directory / f"hirescam_{sha[:16]}.npy", cam)
        ax = axes.flat[i]; ax.imshow(transformed.pixels, cmap="gray", vmin=0, vmax=1)
        ax.imshow(cam, cmap="inferno", alpha=.45, vmin=0, vmax=1)
        ax.set_title(f"{row['target_label']} / predicted {LABELS[target]}\n{sha[:12]}", fontsize=8); ax.axis("off")
    figure.suptitle(f"Fold {fold} {geometry}: internal-validation HiResCAM; shortcut-risk evidence only")
    figure.tight_layout(rect=(0, 0, 1, .95)); figure.savefig(directory / "hirescam_validation_panel.png", dpi=180); plt.close(figure)
    report["hirescam"] = {"target_layer": "features.denseblock4", "border_width": 8, "samples": xai,
                          "limitation": "coarse resized attribution, small prespecified sample; no clinical localization claim"}
    atomic_json(destination, report)
    del model
    gc.collect(); torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-geometry-ablation", action="store_true", required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not args.authorize_geometry_ablation:
        parser.error("Explicit authorization required.")
    ROOT.mkdir(exist_ok=True)
    roles = SavedRoles(PROJECT)
    recipe, spec = prepare(roles)
    if args.prepare_only:
        print("Prespecified training-only geometry panel generated; no training performed.", flush=True)
        return
    results, selections = [], {}
    for fold in range(1, 6):
        fold_results = []
        for geometry in GEOMETRIES:
            print(f"SCIENTIFIC GEOMETRY ABLATION: fold={fold}, geometry={geometry}; outer images locked", flush=True)
            geometry_statistics(roles, fold, geometry)
            r = candidate(roles, fold, geometry, recipe, spec)
            results.append(r); fold_results.append(r)
            summarize(results, selections)
        selected = min(fold_results, key=lambda r: (-r["best_validation_macro_f1"], GEOMETRIES.index(r["geometry"])))
        selection = {"fold": fold, **{r["geometry"] + "_macro_f1": r["best_validation_macro_f1"] for r in fold_results},
                     "selected_geometry": selected["geometry"],
                     "selection_reason": "highest fold-local BEST validation macro-F1; exact ties G1,G2,G3"}
        selections[str(fold)] = selection
        # Lock fold selection before any attribution or padding intervention.
        atomic_json(ROOT / f"fold{fold}_selection_locked.json", selection)
        summarize(results, selections)
        for r in fold_results:
            validation_diagnostics(roles, r, spec)
    atomic_json(ROOT / "completed_runs.json", results)
    atomic_json(ROOT / "progress.json", {"status": "COMPLETED", "fits": 15, "outer_access": False})
    print("ALL 15 GEOMETRY FITS COMPLETED; no outer evaluation performed.", flush=True)


if __name__ == "__main__":
    main()
