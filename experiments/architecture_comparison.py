"""I execute the final ten-fit architecture comparison with immutable preprocessing."""

import argparse
import gc
import json
from pathlib import Path
import shutil
import statistics
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import pandas as pd
from src.experiment_architecture import (ARCHITECTURES, LOCKED_GCA, MEAN, STD, official_spec,
    build_model, verify_weight_file, verified_class_weights, architecture_loaders,
    train_architecture_epochs, select_architecture, image_contract)
from src.experiment_runtime import (EpochRecovery, atomic_json, reproducibility, environment, shutdown_loaders, fingerprint)
from src.experiment_training import SavedRoles, SAVED_FILES, LABELS, digest
from experiments.checkpoint3_engineering import model_hash

ROOT = PROJECT / "experiments/architecture_comparison_v1"
PREVIOUS = PROJECT / "experiments/augmentation_ablation_v1"


class ArchitectureRecovery(EpochRecovery):
    def save_epoch(self, *args, **kwargs):
        if shutil.disk_usage(self.registry.directory).free < 3 * 1024**3:
            raise RuntimeError("Checkpoint headroom below 3 GiB; no evidence removed or recipe changed.")
        return super().save_epoch(*args, **kwargs)


def describe_result(fold, name, checkpoint, history, config, metadata, directory, run_id, resume_events):
    best = max(range(len(history)), key=lambda i: history[i]["validation_metrics"]["macro_f1"])
    record = history[best]
    if Path(checkpoint).name != f"BEST_epoch_{record['epoch']:03d}.pt":
        raise ValueError("Checkpoint does not match earliest BEST validation epoch.")
    return {"fold": fold, "geometry": config["geometry"], "contrast": config["contrast"],
            "augmentation": config["augmentation"], "architecture": name, "run_id": run_id,
            "directory": str(directory), "best_epoch": record["epoch"], "epochs_completed": len(history),
            "validation_metrics": record["validation_metrics"], "best_checkpoint": str(checkpoint),
            "best_checkpoint_sha256": digest(checkpoint), "checkpoint_size_bytes": Path(checkpoint).stat().st_size,
            "parameter_count": metadata["parameter_count"], "weight_enum": metadata["weight_enum"],
            "training_seconds": sum(e["training_seconds"] for e in history),
            "validation_seconds": sum(e["validation_seconds"] for e in history),
            "median_epoch_seconds": statistics.median(e["epoch_seconds"] for e in history),
            "peak_allocated_bytes": max(e["peak_allocated_bytes"] for e in history),
            "peak_reserved_bytes": max(e["peak_reserved_bytes"] for e in history),
            "separate_model_inference_seconds": None,
            "inference_timing_note": "not separately benchmarked; validation time includes loading, transfers, loss and predictions",
            "resume_events": resume_events, "outer_access": False}


def dense_references(roles, metadata):
    locks = pd.read_csv(PREVIOUS / "final_preprocessing_lock.csv")
    if len(locks) != 5 or set(locks.fold) != set(LOCKED_GCA) or not locks.fold.is_unique:
        raise ValueError("The authoritative preprocessing lock must have five unique folds.")
    references, weights = {}, {}
    for lock in locks.itertuples(index=False):
        fold = int(lock.fold)
        if (lock.geometry, lock.contrast, lock.augmentation) != LOCKED_GCA[fold]:
            raise ValueError("Accepted G/C/A differs.")
        previous = json.loads((PREVIOUS / f"fold{fold}_best_validation_metrics.json").read_text())[lock.augmentation]
        if previous["best_checkpoint"] != lock.checkpoint_path or digest(lock.checkpoint_path) != lock.checkpoint_sha256:
            raise ValueError("Accepted DenseNet checkpoint changed.")
        if previous["best_checkpoint_sha256"] != lock.checkpoint_sha256:
            raise ValueError("DenseNet evidence/hash conflict.")
        directory = Path(lock.checkpoint_path).parent
        registry = json.loads((directory / "registry.json").read_text())
        history = json.loads((directory / "epoch_history.json").read_text())
        weights[str(fold)] = verified_class_weights(roles, fold, registry["config"]["class_weights"])
        result = describe_result(fold, "DenseNet-121", lock.checkpoint_path, history, registry["config"],
                                 metadata["DenseNet-121"], directory, registry["run_id"],
                                 registry.get("resume_events", []))
        if (result["best_epoch"] != lock.best_epoch or result["validation_metrics"] != previous["validation_metrics"]
                or abs(result["validation_metrics"]["macro_f1"] - lock.validation_macro_f1) > 1e-14):
            raise ValueError("Accepted DenseNet metric/checkpoint mismatch.")
        references[str(fold)] = result
    return references, weights


def prepare(roles):
    feasibility = json.loads((ROOT / "feasibility.json").read_text())
    if len(feasibility) != 2 or [r["architecture"] for r in feasibility] != list(ARCHITECTURES[1:]):
        raise ValueError("Both prespecified feasibility checks are required.")
    if any(r["status"] != "PASS" or r["batch_size"] != 8 or r["precision"] != "fp32" for r in feasibility):
        raise ValueError("Failed feasibility blocks scientific execution.")
    inventory = json.loads((ROOT / "official_weight_inventory.json").read_text())
    metadata = {}
    for name in ARCHITECTURES:
        entry = inventory[name]
        if verify_weight_file(name, entry["cached_weight_path"]) != entry["weight_sha256"]:
            raise ValueError("Official cached weight changed.")
        reproducibility(42)
        model = build_model(name, entry["cached_weight_path"])
        metadata[name] = dict(entry, parameter_count=sum(p.numel() for p in model.parameters()),
            initial_model_sha256=model_hash(model), **image_contract(),
            head_replacement="only " + entry["head"] + " -> Linear(in_features, 3)",
            default_weight_resize_crop_applied=False, normalization_only=True)
        del model; gc.collect()
    refs, weights = dense_references(roles, metadata)
    recipe_path = PROJECT / "experiments/configs/common_training_recipe.json"
    recipe = json.loads(recipe_path.read_text())
    expected = {"optimizer": "AdamW", "learning_rate": 1e-4, "weight_decay": 1e-4,
                "batch_size": 8, "workers": 4, "precision": "fp32", "maximum_epochs": 25,
                "early_stopping_patience": 5, "scheduler": "none", "fine_tuning": "full",
                "seed": 42, "image_size": [224, 224], "pin_memory": True, "persistent_workers": True}
    if any(recipe.get(k) != v for k, v in expected.items()):
        raise ValueError("Frozen recipe changed.")
    sources = ["src/experiment_architecture.py", "experiments/architecture_comparison.py",
               "experiments/architecture_preflight.py", "tests/test_experiment_architecture.py",
               "src/experiment_preprocessing.py", "src/phase2_pipeline.py", "src/experiment_runtime.py",
               "src/experiment_training.py", "src/experiment_evaluation.py", "src/experiment_contrast.py",
               "src/experiment_augmentation.py", "experiments/checkpoint3_engineering.py"]
    spec = {"study": "architecture_comparison_v1", "new_fit_count": 10, "DenseNet_retrained": False,
            "order": [[f, n] for f in range(1, 6) for n in ARCHITECTURES[1:]],
            "GCA": {str(f): list(v) for f, v in LOCKED_GCA.items()}, "architecture_metadata": metadata,
            "DenseNet_references": refs, "training_class_weights": weights,
            "preprocessing_lock_sha256": digest(PREVIOUS / "final_preprocessing_lock.csv"),
            "baseline_sha256": {p: digest(PROJECT / p) for p in SAVED_FILES},
            "recipe_sha256": digest(recipe_path), "environment": environment(),
            "source_sha256": {p: digest(PROJECT / p) for p in sources},
            "selection": "highest fold-local BEST internal-validation macro-F1 only; no minimum delta",
            "architecture_exact_tie_order": list(ARCHITECTURES), "checkpoint_tie": "earlier epoch",
            "outer_access": False, "XAI": False,
            "preprocessing_order": "native uint8 grayscale -> locked C -> locked G -> training-only locked A -> float32/255 -> RGB replication -> published normalization; no second resize/crop",
            "native_architecture_dropout_and_stochastic_depth": "retained at official torchvision builder defaults in training; disabled by model.eval() for validation"}
    path = ROOT / "prespecified_protocol.json"
    if path.exists() and json.loads(path.read_text()) != spec:
        raise ValueError("Frozen architecture specification differs; no duplicate fit permitted.")
    if not path.exists(): atomic_json(path, spec)
    return spec


def existing_run_config(expected, runs_directory, bridge_path):
    """I retain the original identity only for a documented, source-only logging repair."""
    matches = []
    for path in Path(runs_directory).glob("*/registry.json"):
        registry = json.loads(path.read_text())
        if registry["config"]["fold"] == expected["fold"] and registry["config"]["architecture"] == expected["architecture"]:
            matches.append(registry)
    if not matches:
        return expected
    if len(matches) != 1:
        raise ValueError("Multiple identities exist for one scientific candidate; no fit allowed.")
    registry = matches[0]
    original = registry["config"]
    if original == expected:
        return original
    changed = {key for key in set(original) | set(expected) if original.get(key) != expected.get(key)}
    bridge = json.loads(Path(bridge_path).read_text())
    if (changed != {"source_sha256"} or registry["run_id"] != bridge["original_run_id"]
            or fingerprint(original) != bridge["original_config_fingerprint"]
            or original["source_sha256"] != bridge["original_source_sha256"]
            or expected["source_sha256"] != bridge["repaired_source_sha256"]):
        raise ValueError("Only the documented post-commit logging-import repair may retain an earlier source identity.")
    return original


def fit(roles, fold, name, spec):
    import torch
    reproducibility(42)
    torch.set_num_threads(1)
    metadata = spec["architecture_metadata"][name]
    model = build_model(name, metadata["cached_weight_path"])
    if model_hash(model) != metadata["initial_model_sha256"]:
        raise ValueError("Independent official initialization differs from frozen identity.")
    model.cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    geometry, contrast, augmentation = LOCKED_GCA[fold]
    config = {"fold": fold, "stage": "SCIENTIFIC_ARCHITECTURE_COMPARISON", "architecture": name,
            "geometry": geometry, "contrast": contrast, "augmentation": augmentation, "seed": 42,
            "class_weights": verified_class_weights(roles, fold, spec["training_class_weights"][str(fold)]),
            "precision": "fp32", "maximum_epochs": 25, "patience": 5, "optimizer": "AdamW",
            "learning_rate": 1e-4, "weight_decay": 1e-4, "scheduler": "none", "fine_tuning": "full",
            "batch_size": 8, "workers": 4, "image_size": [224, 224], "pin_memory": True,
            "persistent_workers": True, "normalization_mean": list(MEAN), "normalization_std": list(STD),
            "weight_enum": metadata["weight_enum"], "pretrained_weights_sha256": metadata["weight_sha256"],
            "initial_model_sha256": metadata["initial_model_sha256"], "baseline_sha256": spec["baseline_sha256"],
            "source_sha256": spec["source_sha256"], "recipe_sha256": spec["recipe_sha256"],
            "preprocessing_lock_sha256": spec["preprocessing_lock_sha256"], "outer_access": False}
    config = existing_run_config(config, ROOT / "runs", ROOT / "epoch1_logging_repair.json")
    recovery = ArchitectureRecovery(ROOT / "runs", config, spec["environment"])
    directory, status = recovery.registry.directory, recovery.registry.record["status"]
    if status == "FAILED": raise RuntimeError(f"Failed run needs diagnosis, not another fit: {directory}")
    if status != "COMPLETED":
        atomic_json(ROOT / "progress.json", {"status": "RUNNING", "fold": fold, "architecture": name,
                    "geometry": geometry, "contrast": contrast, "augmentation": augmentation,
                    "run_id": recovery.registry.run_id, "outer_access": False})
        if status == "PLANNED": recovery.start()
        elif (directory / "LAST.pt").exists():
            recovery.resume(model, optimizer)
            print(f"RESUME SAME RUN {recovery.registry.run_id} after epoch {recovery.completed_epoch}", flush=True)
        else:
            if status == "RUNNING": recovery.registry.transition("INTERRUPTED")
            recovery.registry.transition("RUNNING", recovery_note="No LAST; replay first epoch of same fit")
        loaders = architecture_loaders(roles, fold)
        try:
            train_architecture_epochs(model, optimizer, None, loaders, recovery, authorized=True)
        finally:
            shutdown_loaders(loaders)
    last = torch.load(directory / "LAST.pt", map_location="cpu", weights_only=False)
    history = last["history"]
    atomic_json(directory / "epoch_history.json", history)
    pd.json_normalize(history).to_csv(directory / "epoch_history.csv", index=False)
    result = describe_result(fold, name, last["best_checkpoint"], history, config, metadata,
                             directory, recovery.registry.run_id, recovery.registry.record.get("resume_events", []))
    if result["best_epoch"] != last["best_epoch"]: raise ValueError("LAST/BEST history conflict.")
    atomic_json(directory / "result.json", result)
    del last, optimizer, model
    gc.collect(); torch.cuda.empty_cache()
    return result


def save_tables(results):
    rows, selections, locks = [], [], []
    for fold in range(1, 6):
        candidates = [r for r in results if r["fold"] == fold]
        complete = {r["architecture"] for r in candidates} == set(ARCHITECTURES)
        selected = select_architecture({r["architecture"]: r["validation_metrics"]["macro_f1"] for r in candidates}) if complete else None
        for r in candidates:
            metrics = r["validation_metrics"]
            row = {k: r[k] for k in ("fold", "geometry", "contrast", "augmentation", "architecture", "best_epoch", "epochs_completed")}
            row.update(validation_macro_f1=metrics["macro_f1"], balanced_accuracy=metrics["balanced_accuracy"])
            for short, label in zip(("normal", "bacterial", "viral"), LABELS):
                for metric in ("recall", "f1"): row[short + "_" + metric] = metrics["per_class"][label][metric]
            row.update(training_time=r["training_seconds"], validation_time=r["validation_seconds"],
                       peak_vram=r["peak_allocated_bytes"], peak_reserved_vram=r["peak_reserved_bytes"],
                       parameter_count=r["parameter_count"], checkpoint_size=r["checkpoint_size_bytes"],
                       median_epoch_seconds=r["median_epoch_seconds"],
                       selected_for_fold=(r["architecture"] == selected) if complete else None)
            rows.append(row)
        if complete:
            chosen = next(r for r in candidates if r["architecture"] == selected)
            if digest(chosen["best_checkpoint"]) != chosen["best_checkpoint_sha256"]:
                raise ValueError("Selected checkpoint changed before locking.")
            scores = {r["architecture"]: r["validation_metrics"]["macro_f1"] for r in candidates}
            selections.append({"fold": fold, "DenseNet_macro_f1": scores[ARCHITECTURES[0]],
                    "EfficientNet_macro_f1": scores[ARCHITECTURES[1]], "ConvNeXt_macro_f1": scores[ARCHITECTURES[2]],
                    "selected_architecture": selected, "selected_checkpoint_path": chosen["best_checkpoint"],
                    "selected_checkpoint_sha256": chosen["best_checkpoint_sha256"],
                    "selection_reason": "highest fold-local BEST validation macro-F1; exact tie DenseNet, EfficientNet, ConvNeXt"})
            locks.append({"fold": fold, **{k: chosen[k] for k in ("geometry", "contrast", "augmentation", "architecture")},
                    "validation_macro_f1": chosen["validation_metrics"]["macro_f1"], "best_epoch": chosen["best_epoch"],
                    "checkpoint_path": chosen["best_checkpoint"], "checkpoint_sha256": chosen["best_checkpoint_sha256"],
                    "weight_enum": chosen["weight_enum"], "image_size": "224x224", "class_order": "|".join(LABELS)})
    pd.DataFrame(rows).to_csv(ROOT / "architecture_comparison.csv", index=False)
    if selections:
        pd.DataFrame(selections).to_csv(ROOT / "architecture_selection.csv", index=False)
        pd.DataFrame(locks).to_csv(ROOT / "final_flat_model_lock.csv", index=False)
    atomic_json(ROOT / "candidate_results.json", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-architecture-comparison", action="store_true", required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    roles = SavedRoles(PROJECT)
    spec = prepare(roles)
    if args.prepare_only:
        print("Protocol, ten run definitions and DenseNet references verified; zero new fits.", flush=True)
        return
    results = []
    for fold in range(1, 6):
        results.append(spec["DenseNet_references"][str(fold)])
        for name in ARCHITECTURES[1:]:
            print(f"SCIENTIFIC FIT fold={fold} architecture={name} G/C/A={LOCKED_GCA[fold]}; outer sealed", flush=True)
            results.append(fit(roles, fold, name, spec))
            save_tables(results)
    atomic_json(ROOT / "progress.json", {"status": "COMPLETED", "new_fits": 10,
                "DenseNet_retrained": False, "candidate_rows": len(results), "outer_access": False})
    print("ALL TEN NEW FITS COMPLETED; FINAL FLAT LOCK WRITTEN; NO HIERARCHICAL OR OUTER EXECUTION", flush=True)


if __name__ == "__main__": main()
