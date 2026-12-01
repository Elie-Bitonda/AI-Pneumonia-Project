"""I route approved A2 and audit consumed training transforms without changing prior stages."""

from pathlib import Path
import numpy as np

from .experiment_runtime import (CanonicalImages, EpochOrder, atomic_json, shutdown_loaders)
from .experiment_contrast import contrast_worker
from .experiment_training import LABELS, sample_seed, training_weights, require_image_predictors

AUDIT_FIELDS = ("rotation_degrees", "translation_x_fraction", "translation_y_fraction",
                "scale", "shear_degrees", "gamma", "affine_fill_fraction",
                "intensity_min", "intensity_max", "synthetic_padding_fraction")


def audit_vector(result):
    """I validate the actual approved transform, not a separately sampled parameter set."""
    p = result.augmentation_parameters
    if p.get("policy") != "A2" or result.pixels.shape != (224, 224):
        raise ValueError("Actual A2 output required.")
    affine = np.asarray(p["inverse_affine"], dtype=float).reshape(2, 3)
    if not np.isfinite(affine).all() or np.linalg.det(affine[:, :2]) <= 0:
        raise ValueError("Invalid composed inverse affine.")
    if result.pixels.dtype != np.float32 or not np.isfinite(result.pixels).all():
        raise ValueError("Finite float32 intensity output required.")
    if np.any(result.synthetic_padding & result.augmentation_fill):
        raise ValueError("Padding and affine fill must remain separate.")
    vector = np.array([p["rotation_degrees"], p["translation_pixels"][0] / 224,
                       p["translation_pixels"][1] / 224, p["scale"], p["shear_degrees"],
                       p["gamma"], result.augmentation_fill.mean(), result.pixels.min(),
                       result.pixels.max(), result.synthetic_padding.mean()], dtype=np.float64)
    validate_audit_vectors(vector[None, :])
    return vector


def validate_audit_vectors(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(AUDIT_FIELDS) or not np.isfinite(values).all():
        raise ValueError("Finite augmentation audit vectors required.")
    lower = np.array([-5, -.02, -.02, .9, -5, .8, 0, 0, 0, 0])
    upper = np.array([5, .02, .02, 1.1, 5, 1.2, 1, 1, 1, 1])
    if (values < lower - 1e-12).any() or (values > upper + 1e-12).any():
        raise ValueError("Approved bounds or intensity domain exceeded.")
    if (values[:, 7] > values[:, 8]).any():
        raise ValueError("Invalid post-transform intensity range.")


class A2Images(CanonicalImages):
    training_augmentation = "A2"

    def __init__(self, root, records, role, fold=1, seed=42, geometry="G1", contrast="C1"):
        super().__init__(root, records, role, fold, seed, geometry)
        if contrast not in {"C1", "C2"}:
            raise ValueError("Only the locked contrast policies are allowed.")
        self.contrast_policy = contrast

    def __getitem__(self, epoch_index):
        import torch
        from .experiment_preprocessing import load_canonical
        from .phase2_pipeline import pretrained_representation
        epoch, index = epoch_index
        row = self.records[index]
        result = load_canonical(self.root, row, geometry=self.geometry, contrast=self.contrast_policy,
                    clip_limit=2.0, tile_grid=(8, 8), role=self.role,
                    augmentation="A2" if self.role == "train" else None,
                    seed=sample_seed(self.seed, self.fold, epoch, row["sha256_hash"]))
        values = pretrained_representation(result.pixels, published_mean=(.485, .456, .406),
                                           published_std=(.229, .224, .225))
        output = (torch.from_numpy(values), LABELS.index(row["target_label"]), row["sha256_hash"])
        return (*output, audit_vector(result)) if self.role == "train" else output


class AuditedTrainingLoader:
    """I summarize consumed batches in the parent process, independent of prefetch.

    A completed-iteration audit precedes validation/LAST. Recovery treats LAST
    as authoritative and replays any uncommitted epoch, replacing its audit.
    No prefetched-but-unused transformation is counted as a model update.
    """
    def __init__(self, loader, directory):
        self.loader, self.directory = loader, Path(directory)

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        epoch = self.loader.sampler.epoch
        n, batches, with_fill, fill_sum = 0, 0, 0, 0.
        minima, maxima = np.full(len(AUDIT_FIELDS), np.inf), np.full(len(AUDIT_FIELDS), -np.inf)
        for x, y, hashes, statistics in self.loader:
            values = statistics.numpy()
            validate_audit_vectors(values)
            n += len(values); batches += 1
            minima = np.minimum(minima, values.min(axis=0))
            maxima = np.maximum(maxima, values.max(axis=0))
            fill_sum += float(values[:, 6].sum())
            with_fill += int((values[:, 6] > 0).sum())
            yield x, y, hashes
        if n != len(self.loader.dataset):
            raise ValueError("Training audit did not cover the complete active role.")
        report = {"epoch": epoch, "status": "COMPLETE_TRAINING_ITERATION",
                  "scope": "consumed actual-training transforms; LAST determines committed epochs",
                  "samples": n, "batches": batches, "rejected_or_invalid_transformations": 0,
                  "ranges": {field: {"minimum": float(minima[i]), "maximum": float(maxima[i])}
                             for i, field in enumerate(AUDIT_FIELDS)},
                  "images_with_affine_fill": with_fill,
                  "percent_with_affine_fill": 100 * with_fill / n,
                  "mean_affine_fill_fraction": fill_sum / n,
                  "mask_definition": "nearest-neighbor transformed support; not a black-pixel threshold or fractional bilinear mixture"}
        atomic_json(self.directory / f"epoch_{epoch:03d}_augmentation_audit.json", report)


def augmentation_loaders(roles, fold, geometry, contrast, audit_directory):
    import torch
    require_image_predictors()
    loaders = {}
    for role in ("train", "validation"):
        data = A2Images(roles.project / "chest_xray", roles.records(fold, role), role,
                        fold=fold, seed=42, geometry=geometry, contrast=contrast)
        loader = torch.utils.data.DataLoader(data, batch_size=8, num_workers=4,
                    pin_memory=True, persistent_workers=True, multiprocessing_context="spawn",
                    prefetch_factor=2, sampler=EpochOrder(len(data), role, 42),
                    worker_init_fn=contrast_worker, generator=torch.Generator().manual_seed(42),
                    drop_last=False)
        loader.saved_role_checks = dict(roles.checks)
        loaders[role] = AuditedTrainingLoader(loader, audit_directory) if role == "train" else loader
    return loaders


def shutdown_augmentation_loaders(loaders):
    shutdown_loaders({role: loader.loader if isinstance(loader, AuditedTrainingLoader) else loader
                      for role, loader in loaders.items()})


def train_a2_epochs(model, optimizer, scaler, loaders, recovery, *, authorized=False):
    """I preserve the accepted epoch body exactly; only A2 routing/auditing differs."""
    import torch
    from .experiment_evaluation import classification_metrics
    if not authorized:
        raise PermissionError("Five-fit augmentation authorization is required.")
    config = recovery.config
    expected = {"augmentation": "A2", "architecture": "DenseNet-121", "optimizer": "AdamW",
                "learning_rate": 1e-4, "weight_decay": 1e-4, "batch_size": 8, "workers": 4,
                "precision": "fp32", "maximum_epochs": 25, "patience": 5, "scheduler": "none",
                "fine_tuning": "full", "seed": 42, "image_size": [224, 224]}
    if any(config.get(k) != v for k, v in expected.items()) or scaler is not None:
        raise ValueError("A2 must retain the complete frozen recipe.")
    if set(loaders) != {"train", "validation"} or config.get("outer_access", False):
        raise PermissionError("Outer evaluation remains locked.")
    for role, loader in loaders.items():
        data = loader.dataset
        if not isinstance(data, A2Images) or data.role != role:
            raise ValueError("Saved-role A2 adapter required.")
        if not getattr(loader, "saved_role_checks", {}) or not all(loader.saved_role_checks.values()):
            raise ValueError("Leakage checks must pass.")
        if (data.fold != config["fold"] or data.geometry != config["geometry"] or data.seed != 42
                or data.contrast_policy != config["contrast"] or loader.batch_size != 8
                or loader.num_workers != 4 or not loader.pin_memory or not loader.persistent_workers):
            raise ValueError("Loader differs from locked G/C and recipe.")
    if not isinstance(loaders["train"], AuditedTrainingLoader):
        raise ValueError("Consumed training transformations must be audited.")
    if config["class_weights"] != training_weights(row["target_label"] for row in loaders["train"].dataset.records):
        raise ValueError("Class weights must use active training only.")
    if (not isinstance(optimizer, torch.optim.AdamW)
            or any(g["lr"] != 1e-4 or g["weight_decay"] != 1e-4 for g in optimizer.param_groups)
            or not all(p.requires_grad for p in model.parameters())):
        raise ValueError("Full-network frozen AdamW recipe required.")
    if recovery.registry.record["status"] != "RUNNING":
        raise ValueError("Start or resume the same registry first.")
    if recovery.bad_epochs >= 5 or recovery.completed_epoch >= 25:
        recovery.registry.transition("COMPLETED")
        return
    device = next(model.parameters()).device
    if device.type != "cuda":
        raise ValueError("Verified CUDA environment required.")
    amp = False
    weight = torch.tensor([config["class_weights"][c] for c in LABELS], device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=weight)
    try:
        import time
        for epoch in range(recovery.completed_epoch + 1, config["maximum_epochs"] + 1):
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            epoch_start = time.perf_counter()
            measurements = {}
            actual, predicted = [], []
            for role, loader in loaders.items():
                phase_start = time.perf_counter()
                loss_numerator, loss_denominator, seen = 0., 0., 0
                loader.sampler.epoch = epoch
                loader.generator.manual_seed(config["seed"] + epoch - 1)
                model.train(role == "train")
                for x, y, hashes in loader:
                    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                    if role == "train":
                        optimizer.zero_grad(set_to_none=True)
                    with torch.set_grad_enabled(role == "train"):
                        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                            logits = model(x)
                            loss = criterion(logits, y)
                        if not torch.isfinite(loss):
                            raise FloatingPointError("Non-finite internal loss.")
                        batch_weight = float(criterion.weight[y].sum().item())
                        loss_numerator += float(loss.detach().item()) * batch_weight
                        loss_denominator += batch_weight
                        seen += len(y)
                        if role == "train":
                            if amp:
                                scaler.scale(loss).backward()
                                scaler.step(optimizer)
                                scaler.update()
                            else:
                                loss.backward()
                                optimizer.step()
                        else:
                            actual.extend(LABELS[i] for i in y.cpu().tolist())
                            predicted.extend(LABELS[i] for i in logits.argmax(1).cpu().tolist())
                if device.type == "cuda":
                    torch.cuda.synchronize()
                measurements[role] = {"seconds": time.perf_counter() - phase_start,
                                      "loss": loss_numerator / loss_denominator, "samples": seen}
            metrics = classification_metrics(actual, predicted)
            record = {"epoch": epoch, "training_loss": measurements["train"]["loss"],
                      "validation_loss": measurements["validation"]["loss"],
                      "validation_metrics": metrics, "learning_rate": optimizer.param_groups[0]["lr"],
                      "training_seconds": measurements["train"]["seconds"],
                      "validation_seconds": measurements["validation"]["seconds"],
                      "epoch_seconds": time.perf_counter() - epoch_start,
                      "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
                      "peak_reserved_bytes": torch.cuda.max_memory_reserved() if device.type == "cuda" else None}
            _, stop = recovery.save_epoch(model, optimizer, scaler, epoch, metrics["macro_f1"], epoch_record=record)
            atomic_json(recovery.registry.directory / "epoch_history.json", recovery.history)
            print(f"fold={config['fold']} geometry={config['geometry']} epoch={epoch} "
                  f"train_loss={record['training_loss']:.6f} val_loss={record['validation_loss']:.6f} "
                  f"val_macro_f1={metrics['macro_f1']:.6f} best_epoch={recovery.best_epoch} "
                  f"patience={recovery.bad_epochs}/{config['patience']} seconds={record['epoch_seconds']:.2f}", flush=True)
            if stop:
                break
        recovery.registry.transition("COMPLETED")
    except KeyboardInterrupt:
        recovery.registry.transition("INTERRUPTED")
        raise
    except Exception:
        recovery.registry.transition("FAILED")
        raise

