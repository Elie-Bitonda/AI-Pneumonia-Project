"""I add native-image CLAHE without editing the accepted geometry runtime."""

import numpy as np

from .experiment_runtime import (CanonicalImages, EpochOrder, seed_worker, atomic_json)
from .experiment_training import LABELS, sample_seed, training_weights, require_image_predictors


def contrast_worker(worker_id):
    """I avoid nested OpenCV thread pools; this does not change CLAHE parameters."""
    seed_worker(worker_id)
    import cv2
    cv2.setNumThreads(1)


class CLAHEImages(CanonicalImages):
    contrast_policy = "C2"

    def __getitem__(self, epoch_index):
        import torch
        from .experiment_preprocessing import load_canonical
        from .phase2_pipeline import pretrained_representation
        epoch, index = epoch_index
        row = self.records[index]
        image = load_canonical(self.root, row, geometry=self.geometry, contrast="C2",
                               clip_limit=2.0, tile_grid=(8, 8),
                               augmentation="A1" if self.role == "train" else None,
                               role=self.role,
                               seed=sample_seed(self.seed, self.fold, epoch, row["sha256_hash"]))
        values = pretrained_representation(image.pixels, published_mean=(.485, .456, .406),
                                           published_std=(.229, .224, .225))
        return torch.from_numpy(values), LABELS.index(row["target_label"]), row["sha256_hash"]


def clahe_loaders(roles, fold, geometry):
    import torch
    require_image_predictors()
    loaders = {}
    for role in ("train", "validation"):
        data = CLAHEImages(roles.project / "chest_xray", roles.records(fold, role), role,
                           fold=fold, seed=42, geometry=geometry)
        loader = torch.utils.data.DataLoader(data, batch_size=8, num_workers=4,
                    pin_memory=True, persistent_workers=True, multiprocessing_context="spawn",
                    prefetch_factor=2, sampler=EpochOrder(len(data), role, 42),
                    worker_init_fn=contrast_worker, generator=torch.Generator().manual_seed(42),
                    drop_last=False)
        loader.saved_role_checks = dict(roles.checks)
        loaders[role] = loader
    return loaders


def train_c2_epochs(model, optimizer, scaler, loaders, recovery, *, authorized=False):
    """I retain the executed epoch body verbatim; routing guards alone admit C2.

    A structural test compares the entire try/epoch body against the accepted
    geometry runtime. This separate adapter preserves its historical source
    hash while keeping optimization, losses, validation and stopping identical.
    """
    import torch
    from .experiment_evaluation import classification_metrics
    if not authorized:
        raise PermissionError("Contrast fitting requires explicit authorization.")
    config = recovery.config
    expected = {"contrast": "C2", "augmentation": "A1", "architecture": "DenseNet-121",
                "optimizer": "AdamW", "learning_rate": 1e-4, "weight_decay": 1e-4,
                "batch_size": 8, "workers": 4, "precision": "fp32", "maximum_epochs": 25,
                "patience": 5, "scheduler": "none", "fine_tuning": "full", "seed": 42,
                "image_size": [224, 224], "clahe_clip_limit": 2.0, "clahe_tile_grid": [8, 8]}
    if any(config.get(k) != v for k, v in expected.items()) or scaler is not None:
        raise ValueError("C2 must retain the complete frozen common recipe.")
    if set(loaders) != {"train", "validation"} or config.get("outer_access", False):
        raise PermissionError("Outer evaluation remains locked.")
    for role, loader in loaders.items():
        data = loader.dataset
        if not isinstance(data, CLAHEImages) or data.role != role or data.contrast_policy != "C2":
            raise ValueError("Saved-role C2 image loaders required.")
        if not getattr(loader, "saved_role_checks", {}) or not all(loader.saved_role_checks.values()):
            raise ValueError("Leakage checks must pass.")
        if (data.fold != config["fold"] or data.geometry != config["geometry"] or data.seed != 42
                or loader.batch_size != 8 or loader.num_workers != 4 or not loader.pin_memory
                or not loader.persistent_workers):
            raise ValueError("Loader differs from the frozen run configuration.")
    if config["class_weights"] != training_weights(row["target_label"] for row in loaders["train"].dataset.records):
        raise ValueError("Weights must come from actual training only.")
    if (not isinstance(optimizer, torch.optim.AdamW)
            or any(g["lr"] != 1e-4 or g["weight_decay"] != 1e-4 for g in optimizer.param_groups)
            or not all(p.requires_grad for p in model.parameters())):
        raise ValueError("Full-network frozen AdamW recipe required.")
    if recovery.registry.record["status"] != "RUNNING":
        raise ValueError("Start or resume the same registry before training.")
    if recovery.bad_epochs >= 5 or recovery.completed_epoch >= 25:
        recovery.registry.transition("COMPLETED")
        return
    device = next(model.parameters()).device
    if device.type != "cuda":
        raise ValueError("This scientific run requires the verified CUDA environment.")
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

