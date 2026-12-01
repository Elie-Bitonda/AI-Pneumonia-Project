"""I compare the three prespecified architectures without reopening preprocessing."""

from pathlib import Path
import re

from .experiment_runtime import CanonicalImages, EpochOrder, atomic_json
from .experiment_training import LABELS, sample_seed, training_weights, digest, require_image_predictors
from .experiment_contrast import contrast_worker

ARCHITECTURES = ("DenseNet-121", "EfficientNet-B0", "ConvNeXt-Tiny")
LOCKED_GCA = {1: ("G3", "C2", "A1"), 2: ("G2", "C2", "A1"),
              3: ("G2", "C1", "A1"), 4: ("G1", "C1", "A1"), 5: ("G1", "C2", "A2")}
MEAN, STD = (.485, .456, .406), (.229, .224, .225)


def image_contract():
    """I serialize the deployment interface using JSON-native types."""
    return {"image_size": [224, 224], "input_tensor_dtype": "float32",
            "input_tensor_shape": ["batch", 3, 224, 224], "class_order": list(LABELS)}


def official_spec(name):
    from torchvision import models
    mapping = {"DenseNet-121": ("densenet121", "DenseNet121_Weights", "classifier"),
               "EfficientNet-B0": ("efficientnet_b0", "EfficientNet_B0_Weights", "classifier.1"),
               "ConvNeXt-Tiny": ("convnext_tiny", "ConvNeXt_Tiny_Weights", "classifier.2")}
    if name not in mapping:
        raise ValueError("Only the three prespecified architectures are allowed.")
    builder, enumeration, head = mapping[name]
    enum = getattr(models, enumeration).IMAGENET1K_V1
    # I inspect published normalization metadata; I never apply this resize/crop callable.
    metadata = enum.transforms()
    if tuple(metadata.mean) != MEAN or tuple(metadata.std) != STD:
        raise ValueError("Published normalization differs from the controlled study input.")
    return {"builder": builder, "weight_enum": enumeration + ".IMAGENET1K_V1",
            "url": enum.url, "head": head, "mean": list(MEAN), "std": list(STD)}


def verify_weight_file(name, path):
    spec = official_spec(name)
    expected = spec["url"].rsplit("/", 1)[1]
    path = Path(path)
    sha = digest(path)
    if path.name != expected or not sha.startswith(expected.rsplit("-", 1)[1].split(".")[0]):
        raise ValueError("Official filename/hash-prefix identity failed.")
    return sha


def replace_head(model, name):
    import torch
    if name == "DenseNet-121":
        model.classifier = torch.nn.Linear(model.classifier.in_features, 3)
    elif name == "EfficientNet-B0":
        model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 3)
    elif name == "ConvNeXt-Tiny":
        model.classifier[2] = torch.nn.Linear(model.classifier[2].in_features, 3)
    else:
        raise ValueError("Unapproved architecture.")
    model.study_architecture = name
    return model


def build_model(name, weight_path):
    import torch
    from torchvision import models
    spec = official_spec(name)
    verify_weight_file(name, weight_path)
    model = getattr(models, spec["builder"])(weights=None)
    state = torch.load(weight_path, map_location="cpu", weights_only=True)
    if name == "DenseNet-121":
        pattern = re.compile(r"^(.*denselayer\d+\.(?:norm|relu|conv))\.((?:[12])\.(?:weight|bias|running_mean|running_var))$")
        state = {(pattern.sub(r"\1\2", key)): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    return replace_head(model, name)


def select_architecture(scores):
    import math
    if set(scores) != set(ARCHITECTURES) or any(not math.isfinite(v) or not 0 <= v <= 1 for v in scores.values()):
        raise ValueError("Finite BEST validation macro-F1 for exactly three architectures required.")
    return max(ARCHITECTURES, key=lambda name: scores[name])


def verified_class_weights(roles, fold, previous):
    values = training_weights(roles.records(fold, "train").target_label)
    if values != previous:
        raise ValueError("Training-derived class weights differ from the accepted DenseNet run.")
    return values


class ArchitectureImages(CanonicalImages):
    def __init__(self, root, records, role, fold, geometry, contrast, augmentation, seed=42):
        super().__init__(root, records, role, fold, seed, geometry)
        if (geometry, contrast, augmentation) != LOCKED_GCA.get(fold):
            raise ValueError("The authoritative fold-local G/C/A is immutable.")
        self.contrast_policy, self.training_augmentation = contrast, augmentation

    def __getitem__(self, epoch_index):
        import torch
        from .experiment_preprocessing import load_canonical
        from .phase2_pipeline import pretrained_representation
        epoch, index = epoch_index
        row = self.records[index]
        result = load_canonical(self.root, row, geometry=self.geometry, contrast=self.contrast_policy,
                    augmentation=self.training_augmentation if self.role == "train" else None,
                    role=self.role, seed=sample_seed(self.seed, self.fold, epoch, row["sha256_hash"]),
                    clip_limit=2.0, tile_grid=(8, 8))
        # I apply only replication/normalization after the locked 224-square transform.
        values = pretrained_representation(result.pixels, published_mean=MEAN, published_std=STD)
        if values.shape != (3, 224, 224) or str(values.dtype) != "float32":
            raise ValueError("The fixed image tensor contract failed.")
        return torch.from_numpy(values), LABELS.index(row["target_label"]), row["sha256_hash"]


def architecture_loaders(roles, fold):
    import torch
    require_image_predictors()
    loaders = {}
    geometry, contrast, augmentation = LOCKED_GCA[fold]
    for role in ("train", "validation"):
        dataset = ArchitectureImages(roles.project / "chest_xray", roles.records(fold, role), role,
                                     fold, geometry, contrast, augmentation)
        loader = torch.utils.data.DataLoader(dataset, batch_size=8, num_workers=4, pin_memory=True,
                    persistent_workers=True, multiprocessing_context="spawn", prefetch_factor=2,
                    sampler=EpochOrder(len(dataset), role, 42), worker_init_fn=contrast_worker,
                    generator=torch.Generator().manual_seed(42), drop_last=False)
        loader.saved_role_checks = dict(roles.checks)
        loaders[role] = loader
    return loaders


def train_architecture_epochs(model, optimizer, scaler, loaders, recovery, *, authorized=False):
    """I retain the accepted optimization/validation/save epoch body verbatim."""
    import torch
    from .experiment_evaluation import classification_metrics
    if not authorized:
        raise PermissionError("Ten-fit architecture authorization is required.")
    config = recovery.config
    expected = {"optimizer": "AdamW", "learning_rate": 1e-4, "weight_decay": 1e-4,
                "batch_size": 8, "workers": 4, "precision": "fp32", "maximum_epochs": 25,
                "patience": 5, "scheduler": "none", "fine_tuning": "full", "seed": 42,
                "image_size": [224, 224]}
    if any(config.get(k) != v for k, v in expected.items()) or scaler is not None:
        raise ValueError("The full frozen FP32 recipe is required.")
    if config["architecture"] not in ARCHITECTURES[1:] or model.study_architecture != config["architecture"]:
        raise ValueError("Only the two new architectures may be fitted.")
    if set(loaders) != {"train", "validation"} or config.get("outer_access", False):
        raise PermissionError("Outer evaluation remains sealed.")
    for role, loader in loaders.items():
        data = loader.dataset
        if not isinstance(data, ArchitectureImages) or data.role != role:
            raise ValueError("Guarded saved-role datasets required.")
        if not getattr(loader, "saved_role_checks", {}) or not all(loader.saved_role_checks.values()):
            raise ValueError("All saved-role leakage checks must pass.")
        if ((data.geometry, data.contrast_policy, data.training_augmentation) != LOCKED_GCA[config["fold"]]
                or (config["geometry"], config["contrast"], config["augmentation"]) != LOCKED_GCA[config["fold"]]
                or data.fold != config["fold"] or data.seed != 42 or loader.batch_size != 8
                or loader.num_workers != 4 or not loader.pin_memory or not loader.persistent_workers):
            raise ValueError("Loader or run differs from the authoritative preprocessing lock.")
    if training_weights(r["target_label"] for r in loaders["train"].dataset.records) != config["class_weights"]:
        raise ValueError("Only active actual-training class weights are allowed.")
    if (not isinstance(optimizer, torch.optim.AdamW)
            or any(g["lr"] != 1e-4 or g["weight_decay"] != 1e-4 for g in optimizer.param_groups)
            or not all(p.requires_grad for p in model.parameters())):
        raise ValueError("Full-network frozen AdamW required.")
    if recovery.registry.record["status"] != "RUNNING":
        raise ValueError("Start or resume the same run before fitting.")
    if recovery.bad_epochs >= 5 or recovery.completed_epoch >= 25:
        recovery.registry.transition("COMPLETED")
        return
    device = next(model.parameters()).device
    if device.type != "cuda":
        raise ValueError("The verified CUDA environment is required.")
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
