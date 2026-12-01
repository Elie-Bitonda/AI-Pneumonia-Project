"""I enforce saved roles and validation-only selection before model fitting."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .phase2_grouping import (load_manifest, assert_partitions, audit_constraint_graph,
                              filename_group, constrain_groups)
from .experiment_evaluation import LABELS

ARCHITECTURES = ("DenseNet-121", "EfficientNet-B0", "ConvNeXt-Tiny")
PROTOCOL_PATH = "experiments/configs/staged_protocol.json"
SAVED_FILES = ("data/processed/canonical_image_manifest.csv",
               "data/processed/phase2_grouping_manifest.csv",
               "data/processed/phase2_phash_constraints.csv",
               "data/processed/phase2_fold_assignments.csv")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sample_seed(base_seed, fold, epoch, sha256_hash):
    """I derive stable sample seeds without Python's process-randomized hash."""
    key = f"{base_seed}:{fold}:{epoch}:{sha256_hash}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little")


class SavedRoles:
    """I load saved partitions without calling any splitter or role generator.

    All assignment metadata are inspected for isolation. Only training and
    validation image records can be requested by checkpoint-1 consumers.
    """
    def __init__(self, project):
        self.project = Path(project).resolve()
        protocol = json.loads((self.project/PROTOCOL_PATH).read_text())
        for name in SAVED_FILES:
            if digest(self.project/name) != protocol["baseline_sha256"][name]:
                raise ValueError(f"Frozen baseline fingerprint changed: {name}")
        manifest = load_manifest(self.project)
        groups = pd.read_csv(self.project/SAVED_FILES[1])
        edges = pd.read_csv(self.project/SAVED_FILES[2])
        assignments = pd.read_csv(self.project/SAVED_FILES[3])
        if (len(manifest) != 5824 or len(groups) != 5824 or not groups.sha256_hash.is_unique
                or set(groups.sha256_hash) != set(manifest.sha256_hash)):
            raise ValueError("Canonical/grouping membership changed.")
        grouped = manifest.merge(groups.drop(columns="filepath"), on="sha256_hash", validate="one_to_one")
        if not np.array_equal(grouped.filename.map(filename_group), grouped.base_relation_group):
            raise ValueError("Base relation groups changed.")
        canonical_paths = manifest.set_index("sha256_hash").filepath
        if not np.array_equal(groups.filepath, canonical_paths.loc[groups.sha256_hash]):
            raise ValueError("Grouping paths changed.")
        if (len(edges) != 223 or not edges.review_status.eq("CANDIDATE_NOT_CONFIRMED").all()
                or not edges.handling.eq("UNRESOLVED_SPLIT_CONSTRAINT_ONLY").all()):
            raise ValueError("Unresolved-edge policy changed.")
        self.checks = assert_partitions(grouped, assignments, edges)
        graph = audit_constraint_graph(grouped, edges)
        if graph["base_groups"] != 3117 or graph["final_components"] != 2926:
            raise ValueError("Leakage-control structure changed.")
        # Reconstruct graph labels, never folds, and compare exact component IDs.
        reconstructed = constrain_groups(manifest, edges).set_index("sha256_hash")
        if not np.array_equal(grouped.leakage_control_group,
                              reconstructed.loc[grouped.sha256_hash, "leakage_control_group"]):
            raise ValueError("Saved component identifiers differ from constraints.")
        self._assignments = assignments
        self.graph = graph

    def records(self, fold, role):
        if role not in {"train", "validation"}:
            raise PermissionError("Outer image access is locked at checkpoint 1.")
        if fold not in range(1, 6):
            raise ValueError("Outer fold must be 1 through 5.")
        frame = self._assignments
        # Only pixels become X. The three fields below are IO/label records.
        return frame.loc[(frame.outer_fold == fold) & (frame.role == role),
                         ["filepath", "sha256_hash", "target_label"]].copy().reset_index(drop=True)


def require_image_predictors(columns=("pixels",)):
    if tuple(columns) != ("pixels",):
        raise ValueError("CNN predictor allowlist contains decoded pixels only.")


def training_weights(labels, classes=LABELS):
    labels, classes = list(labels), tuple(classes)
    if not labels or len(set(classes)) != len(classes) or set(labels) != set(classes):
        raise ValueError("Training labels must contain every declared class and no unknown labels.")
    return {c: len(labels)/(len(classes)*labels.count(c)) for c in classes}


def pneumonia_records(records):
    if not set(records.target_label) <= set(LABELS):
        raise ValueError("Unknown target.")
    return records.loc[records.target_label != "NORMAL"].copy()


@dataclass(frozen=True)
class ValidationCandidate:
    name: str
    macro_f1: float
    epoch: int
    metric_role: str = "validation"


def select_candidate(candidates, tie_order):
    if not candidates or len({c.name for c in candidates}) != len(candidates):
        raise ValueError("Unique candidates required.")
    for c in candidates:
        if (c.metric_role != "validation" or c.name not in tie_order
                or not np.isfinite(c.macro_f1) or not 0 <= c.macro_f1 <= 1
                or not isinstance(c.epoch, int) or c.epoch < 1):
            raise ValueError("Only valid internal-validation macro-F1 may select candidates.")
    return min(candidates, key=lambda c: (-c.macro_f1, tie_order.index(c.name)))


class CheckpointSelector:
    """I break exact checkpoint ties by earlier epoch and count nonimprovements."""
    def __init__(self, patience=5):
        if not isinstance(patience, int) or patience < 1:
            raise ValueError("Positive patience required.")
        self.patience, self.best, self.bad_epochs, self.last_epoch = patience, None, 0, 0

    def update(self, score, epoch, role="validation"):
        c = ValidationCandidate("checkpoint", score, epoch, role)
        select_candidate([c], ["checkpoint"])
        if epoch <= self.last_epoch:
            raise ValueError("Epochs must increase.")
        self.last_epoch = epoch
        improved = self.best is None or score > self.best.macro_f1
        if improved:
            self.best, self.bad_epochs = c, 0
        else:
            self.bad_epochs += 1
        return improved, self.bad_epochs >= self.patience


def validate_training_decisions(decisions):
    """I refuse to invent unresolved optimizer/batch/fine-tuning decisions."""
    required = ("optimizer", "learning_rate", "weight_decay", "scheduler", "batch_size",
                "fine_tuning", "workers", "precision")
    if any(decisions.get(k) is None for k in required):
        raise ValueError("Explicit training decisions are required before a benchmark.")
    if decisions["optimizer"] != "AdamW" or decisions["scheduler"] != "none":
        raise ValueError("Checkpoint-1 benchmark supports explicit AdamW/no-scheduler only.")
    if decisions["fine_tuning"] not in {"full", "head-only"} or decisions["precision"] != "fp32":
        raise ValueError("Unsupported explicit benchmark schedule/precision.")
    if (not np.isfinite([decisions["learning_rate"], decisions["weight_decay"]]).all()
            or decisions["learning_rate"] <= 0 or decisions["weight_decay"] < 0
            or not isinstance(decisions["batch_size"], int) or decisions["batch_size"] < 1
            or not isinstance(decisions["workers"], int) or decisions["workers"] < 0):
        raise ValueError("Invalid training decisions.")
    return dict(decisions)


def benchmark(project, *, authorized=False, fold=1, epochs=1, architecture="DenseNet-121",
              geometry="G1", contrast="C1", augmentation="A1", seed=42,
              decisions=None, weights_path=None, device="cuda"):
    """I implement one explicitly authorized epoch, never an experiment grid.

    Local ImageNet weights are required; automatic downloads are disabled.
    Benchmark checkpoints are not final experiment locks and cannot open outer
    evaluation. Only training and internal-validation image records are loaded.
    """
    if not authorized:
        raise PermissionError("A separate explicit benchmark authorization is required.")
    if (epochs != 1 or architecture != "DenseNet-121" or geometry != "G1"
            or contrast != "C1" or augmentation != "A1" or fold not in range(1, 6) or seed != 42):
        raise ValueError("One-fold, one-epoch DenseNet-121/G1/C1/A1 benchmark only.")
    decisions = validate_training_decisions(decisions or {})
    if weights_path is None or not Path(weights_path).is_file():
        raise ValueError("Existing local DenseNet-121 ImageNet state dict required; no downloads.")
    weights_digest = digest(weights_path)
    if not weights_digest.startswith("a639ec97"):
        raise ValueError("Expected the official DenseNet121 IMAGENET1K_V1 weight hash prefix.")
    import os
    import re
    import time
    import random
    total_start = time.perf_counter()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from torchvision.models import densenet121
    from .experiment_preprocessing import load_canonical
    from .phase2_pipeline import pretrained_representation
    from .experiment_evaluation import classification_metrics

    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("This GPU benchmark requires an available CUDA device.")
    require_image_predictors()
    roles = SavedRoles(project)
    train, validation = roles.records(fold, "train"), roles.records(fold, "validation")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    root = Path(project)/"chest_xray"

    class Images(torch.utils.data.Dataset):
        def __init__(self, records, role):
            self.records, self.role = records, role
        def __len__(self):
            return len(self.records)
        def __getitem__(self, index):
            row = self.records.iloc[index]
            result = load_canonical(root, row, geometry=geometry, contrast=contrast,
                                    augmentation=augmentation if self.role == "train" else None,
                                    role=self.role, seed=sample_seed(seed, fold, 1, row.sha256_hash))
            # Published ImageNet mean/std; no preset resize or center crop.
            values = pretrained_representation(result.pixels, published_mean=(.485,.456,.406),
                                               published_std=(.229,.224,.225))
            return torch.from_numpy(values), LABELS.index(row.target_label)

    if decisions["workers"] != 0:
        raise ValueError("Windows checkpoint-1 benchmark requires workers=0; worker tuning is deferred.")
    generator = torch.Generator().manual_seed(seed)
    loaders = {role: torch.utils.data.DataLoader(Images(records, role),
                batch_size=decisions["batch_size"], shuffle=role == "train", num_workers=0,
                generator=generator) for role, records in [("train", train), ("validation", validation)]}
    model = densenet121(weights=None)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    # Official legacy DenseNet weights use norm.1/conv.1 keys. Torchvision's
    # DenseNet loader performs the same key adaptation before strict loading.
    pattern = re.compile(r"^(.*denselayer\d+\.(?:norm|relu|conv))\.([12]\.(?:weight|bias|running_mean|running_var))$")
    state = {pattern.sub(r"\1\2", key): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    model.classifier = torch.nn.Linear(model.classifier.in_features, 3)
    if decisions["fine_tuning"] == "head-only":
        for parameter in model.features.parameters():
            parameter.requires_grad_(False)
    model.to(device)
    weights = training_weights(train.target_label)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor([weights[c] for c in LABELS], device=device))
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                 lr=decisions["learning_rate"], weight_decay=decisions["weight_decay"])
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    waits, actual, predicted, train_batches, val_batches = 0., [], [], 0, 0
    role_measurements = {}
    for role in ("train", "validation"):
        role_start = time.perf_counter()
        role_wait, role_compute, loss_numerator, loss_denominator, seen = 0., 0., 0., 0., 0
        model.train(role == "train")
        if role == "train" and decisions["fine_tuning"] == "head-only":
            model.features.eval()
        iterator = iter(loaders[role])
        while True:
            tick = time.perf_counter()
            try:
                x, y = next(iterator)
            except StopIteration:
                break
            data_seconds = time.perf_counter()-tick
            waits += data_seconds
            role_wait += data_seconds
            compute_start = time.perf_counter()
            x, y = x.to(device), y.to(device)
            with torch.set_grad_enabled(role == "train"):
                logits = model(x)
                loss = loss_fn(logits, y)
                batch_weight = float(loss_fn.weight[y].sum().item())
                loss_numerator += float(loss.detach().item()) * batch_weight
                loss_denominator += batch_weight
                seen += len(y)
                if role == "train":
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward(); optimizer.step()
                    train_batches += 1
                else:
                    actual.extend(y.cpu().tolist()); predicted.extend(logits.argmax(1).cpu().tolist())
                    val_batches += 1
            torch.cuda.synchronize()
            role_compute += time.perf_counter()-compute_start
            batches = train_batches if role == "train" else val_batches
            if batches % 25 == 0:
                print(f"benchmark {role}: batches={batches} samples={seen} elapsed={time.perf_counter()-role_start:.1f}s", flush=True)
        batches = train_batches if role == "train" else val_batches
        role_measurements[role] = {
            "samples": seen, "batches": batches, "seconds": time.perf_counter()-role_start,
            "weighted_cross_entropy": loss_numerator/loss_denominator,
            "data_loading_seconds": role_wait,
            "mean_data_loading_seconds_per_batch": role_wait/batches,
            "mean_transfer_and_compute_seconds_per_batch": role_compute/batches,
        }
        if role == "train":
            training_seconds = time.perf_counter()-start
    elapsed = time.perf_counter()-start
    metrics = classification_metrics([LABELS[i] for i in actual], [LABELS[i] for i in predicted])
    properties = torch.cuda.get_device_properties(0)
    output = Path(project)/"experiments/models"/f"benchmark_fold{fold}_{time.time_ns()}"
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = output/"benchmark_only.pt"
    torch.save(model.state_dict(), checkpoint)
    report = {"kind": "one_epoch_compute_benchmark_not_model_selection", "outer_access": False,
              "fold": fold, "epochs": 1, "architecture": architecture, "geometry": geometry,
              "contrast": contrast, "augmentation": augmentation, "seed": seed, "decisions": decisions,
              "gpu_name": properties.name, "vram_bytes": properties.total_memory,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
              "training_seconds": training_seconds, "validation_seconds": elapsed-training_seconds,
              "epoch_seconds_including_validation": elapsed, "dataloader_wait_seconds": waits,
              "train_batches": train_batches, "validation_batches": val_batches,
              "train_n": len(train), "validation_n": len(validation), "checkpoint_bytes": checkpoint.stat().st_size,
              "pretrained_weights_sha256": weights_digest, "validation_metrics": metrics,
              "versions": {"torch": torch.__version__, "numpy": np.__version__,
                           "torch_cuda": torch.version.cuda},
              "role_measurements": role_measurements,
              "training_loss": role_measurements["train"]["weighted_cross_entropy"],
              "validation_loss": role_measurements["validation"]["weighted_cross_entropy"],
              "loss_scope": "global weighted cross entropy using actual-training class weights for both roles",
              "precision_details": {"autocast": False, "matmul_tf32": False, "cudnn_tf32": False},
              "total_benchmark_seconds": time.perf_counter()-total_start,
              "output_directory": str(output.resolve())}
    (output/"benchmark.json").write_text(json.dumps(report, indent=2))
    return report
