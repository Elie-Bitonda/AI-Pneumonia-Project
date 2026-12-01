"""I isolate loader efficiency and epoch-boundary recovery from model selection."""

import hashlib
import json
import os
from pathlib import Path
import platform
import random
import tempfile

import numpy as np

from .experiment_training import LABELS, sample_seed, training_weights


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def environment():
    import importlib.metadata as metadata
    packages = {name: metadata.version(name) for name in
                ("torch", "torchvision", "numpy", "pillow", "pandas", "scikit-learn")}
    result = {"python": platform.python_version(), "platform": platform.platform(),
              "packages": packages}
    return dict(result, fingerprint=fingerprint(result))


def reproducibility(seed=42):
    """I control seeds and algorithms without claiming cross-device bit identity."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    return {"python_seed": seed, "numpy_seed": seed, "torch_seed": seed,
            "cuda_seed_all": seed, "cudnn_deterministic": True,
            "cudnn_benchmark": False, "deterministic_algorithms": True,
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "matmul_tf32": False, "cudnn_tf32": False,
            "bitwise_cross_hardware_reproducibility_claimed": False}


class CanonicalImages:
    """I carry epoch in each sampler index so persistent workers see current seeds."""
    def __init__(self, root, records, role, fold=1, seed=42, geometry="G1"):
        if role not in {"train", "validation"}:
            raise PermissionError("Outer images remain locked.")
        self.root, self.records = Path(root), records.to_dict("records")
        self.role, self.fold, self.seed = role, fold, seed
        if geometry not in {"G1", "G2", "G3"}:
            raise ValueError("Only the three prespecified geometries are allowed.")
        self.geometry = geometry

    def __len__(self):
        return len(self.records)

    def __getitem__(self, epoch_index):
        import torch
        from .experiment_preprocessing import load_canonical
        from .phase2_pipeline import pretrained_representation
        epoch, index = epoch_index
        row = self.records[index]
        result = load_canonical(self.root, row, geometry=self.geometry, contrast="C1",
                                augmentation="A1" if self.role == "train" else None,
                                role=self.role,
                                seed=sample_seed(self.seed, self.fold, epoch, row["sha256_hash"]))
        x = pretrained_representation(result.pixels, published_mean=(.485, .456, .406),
                                      published_std=(.229, .224, .225))
        return torch.from_numpy(x), LABELS.index(row["target_label"]), row["sha256_hash"]


class EpochOrder:
    """I make ordering independent of worker initialization and prefetch RNG draws."""
    def __init__(self, n, role, seed=42):
        self.n, self.role, self.seed, self.epoch = n, role, seed, 1

    def __len__(self):
        return self.n

    def __iter__(self):
        import torch
        order = range(self.n)
        if self.role == "train":
            generator = torch.Generator().manual_seed(self.seed + self.epoch - 1)
            order = torch.randperm(self.n, generator=generator).tolist()
        return iter((self.epoch, i) for i in order)


def seed_worker(worker_id):
    import torch
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)


def saved_loaders(roles, fold=1, workers=0, batch_size=8, seed=42, geometry="G1"):
    import torch
    from .experiment_training import require_image_predictors
    require_image_predictors()
    if workers not in (0, 2, 4):
        raise ValueError("Only prespecified worker counts are allowed.")
    loaders = {}
    for role in ("train", "validation"):
        records = roles.records(fold, role)
        dataset = CanonicalImages(roles.project / "chest_xray", records, role, fold, seed, geometry)
        options = dict(batch_size=batch_size, num_workers=workers, pin_memory=True,
                       sampler=EpochOrder(len(dataset), role, seed), worker_init_fn=seed_worker,
                       generator=torch.Generator().manual_seed(seed), drop_last=False)
        if workers:
            options.update(persistent_workers=True, multiprocessing_context="spawn", prefetch_factor=2)
        loaders[role] = torch.utils.data.DataLoader(dataset, **options)
        loaders[role].saved_role_checks = dict(roles.checks)
    return loaders


def shutdown_loaders(loaders):
    """I explicitly release persistent workers between bounded configurations."""
    for loader in loaders.values():
        iterator = getattr(loader, "_iterator", None)
        if iterator is not None:
            iterator._shutdown_workers()
            loader._iterator = None


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        with open(name, encoding="utf-8") as stream:
            json.load(stream)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def atomic_checkpoint(path, state):
    """I verify a complete temporary checkpoint before replacing the destination."""
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        verified = torch.load(name, map_location="cpu", weights_only=False)
        if verified["config_fingerprint"] != state["config_fingerprint"]:
            raise ValueError("Temporary checkpoint verification failed.")
        del verified
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def rng_state():
    import torch
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    import torch
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"]:
        if not torch.cuda.is_available() or len(state["torch_cuda"]) != torch.cuda.device_count():
            raise ValueError("CUDA topology differs from checkpoint.")
        torch.cuda.set_rng_state_all(state["torch_cuda"])


class RunRegistry:
    """I keep one deterministic identity across interruptions; one writer per run."""
    transitions = {"PLANNED": {"RUNNING", "FAILED"},
                   "RUNNING": {"INTERRUPTED", "COMPLETED", "FAILED"},
                   "INTERRUPTED": {"RUNNING", "FAILED"}, "COMPLETED": set(), "FAILED": set()}

    def __init__(self, directory, config, env):
        self.config, self.env = config, env
        self.run_id = fingerprint(config)
        self.directory = Path(directory) / self.run_id
        self.path = self.directory / "registry.json"
        if self.path.exists():
            self.record = json.loads(self.path.read_text())
            if self.record["config_fingerprint"] != self.run_id:
                raise ValueError("Registry fingerprint mismatch.")
        else:
            self.record = {"run_id": self.run_id, "config_fingerprint": self.run_id,
                           "config": config, "environment": env, "status": "PLANNED",
                           "start_time": None, "completed_epoch": 0, "validation_best": None,
                           "best_checkpoint": None, "last_checkpoint": None,
                           **{k: config[k] for k in ("fold", "stage", "architecture", "geometry",
                                                     "contrast", "augmentation", "seed")}}
            atomic_json(self.path, self.record)

    def transition(self, status, **updates):
        from datetime import datetime, timezone
        if status not in self.transitions[self.record["status"]]:
            raise ValueError("Invalid registry state transition.")
        if status == "RUNNING" and self.record["start_time"] is None:
            self.record["start_time"] = datetime.now(timezone.utc).isoformat()
        self.record.update(updates, status=status)
        atomic_json(self.path, self.record)


class EpochRecovery:
    """I recover completed epochs, not partial epochs or new independent fits.

    BEST files are immutable epoch versions. LAST is the commit point and holds
    the authoritative BEST pointer; an orphan BEST after a crash is ignored.
    Local checkpoints include pickle RNG state and must never be loaded from
    untrusted sources. Atomic replacement reduces risk, not hardware failure.
    """
    def __init__(self, directory, config, env):
        required = {"fold", "stage", "architecture", "geometry", "contrast", "augmentation",
                    "seed", "class_weights", "precision", "maximum_epochs", "patience",
                    "optimizer", "learning_rate", "weight_decay", "scheduler", "fine_tuning",
                    "batch_size", "workers", "image_size", "baseline_sha256", "pretrained_weights_sha256"}
        if not required <= config.keys() or config.get("outer_access", False):
            raise ValueError("Complete internal-only run configuration required.")
        if (config["precision"] not in {"amp", "fp32"} or config["fold"] not in range(1, 6)
                or config["maximum_epochs"] < 1 or config["patience"] < 1):
            raise ValueError("Invalid run configuration.")
        # A caller cannot mutate the configuration after the identity is frozen.
        config = json.loads(json.dumps(config, allow_nan=False))
        env = json.loads(json.dumps(env, allow_nan=False))
        self.registry = RunRegistry(directory, config, env)
        self.config, self.env = config, env
        self.completed_epoch, self.best, self.best_epoch, self.bad_epochs = 0, None, None, 0
        self.best_checkpoint = None
        self.history = []

    def start(self):
        self.registry.transition("RUNNING")

    def save_epoch(self, model, optimizer, scaler, epoch, validation_macro_f1, *, epoch_record=None):
        if self.registry.record["status"] != "RUNNING":
            raise ValueError("Only an active run may save an epoch.")
        if epoch != self.completed_epoch + 1 or epoch > self.config["maximum_epochs"]:
            raise ValueError("Only the next completed epoch may be committed.")
        if not np.isfinite(validation_macro_f1) or not 0 <= validation_macro_f1 <= 1:
            raise ValueError("Finite internal-validation macro-F1 required.")
        if (self.config["precision"] == "amp") != (scaler is not None):
            raise ValueError("AMP scaler presence must match precision.")
        improved = self.best is None or validation_macro_f1 > self.best
        best = validation_macro_f1 if improved else self.best
        best_epoch = epoch if improved else self.best_epoch
        bad = 0 if improved else self.bad_epochs + 1
        best_path = self.registry.directory / f"BEST_epoch_{epoch:03d}.pt" if improved else Path(self.best_checkpoint)
        payload = {"schema": 1, "config": self.config,
                   "config_fingerprint": fingerprint(self.config), "environment": self.env,
                   "run_id": self.registry.run_id, "model": model.state_dict(),
                   "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict() if scaler else None,
                   "completed_epoch": epoch, "validation_best": best, "best_epoch": best_epoch,
                   "early_stopping_counter": bad, "best_checkpoint": str(best_path),
                   "rng": rng_state(),
                   "history": self.history + [epoch_record or {"epoch": epoch, "validation_macro_f1": validation_macro_f1}]}
        if improved:
            atomic_checkpoint(best_path, payload)
        last = self.registry.directory / "LAST.pt"
        atomic_checkpoint(last, payload)
        self.completed_epoch, self.best, self.best_epoch, self.bad_epochs = epoch, best, best_epoch, bad
        self.best_checkpoint = str(best_path)
        self.history = payload["history"]
        self.registry.record.update(completed_epoch=epoch, validation_best=best,
                                    best_checkpoint=str(best_path), last_checkpoint=str(last))
        atomic_json(self.registry.path, self.registry.record)
        return improved, bad >= self.config["patience"]

    def resume(self, model, optimizer, scaler=None, checkpoint=None):
        import torch
        path = Path(checkpoint) if checkpoint else self.registry.directory / "LAST.pt"
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state["config_fingerprint"] != fingerprint(self.config) or state["run_id"] != self.registry.run_id:
            raise ValueError("Resume refused: configuration fingerprint differs.")
        if state["environment"]["fingerprint"] != self.env["fingerprint"]:
            raise ValueError("Resume refused: environment differs.")
        if (state["scaler"] is not None) != (scaler is not None):
            raise ValueError("Resume scaler/precision mismatch.")
        if self.registry.record["status"] not in {"RUNNING", "INTERRUPTED"}:
            raise ValueError("Only interrupted or crash-stale RUNNING fits can resume.")
        if not Path(state["best_checkpoint"]).is_file():
            raise ValueError("Referenced BEST checkpoint is unavailable.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scaler is not None:
            scaler.load_state_dict(state["scaler"])
        restore_rng(state["rng"])
        self.completed_epoch, self.best = state["completed_epoch"], state["validation_best"]
        self.best_epoch, self.bad_epochs = state["best_epoch"], state["early_stopping_counter"]
        self.best_checkpoint = state["best_checkpoint"]
        self.history = state.get("history", [])
        if self.registry.record["status"] == "RUNNING":
            self.registry.transition("INTERRUPTED")
        from datetime import datetime, timezone
        events = self.registry.record.get("resume_events", []) + [{
            "time": datetime.now(timezone.utc).isoformat(), "from_completed_epoch": self.completed_epoch}]
        self.registry.transition("RUNNING", completed_epoch=self.completed_epoch,
                                 validation_best=self.best, best_checkpoint=self.best_checkpoint,
                                 last_checkpoint=str(path), resume_events=events)
        return self.completed_epoch + 1


def train_internal_epochs(model, optimizer, scaler, loaders, recovery, *, authorized=False):
    """I connect recovery to future internal-only training; no grid CLI calls this.

    Checkpoint 3 exercises recovery with synthetic models only. A future fit
    needs separate authorization. Replaying an interrupted partial epoch starts
    from LAST; the same deterministic epoch order and augmentation seeds recur.
    """
    import torch
    from .experiment_evaluation import classification_metrics
    if not authorized:
        raise PermissionError("Scientific model fitting requires separate authorization.")
    if set(loaders) != {"train", "validation"}:
        raise PermissionError("Only actual-training and internal-validation loaders are allowed.")
    for role, loader in loaders.items():
        if not isinstance(loader.dataset, CanonicalImages) or loader.dataset.role != role:
            raise ValueError("Saved-role canonical image loaders are required.")
        if not getattr(loader, "saved_role_checks", {}) or not all(loader.saved_role_checks.values()):
            raise ValueError("Saved-role leakage checks are required before training.")
    config = recovery.config
    if config["geometry"] not in {"G1", "G2", "G3"} or (config["contrast"], config["augmentation"]) != ("C1", "A1"):
        raise ValueError("Only G1/G2/G3 with C1/A1 are authorized here.")
    for loader in loaders.values():
        if loader.batch_size != config["batch_size"] or loader.num_workers != config["workers"]:
            raise ValueError("Loader configuration differs from run fingerprint.")
        if loader.dataset.fold != config["fold"] or loader.dataset.seed != config["seed"]:
            raise ValueError("Loader fold/seed differs from run fingerprint.")
        if loader.dataset.geometry != config["geometry"]:
            raise ValueError("Loader geometry differs from run fingerprint.")
    derived = training_weights(row["target_label"] for row in loaders["train"].dataset.records)
    if config["class_weights"] != derived:
        raise ValueError("Class weights must be derived from the active training role.")
    if (not isinstance(optimizer, torch.optim.AdamW) or config["optimizer"] != "AdamW"
            or any(group["lr"] != config["learning_rate"] or group["weight_decay"] != config["weight_decay"]
                   for group in optimizer.param_groups)):
        raise ValueError("Optimizer differs from the run fingerprint.")
    if recovery.registry.record["status"] != "RUNNING":
        raise ValueError("Start or resume the registry before fitting.")
    amp = config["precision"] == "amp"
    if amp != (scaler is not None):
        raise ValueError("Scaler must match the configured precision.")
    if recovery.bad_epochs >= config["patience"] or recovery.completed_epoch >= config["maximum_epochs"]:
        recovery.registry.transition("COMPLETED")
        return
    device = next(model.parameters()).device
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
