"""I check official initialization and batch-8 FP32 feasibility before scientific fits."""

import argparse
import gc
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.experiment_architecture import ARCHITECTURES, official_spec, build_model, verify_weight_file
from src.experiment_runtime import atomic_json, reproducibility, environment
from src.experiment_training import SavedRoles, training_weights, LABELS

ROOT = PROJECT / "experiments/architecture_comparison_v1"
CACHE = Path(r"D:\venvs\ai-pneumonia-experiments\cache\torch\hub\checkpoints")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-preflight", action="store_true", required=True)
    parser.parse_args()
    import torch
    import torchvision
    if (ROOT / "feasibility.json").exists():
        raise RuntimeError("Existing feasibility evidence requires inspection; no repeated engineering step.")
    ROOT.mkdir(exist_ok=True)
    inventory = {}
    for name in ARCHITECTURES:
        spec = official_spec(name)
        if not spec["url"].startswith("https://download.pytorch.org/models/"):
            raise ValueError("Only the official torchvision download endpoint is allowed.")
        path = CACHE / spec["url"].rsplit("/", 1)[1]
        if not path.exists():
            prefix = path.stem.rsplit("-", 1)[1]
            print(f"OFFICIAL WEIGHT DOWNLOAD ONLY: {spec['url']}", flush=True)
            torch.hub.download_url_to_file(spec["url"], str(path), hash_prefix=prefix, progress=True)
        sha = verify_weight_file(name, path)
        inventory[name] = dict(spec, cached_weight_path=str(path), weight_sha256=sha,
                               torchvision_version=torchvision.__version__)
    atomic_json(ROOT / "official_weight_inventory.json", inventory)
    roles = SavedRoles(PROJECT)
    weights = training_weights(roles.records(1, "train").target_label)
    records = []
    for name in ARCHITECTURES[1:]:
        reproducibility(42)
        torch.set_num_threads(1)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        record = {"architecture": name, "scope": "one synthetic batch only; no training/validation/outer image access",
                  "batch_size": 8, "input_shape": [8, 3, 224, 224], "precision": "fp32",
                  "optimizer": "AdamW", "learning_rate": 1e-4, "weight_decay": 1e-4,
                  "gpu_name": torch.cuda.get_device_name(0),
                  "device_vram_bytes": torch.cuda.get_device_properties(0).total_memory,
                  "class_weights_source": "saved fold-1 actual-training label metadata only",
                  "scientific_fit": False, "environment": environment()}
        model = optimizer = images = targets = logits = loss = None
        try:
            model = build_model(name, inventory[name]["cached_weight_path"]).cuda().train()
            record["parameter_count"] = sum(p.numel() for p in model.parameters())
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
            images = torch.rand(8, 3, 224, 224, dtype=torch.float32, device="cuda")
            mean = torch.tensor(inventory[name]["mean"], device="cuda")[None, :, None, None]
            std = torch.tensor(inventory[name]["std"], device="cuda")[None, :, None, None]
            images = (images - mean) / std
            targets = torch.arange(8, device="cuda") % 3
            logits = model(images)
            if logits.shape != (8, 3) or not torch.isfinite(logits).all():
                raise FloatingPointError("Invalid architecture output.")
            criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor([weights[c] for c in LABELS], device="cuda"))
            loss = criterion(logits, targets)
            if not torch.isfinite(loss): raise FloatingPointError("Nonfinite feasibility loss.")
            loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad):
                raise FloatingPointError("Nonfinite or absent trainable gradient.")
            optimizer.step()
            if any(not torch.isfinite(p).all() for p in model.parameters()):
                raise FloatingPointError("Nonfinite parameter after AdamW step.")
            torch.cuda.synchronize()
            record.update(status="PASS", loss=float(loss.detach()), finite_loss_gradients_parameters=True,
                          peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved())
        except Exception as exc:
            record.update(status="CUDA_OOM" if isinstance(exc, torch.cuda.OutOfMemoryError) else "FAIL",
                          error=repr(exc), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved())
        finally:
            records.append(record)
            atomic_json(ROOT / "feasibility.json", records)
            print(record, flush=True)
            del model, optimizer, images, targets, logits, loss
            gc.collect(); torch.cuda.empty_cache()
        if record["status"] != "PASS":
            raise RuntimeError("Feasibility failed: scientific fits remain blocked; no recipe adjustment.")
    print("BOTH BATCH-8 FP32 CHECKS PASSED; ZERO SCIENTIFIC FITS IN THIS COMMAND", flush=True)


if __name__ == "__main__": main()
