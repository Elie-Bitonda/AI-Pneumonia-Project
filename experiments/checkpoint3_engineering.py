"""I measure engineering throughput only; this command cannot run a scientific grid."""

import argparse
import ctypes
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.experiment_runtime import (saved_loaders, shutdown_loaders, reproducibility,
                                    atomic_json, environment)
from src.experiment_training import SavedRoles, LABELS, training_weights, digest


def cpu_times():
    if sys.platform != "win32":
        return None
    idle, kernel, user = ctypes.c_ulonglong(), ctypes.c_ulonglong(), ctypes.c_ulonglong()
    ok = ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
    return (idle.value, kernel.value + user.value) if ok else None


def loader_bench(output):
    roles = SavedRoles(PROJECT)
    results, reference = [], {}
    for workers in (0, 2, 4):
        print(f"ENGINEERING ONLY loader workers={workers}", flush=True)
        loaders = saved_loaders(roles, workers=workers)
        result = {"workers": workers, "pin_memory": True, "persistent_workers": workers > 0,
                  "spawn": workers > 0, "status": "completed", "roles": {}}
        try:
            for role, loader in loaders.items():
                order, values = hashlib.sha256(), hashlib.sha256()
                n = batches = 0
                cpu_start, start = cpu_times(), time.perf_counter()
                for x, y, hashes in loader:
                    n += len(y)
                    batches += 1
                    order.update("\n".join(hashes).encode())
                    values.update(x.numpy().tobytes())
                    values.update(y.numpy().tobytes())
                elapsed = time.perf_counter() - start
                end_cpu = cpu_times()
                hashes = (order.hexdigest(), values.hexdigest())
                if role not in reference:
                    reference[role] = hashes
                same = hashes == reference[role]
                if not same:
                    raise RuntimeError("Worker configuration changed order or transformed pixels.")
                cpu = None
                if cpu_start and end_cpu and end_cpu[1] > cpu_start[1]:
                    cpu = 100 * (1 - (end_cpu[0] - cpu_start[0]) / (end_cpu[1] - cpu_start[1]))
                result["roles"][role] = {"seconds": elapsed, "samples": n, "batches": batches,
                    "samples_per_second": n / elapsed, "batches_per_second": batches / elapsed,
                    "system_cpu_utilization_percent": cpu, "order_sha256": hashes[0],
                    "transformed_tensor_sha256": hashes[1], "matches_workers0": same}
                print(f"loader workers={workers} role={role}: {elapsed:.3f}s, {n/elapsed:.2f} samples/s", flush=True)
        except Exception as exc:
            result.update(status="failed", error=repr(exc))
        finally:
            shutdown_loaders(loaders)
            gc.collect()
        results.append(result)
        atomic_json(output / "dataloader.json", results)
    eligible = [r for r in results if r["status"] == "completed" and len(r["roles"]) == 2]
    if not eligible:
        raise RuntimeError("No stable loader configuration.")
    selected = min(eligible, key=lambda r: (sum(x["seconds"] for x in r["roles"].values()), r["workers"]))
    atomic_json(output / "loader_selection.json", {
        "workers": selected["workers"], "criterion": "lowest combined first-pass train+validation iteration time; stable identical pixels/order",
        "timing_scope": "includes spawn/startup, tensor checksumming and pinning; no dataset cache; one sequential pass per configuration",
        "limitation": "OS file cache and thermal state are uncontrolled; persistent-worker warm-epoch benefit not timed"})
    return selected["workers"]


def initial_model(weights):
    import re
    import torch
    from torchvision.models import densenet121
    if digest(weights) != "a639ec97d7c33b07ae66f0b5fb7d0192f95a3b11b7576c66c0126c2a727c4395":
        raise ValueError("Official initialization fingerprint differs.")
    model = densenet121(weights=None)
    state = torch.load(weights, weights_only=True, map_location="cpu")
    pattern = re.compile(r"^(.*denselayer\d+\.(?:norm|relu|conv))\.([12]\.(?:weight|bias|running_mean|running_var))$")
    model.load_state_dict({pattern.sub(r"\1\2", k): v for k, v in state.items()}, strict=True)
    model.classifier = torch.nn.Linear(model.classifier.in_features, 3)
    return model


def model_hash(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.cpu().numpy().tobytes())
    return h.hexdigest()


def precision_bench(output, workers, weights):
    import torch
    roles = SavedRoles(PROJECT)
    weights_by_class = training_weights(roles.records(1, "train").target_label)
    results = []
    for mode in ("fp32", "amp"):
        gc.collect()
        torch.cuda.empty_cache()
        settings = reproducibility(42)
        model = initial_model(weights)
        initial_hash = model_hash(model)
        model.cuda().train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=mode == "amp")
        loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor([weights_by_class[c] for c in LABELS], device="cuda"))
        loaders = saved_loaders(roles, workers=workers)
        order, tensors = hashlib.sha256(), hashlib.sha256()
        finite_loss = finite_gradients = True
        skipped_steps, numerator, denominator, data_seconds = 0, 0., 0., 0.
        print(f"ENGINEERING ONLY precision={mode}, first 100 fixed training batches", flush=True)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        x = y = loss = None
        try:
            iterator = iter(loaders["train"])
            for batch in range(100):
                tick = time.perf_counter()
                x, y, hashes = next(iterator)
                data_seconds += time.perf_counter() - tick
                order.update("\n".join(hashes).encode())
                tensors.update(x.numpy().tobytes())
                x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=mode == "amp"):
                    loss = loss_fn(model(x), y)
                finite_loss &= bool(torch.isfinite(loss).item())
                if not finite_loss:
                    raise FloatingPointError("Non-finite engineering loss.")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grads_ok = all(bool(torch.isfinite(p.grad).all().item()) for p in model.parameters() if p.grad is not None)
                finite_gradients &= grads_ok
                previous_scale = scaler.get_scale()
                if mode == "fp32" and not grads_ok:
                    raise FloatingPointError("Non-finite FP32 gradients.")
                scaler.step(optimizer)
                scaler.update()
                skipped_steps += int(scaler.get_scale() < previous_scale)
                weight_sum = float(loss_fn.weight[y].sum().item())
                numerator += float(loss.item()) * weight_sum
                denominator += weight_sum
                torch.cuda.synchronize()
                if (batch + 1) % 25 == 0:
                    print(f"precision={mode} batches={batch+1} elapsed={time.perf_counter()-start:.2f}s", flush=True)
            elapsed = time.perf_counter() - start
            result = {"precision": mode, "status": "completed", "batches": 100, "samples": 800,
                "seconds": elapsed, "mean_batch_seconds": elapsed / 100, "data_seconds": data_seconds,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "loss_finite": finite_loss, "all_unscaled_gradients_finite": finite_gradients,
                "scaler_skipped_steps": skipped_steps, "final_scale": scaler.get_scale(),
                "weighted_cross_entropy_engineering_only": numerator / denominator,
                "initial_model_sha256": initial_hash, "order_sha256": order.hexdigest(),
                "input_tensor_sha256": tensors.hexdigest(), "reproducibility": settings}
        except Exception as exc:
            result = {"precision": mode, "status": "failed", "error": repr(exc),
                      "loss_finite": finite_loss, "all_unscaled_gradients_finite": finite_gradients,
                      "seconds": time.perf_counter() - start,
                      "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                      "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
        finally:
            shutdown_loaders(loaders)
            del x, y, loss, loss_fn, model, optimizer, scaler, loaders
            gc.collect()
            torch.cuda.empty_cache()
        results.append(result)
        atomic_json(output / "precision.json", results)
    fp, amp = results
    if fp["status"] != "completed":
        raise RuntimeError("FP32 reference failed; no recipe may be frozen.")
    if amp["status"] == "completed":
        for name in ("initial_model_sha256", "order_sha256", "input_tensor_sha256"):
            if fp[name] != amp[name]:
                raise RuntimeError("Precision comparison initialization/input mismatch.")
    stable = amp["status"] == "completed" and amp["loss_finite"] and amp["all_unscaled_gradients_finite"] and amp["scaler_skipped_steps"] == 0
    selected = "amp" if stable and amp["seconds"] < fp["seconds"] else "fp32"
    decision = {"precision": selected, "stable_amp": stable,
                "speedup_fp32_over_amp": fp["seconds"] / amp["seconds"] if amp["status"] == "completed" else None,
                "criterion": "finite loss and every unscaled gradient; no scaler skips; lower elapsed time",
                "validation_metrics_used": False, "timing_scope": "100 batches including loader startup, input checksums and per-parameter gradient-finiteness checks; no warmup exclusion"}
    atomic_json(output / "precision_selection.json", decision)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", choices=["loaders", "precision", "freeze"])
    parser.add_argument("--authorize-checkpoint3", action="store_true", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    if not args.authorize_checkpoint3:
        parser.error("Explicit authorization required.")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.section == "loaders":
        if (args.output / "dataloader.json").exists():
            raise FileExistsError("Engineering evidence already exists.")
        reproducibility(42)
        loader_bench(args.output)
    elif args.section == "precision":
        if (args.output / "precision.json").exists():
            raise FileExistsError("Engineering evidence already exists.")
        workers = json.loads((args.output / "loader_selection.json").read_text())["workers"]
        precision_bench(args.output, workers, args.weights)
    else:
        worker = json.loads((args.output / "loader_selection.json").read_text())
        precision = json.loads((args.output / "precision_selection.json").read_text())
        recipe = {"scope": "common core recipe; scientific experiments not authorized by this file",
            "pretraining": "official torchvision architecture-specific ImageNet weights",
            "optimizer": "AdamW", "learning_rate": 1e-4, "weight_decay": 1e-4,
            "loss": "weighted cross-entropy; active actual-training N/(K*n_c)",
            "fine_tuning": "full", "batch_size": 8, "scheduler": "none",
            "maximum_epochs": 25, "early_stopping_patience": 5,
            "checkpoint_metric": "internal-validation macro-F1", "checkpoint_tie": "earlier epoch",
            "image_size": [224, 224], "seed": 42, "workers": worker["workers"],
            "pin_memory": True, "persistent_workers": worker["workers"] > 0,
            "precision": precision["precision"], "outer_access": False,
            "engineering_evidence": str(args.output.relative_to(PROJECT)),
            "reproducibility": reproducibility(42), "environment": environment()}
        path = PROJECT / "experiments/configs/common_training_recipe.json"
        if path.exists():
            raise FileExistsError("Recipe already frozen.")
        atomic_json(path, recipe)
        print(json.dumps(recipe, indent=2))


if __name__ == "__main__":
    main()
