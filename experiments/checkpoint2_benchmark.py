"""I run only the authorized checkpoint-2 benchmark and OOM fallbacks."""

import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))


def run(weights_path, output):
    """I record real attempts; only CUDA OOM permits a smaller-batch retry."""
    import torch
    from src.experiment_training import benchmark
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    stop, samples = threading.Event(), []

    def monitor():
        while not stop.is_set():
            tick = time.time()
            try:
                result = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,utilization.memory,memory.used,temperature.gpu,power.draw",
                                         "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
                samples.append({"unix_time": tick, "query": result.stdout.strip(),
                                "error": result.stderr.strip(), "returncode": result.returncode})
            except (OSError, subprocess.TimeoutExpired) as exc:
                samples.append({"unix_time": tick, "error": str(exc)})
            stop.wait(2)

    worker = threading.Thread(target=monitor, daemon=True)
    attempts, successful = [], None
    worker.start()
    wall_start = time.perf_counter()
    try:
        for batch_size in (8, 4, 2):
            tick = time.perf_counter()
            print(f"Authorized benchmark attempt: batch_size={batch_size}, fold=1, epochs=1", flush=True)
            try:
                successful = benchmark(PROJECT, authorized=True, fold=1, epochs=1,
                    architecture="DenseNet-121", geometry="G1", contrast="C1", augmentation="A1", seed=42,
                    decisions={"optimizer":"AdamW", "learning_rate":.0001, "weight_decay":.0001,
                               "scheduler":"none", "batch_size":batch_size, "fine_tuning":"full",
                               "workers":0, "precision":"fp32"}, weights_path=weights_path, device="cuda")
                attempts.append({"batch_size":batch_size,"status":"completed_one_epoch",
                                 "seconds":time.perf_counter()-tick,
                                 "output_directory":successful["output_directory"]})
                break
            except torch.cuda.OutOfMemoryError as exc:
                attempts.append({"batch_size":batch_size,"status":"CUDA_OOM",
                                 "seconds":time.perf_counter()-tick,"error":str(exc)})
                print(f"CUDA OOM at batch size {batch_size}; recording failed attempt.", flush=True)
                exc.__traceback__ = None
                (output/"attempts.json").write_text(json.dumps(attempts,indent=2))
            gc.collect()
            torch.cuda.empty_cache()
        if successful is None:
            raise RuntimeError("Batch sizes 8, 4 and 2 failed; no further retries authorized.")
    finally:
        stop.set(); worker.join(timeout=12)
        (output/"attempts.json").write_text(json.dumps(attempts,indent=2))
        (output/"gpu_samples.json").write_text(json.dumps(samples,indent=2))
        (output/"wall_time.json").write_text(json.dumps({"seconds":time.perf_counter()-wall_start,
                                                         "outer_access":False},indent=2))
    (output/"successful_benchmark.json").write_text(json.dumps(successful,indent=2))
    print(json.dumps(successful,indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize-checkpoint2", action="store_true")
    parser.add_argument("--weights-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.authorize_checkpoint2:
        parser.error("Explicit checkpoint-2 authorization is required.")
    run(args.weights_path, args.output)
