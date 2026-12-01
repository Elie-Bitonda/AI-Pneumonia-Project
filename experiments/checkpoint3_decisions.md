# Engineering efficiency and epoch-boundary recovery

I evaluated loading and precision as engineering decisions, separately from
scientific model selection. I used only Fold 1 actual training (4,191 images)
and internal validation (468 images). No outer image was opened for these
benchmarks, and no validation prediction metric selected workers or precision.

## Executed loader evidence

| Workers | Training iteration (s) | Validation iteration (s) | Training images/s | Validation images/s |
|---|---:|---:|---:|---:|
| 0 | 58.511 | 6.000 | 71.628 | 78.006 |
| 2 | 53.859 | 11.849 | 77.814 | 39.497 |
| 4 | 36.769 | 13.084 | 113.983 | 35.768 |

I retained four workers because their combined training/validation iteration
time was lowest. All runs used batch size 8, G1/C1/A1, seed 42, the same
saved roles and storage, and pinned memory. Positive worker counts used Windows
spawn, prefetch factor 2 and persistent workers. No worker failed. Ordered SHA
sequences and complete transformed-tensor hashes matched the zero-worker
reference exactly for both roles. Validation received no augmentation.

These measurements include first-pass worker startup, tensor hashing and
pinning. The sequential order was 0, 2, 4; OS file-cache and thermal conditions
were not controlled. I did not introduce dataset caching. Four workers did
not improve the first validation pass; the common configuration prioritizes
combined time. Persistent-worker warm-epoch benefit remains unmeasured.

## Executed precision evidence

Each precision mode started afresh from the same official DenseNet-121 weights
and identical randomly initialized three-class head. Initial model hashes,
sample-order hashes and input tensor hashes matched exactly. Each mode used
the same first 100 training batches (800 images), four workers, batch size 8,
G1/C1/A1 and training-only class weights. Neither mode used validation metrics.

| Mode | Elapsed (s) | Seconds/batch | Peak allocated bytes | Peak reserved bytes | Finite loss | Every unscaled gradient finite | Scaler skips |
|---|---:|---:|---:|---:|---|---|---:|
| FP32 | 49.459 | 0.49459 | 1227468288 | 1468006400 | Yes | Yes | 0 |
| AMP float16 | 41.028 | 0.41028 | 709142016 | 740294656 | Yes | No | 3 |

AMP was 1.2055 times faster and used less memory. Its default CUDA GradScaler
reduced the scale from 65,536 to 8,192 and skipped three non-finite-gradient
updates. This is an overflow-handling mechanism, not evidence of divergent
clinical performance. I nevertheless retained FP32 under the prespecified
conservative engineering rule requiring finite loss and every unscaled
gradient, no skipped updates, and lower elapsed time. I did not search scaler
settings or use diagnostic losses as model-selection evidence. Engineering
models were discarded and are excluded from scientific fit results.

Both timings include worker startup, input checksums and per-parameter gradient
finiteness checks, with no warmup exclusion. They are instrumented timings,
not claims about sustained uninstrumented epoch speed. The runtime projection
and its assumptions are saved in `engineering_summary.json` beside the raw
benchmark evidence. A full optimized epoch was not authorized or measured.

## Frozen recipe

`configs/common_training_recipe.json` is the current common recipe. The
checkpoint-1 `staged_protocol.json` remains an unchanged historical snapshot;
its unresolved training fields do not override the new recipe. The frozen
choices are official torchvision ImageNet pretraining, full fine-tuning,
AdamW at learning rate 1e-4 and weight decay 1e-4, training-derived weighted
cross-entropy, batch size 8, no scheduler, 224 by 224 inputs, seed 42, FP32,
four workers, pinned memory and persistent workers. Maximum epochs are 25;
early stopping counts five completed epochs without improvement in internal
validation macro-F1. Exact checkpoint ties retain the earlier epoch.

This file does not authorize scientific experiments. I did not change saved
partitions, Phase 1/2 evidence, reports, notebooks, figures or raw images.

## Reproducibility

Python, NumPy, torch CPU and all CUDA devices receive seed 42. cuDNN
deterministic mode is enabled, cuDNN benchmarking disabled, deterministic
algorithms enabled and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. CUDA matmul and cuDNN
TF32 are disabled. AMP used float16 autocast and dynamic CUDA GradScaler only
for the bounded comparison. I make no cross-hardware bitwise guarantee.

The sampler's order depends only on seed and epoch. Each index also carries
its epoch to persistent worker copies. Augmentation derives its seed from
base seed, fold, epoch and canonical SHA, so worker scheduling does not alter
the transformation. Worker seeds initialize Python/NumPy separately; workers
use one torch CPU thread. A synthetic persistent-worker test covers epoch
changes and replay rather than assuming parent-process attribute changes
propagate to worker copies.

## Recovery contract

`src/experiment_runtime.py` provides `EpochRecovery`, `RunRegistry` and the
internal-only `train_internal_epochs` integration. It exposes no scientific
grid command. Future fits require separate authorization. The current image
loader intentionally accepts G1/C1/A1 only; extending it for scientific
geometry comparisons is a later, explicit step.

A run configuration includes fold, stage, architecture, G/C/A, seed, active
training class weights, image size, optimizer settings, batch size, workers,
precision, maximum epochs, patience, initialization hash and saved-baseline
hashes. Its canonical JSON SHA-256 is the deterministic run ID. Resume refuses
a different configuration or execution-environment fingerprint.

To begin a future authorized fit, construct the model/optimizer and optional
scaler, create `EpochRecovery`, and call `start()`. To recover an interrupted
fit, construct the same objects and configuration and call `resume()` instead.
The returned next epoch is the epoch after LAST. Both paths then use
`train_internal_epochs`; no interrupted run becomes an independent model fit.

LAST contains model, optimizer, optional scaler, completed epoch, best score,
best epoch, patience counter, full configuration, environment, run ID, BEST
pointer and Python/NumPy/torch CPU/all-CUDA RNG states. It is saved after each
completed training-and-validation epoch. Partial epochs are replayed from the
previous LAST with the same epoch order and augmentation seeds. A crash before
the first LAST requires restarting the first epoch of the same identity.

BEST is selected strictly by internal-validation macro-F1. Versioned BEST files
preserve earlier committed choices. An improving BEST is written before LAST;
LAST is the authoritative commit point. If power fails between them, the new
orphan BEST is ignored on recovery. The registry is updated after LAST and is
reconciled from LAST if the registry update was interrupted.

Each checkpoint is serialized to a unique temporary file in the destination
directory, flushed and fsynced, read back successfully, then atomically
replaced. On a handled write failure the previous target remains intact.
Atomic replacement reduces corruption risk; it does not guarantee persistence
through every disk/controller failure. Only trusted local checkpoints may be
loaded because RNG serialization requires pickle. One writer per run is the
supported execution model; concurrent ownership and automatic disk-loss
recovery are outside this checkpoint.

The registry records PLANNED, RUNNING, INTERRUPTED, COMPLETED and FAILED,
original start time, completed epoch, validation best, BEST/LAST paths,
configuration and environment fingerprint. A stale RUNNING run with a valid
LAST is reconciled as interrupted before resuming under the same run ID.
FAILED and COMPLETED runs do not automatically restart. Abrupt OS termination
cannot execute an interruption handler; LAST remains the recovery source.
