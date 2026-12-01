# Experimental infrastructure and staged protocol

I retain the verified Phase 2 implementation as the baseline. This extension
implements infrastructure only. I have not trained an experiment model,
performed a compute benchmark, or produced outer-evaluation metrics.

## Frozen cohort and roles

The canonical cohort contains 5,824 SHA-256-unique contents: 1,579 Normal,
2,760 bacterial pneumonia, and 1,485 viral pneumonia. I preserve 3,117 base
relation groups, 2,926 allocation components, and all 223 unresolved pHash
constraints. These components are not verified patient identities. I consume
the saved five outer-fold partitions and saved internal roles; I never call
a fold generator. The protocol records exact hashes of the four input tables.

The saved-role loader inspects all role metadata to assert isolation and
exactly-once evaluation membership, but exposes image records for actual
training and internal validation only. Reading assignment metadata does not
perform outer inference. Raw paths and hashes are IO/integrity fields, targets
are Y, and decoded pixels are the sole CNN predictor.

## Geometry and contrast

- G1 reproduces Phase 2 fit-inside geometry with rounded dimensions, bilinear
  antialiasing, symmetric black padding, and extra bottom/right padding pixels.
- G2 directly resizes to a square. It is an experimental distortion comparison.
- G3 scales with `max(224/w, 224/h)`, rounds each dimension to at least 224,
  then crops a centered square. Odd excess is discarded on the bottom/right.
  Crop coordinates use the resized image and half-open pixel bounds.

Geometry records retain original and resized dimensions, padding, crop bounds,
canvas padding fraction, and retained fraction of the resized image area.
G3 can remove peripheral anatomy; G2 can distort proportions. Neither becomes
the baseline without training/internal-validation evidence.

C1 is unchanged intensity. C2 is native uint8 grayscale OpenCV CLAHE with
`clipLimit=2.0` and `tileGridSize=(8,8)`, before geometry. Synthetic padding
therefore does not enter CLAHE histograms. These parameters are fixed protocol
choices, not optimized or observed superior settings. CLAHE is a deterministic
per-image operation, not a fitted cohort transform.

## Augmentation and masks

Validation and evaluation reject stochastic augmentation before image loading.
Native grayscale conversion and any CLAHE precede geometry; augmentation follows
geometry; uint8 images become float32/255 afterwards.

A1 uses the exact Phase 2 Pillow rotation implementation. One seeded NumPy
generator samples angle uniformly from [-5,5] degrees, then independent x/y
translations from [-0.02,0.02] times canvas width/height. Pillow's positive
rotation is counterclockwise; interpolation is bilinear and fill is black.

A2 samples angle and translation first, then gamma U(0.8,1.2), scale
U(0.9,1.1), and x-shear U(-5,5) degrees. All draws are independent. In image
coordinates (x right, y down), its forward linear map is
`R(angle) @ shear_x(tan(shear)) * scale`, centered at `(width/2,height/2)`,
then translated. Positive A2 angle is clockwise in these coordinates; the
symmetric angle distribution has the same permitted magnitude as A1. The
inverse affine map is supplied to Pillow for a single bilinear resampling,
with black fill. Gamma `x**gamma` is applied to [0,1] intensities after the
affine operation, followed by nearest uint8 rounding. Geometry resize and
augmentation are distinct resampling steps; the affine itself is composed once.

Sample/epoch seeds derive from SHA-256 of base seed, fold, epoch, and canonical
hash rather than Python's randomized hash(). Identical inputs/configurations
and seeds reproduce outputs. No source image is written.

Synthetic G1 padding comes from geometry coordinates. Padding and all-ones
support masks follow the same affine map using nearest-neighbor interpolation.
Augmentation fill is the complement of transformed support, and is excluded
from transformed padding. These categorical provenance masks do not model
fractional bilinear support at the interpolation boundary. Naturally black
source pixels are never inferred to be padding. Image-border masks are separate
and may overlap other regions; their attribution masses are not additive.

## Selection protocol and outer lock

I use internal-validation macro-F1 only. Exact ties favor G1, C1, A1, and
DenseNet-121 then EfficientNet-B0 then ConvNeXt-Tiny. Checkpoint ties retain the
earlier epoch. Maximum training length is 25 epochs and patience is five
nonimproving validation epochs. Geometry's complete tie order is G1/G2/G3.

XAI and border/padding diagnostics are separate shortcut-risk evidence. No
objective shortcut-failure threshold is currently specified, so visual findings
must not become an improvised selection rule. Any future objective exclusion
criterion must be defined and versioned before training.

All choices are fold-local. Across-fold internal-validation aggregation cannot
select a shared configuration because roles overlap across outer folds. All
five selection workflows must be frozen before any outer results are exposed.
Only a fold's locked final flat model may later access its evaluation role.
The independently validation-locked two-stage hierarchical framework is the
only prespecified additional outer comparison. Candidate-by-candidate outer
inference is prohibited. Checkpoint 1 has no outer-inference or outer-XAI
implementation, even if a caller supplies an alleged lock flag.

The upper-bound core protocol remains 45 neural-network fits: per fold, three
geometries, one additional CLAHE comparison, one additional augmentation
comparison, two additional architectures, and two hierarchical stages. Reuse
refers to identical selected DenseNet training trajectories, never warm-starting
a new ablation from another candidate's learned state. The grid is not launched.

## Metrics and hierarchy

Metrics include macro-F1, unadjusted balanced accuracy, macro recall, per-class
precision/recall/F1/support, count confusion matrices and row-normalized
matrices. All declared true classes must be present. In this standard
single-label setting, unadjusted balanced accuracy equals macro recall.

The hierarchy composes `[1-p, p*b, p*(1-b)]`, where p is pneumonia probability
and b is bacterial probability conditional on pneumonia. Stage 2 uses true
pneumonia training/validation records without changing any saved role or
component. Conditional stage-2 results must be separated from end-to-end
three-class performance, where stage-1 mistakes propagate.

## HiResCAM interface

The interface takes an existing model, explicit target layer, input tensor,
class logit target and permitted role. It never constructs or downloads model
weights. Outer XAI is locked. Smoothing is disabled; model modes are restored.
Architecture-specific layers and example-selection rules still need to be
locked before actual attribution execution. They are not selected from outer
examples. The initial border width is eight pixels.

For positive attribution, each region reports mass fraction, area fraction,
and mass/area concentration. Empty regions and zero-positive-mass maps return
undefined `None` values, not misleading zeros. Coarse CAM interpolation and
area effects limit interpretation. No clinical localization claim is justified
without anatomical annotations.

## Benchmark preparation, not execution

`run_experiments.py validate` performs metadata-only integrity checks. The only
training entry point is a separately authorized, one-fold, one-epoch
DenseNet-121/G1/C1/A1 CUDA benchmark. It opens only actual-training and internal-
validation image records, verifies source hashes on loading, and requires
explicit optimizer, learning-rate, weight-decay, scheduler, batch-size,
fine-tuning, worker and precision decisions. The protocol leaves these null.

The benchmark requires a local official DenseNet-121 ImageNet state dict;
automatic downloads are disabled. Its checkpoint is labeled benchmark-only
and cannot unlock outer evaluation. A unique new directory is created only
after genuine execution. No placeholder result files are created.

Proposed, unapproved benchmark settings are AdamW, learning rate 1e-4, weight
decay 1e-4, no scheduler, batch size 8, full fine-tuning, workers 0, and fp32.
They offer a transparent first GPU feasibility measurement, not optimized
training settings. OOM would be recorded as a failed feasibility attempt;
there is no automatic hidden batch-size search or retry grid.

After authorization and local dependency/weight preparation, the proposed
PowerShell command from the project root is:

```powershell
& .\.venv\Scripts\python.exe -B experiments/run_experiments.py benchmark `
  --authorize-benchmark --fold 1 --epochs 1 `
  --architecture DenseNet-121 --geometry G1 --contrast C1 --augmentation A1 `
  --seed 42 --optimizer AdamW --learning-rate 0.0001 --weight-decay 0.0001 `
  --scheduler none --batch-size 8 --fine-tuning full --workers 0 --precision fp32 `
  --device cuda --weights-path experiments/models/densenet121-a639ec97.pth
```

This command is prepared only. Its authorization flag does not authorize its
execution during this checkpoint. The proposed weight path does not yet exist.
The benchmark records GPU name/VRAM, requested batch feasibility, train and
validation time, peak allocated/reserved GPU memory, loader wait, batch counts,
weight provenance, checkpoint size and internal-validation metrics. No outer
metrics are generated. A complete fine-tuning schedule remains undecided.

## Dependency proposal

Python 3.12.14 and the existing scientific pins remain unchanged. PyPI metadata
identifies torch 2.9.1 with torchvision 0.24.1 as an exact matched pair.
OpenCV 4.12.0.88 requires NumPy >=2,<2.3 on this interpreter and conflicts with
the preserved NumPy 2.5.3 pin. OpenCV 4.11.0.86 declares NumPy >=1.26 for Python
3.12 with no upper bound; binary behavior with NumPy 2.5.3 is still unverified.

The distribution is named `grad-cam` (import `pytorch_grad_cam`). Version 1.5.5
declares torch>=1.7.1 and torchvision>=0.8.2, but also requires `opencv-python`.
OpenCV advises installing only one cv2 distribution. I therefore propose the
normal OpenCV 4.11.0.86 variant for a resolver-consistent future XAI environment,
or headless 4.11.0.86 alone for CLAHE infrastructure without grad-cam installed.
A headless-only XAI installation requires a separately reviewed dependency
strategy; I do not silently use `--no-deps` or install both variants.

All packages remain uninstalled. The dedicated requirements file is a proposal,
not a tested lock. GPU wheel selection depends on verified hardware/driver
support; no CUDA index is guessed. A separate environment is preferable if
compatibility would otherwise require changing preserved baseline pins.

Sources:
- https://pytorch.org/get-started/previous-versions/
- https://pypi.org/pypi/torchvision/0.24.1/json
- https://pypi.org/pypi/opencv-python-headless/4.11.0.86/json
- https://pypi.org/pypi/opencv-python-headless/4.12.0.88/json
- https://pypi.org/pypi/grad-cam/1.5.5/json

## Outputs and limitations

Future genuine results use `experiments/preprocessing`, `experiments/models`,
`experiments/hierarchical`, `experiments/xai`, `figures/experiments`, and clearly
prefixed `data/processed/phase2_experiments_*` outputs. Existing evidence and
reports remain unchanged. Learned checkpoints should remain local unless a
separate versioning decision is made; no Git ignore rules are changed here.

This checkpoint validates NumPy/Pillow/sklearn logic and guards. Actual CLAHE,
PyTorch/CUDA and HiResCAM behavior cannot be claimed verified without their
dependencies. No model performance, generalization, or clinical validity has
been evaluated by this infrastructure work.
