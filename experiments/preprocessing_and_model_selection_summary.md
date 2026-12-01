# Preprocessing and model-selection summary

## Research objective and data

I developed a three-class chest X-ray classification study using 5,824 canonical images: 1,579 NORMAL, 2,760 BACTERIAL_PNEUMONIA and 1,485. I used one canonical image per unique readable SHA-256 content. Packaging sidecars and redundant alternative copies were excluded from modeling. The original image files remained unchanged.

## How I preprocessed the images

1. **Common grayscale:** I used the stored grayscale intensities. For the canonical RGB images, the three channels had already been verified as identical, so I retained their common intensity representation. This gave every image the same representation without introducing color information.
2. **Contrast before geometry:** C1 retained native grayscale intensity. C2 applied deterministic CLAHE to native uint8 grayscale using clipLimit=2.0 and tileGridSize=(8,8). Applying it before padding ensured that artificial black borders did not enter the CLAHE calculation.
3. **A 224 x 224 canvas:** I evaluated three bilinear geometry options. G1 preserved aspect ratio and added symmetric black padding, with an odd extra pixel on the bottom/right. G2 resized directly to a square, allowing geometric distortion. G3 preserved aspect ratio while scaling to cover the canvas, then center-cropped, potentially removing peripheral anatomy. These were empirical alternatives with different tradeoffs.
4. **Training-only augmentation:** A1 used rotation within +/-5 degrees and translation within 2%. A2 added gamma 0.8-1.2, isotropic scale 0.9-1.1 and shear within +/-5 degrees. Internal validation was deterministic and unaugmented.
5. **Pretrained-model input:** I divided intensities by 255 to obtain float32 values in [0,1], replicated grayscale into three channels, and applied published ImageNet mean (0.485,0.456,0.406) and standard deviation (0.229,0.224,0.225). I did not apply the weights presets' resize/crop again or estimate normalization statistics from this dataset.

The separate scikit-learn metadata branch was used for diagnostic analyses such as missingness, outliers, correlation and PCA. Diagnostic metadata, identifiers and source-folder assignments were not CNN predictors. Pixels were not Winsorized or processed with SMOTE.

## How I decided which preprocessing to retain

I used the saved group-aware five-fold assignments and their internal training/validation roles. The 3,117 filename-derived base groups and 2,926 constrained components are leakage-control relations, not verified patient identities. The 223 unresolved pHash edges remained split constraints. Original train/val/test folders were provenance only.

Within each fold, I selected geometry first, then contrast, then augmentation using BEST internal-validation macro-F1. Macro-F1 averages the three class-specific F1 scores, giving each class equal importance despite the class imbalance. The selected preprocessing was then frozen for architecture comparison.

| Fold | Geometry selected | Contrast selected | C2 minus C1 macro-F1 | Augmentation selected | A2 minus A1 macro-F1 |
|---|---|---|---:|---|---:|
| 1 | G3 | C2 | +0.016708 | A1 | -0.037402 |
| 2 | G2 | C2 | +0.010786 | A1 | -0.008752 |
| 3 | G2 | C1 | -0.017485 | A1 | -0.018261 |
| 4 | G1 | C1 | -0.015606 | A1 | -0.014169 |
| 5 | G1 | C2 | +0.001188 | A2 | +0.000959 |

Each geometry shown above had the highest macro-F1 in its geometry-stage comparison. CLAHE was retained only in folds 1, 2 and 5 because it improved that fold's validation macro-F1. A1 was retained in folds 1-4 because A2 performed worse; A2 was retained in fold 5 because its macro-F1 was slightly higher. Increased visible contrast or stronger augmentation was not treated as evidence of better classification.

## Models I applied and how I compared them

- **DenseNet-121:** the primary recommended baseline. Its densely connected blocks support reuse of earlier feature maps.
- **EfficientNet-B0:** a compact alternative for examining whether a smaller model could achieve competitive validation performance.
- **ConvNeXt-Tiny:** a modern convolutional alternative with greater parameter capacity. Greater size was not assumed to mean better performance.

I used official torchvision IMAGENET1K_V1 initialization and replaced only each final classification layer with three outputs. All models used full-network FP32 fine-tuning, AdamW with learning rate 0.0001 and weight decay 0.0001, batch size 8, seed 42, no scheduler, a maximum of 25 epochs and patience of five completed non-improving epochs. Weighted cross-entropy used class weights N_train/(3*n_class), calculated only from the active training subset.

I reused the five accepted DenseNet BEST checkpoints and trained five EfficientNet and five ConvNeXt candidates independently from their official pretrained weights. I did not initialize a candidate from another fitted model. Checkpoint ties retained the earlier epoch; exact architecture ties preferred DenseNet, then EfficientNet, then ConvNeXt.

## Why I chose one architecture over the others

| Fold | DenseNet-121 macro-F1 | EfficientNet-B0 macro-F1 | ConvNeXt-Tiny macro-F1 | Selected architecture |
|---|---:|---:|---:|---|
| 1 | 0.826210 | 0.823629 | 0.821882 | DenseNet-121 |
| 2 | 0.855360 | 0.835634 | 0.862563 | ConvNeXt-Tiny |
| 3 | 0.859508 | 0.844623 | 0.842935 | DenseNet-121 |
| 4 | 0.869190 | 0.854031 | 0.859647 | DenseNet-121 |
| 5 | 0.874968 | 0.838963 | 0.872329 | DenseNet-121 |

I retained DenseNet in folds 1, 3, 4 and 5 because it had the highest BEST validation macro-F1 in each. I selected ConvNeXt in fold 2 because its 0.862563 exceeded DenseNet's 0.855360 and EfficientNet's 0.835634. EfficientNet was computationally lighter, but it did not win a fold. Speed, parameter count, validation loss, viral recall and visual explanations did not override macro-F1. I did not average folds to impose a global architecture choice.

VIRAL had the lowest class F1 in all 15 architecture candidates. Class-specific tradeoffs therefore mattered when interpreting results, even though they did not change selection. For example, fold-4 ConvNeXt had higher viral recall than DenseNet but lower bacterial recall and lower overall macro-F1. This does not establish why an architecture learned particular features or whether those features are clinically appropriate.

## What these results establish

These results support the recorded fold-local choices under the fixed preprocessing and training recipe. They do not establish a universally best architecture, statistically significant superiority, patient-independent performance or clinical readiness. The study used one seed and overlapping training subsets, and the architectures were compared under preprocessing previously selected with DenseNet.

Outer evaluation and hierarchical-model training have not been performed. A custom CNN was not fitted in these completed image-model experiments. No new training, inference or XAI was run to prepare this summary. The original reports, research evidence and portable Kaggle package were not changed.

## Evidence used

- [Geometry selections](D:/AI-Pneumonia-Project/experiments/geometry_ablation_v1/fold_geometry_selection.csv)
- [Contrast comparison](D:/AI-Pneumonia-Project/experiments/contrast_ablation_v1/contrast_comparison.csv)
- [Augmentation comparison](D:/AI-Pneumonia-Project/experiments/augmentation_ablation_v1/augmentation_comparison.csv)
- [Complete architecture results](D:/AI-Pneumonia-Project/experiments/architecture_comparison_v1/architecture_comparison.csv)
- [Final flat-model lock](D:/AI-Pneumonia-Project/experiments/architecture_comparison_v1/final_flat_model_lock.csv)
