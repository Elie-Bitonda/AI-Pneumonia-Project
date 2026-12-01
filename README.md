# Explainable Deep Learning for Multiclass Pediatric Pneumonia Classification

**Carnegie Mellon University Africa**

**04-652 Artificial Intelligence System Design**

**Author:** Elie Bitonda Tuyizere

**Final technical evaluation:** December 1, 2026

## 1. Project overview

This research investigates explainable deep learning for three-class pediatric chest X-ray classification: NORMAL, BACTERIAL_PNEUMONIA and VIRAL_PNEUMONIA.

The project addresses data quality, leakage prevention, shortcut learning, model selection, uncertainty, robustness, explainability and cloud deployment.

This system is an academic research prototype, not a clinically validated diagnostic device.

## 2. Live Azure deployment

- [Interactive API documentation](https://pneumonia-api-v2.greenisland-cf439c8a.centralindia.azurecontainerapps.io/docs)
- [Health endpoint](https://pneumonia-api-v2.greenisland-cf439c8a.centralindia.azurecontainerapps.io/health)
- [Readiness endpoint](https://pneumonia-api-v2.greenisland-cf439c8a.centralindia.azurecontainerapps.io/ready)

The deployed API combines the frozen Fold 4 DenseNet-121 classifier with an input-domain detector.

Do not upload identifiable patient images or confidential medical information.

## 3. Final evaluation

The evaluation contains exactly one held-out prediction per unique image across five outer folds, covering 5,824 images.

The results represent a locked fold-specific CNN pipeline, not a single DenseNet-121 model.

| Model | Accuracy | Macro-F1 | Balanced accuracy |
|---|---:|---:|---:|
| Majority baseline | 47.39% | 21.44% | 33.33% |
| Metadata logistic regression | 73.85% | 69.46% | 69.25% |
| Metadata random forest | 75.46% | 73.36% | 72.69% |
| Locked CNN pipeline | 81.89% | 81.30% | 81.25% |

The CNN improves macro-F1 by 7.94 percentage points over the metadata random forest.

### Per-class results

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Normal | 95.52% | 94.43% | 94.97% | 1,579 |
| Bacterial | 83.16% | 83.19% | 83.17% | 2,760 |
| Viral | 65.38% | 66.13% | 65.75% | 1,485 |

### Probability metrics and calibration

| Metric | Result |
|---|---:|
| Macro average precision | 84.53% |
| Macro ROC-AUC | 92.17% |
| Brier score | 0.2741 |
| Log loss | 0.5196 |
| Expected calibration error | 6.99% |
| Mean confidence | 88.83% |

Calibration was evaluated but no post-hoc calibration model was fitted.

### Group-bootstrap confidence intervals

| Metric | Estimate | 95% confidence interval |
|---|---:|---:|
| Accuracy | 81.89% | 80.47%-83.31% |
| Macro-F1 | 81.30% | 80.04%-82.52% |
| Balanced accuracy | 81.25% | 79.90%-82.55% |
| Bacterial recall | 83.19% | 81.43%-84.89% |

The intervals use 2,000 group-bootstrap repetitions with seed 42, conditional on the saved predictions. They do not include model retraining uncertainty.

### Confusion matrix

![Confusion matrix](results/final_evaluation/confusion_matrix.png)

### Precision-recall curves

![Precision-recall curves](results/final_evaluation/precision_recall_curves.png)

### Calibration

![Reliability diagram](results/final_evaluation/reliability_diagram.png)

## 4. Data hygiene, features and collinearity

The original dataset audit identified 17,568 discovered files, 11,712 readable images, 5,856 sidecars, 5,824 unique image contents and 2,188 flagged records.

The unit of analysis is unique image content identified by SHA-256.

| Class | Images | Proportion |
|---|---:|---:|
| Normal | 1,579 | 27.11% |
| Bacterial | 2,760 | 47.39% |
| Viral | 1,485 | 25.50% |

The six canonical metadata predictors were complete. Predictor imputation and Little's MCAR test were therefore not applicable to that complete predictor matrix.

Structural missing values and unavailable identifiers were investigated separately.

IQR diagnostics flagged potential outliers without automatically deleting valid medical images.

Spearman correlation, rank-based VIF, mutual information and PCA were investigated.

The retained metadata predictors were image width, file size, mean intensity and intensity standard deviation.

Aspect ratio and height were removed from the retained metadata predictor set because of redundancy.

The CNN receives image pixels, not explicit metadata predictors. However, acquisition-related information can remain encoded in pixels.

The metadata-only baselines demonstrate a substantial shortcut-learning risk.

## 5. Split integrity and leakage prevention

The dataset contains 3,117 base relation groups and 2,926 final leakage-control components.

All 223 unresolved perceptual-hash candidate constraints were handled through split isolation, not treated as confirmed duplicate relationships.

| Fold | Training | Validation | Outer evaluation |
|---|---:|---:|---:|
| 1 | 4,191 | 468 | 1,165 |
| 2 | 4,192 | 466 | 1,166 |
| 3 | 4,195 | 466 | 1,163 |
| 4 | 4,192 | 466 | 1,166 |
| 5 | 4,194 | 466 | 1,164 |

The saved audits verified SHA-256 isolation, group isolation, perceptual-hash constraint isolation and exactly one outer evaluation prediction per unique image.

Learned metadata transformations and class weights were fitted using training data only.

Candidate model and checkpoint selection used internal validation, not outer evaluation performance.

The recorded leakage-control constraints passed verification. Reliable patient-level independence is not established because verified patient identifiers are unavailable.

## 6. Modeling strategy

The experimental sequence was geometry ablation, contrast ablation, augmentation ablation, architecture comparison, configuration freezing and outer evaluation.

Candidate architectures were DenseNet-121, EfficientNet-B0 and ConvNeXt-Tiny.

The recorded training recipe used ImageNet initialization, 224 x 224 inputs, AdamW, learning rate 0.0001, weight decay 0.0001, batch size 8, maximum 25 epochs, early-stopping patience 5 and seed 42.

Stochastic augmentation was restricted to training.

### Frozen model configurations

| Fold | Architecture | Geometry | Contrast | Augmentation | Epoch | Validation macro-F1 |
|---|---|---|---|---|---:|---:|
| 1 | DenseNet-121 | G3 | C2 | A1 | 10 | 0.8262 |
| 2 | ConvNeXt-Tiny | G2 | C2 | A1 | 5 | 0.8626 |
| 3 | DenseNet-121 | G2 | C1 | A1 | 8 | 0.8595 |
| 4 | DenseNet-121 | G1 | C1 | A1 | 3 | 0.8692 |
| 5 | DenseNet-121 | G1 | C2 | A2 | 6 | 0.8750 |

DenseNet-121 was selected in four folds. ConvNeXt-Tiny was selected in Fold 2.

The deployed classifier is specifically the frozen Fold 4 DenseNet-121, not a five-model ensemble.

## 7. Error analysis and decision costs

The CNN produced 1,055 errors, of which 897 were bacterial-versus-viral subtype errors, representing 85.02% of all errors.

Among 2,760 true bacterial cases, 2,296 were correctly classified, 19 were predicted as normal and 445 were predicted as viral pneumonia.

Bacterial recall was 83.19%, with a false-negative rate of 16.81%.

### Illustrative cost-sensitive evaluation

| Model | Equal cost | Moderate bacterial penalty | High bacterial penalty |
|---|---:|---:|---:|
| Majority baseline | 52.61 | 52.61 | 52.61 |
| Logistic regression | 26.15 | 39.78 | 54.07 |
| Random forest | 24.54 | 42.63 | 61.37 |
| Locked CNN | 18.11 | 36.45 | 55.12 |

Values are hypothetical cost units per 100 images.

The CNN performs best under equal and moderate costs, but not under the high bacterial-penalty scenario.

Costs are illustrative and not clinically validated. No decision threshold was optimized on outer evaluation predictions.

## 8. Robustness and explainability

The representative Fold 4 robustness audit covered 1,166 images.

| Perturbation | Prediction changes |
|---|---:|
| JPEG quality 95 | 0.00% |
| JPEG quality 75 | 0.00% |
| JPEG quality 50 | 1.20% |
| Resolution 75% | 0.09% |
| Resolution 50% | 0.26% |
| Resolution 25% | 0.34% |
| Edge padding | 13.64% |
| Reflection padding | 17.50% |

The classifier showed relatively low sensitivity to the tested JPEG and resolution perturbations, but substantial sensitivity to padding changes.

HiResCAM was used to investigate spatial attribution and synthetic border reliance.

A 30-case attribution audit found overrepresentation of padding attribution in some padding-sensitive groups.

Central cropping removed approximately 28.71% of image area on average, risking removal of relevant anatomy.

The robustness results do not establish causal proof of shortcut reliance.

No preprocessing change was selected retrospectively using outer evaluation performance.

See [model selection and robustness evidence](results/model_selection_and_robustness.md).

## 9. Input-domain detector

The API uses a frozen MobileNetV3-Small feature extractor, 576-dimensional features, a training-fitted StandardScaler and a One-Class SVM with RBF kernel.

The threshold was selected using internal validation scores and frozen at -0.4903177755050039.

| Partition | Accepted | Acceptance |
|---|---:|---:|
| Training | 4192/4192 | 100.00% |
| Validation | 461/466 | 98.93% |
| Outer evaluation | 1161/1166 | 99.57% |

These are in-domain acceptance rates, not classification accuracy.

An exploratory external candidate set contained 13 chest images and 15 non-chest or mixed-domain images. All 15 non-chest or mixed-domain examples were rejected, while only 7 of 13 chest candidates were accepted.

The detector can reject legitimate chest images under domain shift. Acceptance does not certify that an image is a pediatric chest X-ray.

## 10. Cloud engineering

The service uses FastAPI, PyTorch CPU inference, Docker and Azure Container Apps.

| Configuration | Value |
|---|---|
| Region | Central India |
| Workload | Consumption |
| CPU | 1 vCPU |
| Memory | 2 GiB |
| Minimum replicas | 1 |
| Maximum replicas | 1 |
| Registry | Basic |

The container runs as a non-root user.

Endpoints: GET /health, GET /ready, POST /predict and GET /docs.

Unsupported inputs return HTTP 422 without classification. Invalid or empty inputs return HTTP 400. Oversized inputs return HTTP 413. Unavailable model components return HTTP 503.

All eight recorded live rejection tests passed.

### Latency benchmark

The benchmark used eight warm-up requests and 80 measured requests.

All 80 measured requests passed the expected response-contract checks.

| Input | Requests | Mean latency | P95 latency |
|---|---:|---:|---:|
| Normal | 20 | 2217.71 ms | 2442.91 ms |
| Bacterial | 20 | 1500.84 ms | 1697.98 ms |
| Viral | 20 | 1282.96 ms | 1469.08 ms |
| Unsupported dog image | 20 | 1104.58 ms | 1190.57 ms |
| All supported inputs | 60 | 1667.17 ms | 2394.56 ms |

These are sequential warm-service end-to-end measurements, including network and processing time.

They do not establish concurrent throughput, cold-start performance or classification accuracy.

The viral demonstration image was consistently misclassified as bacterial.

### Estimated monthly operating cost

| Monthly requests | Gross estimated cost |
|---|---:|
| 0 | USD 28.33 |
| 1,000 | USD 28.37 |
| 10,000 | USD 28.75 |
| 100,000 | USD 32.57 |

Continuously active compute plus the Basic registry is estimated at USD 82.76 per month.

Estimates use Azure retail prices, a 30-day month and an assumed two seconds of billable active replica time per request.

Actual billable time was not measured. Additional resources, monitoring, networking, taxes and student credits are excluded.

These estimates are not verified invoices.

## 11. Reproducibility

### Repository organization

| Directory | Purpose |
|---|---|
| data/processed/ | Dataset manifests and split evidence |
| src/ | Research implementation |
| experiments/ | Ablation and architecture experiments |
| tests/ | Unit tests |
| phase2_implementation/ | Preprocessing implementation |
| kaggle_export/metadata/ | Selected model-lock and provenance records |
| notebooks/ | Source-only notebook publication candidates |
| results/final_evaluation/ | Aggregate evaluation evidence |
| results/deployment/ | Cloud benchmarks |
| deployment/ | API and Docker implementation |

### Clone and install

    git clone https://github.com/Elie-Bitonda/AI-Pneumonia-Project.git
    cd AI-Pneumonia-Project
    python -m venv .venv

Activate the environment for your operating system.

    python -m pip install -r requirements.txt
    python -m pip check

The historical experiment requirements are not a verified final GPU training environment lock.

### Reproduce final evaluation

The final evaluation environment uses Python 3.13.17.

    python -m venv .evaluation_venv

Activate the evaluation environment.

    python -m pip install -r results/requirements-evaluation.txt
    python -m pip check

Obtain the frozen OOF prediction CSV through authorized research artifact access.

Expected SHA-256:

    868e61c9a6b37b4359093e15859df3cb31d7c815db6f9372eafc6c676d42f2a9

Windows PowerShell example:

    $env:PNEUMONIA_OOF_CSV = "C:\research\final_5824_oof_predictions.csv"
    python results/evaluate_locked_oof.py
    python results/evaluate_metadata_baseline.py
    python results/evaluate_cost_sensitive.py

The OOF metric calculation was successfully repeated after making its input path configurable.

Medical images, private model binaries, serialized detector artifacts, downloaded wheels and credentials are excluded from public version control.

A fresh-clone end-to-end training and deployment reproduction has not been independently demonstrated.

See the [deployment instructions](deployment/README.md) for artifact provisioning and Docker build requirements.

## 12. Limitations and responsible use

- Verified patient-level independence is unavailable.
- Independent external clinical validation is unavailable.
- Temporal and clinical cohort generalization remain unverified.
- Acquisition-related shortcut risks remain present.
- Padding sensitivity remains substantial.
- Viral classification performance is comparatively weak.
- Some bacterial cases are missed.
- Calibration was assessed but not corrected.
- The input detector can reject legitimate chest images.
- Production-grade authentication, rate limiting and clinical privacy controls are not established.
- Latency and cost estimates are limited to the documented protocols.

The system must not be used to diagnose patients or recommend treatment.

## 13. Technical evaluation evidence

| Evaluation category | Evidence |
|---|---|
| Data hygiene, features and collinearity | Phase 1 and Phase 2 reports, manifests and diagnostics |
| Split integrity and leakage-free pipeline | Saved folds, group constraints and split integrity audit |
| Modeling strategy and evaluation rigor | Training records, baselines, calibration and confidence intervals |
| Error analysis and robustness | Cost-sensitive evaluation, perturbation and attribution audits |
| Code reproducibility and cloud deployment | Source modules, Docker, API, latency and cost evidence |

### Key evidence files

- [Split integrity](results/final_evaluation/split_integrity_verification.json)
- [Final evaluation](results/final_evaluation/evaluation_metrics.json)
- [Model comparison](results/final_evaluation/final_model_comparison.csv)
- [Confidence intervals](results/final_evaluation/bootstrap_confidence_intervals.csv)
- [Calibration metrics](results/final_evaluation/calibration_metrics.json)
- [Cost-sensitive evaluation](results/final_evaluation/cost_sensitive_evaluation.csv)
- [Live rejection tests](results/deployment/live_api_rejection_tests.csv)
- [Live latency summary](results/deployment/live_api_latency_summary.csv)
- [Azure cost scenarios](results/deployment/azure_cost_scenarios.csv)
- [Azure cost assumptions](results/deployment/azure_cost_protocol.json)

---

## Historical Phase 1 and Phase 2 documentation

The following preserves earlier project documentation for traceability. Where historical plans differ from the final implementation, the final research summary above takes precedence.

---

# Explainable Deep Learning for Multiclass Pediatric Pneumonia Classification

This project prepares a reliable pediatric chest X-ray pipeline for three research labels:

- **Normal** â€” no pneumonia label in the dataset.
- **Bacterial Pneumonia** â€” pneumonia cases labeled as bacterial.
- **Viral Pneumonia** â€” pneumonia cases labeled as viral.

These three labels are kept because the dataset already separates pneumonia into two subtypes. This gives a more useful research problem than only asking â€œpneumonia or not,â€ but it also makes the task harder because bacterial and viral cases can look similar on X-rays.

> **Research use only.** These are dataset labels and should not be treated as a clinical diagnosis.

## What Phase 2 focused on

Before training a classifier, I first checked whether the data preparation itself was trustworthy.

```mermaid
flowchart LR
    A[Raw X-rays] --> B[Remove duplicate content]
    B --> C[Canonical set<br/>5,824 images]
    C --> D[Group related images]
    D --> E[5 leakage-safe folds]
    E --> F[Train-only preprocessing]
    F --> G[Statistical diagnostics]
    G --> H[Reproducibility checks]
```

| Item | Phase 2 result |
|---|---:|
| Canonical readable images | **5,824** |
| Normal | **1,579 (27.11%)** |
| Bacterial | **2,760 (47.39%)** |
| Viral | **1,485 (25.50%)** |
| Relation groups | **3,117** |
| Final leakage-control components | **2,926** |
| Unresolved pHash constraints | **223** |
| Notebook execution | **16/16 code cells** |
| Phase 2 tests | **30/30 passed** |

The 5,824 images are unique readable **SHA-256 contents**. They should not be interpreted as 5,824 confirmed independent patients.

## Why the pipeline changed

Phase 2 was useful because some simple choices from the beginning were not strong enough once the data were inspected more carefully.

### 1. I did not trust the original train/test folders

Images that are related can appear in different source folders. Using those folders directly could therefore make evaluation look better than it really is.

**Decision:** use group-aware folds and keep related images in the same role.

| Fold | Train | Validation | Outer evaluation |
|---:|---:|---:|---:|
| 1 | 4,191 | 468 | 1,165 |
| 2 | 4,192 | 466 | 1,166 |
| 3 | 4,195 | 466 | 1,163 |
| 4 | 4,192 | 466 | 1,166 |
| 5 | 4,194 | 466 | 1,164 |

### 2. I did not use metadata as model inputs

Width, height, aspect ratio, and file size are strongly related. They may describe how an image was stored or acquired rather than what disease is present.

![Fold-1 correlation matrix](figures/fig3_1_correlation_matrix.png)

For Fold 1, the maximum rank-VIF dropped from **121.224 to 6.146** after removing redundant metadata.

The diagnostic matrix changed from:

[
4{,}191 \times 6 \rightarrow 4{,}191 \times 4
]

The retained variables are:

- width
- file size
- mean intensity
- intensity standard deviation

These variables are used for **diagnostics only**, not as CNN predictors.

### 3. I did not automatically delete outliers

An unusual X-ray is not automatically a bad X-ray. Removing every statistical outlier could remove valid clinical variation.

**Decision:** flag unusual metadata for inspection, but do not delete images only because they fall outside an IQR boundary.

### 4. I preferred Spearman correlation over Pearson

The metadata are not normally distributed and several variables are strongly skewed.

**Decision:** use **Spearman correlation**, which is more suitable for monotonic relationships in this setting.

### 5. A transformation can look better without being necessary

File-size skewness in Fold 1 changed from **2.634 to 0.470** after a diagnostic `log1p` transformation.

![Transformation comparison](figures/fig4_1_transformation_grid.png)

This shows that the transformation reduces skew, but that alone is not enough reason to force it into the final image pipeline.

### 6. PCA was used to understand the data, not to force compression

![PCA diagnostic](figures/fig5_1_pca_scree_plot.png)

For the four retained metadata variables:

| Component | Variance explained |
|---|---:|
| PC1 | **51.68%** |
| PC2 | **24.39%** |
| PC3 | **17.94%** |
| PC4 | **5.98%** |

Three components explain more than **90%** of the variance, while all four are needed to exceed **95%**.

Because this branch is diagnostic and already small, PCA was not automatically added to the final preprocessing pipeline.

## Class balance

![Target distribution](figures/fig1_2_target_distribution.png)

Bacterial pneumonia is the largest class, while Viral and Normal are smaller. This matters because a model could appear good overall while still performing poorly on one class.

For that reason, later model evaluation should not rely on accuracy alone.

## Which metrics matter and why

For the later classifier, I will report several metrics because each answers a different question:

| Metric | Why it matters here |
|---|---|
| **Recall / Sensitivity** | Shows how many true cases of a class are found. Important when missing pneumonia is costly. |
| **Precision** | Shows how often a predicted class is actually correct. Important when making a specific bacterial or viral prediction. |
| **F1-score** | Balances precision and recall. Useful when neither type of error should dominate. |
| **Macro F1** | Gives Normal, Bacterial, and Viral equal importance even though the classes are imbalanced. |
| **Balanced Accuracy** | Prevents the largest class from dominating the overall score. |
| **Confusion Matrix** | Shows exactly which classes are being confused. |

### Precision or recall?

For **Normal vs Pneumonia**, I would give more attention to **recall for pneumonia**, because missing a pneumonia case is more serious than sending an extra case for further review.

For **Bacterial vs Viral**, I would not optimize only recall or only precision. A wrong subtype prediction can also be misleading, so I would look at **both precision and recall**, together with macro F1 and the confusion matrix.

The goal is therefore not to find one impressive number, but to understand **what type of mistakes the model makes**.

## Other things that still matter

A good result should also consider:

- **class imbalance** â€” bacterial cases are more common;
- **data leakage** â€” related images must not cross train/evaluation roles;
- **shortcut learning** â€” the model should not rely mainly on borders, padding, image size, or storage artifacts;
- **uncertainty** â€” close predictions should be treated differently from very confident ones;
- **external validation** â€” good performance on this dataset does not prove performance in another hospital;
- **explainability** â€” model attention should be checked, but heatmaps are not clinical proof of disease location.

## Phase 2 visual summary

<p align="center">
  <img src="figures/fig1_1_missingness_heatmap.png" width="47%" alt="Missingness heatmap">
  <img src="figures/fig2_1_outlier_boxplots.png" width="47%" alt="Outlier diagnostics">
</p>

<p align="center">
  <img src="figures/fig3_2_collinear_scatterplots.png" width="47%" alt="Collinear scatterplots">
  <img src="figures/fig3_3_target_importance.png" width="47%" alt="Target association diagnostics">
</p>

The full diagnostic set is available in [`figures/`](figures/).

## Current Phase 2 update

Phase 2 now has a complete preprocessing and diagnostic workflow. The canonical dataset is fixed, the leakage-safe folds are defined, the image and metadata branches are separated, the main statistical checks are saved as figures and tables, and the notebook and tests run successfully.

This gives a stable starting point for model development because the data preparation decisions are now recorded and can be reproduced.

## Repository

```text
AI-Pneumonia-Project/
â”œâ”€â”€ data/processed/          # fold, grouping and diagnostic evidence
â”œâ”€â”€ figures/                 # Phase 2 figures
â”œâ”€â”€ phase1_strategy/         # original research strategy
â”œâ”€â”€ phase2_implementation/
â”‚   â”œâ”€â”€ notebooks/           # executed pipeline notebook
â”‚   â”œâ”€â”€ execute_notebook.py
â”‚   â””â”€â”€ phase2_decision_log.md
â”œâ”€â”€ src/                     # Phase 2 implementation
â”œâ”€â”€ tests/                   # Phase 2 tests
â””â”€â”€ requirements.txt
```

Executed notebook: [`phase2_implementation/notebooks/pipeline_execution.ipynb`](phase2_implementation/notebooks/pipeline_execution.ipynb)

## Phase 2 report

- [Final IEEE report (PDF)](phase2_implementation/Assignment3_Phase2.pdf)
- [LaTeX source](phase2_implementation/Assignment3_Phase2.tex)

## Limitations

- Patient identities are not fully verified.
- Filename relations and pHash edges are conservative grouping rules, not confirmed patient relationships.
- Metadata patterns may come from image acquisition or storage rather than disease.
- Phase 2 validates the data and preprocessing workflow; it does not by itself establish clinical performance.

## Reference

D. S. Kermany *et al.*, â€œIdentifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning,â€ *Cell*, vol. 172, no. 5, pp. 1122â€“1131.e9, 2018. https://doi.org/10.1016/j.cell.2018.02.010


## Deployment phase â€” November 17, 2026

The project has now moved from model evaluation into deployment preparation.

### Model direction

The current deployment architecture is **DenseNet-121** because it was the most consistent architecture in the five-fold comparison, winning **4 of 5 folds**.

Five-fold outer evaluation:

- **Accuracy:** 81.89%
- **Macro-F1:** 81.30%
- **Normal F1:** 94.97%
- **Bacterial pneumonia F1:** 83.17%
- **Viral pneumonia F1:** 65.75%

A detailed model-selection and robustness summary is available here:

- [Model selection and robustness summary](results/model_selection_and_robustness.md)

### Deployment starter

A Dockerized FastAPI starter is now available in:

- [deployment/](deployment/)

Current routes:

- `GET /` â€” project status
- `GET /health` â€” service/model readiness
- `POST /predict` â€” reserved for the frozen DenseNet-121 inference adapter

The API deliberately does **not** return mock medical predictions. Real inference will be connected after the exact deployment checkpoint and preprocessing contract are frozen.

Planned deployment path:

```text
Chest X-ray
    â†“
FastAPI /predict
    â†“
Preprocessing
    â†“
Frozen DenseNet-121
    â†“
Class probabilities
    â†“
Azure Container Apps HTTPS endpoint
```

The current cloud target is **Azure Container Apps** using the activated Azure for Students subscription.

> Research use only. This system is not clinically validated.

