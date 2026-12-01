from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path.cwd()
OUT = ROOT / "results" / "final_evaluation"

CLASSES = [
    "NORMAL",
    "BACTERIAL_PNEUMONIA",
    "VIRAL_PNEUMONIA"
]

def read_matrix(filename):
    df = pd.read_csv(OUT / filename, index_col=0)

    df = df.loc[CLASSES, CLASSES]

    cm = df.to_numpy(dtype=int)

    assert cm.shape == (3, 3)
    assert (cm >= 0).all()
    assert cm.sum() == 5824

    assert np.array_equal(
        cm.sum(axis=1),
        [1579, 2760, 1485]
    )

    return cm

dense_cm = read_matrix("confusion_matrix.csv")

lr_cm = read_matrix(
    "metadata_logistic_regression_confusion_matrix.csv"
)

rf_cm = read_matrix(
    "metadata_random_forest_confusion_matrix.csv"
)

folds = pd.read_csv(
    ROOT / "data/processed/phase2_fold_assignments.csv"
)

majority_cm = np.zeros((3, 3), dtype=int)

for fold in range(1, 6):
    train = folds[
        (folds["outer_fold"] == fold) &
        (folds["role"] == "train")
    ]

    evaluation = folds[
        (folds["outer_fold"] == fold) &
        (folds["role"] == "evaluation")
    ]

    majority = train["target_label"].value_counts().idxmax()

    j = CLASSES.index(majority)

    for i, label in enumerate(CLASSES):
        majority_cm[i, j] += int(
            (evaluation["target_label"] == label).sum()
        )

assert majority_cm.sum() == 5824

models = {
    "majority_class": majority_cm,
    "metadata_logistic_regression": lr_cm,
    "metadata_random_forest": rf_cm,
    "Locked fold-specific CNN pipeline": dense_cm
}

costs = {
    "equal_cost": np.array([
        [0, 1, 1],
        [1, 0, 1],
        [1, 1, 0]
    ]),

    "moderate_penalty": np.array([
        [0, 1, 1],
        [5, 0, 3],
        [3, 1, 0]
    ]),

    "high_penalty": np.array([
        [0, 1, 1],
        [10, 0, 5],
        [5, 1, 0]
    ])
}

print("\n===== COST-SENSITIVE EVALUATION =====")

cost_rows = []
class_rows = []
binary_rows = []

for model, cm in models.items():

    n = int(cm.sum())

    for scenario, cost in costs.items():

        total_cost = int((cm * cost).sum())

        cost_rows.append({
            "model": model,
            "scenario": scenario,
            "total_cost_units": total_cost,
            "mean_cost_per_image": total_cost / n,
            "cost_per_100_images": 100 * total_cost / n
        })

    for i, label in enumerate(CLASSES):

        tp = int(cm[i, i])
        fn = int(cm[i, :].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        tn = n - tp - fn - fp

        class_rows.append({
            "model": model,
            "class": label,
            "true_positive": tp,
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
            "sensitivity": tp / (tp + fn),
            "specificity": tn / (tn + fp),
            "false_negative_rate": fn / (tp + fn),
            "false_positive_rate": fp / (tn + fp)
        })

    # Collapse existing multiclass decisions into
    # NORMAL versus any PNEUMONIA.
    tp = int(cm[1:, 1:].sum())
    tn = int(cm[0, 0])
    fp = int(cm[0, 1:].sum())
    fn = int(cm[1:, 0].sum())

    binary_rows.append({
        "model": model,
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "accuracy": (tp + tn) / n,
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "balanced_accuracy": (
            tp / (tp + fn) + tn / (tn + fp)
        ) / 2
    })

cost_df = pd.DataFrame(cost_rows)

cost_df.to_csv(
    OUT / "cost_sensitive_evaluation.csv",
    index=False
)

class_df = pd.DataFrame(class_rows)

class_df.to_csv(
    OUT / "class_sensitivity_specificity.csv",
    index=False
)

binary_df = pd.DataFrame(binary_rows)

binary_df.to_csv(
    OUT / "binary_pneumonia_evaluation.csv",
    index=False
)

print("\n===== COST PER 100 IMAGES =====")

print(
    cost_df.pivot(
        index="model",
        columns="scenario",
        values="cost_per_100_images"
    ).round(4).to_string()
)

print("\n===== BACTERIAL SENSITIVITY AND SPECIFICITY =====")

print(
    class_df[
        class_df["class"] == "BACTERIAL_PNEUMONIA"
    ][[
        "model",
        "sensitivity",
        "specificity",
        "false_negative"
    ]].to_string(index=False)
)

print("\n===== DENSENET CLASS-SPECIFIC RESULTS =====")

print(
    class_df[
        class_df["model"] == "Locked fold-specific CNN pipeline"
    ].to_string(index=False)
)

print("\n===== NORMAL VS PNEUMONIA =====")

print(binary_df.to_string(index=False))

protocol = {
    "class_order": CLASSES,
    "matrix_orientation": "Rows actual, columns predicted",
    "cost_matrices": {
        name: matrix.tolist()
        for name, matrix in costs.items()
    },
    "cost_type": "Illustrative dimensionless research weights",
    "clinically_validated": False,
    "threshold_optimization": False,
    "predictions_modified": False,
    "binary_evaluation": (
        "Collapsed multiclass argmax decisions, "
        "not a separate binary probability threshold."
    ),
    "limitation": (
        "Retrospective sensitivity analysis only. "
        "Costs were not elicited from clinicians. "
        "Results must not guide treatment decisions."
    )
}

with open(
    OUT / "cost_sensitive_protocol.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(protocol, f, indent=2)

print("\n===== COMPLETED SUCCESSFULLY =====")

