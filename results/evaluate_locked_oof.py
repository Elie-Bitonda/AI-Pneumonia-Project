import os
import json
import hashlib
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import scipy
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    log_loss
)

ROOT = Path(__file__).resolve().parents[1]
DOWNLOADS = Path.home() / "Downloads"
OUT = ROOT / "results" / "final_evaluation"
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "NORMAL",
    "BACTERIAL_PNEUMONIA",
    "VIRAL_PNEUMONIA"
]

SEED = 42
N_BOOTSTRAP = 2000

prediction_path = Path(
    os.environ.get(
        "PNEUMONIA_OOF_CSV",
        str(DOWNLOADS / "final_5824_oof_predictions.csv")
    )
)
fold_path = ROOT / "data/processed/phase2_fold_assignments.csv"
constraint_path = ROOT / "data/processed/phase2_phash_constraints.csv"

df = pd.read_csv(prediction_path)
folds = pd.read_csv(fold_path)
constraints = pd.read_csv(constraint_path)

def save_json(name, data):
    with open(OUT / name, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)

def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

print("\n===== VERIFYING SPLIT INTEGRITY =====")

df["sha256_hash"] = df["canonical_export_filename"].map(
    lambda x: Path(x).stem.lower()
)

assert len(df) == 5824
assert df["sha256_hash"].is_unique
assert df["sha256_hash"].str.fullmatch("[0-9a-f]{64}").all()

assert set(folds["outer_fold"]) == set(range(1, 6))
assert set(folds["role"]) == {"train", "validation", "evaluation"}
assert not folds.duplicated(["outer_fold", "sha256_hash"]).any()
assert folds.groupby("outer_fold").size().eq(5824).all()
assert set(folds["sha256_hash"]) == set(df["sha256_hash"])

for col in ["base_relation_group", "leakage_control_group", "target_label"]:
    assert folds[col].notna().all()
    assert folds.groupby("sha256_hash")[col].nunique().eq(1).all()

for col in ["base_relation_group", "leakage_control_group"]:
    assert folds.groupby(["outer_fold", col])["role"].nunique().eq(1).all()

for fold, subset in folds.groupby("outer_fold"):
    roles = subset.set_index("sha256_hash")["role"]
    left = constraints["sha256_1"].map(roles)
    right = constraints["sha256_2"].map(roles)

    assert left.notna().all()
    assert right.notna().all()
    assert left.eq(right).all(), f"pHash violation in fold {fold}"

evaluation = folds[folds["role"] == "evaluation"].copy()

assert len(evaluation) == 5824
assert evaluation["sha256_hash"].is_unique

df = df.merge(
    evaluation[
        [
            "sha256_hash",
            "outer_fold",
            "target_label",
            "leakage_control_group"
        ]
    ],
    on="sha256_hash",
    validate="one_to_one"
)

assert len(df) == 5824
assert df["outer_fold"].eq(df["outer_evaluation_fold"]).all()
assert df["true_label"].eq(df["target_label"]).all()

label_map = {name: i for i, name in enumerate(CLASSES)}

y = df["true_label"].map(label_map).to_numpy(dtype=int)
pred = df["predicted_label"].map(label_map).to_numpy(dtype=int)

assert np.array_equal(y, df["true_class_index"])
assert np.array_equal(pred, df["predicted_class_index"])

prob = df[["prob_" + c for c in CLASSES]].to_numpy(dtype=float)

assert np.isfinite(prob).all()
assert (prob >= 0).all()
assert (prob <= 1).all()
raw_probability_sums = prob.sum(axis=1)
max_probability_sum_error = float(
    np.abs(raw_probability_sums - 1).max()
)

assert (raw_probability_sums > 0).all()
assert np.allclose(
    raw_probability_sums, 1, atol=1e-6, rtol=0
)
assert np.array_equal(prob.argmax(axis=1), pred)

# Correct negligible floating-point export rounding.
# This is not probability calibration or threshold tuning.
prob = prob / raw_probability_sums[:, None]

assert np.allclose(prob.sum(axis=1), 1, atol=1e-12, rtol=0)
assert np.array_equal(prob.argmax(axis=1), pred)

print("Maximum original probability sum error:",
      max_probability_sum_error)
print("Probability normalization completed.")
print("Predicted classes unchanged.")

OUT.mkdir(parents=True, exist_ok=True)

integrity = {
    "status": "PASS",
    "unique_predictions": len(df),
    "evaluation_groups": int(df["leakage_control_group"].nunique()),
    "phash_constraints_checked_per_fold": len(constraints),
    "fold_assignments_match": True,
    "ground_truth_labels_match": True,
    "group_role_isolation": True,
    "phash_edge_isolation": True,
    "evaluation_coverage_exactly_once": True,
    "valid_probabilities": True,
    "probability_normalization_applied": True,
    "max_original_probability_sum_error": max_probability_sum_error,
    "predictions_changed_after_normalization": 0,
    "prediction_argmax_matches": True,
    "prediction_sha256": fingerprint(prediction_path),
    "fold_assignments_sha256": fingerprint(fold_path),
    "phash_constraints_sha256": fingerprint(constraint_path),
    "limitation": (
        "Saved split integrity verified. This does not independently "
        "prove actual training execution or patient independence."
    )
}

save_json("split_integrity_verification.json", integrity)

print("PASS: All saved split integrity checks.")

print("\n===== CLASSIFICATION METRICS =====")

metrics = {
    "n_images": len(df),
    "accuracy": float(accuracy_score(y, pred)),
    "macro_f1": float(f1_score(y, pred, average="macro")),
    "balanced_accuracy": float(balanced_accuracy_score(y, pred))
}

report = classification_report(
    y,
    pred,
    labels=[0, 1, 2],
    target_names=CLASSES,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()
report_df.to_csv(OUT / "per_class_metrics.csv")

cm = confusion_matrix(y, pred, labels=[0, 1, 2])

pd.DataFrame(
    cm,
    index=CLASSES,
    columns=CLASSES
).to_csv(OUT / "confusion_matrix.csv")

print(report_df)
print("\nConfusion matrix:")
print(cm)

print("\n===== MAJORITY CLASS BASELINE =====")

baseline = np.zeros(len(df), dtype=int)

for fold in range(1, 6):
    train = folds[
        (folds["outer_fold"] == fold) &
        (folds["role"] == "train")
    ]

    majority = train["target_label"].value_counts().idxmax()
    baseline[df["outer_fold"].to_numpy() == fold] = label_map[majority]

metrics["majority_baseline"] = {
    "accuracy": float(accuracy_score(y, baseline)),
    "macro_f1": float(f1_score(
        y, baseline, labels=[0, 1, 2], average="macro",
        zero_division=0
    )),
    "balanced_accuracy": float(balanced_accuracy_score(y, baseline))
}

print(metrics["majority_baseline"])

print("\n===== PROBABILITY METRICS =====")

onehot = np.eye(3)[y]
probability_metrics = []

for i, name in enumerate(CLASSES):
    probability_metrics.append({
        "class": name,
        "average_precision": float(
            average_precision_score(onehot[:, i], prob[:, i])
        ),
        "roc_auc": float(
            roc_auc_score(onehot[:, i], prob[:, i])
        )
    })

prob_df = pd.DataFrame(probability_metrics)
prob_df.to_csv(OUT / "probability_metrics.csv", index=False)

metrics["macro_average_precision"] = float(
    prob_df["average_precision"].mean()
)

metrics["macro_ovr_roc_auc"] = float(
    prob_df["roc_auc"].mean()
)

print(prob_df)

print("\n===== CALIBRATION =====")

confidence = prob.max(axis=1)
correct = (y == pred).astype(float)

n_bins = 15
bin_ids = np.minimum(
    (confidence * n_bins).astype(int),
    n_bins - 1
)

reliability = []
ece = 0.0

for i in range(n_bins):
    mask = bin_ids == i

    if not mask.any():
        continue

    mean_conf = float(confidence[mask].mean())
    observed_acc = float(correct[mask].mean())
    count = int(mask.sum())

    ece += count / len(y) * abs(mean_conf - observed_acc)

    reliability.append({
        "bin": i,
        "count": count,
        "mean_confidence": mean_conf,
        "observed_accuracy": observed_acc
    })

calibration = {
    "multiclass_brier_score": float(
        np.mean(np.sum((prob - onehot) ** 2, axis=1))
    ),
    "brier_definition": "Mean sum of squared errors across three classes",
    "expected_calibration_error": float(ece),
    "ece_definition": "Top-label ECE, 15 equal-width bins",
    "log_loss": float(log_loss(y, prob, labels=[0, 1, 2])),
    "mean_confidence": float(confidence.mean()),
    "observed_accuracy": float(correct.mean()),
    "calibration_model_fitted": False
}

save_json("calibration_metrics.json", calibration)

rel_df = pd.DataFrame(reliability)
rel_df.to_csv(OUT / "reliability_bins.csv", index=False)

print(json.dumps(calibration, indent=2))

print("\n===== BACTERIAL ERROR ANALYSIS =====")

bacterial_total = int(cm[1].sum())
bacterial_fn = int(cm[1, 0] + cm[1, 2])

bacterial = {
    "total_true_bacterial": bacterial_total,
    "correct_bacterial": int(cm[1, 1]),
    "bacterial_predicted_normal": int(cm[1, 0]),
    "bacterial_predicted_viral": int(cm[1, 2]),
    "total_false_negatives": bacterial_fn,
    "bacterial_recall": float(cm[1, 1] / bacterial_total),
    "bacterial_false_negative_rate": float(
        bacterial_fn / bacterial_total
    )
}

pd.DataFrame([bacterial]).to_csv(
    OUT / "bacterial_error_analysis.csv",
    index=False
)

print(json.dumps(bacterial, indent=2))

print("\n===== FOLD LEVEL METRICS =====")

fold_results = []

for fold in range(1, 6):
    mask = df["outer_fold"].to_numpy() == fold

    fold_results.append({
        "fold": fold,
        "n_images": int(mask.sum()),
        "accuracy": float(accuracy_score(y[mask], pred[mask])),
        "macro_f1": float(f1_score(
            y[mask], pred[mask],
            labels=[0, 1, 2], average="macro", zero_division=0
        )),
        "balanced_accuracy": float(
            balanced_accuracy_score(y[mask], pred[mask])
        )
    })

fold_df = pd.DataFrame(fold_results)
fold_df.to_csv(OUT / "fold_metrics.csv", index=False)

print(fold_df)

print("\n===== GROUP BOOTSTRAP CONFIDENCE INTERVALS =====")

rng = np.random.default_rng(SEED)

boot_cm = np.zeros((N_BOOTSTRAP, 3, 3), dtype=np.int64)

for fold in range(1, 6):
    subset = df[df["outer_fold"] == fold]

    indices = subset.index.to_numpy()

    groups, group_ids = np.unique(
        subset["leakage_control_group"].to_numpy(),
        return_inverse=True
    )

    group_cm = np.zeros((len(groups), 3, 3), dtype=np.int64)

    np.add.at(
        group_cm,
        (group_ids, y[indices], pred[indices]),
        1
    )

    for start in range(0, N_BOOTSTRAP, 100):
        size = min(100, N_BOOTSTRAP - start)

        sampled = rng.integers(
            0, len(groups), size=(size, len(groups))
        )

        boot_cm[start:start + size] += group_cm[sampled].sum(axis=1)

    print(f"Fold {fold}: {len(groups)} groups resampled.")

def metrics_from_cm(matrix):
    matrix = np.asarray(matrix, dtype=float)

    tp = np.diagonal(matrix, axis1=-2, axis2=-1)
    support = matrix.sum(axis=-1)
    predicted = matrix.sum(axis=-2)

    recall = np.divide(
        tp, support,
        out=np.zeros_like(tp),
        where=support > 0
    )

    f1 = np.divide(
        2 * tp,
        support + predicted,
        out=np.zeros_like(tp),
        where=(support + predicted) > 0
    )

    return {
        "accuracy": tp.sum(axis=-1) / matrix.sum(axis=(-2, -1)),
        "macro_f1": f1.mean(axis=-1),
        "balanced_accuracy": recall.mean(axis=-1),
        "bacterial_recall": recall[..., 1]
    }

bootstrap_metrics = metrics_from_cm(boot_cm)
point_metrics = metrics_from_cm(cm)

ci_rows = []

for name, values in bootstrap_metrics.items():
    lower, upper = np.percentile(values, [2.5, 97.5])

    ci_rows.append({
        "metric": name,
        "estimate": float(point_metrics[name]),
        "lower_95": float(lower),
        "upper_95": float(upper)
    })

ci_df = pd.DataFrame(ci_rows)
ci_df.to_csv(OUT / "bootstrap_confidence_intervals.csv", index=False)

print(ci_df)

print("\n===== GENERATING FIGURES =====")

short_labels = ["Normal", "Bacterial", "Viral"]

fig, ax = plt.subplots(figsize=(7, 6))

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=short_labels
).plot(ax=ax, cmap="Blues", values_format="d")

ax.set_title("Five-fold out-of-fold confusion matrix")

fig.tight_layout()
fig.savefig(OUT / "confusion_matrix.png", dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 6))

ax.plot([0, 1], [0, 1], "--", label="Perfect calibration")

ax.scatter(
    rel_df["mean_confidence"],
    rel_df["observed_accuracy"],
    s=20 + 200 * rel_df["count"] / len(df),
    label="Observed confidence bins"
)

ax.set(
    xlabel="Mean predicted confidence",
    ylabel="Observed accuracy",
    title=f"Reliability diagram (ECE = {ece:.4f})",
    xlim=(0, 1),
    ylim=(0, 1)
)

ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(OUT / "reliability_diagram.png", dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 6))

for i, name in enumerate(short_labels):
    precision, recall, _ = precision_recall_curve(
        onehot[:, i], prob[:, i]
    )

    ap = average_precision_score(onehot[:, i], prob[:, i])

    ax.plot(recall, precision, label=f"{name} (AP={ap:.3f})")

    ax.axhline(
        onehot[:, i].mean(),
        linestyle=":",
        color=ax.lines[-1].get_color(),
        alpha=0.5
    )

ax.set(
    xlabel="Recall",
    ylabel="Precision",
    title="One-vs-rest precision-recall curves",
    xlim=(0, 1),
    ylim=(0, 1.02)
)

ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(OUT / "precision_recall_curves.png", dpi=200)
plt.close(fig)

metrics["calibration"] = calibration
metrics["bacterial_error_analysis"] = bacterial

metrics["bootstrap"] = {
    "seed": SEED,
    "repetitions": N_BOOTSTRAP,
    "method": "Group resampling within each outer evaluation fold",
    "interval": "95% percentile",
    "limitation": (
        "Conditional uncertainty for saved predictions; "
        "does not include model retraining uncertainty."
    )
}

metrics["versions"] = {
    "python": platform.python_version(),
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "scikit_learn": sklearn.__version__,
    "scipy": scipy.__version__,
    "matplotlib": matplotlib.__version__
}

save_json("evaluation_metrics.json", metrics)

print("\n===== FINAL EVALUATION SUMMARY =====")
print(json.dumps(metrics, indent=2))

print("\n===== COMPLETED SUCCESSFULLY =====")
print(f"Results saved to: {OUT}")

