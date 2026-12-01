from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

ROOT = Path.cwd()
OUT = ROOT / "results" / "final_evaluation"

FEATURES = [
    "width",
    "file_size_bytes",
    "mean_intensity",
    "std_intensity"
]

CLASSES = [
    "NORMAL",
    "BACTERIAL_PNEUMONIA",
    "VIRAL_PNEUMONIA"
]

SEED = 42

manifest_path = ROOT / "data/processed/canonical_image_manifest.csv"
fold_path = ROOT / "data/processed/phase2_fold_assignments.csv"

manifest = pd.read_csv(manifest_path)
folds = pd.read_csv(fold_path)

print("\n===== VERIFYING METADATA =====")

required = ["sha256_hash"] + FEATURES

missing = [c for c in required if c not in manifest.columns]

assert not missing, f"Missing columns: {missing}"
assert len(manifest) == 5824
assert manifest["sha256_hash"].is_unique
assert manifest[FEATURES].notna().all().all()
assert np.isfinite(
    manifest[FEATURES].to_numpy(dtype=float)
).all()

assert set(manifest["sha256_hash"]) == set(folds["sha256_hash"])

data = folds.merge(
    manifest[required],
    on="sha256_hash",
    validate="many_to_one"
)

assert len(data) == len(folds)

assert data.groupby(
    ["outer_fold", "leakage_control_group"]
)["role"].nunique().eq(1).all()

print("Metadata features:", FEATURES)
print("Canonical images:", len(manifest))
print("Missing predictor values: 0")
print("Group isolation: PASS")

models = {
    "metadata_logistic_regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=1.0,
            max_iter=2000,
            random_state=SEED
        ))
    ]),
    "metadata_random_forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=5,
        random_state=SEED,
        n_jobs=-1
    )
}

all_results = []
all_predictions = []
feature_importances = []

for name, model in models.items():

    print(f"\n===== {name.upper()} =====")

    predictions = []

    for fold in range(1, 6):

        train = data[
            (data["outer_fold"] == fold) &
            (data["role"] == "train")
        ].copy()

        test = data[
            (data["outer_fold"] == fold) &
            (data["role"] == "evaluation")
        ].copy()

        assert set(train["sha256_hash"]).isdisjoint(
            test["sha256_hash"]
        )

        assert set(train["leakage_control_group"]).isdisjoint(
            test["leakage_control_group"]
        )

        X_train = train[FEATURES]
        y_train = train["target_label"]

        X_test = test[FEATURES]
        y_test = test["target_label"]

        model.fit(X_train, y_train)

        pred = model.predict(X_test)

        result = {
            "model": name,
            "fold": fold,
            "n_train": len(train),
            "n_evaluation": len(test),
            "accuracy": float(
                accuracy_score(y_test, pred)
            ),
            "macro_f1": float(
                f1_score(
                    y_test, pred,
                    labels=CLASSES,
                    average="macro",
                    zero_division=0
                )
            ),
            "balanced_accuracy": float(
                balanced_accuracy_score(y_test, pred)
            )
        }

        all_results.append(result)

        print(
            f"Fold {fold}: "
            f"Accuracy={result['accuracy']:.4f}, "
            f"Macro-F1={result['macro_f1']:.4f}, "
            f"Balanced accuracy="
            f"{result['balanced_accuracy']:.4f}"
        )

        fold_pred = pd.DataFrame({
            "model": name,
            "sha256_hash": test["sha256_hash"].to_numpy(),
            "outer_fold": fold,
            "true_label": y_test.to_numpy(),
            "predicted_label": pred
        })

        predictions.append(fold_pred)

        if name == "metadata_random_forest":
            for feature, importance in zip(
                FEATURES, model.feature_importances_
            ):
                feature_importances.append({
                    "fold": fold,
                    "feature": feature,
                    "importance": float(importance)
                })

    oof = pd.concat(predictions, ignore_index=True)

    assert len(oof) == 5824
    assert oof["sha256_hash"].is_unique

    all_predictions.append(oof)

    y = oof["true_label"]
    pred = oof["predicted_label"]

    overall = {
        "model": name,
        "fold": "ALL",
        "n_train": None,
        "n_evaluation": len(oof),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(
            f1_score(
                y, pred,
                labels=CLASSES,
                average="macro",
                zero_division=0
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, pred)
        )
    }

    all_results.append(overall)

    print("\nOverall results:")
    print(json.dumps(overall, indent=2))

    print("\nClassification report:")
    print(classification_report(
        y, pred,
        labels=CLASSES,
        zero_division=0
    ))

    cm = confusion_matrix(y, pred, labels=CLASSES)

    pd.DataFrame(
        cm,
        index=CLASSES,
        columns=CLASSES
    ).to_csv(OUT / f"{name}_confusion_matrix.csv")

results = pd.DataFrame(all_results)

results.to_csv(
    OUT / "metadata_baseline_metrics.csv",
    index=False
)

pd.concat(
    all_predictions,
    ignore_index=True
).to_csv(
    OUT / "metadata_baseline_oof_predictions.csv",
    index=False
)

importance_df = pd.DataFrame(feature_importances)

importance_df.to_csv(
    OUT / "metadata_feature_importance.csv",
    index=False
)

print("\n===== MEAN RANDOM FOREST FEATURE IMPORTANCE =====")

print(
    importance_df.groupby("feature")["importance"]
    .agg(["mean", "std"])
    .sort_values("mean", ascending=False)
)

with open(
    OUT / "evaluation_metrics.json",
    encoding="utf-8"
) as f:
    existing = json.load(f)

comparison = [{
    "model": "majority_class",
    **existing["majority_baseline"]
}]

for result in all_results:
    if result["fold"] == "ALL":
        comparison.append({
            "model": result["model"],
            "accuracy": result["accuracy"],
            "macro_f1": result["macro_f1"],
            "balanced_accuracy": result["balanced_accuracy"]
        })

comparison.append({
    "model": "Locked fold-specific CNN pipeline",
    "accuracy": existing["accuracy"],
    "macro_f1": existing["macro_f1"],
    "balanced_accuracy": existing["balanced_accuracy"]
})

comparison_df = pd.DataFrame(comparison)

comparison_df.to_csv(
    OUT / "final_model_comparison.csv",
    index=False
)

protocol = {
    "features": FEATURES,
    "seed": SEED,
    "training_role": "train",
    "evaluation_role": "evaluation",
    "hyperparameter_tuning": False,
    "manifest_sha256": hashlib.sha256(
        manifest_path.read_bytes()
    ).hexdigest(),
    "fold_assignments_sha256": hashlib.sha256(
        fold_path.read_bytes()
    ).hexdigest(),
    "limitation": (
        "Retrospective shortcut diagnostic. Metadata "
        "predictability does not establish causal shortcut "
        "reliance by the CNN. Random forest impurity-based "
        "importance is descriptive, not causal."
    )
}

with open(
    OUT / "metadata_baseline_protocol.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(protocol, f, indent=2)

print("\n===== FINAL MODEL COMPARISON =====")
print(comparison_df.to_string(index=False))

print("\n===== COMPLETED SUCCESSFULLY =====")

