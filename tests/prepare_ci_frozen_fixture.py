"""Create a source-only CI *compatibility fixture* for the historical training-role guard.

The original experiments/configs/staged_protocol.json has not been published.
This ephemeral file is NOT a reconstruction or replacement of the historical
protocol. It exists only on GitHub Actions runners to exercise SavedRoles
against independently pinned Git blob IDs of published Phase 2 evidence.\nThe original Windows export SHA-256 hashes may differ from checked-out bytes\nbecause Git normalizes line endings; exact Git objects are the CI authority. No training
or raw-image access occurs, and the generated file is never committed.
"""
import subprocess
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "data/processed/canonical_image_manifest.csv":
        "9d26d2e6b6451e8d6dd85aa19766bc2d93127f40",
    "data/processed/phase2_grouping_manifest.csv":
        "9f441d1c34a67025cfb11edfb00426a180b39ba3",
    "data/processed/phase2_phash_constraints.csv":
        "cd89c78b704c75184addad86f16572f7f63ce884",
    "data/processed/phase2_fold_assignments.csv":
        "9cb14f19e45ed28c5113cc4564156720284dd1df",
}
OUTPUT = ROOT / "experiments/configs/staged_protocol.json"

def main():
    if os.environ.get("GITHUB_ACTIONS") != "true":
        raise RuntimeError("CI-only compatibility fixture; refusing to create locally.")
    if OUTPUT.exists():
        raise RuntimeError("Historical protocol already present; refusing overwrite.")
    for name, expected in EXPECTED.items():
        path = ROOT / name
        if not path.is_file():
            raise RuntimeError(f"Required frozen evidence missing: {name}")
        actual = subprocess.check_output(\n            ["git", "hash-object", "--", name], cwd=ROOT, text=True\n        ).strip()
        if actual != expected:
            raise RuntimeError(f"Frozen evidence hash mismatch: {name}")
        print(f"PINNED GIT BLOB PASS: {name}")
    fixture = {
        "_ci_compatibility_fixture_not_historical_protocol": True,
        "_scope": "source-only automated role-integrity tests; not experiment execution",
        "baseline_sha256": {\n            name: __import__("hashlib").sha256((ROOT / name).read_bytes()).hexdigest()\n            for name in EXPECTED\n        },
        "ties": {
            "architecture": ["DenseNet-121", "EfficientNet-B0", "ConvNeXt-Tiny"],
            "geometry": ["G1", "G2", "G3"],
            "contrast": ["C1", "C2"],
            "augmentation": ["A1", "A2"]
        },
        "maximum_epochs": 25,
        "early_stopping_patience": 5,
        "training_decisions": {
            name: None for name in (
                "optimizer", "learning_rate", "weight_decay", "scheduler",
                "batch_size", "fine_tuning", "workers", "precision"
            )
        },
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")
    print("CI COMPATIBILITY FIXTURE CREATED (NOT ORIGINAL HISTORICAL PROTOCOL)")
    print("No training and no raw image files accessed.")

if __name__ == "__main__":
    main()
