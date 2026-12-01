"""Create a source-only CI *compatibility fixture* for the historical training-role guard.

The original experiments/configs/staged_protocol.json has not been published.
This ephemeral file is NOT a reconstruction or replacement of the historical
protocol. It exists only on GitHub Actions runners to exercise SavedRoles
against independently pinned, already-published Phase 2 evidence. No training
or raw-image access occurs, and the generated file is never committed.
"""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "data/processed/canonical_image_manifest.csv":
        "d23f6446949866a314efcc85809750bf9ddfe8d8f8108c75159795a05d0b6bd3",
    "data/processed/phase2_grouping_manifest.csv":
        "138cfce814d96a54e2a7e9faad785da5d8af7127e9a7902312162cdc406dd272",
    "data/processed/phase2_phash_constraints.csv":
        "10346a19b60ccf1c90292d8ab635bfaf7a7778c6695ba0a3c490c416517f76c7",
    "data/processed/phase2_fold_assignments.csv":
        "1a1ca251512097a41383db6ea4e6fdfa391f057debb476c9f567aa3b1be39448",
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
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Frozen evidence hash mismatch: {name}")
        print(f"PINNED EVIDENCE PASS: {name}")
    fixture = {
        "_ci_compatibility_fixture_not_historical_protocol": True,
        "_scope": "source-only automated role-integrity tests; not experiment execution",
        "baseline_sha256": EXPECTED,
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
