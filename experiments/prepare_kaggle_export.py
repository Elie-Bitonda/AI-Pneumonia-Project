"""I export immutable canonical bytes and locked models; I run no model forward pass."""

import ast
import csv
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np
import pandas as pd
from PIL import Image

ROOT = PROJECT / "kaggle_export"
EVIDENCE = PROJECT / "experiments/kaggle_export_preparation"
ARCH = PROJECT / "experiments/architecture_comparison_v1"
LABELS = ("NORMAL", "BACTERIAL_PNEUMONIA", "VIRAL_PNEUMONIA")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def extract(file, names):
    text = (PROJECT / file).read_text()
    lines = text.splitlines(keepends=True)
    nodes = {n.name: n for n in ast.parse(text).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    pieces = []
    for name in names:
        node = nodes[name]
        start = min([node.lineno] + [d.lineno for d in node.decorator_list])
        pieces.append("".join(lines[start - 1:node.end_lineno]).rstrip() + "\n")
    return "\n\n".join(pieces)


def clean_verify(package, workdir):
    script = r'''
import gc,json,sys
from pathlib import Path
package=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(package))
from src.verify_package import verify
import src
assert Path(src.__file__).resolve().is_relative_to(package)
result=verify(package)
import torch
torch.set_num_threads(1)
from unittest.mock import patch
from src.models import load_fold_model
loaded=[]
with patch.object(torch.nn.Module,'_call_impl',side_effect=AssertionError('Inference forbidden during export')):
 for fold in range(1,6):
  model,config=load_fold_model(package,fold,device='cpu')
  assert not model.training
  loaded.append({'fold':fold,'architecture':config['architecture'],'strict_state_loading':'PASS','parameters':sum(p.numel() for p in model.parameters())})
  del model;gc.collect()
result.update(isolated_python=True,working_directory=str(Path.cwd()),package_root=str(package),strict_cpu_checkpoint_loads=loaded,model_forward_calls=0)
print(json.dumps(result,indent=2))
'''
    completed = subprocess.run([sys.executable, "-I", "-B", "-c", script, str(package)],
                               cwd=workdir, capture_output=True, text=True, check=True)
    return json.loads(completed.stdout)


def main():
    assert not (ROOT / "canonical_images").exists() and not (PROJECT / "pneumonia_kaggle_export.zip").exists()
    assert (EVIDENCE / "preservation_before.json").is_file()
    for name in ("canonical_images", "metadata", "checkpoints", "configs", "src"):
        (ROOT / name).mkdir(exist_ok=True)
    manifest = pd.read_csv(PROJECT / "data/processed/canonical_image_manifest.csv")
    assignments = pd.read_csv(PROJECT / "data/processed/phase2_fold_assignments.csv")
    assert len(manifest) == 5824 and manifest.sha256_hash.is_unique
    assert manifest.target_label.value_counts().to_dict() == dict(zip(LABELS, (1579, 2760, 1485)))
    eval_rows = assignments.loc[assignments.role == "evaluation"].set_index("sha256_hash")
    assert len(eval_rows) == 5824 and eval_rows.index.is_unique
    rows = []
    raw = (PROJECT / "chest_xray").resolve()
    for row in manifest.itertuples(index=False):
        source = (raw / row.filepath).resolve()
        assert source.is_relative_to(raw) and sha(source) == row.sha256_hash
        filename = row.sha256_hash + source.suffix.lower()
        target = ROOT / "canonical_images" / filename
        assert not target.exists()
        shutil.copyfile(source, target)
        assert sha(target) == row.sha256_hash
        rows.append({"canonical_export_filename": filename, "original_canonical_path": row.filepath,
                     "sha256_hash": row.sha256_hash, "target_label": row.target_label,
                     "class_index": LABELS.index(row.target_label),
                     "outer_evaluation_fold": int(eval_rows.loc[row.sha256_hash, "outer_fold"])})
    pd.DataFrame(rows).to_csv(ROOT / "metadata/canonical_manifest.csv", index=False)
    print("Copied and SHA-256 verified all 5,824 canonical image contents; no image decoding.", flush=True)
    copies = {"data/processed/phase2_fold_assignments.csv": "metadata/phase2_fold_assignments.csv",
              "data/processed/phase2_grouping_manifest.csv": "metadata/phase2_grouping_manifest.csv",
              "data/processed/phase2_phash_constraints.csv": "metadata/phase2_phash_constraints.csv",
              "experiments/architecture_comparison_v1/final_flat_model_lock.csv": "metadata/final_flat_model_lock.csv",
              "experiments/architecture_comparison_v1/deployment_metadata.json": "configs/deployment_metadata.json"}
    copy_hashes = {}
    for source, target in copies.items():
        shutil.copyfile(PROJECT / source, ROOT / target)
        assert sha(PROJECT / source) == sha(ROOT / target)
        copy_hashes[target] = {"original_path": source, "sha256": sha(ROOT / target), "byte_identical": True}
    inventory = []
    locks = pd.read_csv(ARCH / "final_flat_model_lock.csv")
    assert len(locks) == 5 and locks.fold.is_unique
    for row in locks.itertuples(index=False):
        portable = f"checkpoints/fold{row.fold}_best.pt"
        assert sha(row.checkpoint_path) == row.checkpoint_sha256
        shutil.copyfile(row.checkpoint_path, ROOT / portable)
        actual = sha(ROOT / portable)
        assert actual == row.checkpoint_sha256
        inventory.append({"fold": row.fold, "architecture": row.architecture, "geometry": row.geometry,
                "contrast": row.contrast, "augmentation": row.augmentation,
                "source_checkpoint": row.checkpoint_path, "portable_checkpoint": portable,
                "expected_sha256": row.checkpoint_sha256, "actual_export_sha256": actual, "match": True})
    pd.DataFrame(inventory).to_csv(ROOT / "metadata/checkpoint_inventory.csv", index=False)
    provenance = {}
    components = [("src/transformers.py", ["is_filesystem_metadata"]),
                  ("src/phase2_pipeline.py", ["resize_geometry", "pretrained_representation"]),
                  ("src/experiment_preprocessing.py", ["Geometry", "ImageResult", "read_grayscale", "contrast_image", "geometry_image"])]
    parts = ['"""I preserve the approved deterministic image functions without training dependencies."""\nfrom dataclasses import dataclass\nfrom pathlib import Path\nimport warnings\nimport numpy as np\nfrom PIL import Image, ImageChops\n']
    for file, names in components:
        parts.append(extract(file, names))
        provenance[file] = {"source_sha256": sha(PROJECT / file), "copied_definitions": names}
    (ROOT / "src/preprocessing.py").write_text("\n\n".join(parts), encoding="utf-8")
    metrics = '"""I expose multiclass metrics only; no evaluation loop is launched."""\nimport numpy as np\nfrom sklearn.metrics import confusion_matrix, precision_recall_fscore_support, f1_score, balanced_accuracy_score\nfrom .models import CLASS_ORDER as LABELS\n\n'
    (ROOT / "src/metrics.py").write_text(metrics + extract("src/experiment_evaluation.py", ["classification_metrics"]), encoding="utf-8")
    provenance["src/experiment_evaluation.py"] = {"source_sha256": sha(PROJECT / "src/experiment_evaluation.py"), "copied_definitions": ["classification_metrics"]}
    dump(ROOT / "metadata/export_provenance.json", {"canonical_source_manifest_sha256": sha(PROJECT / "data/processed/canonical_image_manifest.csv"),
         "original_dataset_root_provenance_only": str(raw), "copied_evidence": copy_hashes,
         "source_definitions_copied_verbatim": provenance,
         "portable_adapters": "validation.py, models.py and verify_package.py add relative-path mapping without autonomous inference/training",
         "inventory_scope": "package_inventory.csv covers every package file except itself"})
    (ROOT / "requirements_kaggle.txt").write_text('''# No mandatory add-on installation is identified for a standard Kaggle PyTorch image.
# First inspect COMPATIBILITY.md and test the installed packages.
# Required runtime imports: torch, torchvision, numpy, Pillow, sklearn; OpenCV for C2.
# pandas is convenient for interactive notebook tables, but not required by the verifier.
# If cv2 is absent, install only this optional dependency separately:
# opencv-python-headless==4.11.0.86
# Do not install another OpenCV distribution over a working cv2 installation.
# No CUDA-specific torch wheel, grad-cam, training runner or notebook is included.
''', encoding="utf-8")
    (ROOT / "COMPATIBILITY.md").write_text('''# Runtime compatibility

I tested this export with Python 3.12.14, torch 2.9.1+cu128, torchvision 0.24.1+cu128,
NumPy 2.5.2, Pillow 12.3.0, OpenCV 4.11.0, pandas 3.1.0 and scikit-learn 1.9.1.
These are the observed local versions, not a claim about Kaggle's current image.

Use Kaggle's installed torch/torchvision when compatible; their builds must match.
Python 3.10+ supports the portable code. The full original research checkpoints
also contain NumPy RNG objects; NumPy 2.x is the conservative choice for reading
their numpy._core pickle references. Strict CPU loading of all five checkpoints
must succeed before any later manual model evaluation. I have not tested every
other torch/torchvision/NumPy combination. No CUDA wheel installation is required
to inspect or strictly load the checkpoints on CPU.

The selected architectures use densenet121 and convnext_tiny with weights=None,
followed by the fitted three-class state. No new pretrained download is needed.
Only trusted, hash-verified original study checkpoints should be loaded: their
optimizer/RNG payload requires explicit weights_only=False. The loader checks
the authoritative checkpoint hash before deserializing.

The image path uses uint8 grayscale, native-image CLAHE when C2 is locked, then
the locked geometry, float32/255, three-channel replication and published
ImageNet normalization. No default weights resize/crop is applied. Keep the
documented Pillow/OpenCV versions when exact preprocessing parity is required;
other versions need explicit compatibility checking, rather than an assumption
of bit-identical numerical output. GPU availability does not establish
cross-device bitwise reproducibility.
''', encoding="utf-8")
    (ROOT / "README_KAGGLE.md").write_text('''# Portable pneumonia study package

I prepared this package for manual, interactive work in a Kaggle notebook.
No model training, outer inference or XAI occurred during export. Outer
evaluation has not yet been run. I will implement and run that evaluation
manually in Kaggle after the remaining procedure decisions are locked.

## Folders

- canonical_images/: exactly 5,824 original canonical image byte sequences.
  Each filename is its SHA-256 plus the original image extension.
- metadata/: the portable manifest, unchanged saved fold/group/constraint files,
  unchanged final flat-model lock, checkpoint mapping, provenance and inventory.
- checkpoints/: exactly five unchanged copies, named fold1_best.pt through
  fold5_best.pt. These are full research checkpoints, not production exports.
- configs/deployment_metadata.json: the unchanged local deployment metadata.
- src/: deterministic preprocessing, selected model constructors/loading,
  multiclass metrics and integrity verification. No training study runner exists.

There are five checkpoints because the five outer folds have separate actual
training/internal-validation roles and separately selected flat models. Folds
1, 3, 4 and 5 use DenseNet-121; fold 2 uses ConvNeXt-Tiny. These choices were made
using internal validation, not outer performance. The flat choices remain locked.

## Frozen preprocessing

G1 fits the image inside 224 x 224 while preserving aspect ratio, then adds
symmetric black padding. An odd extra pixel goes to bottom/right.
G2 directly resizes to 224 x 224. G3 preserves aspect ratio while scaling to
cover the canvas, then takes a deterministic center crop. Resizing is bilinear.
C1 retains native grayscale intensity. C2 applies CLAHE to native uint8
grayscale before geometry, with clipLimit=2.0 and tileGridSize=(8,8).
A1 means training-only rotation within +/-5 degrees and translation within 2%.
A2 adds gamma 0.8–1.2, isotropic scale 0.9–1.1 and shear within +/-5 degrees.
Neither A1 nor A2 is applied during validation, final evaluation or inference.

| Fold | Geometry | Contrast | Training augmentation | Architecture |
|---|---|---|---|---|
| 1 | G3 | C2 | A1 | DenseNet-121 |
| 2 | G2 | C2 | A1 | ConvNeXt-Tiny |
| 3 | G2 | C1 | A1 | DenseNet-121 |
| 4 | G1 | C1 | A1 | DenseNet-121 |
| 5 | G1 | C2 | A2 | DenseNet-121 |

The model tensor is float32 [batch,3,224,224], with grayscale replicated three
times and mean (0.485,0.456,0.406), SD (0.229,0.224,0.225). Class indices are
0=NORMAL, 1=BACTERIAL_PNEUMONIA, 2=VIRAL_PNEUMONIA. I never apply a pretrained
weights object's full resize/crop transform after the locked geometry.

## Portable paths and saved roles

The unchanged lock and deployment JSON retain historical Windows paths.
Those paths are provenance only. src.models.load_fold_model uses the relative
portable_checkpoint field in checkpoint_inventory.csv. Image access uses
canonical_export_filename in canonical_manifest.csv. No original D: drive is
required. metadata/phase2_fold_assignments.csv is copied unchanged: join it to
the portable manifest by sha256_hash, never by a regenerated split or filename.
The 3,117 base groups and 2,926 constrained components are relation groups, not
verified patient identities. All 223 pHash edges remain unresolved similarity
constraints. Group identifiers are integrity metadata, never CNN predictors.

## First manual Kaggle steps

Read COMPATIBILITY.md before installing anything. Keep the dataset read-only;
write notebook outputs to /kaggle/working. Locate the extracted kaggle_export
folder under the mounted dataset, then verify it explicitly:

```python
import sys
from pathlib import Path
sys.dont_write_bytecode = True
ROOT = Path('/kaggle/input/YOUR_DATASET/kaggle_export')  # adjust to the mount
sys.path.insert(0, str(ROOT))
from src.verify_package import verify
integrity = verify(ROOT)  # only files, hashes and saved-role checks
```

The verifier does not decode study images, load a model, train or infer.
The checkpoint loader can separately deserialize and strictly load a selected
model on CPU without a forward pass. Constructing a model does not run it.
src.validation.image_tensor is an explicit utility for the later manually
written notebook; nothing automatically iterates or evaluates outer roles.
The package contains no autonomous experiment runner and no prewritten Kaggle
notebook. Exporting all canonical bytes does not constitute outer evaluation.

This is a research package, not a clinical diagnostic system.
''', encoding="utf-8")
    # I compare only synthetic images with the approved local implementations.
    from src.experiment_preprocessing import preprocess as original
    sys.path.insert(0, str(ROOT))
    # Original src is already imported here; a unique package alias avoids shadowing it.
    import importlib.util
    alias = "portable_study"
    module_spec = importlib.util.spec_from_file_location(alias, ROOT / "src/__init__.py", submodule_search_locations=[str(ROOT / "src")])
    package = importlib.util.module_from_spec(module_spec); sys.modules[alias] = package; module_spec.loader.exec_module(package)
    from portable_study.validation import preprocess_validation
    parity = []
    temp_parent = PROJECT / ".venv/tmp"
    with tempfile.TemporaryDirectory(prefix="kaggle_export_checks_", dir=temp_parent) as folder:
        temporary = Path(folder).resolve(); assert temporary.is_relative_to(temp_parent.resolve())
        synthetic = temporary / "synthetic.png"
        Image.fromarray((np.arange(139 * 311).reshape(139, 311) % 256).astype(np.uint8)).save(synthetic)
        for geometry in ("G1", "G2", "G3"):
            for contrast in ("C1", "C2"):
                before = original(synthetic, geometry=geometry, contrast=contrast, role="validation")
                after = preprocess_validation(synthetic, geometry=geometry, contrast=contrast)
                assert np.array_equal(before.pixels, after.pixels) and asdict(before.geometry) == asdict(after.geometry)
                assert np.array_equal(before.synthetic_padding, after.synthetic_padding)
                parity.append({"geometry": geometry, "contrast": contrast, "identical_pixels_and_geometry": True})
        for policy in ("A1", "A2"):
            try: preprocess_validation(synthetic, augmentation=policy)
            except ValueError: pass
            else: raise AssertionError("Stochastic evaluation augmentation must be rejected.")
        # No temporary synthetic image is added to the package.
        files = sorted(p for p in ROOT.rglob("*") if p.is_file())
        with (ROOT / "metadata/package_inventory.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=("path", "size_bytes", "sha256")); writer.writeheader()
            for path in files:
                writer.writerow({"path": path.relative_to(ROOT).as_posix(), "size_bytes": path.stat().st_size, "sha256": sha(path)})
        result = clean_verify(ROOT, temporary)
        dump(EVIDENCE / "portability_directory.json", result)
        dump(EVIDENCE / "synthetic_preprocessing_parity.json", parity)
        print("Clean isolated-process integrity and five strict CPU loads passed; zero model forward calls.", flush=True)
        archive = PROJECT / "pneumonia_kaggle_export.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as zipped:
            for path in sorted(p for p in ROOT.rglob("*") if p.is_file()):
                zipped.write(path, "kaggle_export/" + path.relative_to(ROOT).as_posix())
        print("ZIP created; verifying the actually extracted portable copy.", flush=True)
        unpacked = temporary / "renamed_machine_location"; unpacked.mkdir()
        with zipfile.ZipFile(archive) as zipped:
            members = zipped.infolist()
            for member in members:
                assert (unpacked / member.filename).resolve().is_relative_to(unpacked.resolve())
            zipped.extractall(unpacked)
        restored = clean_verify(unpacked / "kaggle_export", temporary)
        dump(EVIDENCE / "portability_extracted_zip.json", restored)
        zip_result = {"zip_path": str(archive), "size_bytes": archive.stat().st_size, "sha256": sha(archive),
                      "file_count": sum(not m.is_dir() for m in members),
                      "total_uncompressed_bytes": sum(m.file_size for m in members if not m.is_dir()),
                      "archive_extraction_and_hash_verification": "PASS"}
        dump(EVIDENCE / "archive_summary.json", zip_result)
    before = json.loads((EVIDENCE / "preservation_before.json").read_text())
    changed = [name for name, expected in before.items() if not (PROJECT / name).is_file() or sha(PROJECT / name) != expected]
    assert not changed, changed
    raw_before = json.loads((PROJECT / ".venv/tmp/checkpoint2_preservation.json").read_text())["raw"]
    changed_raw = [name for name, expected in raw_before.items() if not (raw / name).is_file() or sha(raw / name) != expected]
    raw_names = {p.relative_to(raw).as_posix() for p in raw.rglob("*") if p.is_file()}
    assert not changed_raw and raw_names == set(raw_before)
    preservation = {"protected_files_checked": len(before), "protected_files_changed": changed,
                    "raw_files_checked": len(raw_before), "raw_hash_mismatches": changed_raw,
                    "raw_membership_identical": True, "canonical_export_hashes_verified": 5824,
                    "checkpoint_copies_verified": 5, "training": False, "model_inference": False,
                    "outer_inference": False, "XAI": False, "original_reports_modified": False}
    dump(EVIDENCE / "preservation_after.json", preservation)
    subprocess.run(["git", "diff", "--check"], cwd=PROJECT, check=True)
    status = subprocess.check_output(["git", "status", "--short"], cwd=PROJECT, text=True)
    (EVIDENCE / "git_status.txt").write_text(status)
    print(json.dumps(zip_result, indent=2), flush=True)
    print(json.dumps(preservation, indent=2), flush=True)
    print(status, flush=True)


if __name__ == "__main__": main()
