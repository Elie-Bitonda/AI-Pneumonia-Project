import sys
import os
import json
import subprocess
from pathlib import Path

import torch

torch.set_num_threads(2)

backup = Path("deployment_backup_20261128_101130").resolve()

os.environ["MODEL_PATH"] = str(
    backup / "model" / "fold4_best.pt"
)

sys.path.insert(0, str(backup))

import app as original

assert original.MODEL is not None, original.MODEL_ERROR

print("Original API version:", original.app.version)
print("Original classifier: READY")

images = [
    "NORMAL2-IM-1427-0001.jpeg",
    "person1946_bacteria_4874.jpeg",
    "person1_virus_6.jpeg",
]

passed = 0

for filename in images:

    path = Path("input_detector/test_images") / filename

    # Original classifier inference.
    image = original.read_grayscale_bytes(path.read_bytes())

    tensor = original.preprocess_image(image).to(
        original.DEVICE
    )

    with torch.no_grad():
        logits = original.MODEL(tensor)
        old_probs = torch.softmax(
            logits, dim=1
        )[0].cpu().numpy()

    old_index = int(old_probs.argmax())
    old_prediction = original.CLASS_NAMES[old_index]

    # Updated API inference.
    response = subprocess.check_output([
        "curl.exe",
        "--fail",
        "-sS",
        "--max-time", "120",
        "-X", "POST",
        "http://127.0.0.1:8001/predict",
        "-F", f"file=@{path}"
    ])

    new = json.loads(response)

    print("\n" + "=" * 55)
    print("Image:", filename)
    print("Original prediction:", old_prediction)
    print("Updated prediction: ", new["prediction"])
    print("Detector accepted:  ", new["input_validation"]["accepted"])

    differences = []

    for i, name in enumerate(original.CLASS_NAMES):

        old_value = float(old_probs[i])
        new_value = float(new["probabilities"][name])
        difference = abs(old_value - new_value)

        differences.append(difference)

        print(f"\n{name}")
        print(f"  Original:   {old_value:.10f}")
        print(f"  Updated:    {new_value:.10f}")
        print(f"  Difference: {difference:.10f}")

    max_diff = max(differences)

    print("\nMaximum probability difference:", max_diff)

    success = (
        old_prediction == new["prediction"]
        and max_diff <= 0.000001
        and new["input_validation"]["accepted"] is True
    )

    if success:
        passed += 1
        print("REGRESSION TEST: PASSED")
    else:
        print("REGRESSION TEST: FAILED")

print("\n" + "=" * 55)
print(f"FINAL RESULT: {passed}/{len(images)} tests passed")
print("=" * 55)
