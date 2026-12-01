import sys
import os
import asyncio
import io
from pathlib import Path
from unittest.mock import patch

import torch
from fastapi import UploadFile, HTTPException

torch.set_num_threads(2)

deployment = Path("deployment").resolve()

os.environ["MODEL_PATH"] = str(
    deployment / "model" / "fold4_best.pt"
)

sys.path.insert(0, str(deployment))

import app as api

assert api.MODEL is not None, "Classifier not ready"
assert api.DOMAIN_DETECTOR.ready, "Detector not ready"

print("Both models loaded successfully.")

image_path = Path(
    "input_detector/test_images/NORMAL2-IM-1427-0001.jpeg"
)

dog_path = Path(
    "input_detector/test_images/images (2).jpg"
)

passed = 0

async def test_rejection(name, path, expected_status):
    global passed

    upload = UploadFile(
        filename=path.name,
        file=io.BytesIO(path.read_bytes())
    )

    print("\n" + "=" * 55)
    print("TEST:", name)

    try:
        result = await api.predict(upload)
        print("FAILED: API returned a prediction.")

    except HTTPException as exc:
        print("Expected status:", expected_status)
        print("Actual status:  ", exc.status_code)
        print("Response:", exc.detail)

        if exc.status_code == expected_status:
            passed += 1
            print("TEST: PASSED")
        else:
            print("TEST: FAILED")

    finally:
        await upload.close()

async def main():

    # Test 1: Detector unavailable.
    with patch.object(api.DOMAIN_DETECTOR, "ready", False):
        await test_rejection(
            "Detector unavailable",
            image_path,
            503
        )

    # Test 2: Detector internal failure.
    with patch.object(
        api.DOMAIN_DETECTOR,
        "predict",
        side_effect=RuntimeError("Simulated detector failure")
    ):
        await test_rejection(
            "Detector internal error",
            image_path,
            503
        )

    # Test 3: Classifier unavailable.
    with patch.object(api, "MODEL", None):
        await test_rejection(
            "Classifier unavailable",
            image_path,
            503
        )

    # Test 4: Rejected image must not reach classifier.
    with patch.object(
        api.MODEL,
        "forward",
        side_effect=AssertionError(
            "Classifier must not process rejected images"
        )
    ) as classifier:

        await test_rejection(
            "Unsupported image blocked before classification",
            dog_path,
            422
        )

        classifier.assert_not_called()
        print("Classifier invocation count:", classifier.call_count)

    print("\n" + "=" * 55)
    print(f"FINAL RESULT: {passed}/4 tests passed")
    print("Detector restored:", api.DOMAIN_DETECTOR.ready)
    print("Classifier restored:", api.MODEL is not None)
    print("=" * 55)

asyncio.run(main())
