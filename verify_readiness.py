import sys
import os
import json
from pathlib import Path
from unittest.mock import patch

deployment = Path("deployment").resolve()

os.environ["MODEL_PATH"] = str(
    deployment / "model" / "fold4_best.pt"
)

sys.path.insert(0, str(deployment))

import torch
torch.set_num_threads(2)

import app as api

passed = 0

def check(name, expected):
    global passed

    response = api.readiness()
    body = json.loads(response.body)

    print(f"\nTEST: {name}")
    print(f"Expected HTTP: {expected}")
    print(f"Actual HTTP: {response.status_code}")
    print(json.dumps(body, indent=2))

    if (
        response.status_code == expected
        and body["service_ready"] == (expected == 200)
    ):
        print("PASS")
        passed += 1
    else:
        print("FAIL")

check("Both models available", 200)

with patch.object(api, "MODEL", None):
    check("Classifier unavailable", 503)

with patch.object(api.DOMAIN_DETECTOR, "ready", False):
    check("Detector unavailable", 503)

with patch.object(api, "MODEL", None):
    with patch.object(api.DOMAIN_DETECTOR, "ready", False):
        check("Both models unavailable", 503)

check("Both models restored", 200)

print("\n===== READINESS TEST SUMMARY =====")
print("Total tests: 5")
print(f"Passed: {passed}")
print(f"Failed: {5 - passed}")

sys.exit(0 if passed == 5 else 1)
