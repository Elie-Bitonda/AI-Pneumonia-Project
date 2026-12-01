from pathlib import Path
from datetime import datetime, timezone
import os
import subprocess
import json
import math
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "deployment"
OUT.mkdir(parents=True, exist_ok=True)

BASE_URL = (
    "https://pneumonia-api-v2.greenisland-"
    "cf439c8a.centralindia.azurecontainerapps.io"
)

DATASET = Path(
    os.environ.get(
        "PNEUMONIA_DATASET",
        str(ROOT / "data/raw/chest_xray")
    )
)

WARMUP = 2
REPEATS = 20

def find_image(filename):
    matches = sorted(DATASET.rglob(filename))

    if not matches:
        raise FileNotFoundError(filename)

    return matches[0]

cases = [
    {
        "name": "normal",
        "path": find_image(
            "NORMAL2-IM-1427-0001.jpeg"
        ),
        "expected_status": 200
    },
    {
        "name": "bacterial",
        "path": find_image(
            "person1946_bacteria_4874.jpeg"
        ),
        "expected_status": 200
    },
    {
        "name": "viral",
        "path": find_image(
            "person1_virus_6.jpeg"
        ),
        "expected_status": 200
    },
    {
        "name": "unsupported_dog",
        "path": Path(
            os.environ.get(
                "PNEUMONIA_UNSUPPORTED_IMAGE",
                str(ROOT / "input_detector/test_images/images (2).jpg")
            )
        ),
        "expected_status": 422
    }
]

for case in cases:
    assert case["path"].is_file(), case["path"]

def request(case):

    cmd = [
        "curl.exe",
        "-sS",
        "--max-time", "60",
        "-X", "POST",
        f"{BASE_URL}/predict",
        "-F", f"file=@{case['path']}",
        "-w",
        "\n%{http_code},%{time_total},"
        "%{time_starttransfer}"
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )

    row = {
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "case": case["name"],
        "file_size_bytes": case["path"].stat().st_size,
        "expected_status": case["expected_status"],
        "http_status": None,
        "latency_ms": None,
        "time_to_first_byte_ms": None,
        "passed": False,
        "prediction": None,
        "error": None
    }

    if result.returncode != 0:
        row["error"] = result.stderr.strip()
        return row

    try:
        body, timing = result.stdout.strip().rsplit(
            "\n", 1
        )

        status, total, first_byte = timing.split(",")

        status = int(status)
        data = json.loads(body)

        row["http_status"] = status
        row["latency_ms"] = float(total) * 1000
        row["time_to_first_byte_ms"] = (
            float(first_byte) * 1000
        )

        valid = False

        if status == 200:

            probabilities = data.get(
                "probabilities", {}
            )

            prediction = data.get("prediction")

            expected_classes = {
                "NORMAL",
                "BACTERIAL_PNEUMONIA",
                "VIRAL_PNEUMONIA"
            }

            valid = (
                isinstance(probabilities, dict)
                and set(probabilities) == expected_classes
                and all(
                    math.isfinite(float(v))
                    and 0 <= float(v) <= 1
                    for v in probabilities.values()
                )
                and abs(
                    sum(probabilities.values()) - 1
                ) < 1e-5
                and prediction in expected_classes
                and prediction == max(
                    probabilities,
                    key=probabilities.get
                )
                and data.get(
                    "input_validation", {}
                ).get("accepted") is True
                and data.get(
                    "research_use_only"
                ) is True
            )

            row["prediction"] = prediction

        elif status == 422:

            detail = data.get("detail", {})

            valid = (
                isinstance(detail, dict)
                and detail.get("error") ==
                    "unsupported_image"
                and detail.get(
                    "input_validation", {}
                ).get("accepted") is False
                and "prediction" not in data
                and "prediction" not in detail
                and "probabilities" not in data
                and "probabilities" not in detail
            )

        row["passed"] = (
            status == case["expected_status"]
            and valid
        )

        if not row["passed"]:
            row["error"] = body[:1000]

    except Exception as exc:
        row["error"] = str(exc)

    return row

print("\n===== LIVE AZURE LATENCY BENCHMARK =====")

for case in cases:

    print(
        case["name"],
        case["path"].name,
        case["path"].stat().st_size,
        "bytes"
    )

print("\n===== WARM-UP =====")

warmup_rows = []

for case in cases:

    for i in range(WARMUP):

        row = request(case)
        warmup_rows.append(row)

        print(
            case["name"],
            i + 1,
            row["http_status"],
            row["latency_ms"],
            "PASS" if row["passed"] else "FAIL",
            flush=True
        )

pd.DataFrame(warmup_rows).to_csv(
    OUT / "live_api_warmup.csv",
    index=False
)

assert all(
    r["passed"] for r in warmup_rows
), "Warm-up validation failed. Inspect warm-up CSV."

print("\n===== MEASURED REQUESTS =====")

rows = []

for i in range(REPEATS):

    for case in cases:

        row = request(case)
        row["repeat"] = i + 1

        rows.append(row)

        print(
            f"{i + 1:02d}/{REPEATS}",
            case["name"],
            row["http_status"],
            row["latency_ms"],
            "PASS" if row["passed"] else "FAIL",
            flush=True
        )

        time.sleep(0.25)

df = pd.DataFrame(rows)

df.to_csv(
    OUT / "live_api_latency_requests.csv",
    index=False
)

def summarize(name, group):

    successful = group[group["passed"]]
    latency = successful["latency_ms"].to_numpy()

    result = {
        "case": name,
        "requests": len(group),
        "passed": len(successful),
        "failed": len(group) - len(successful),
        "success_rate": len(successful) / len(group)
    }

    if len(latency):

        result.update({
            "mean_ms": float(np.mean(latency)),
            "median_ms": float(np.median(latency)),
            "p95_ms": float(np.percentile(latency, 95)),
            "min_ms": float(np.min(latency)),
            "max_ms": float(np.max(latency)),
            "std_ms": float(np.std(latency))
        })

    return result

summary = []

for name, group in df.groupby("case"):
    summary.append(summarize(name, group))

summary.append(
    summarize(
        "all_supported",
        df[df["expected_status"] == 200]
    )
)

summary.append(
    summarize("all_requests", df)
)

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUT / "live_api_latency_summary.csv",
    index=False
)

protocol = {
    "endpoint": BASE_URL,
    "timestamp_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "warmup_per_case": WARMUP,
    "measured_requests_per_case": REPEATS,
    "total_measured_requests": len(df),
    "execution": "Sequential round-robin",
    "timing": "curl end-to-end HTTP time_total",
    "warmup_excluded": True,
    "successful_requests_only_for_latency": True,
    "failed_requests_retained": True,
    "cold_start_benchmark": False,
    "concurrent_load_benchmark": False,
    "classification_accuracy_benchmark": False,
    "limitation": (
        "Includes network, TLS, upload, server "
        "processing and response transfer. "
        "Uses repeated fixed research test images."
    )
}

with open(
    OUT / "live_api_latency_protocol.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(protocol, f, indent=2)

print("\n===== FINAL LATENCY SUMMARY =====")

print(
    summary_df.round(3).to_string(index=False)
)

print("\n===== PREDICTIONS OBSERVED =====")

print(
    df.groupby(
        ["case", "prediction"],
        dropna=False
    ).size().to_string()
)

print("\nPassed:", int(df["passed"].sum()))
print("Failed:", int((~df["passed"]).sum()))
print("Total:", len(df))

print("\nEvidence directory:", OUT.resolve())

