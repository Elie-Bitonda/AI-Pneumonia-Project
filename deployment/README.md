# Pneumonia Research API

## Version 0.3.0

Frozen Fold 4 DenseNet-121 classifier with a MobileNetV3-Small and One-Class SVM input-domain detector.

Research use only. Not for clinical diagnosis.

## Live deployment

- [Swagger documentation](https://pneumonia-api-v2.greenisland-cf439c8a.centralindia.azurecontainerapps.io/docs)
- [Health endpoint](https://pneumonia-api-v2.greenisland-cf439c8a.centralindia.azurecontainerapps.io/health)
- [Readiness endpoint](https://pneumonia-api-v2.greenisland-cf439c8a.centralindia.azurecontainerapps.io/ready)

## Inference workflow

1. Verify model availability.
2. Validate uploaded image size and integrity.
3. Evaluate the input-domain detector.
4. Reject unsupported inputs without classification.
5. Apply frozen classifier preprocessing.
6. Run DenseNet-121 inference.
7. Return probabilities and a research-only warning.

## Frozen classifier contract

- Architecture: DenseNet-121.
- Fold: 4.
- Best epoch: 3.
- Geometry: G1.
- Contrast: C1.
- Training augmentation: A1.
- Input size: 224 x 224.
- Grayscale replicated into three channels.
- ImageNet normalization.

Class order: NORMAL, BACTERIAL_PNEUMONIA, VIRAL_PNEUMONIA.

See model_contract.json.

## Required private artifacts

Obtain trusted artifacts from the project author through authorized transfer.

Paths relative to the repository root:

    deployment/model/fold4_best.pt
    deployment/input_detector/mobilenetv3_small_features.pt
    deployment/input_detector/one_class_svm.joblib

### Expected SHA-256 fingerprints

Classifier:

    404deb43f00463371c6898360e7b89231846c9c5684b4284891db2d87cb480e4

MobileNetV3-Small features:

    ef0146a6fb4466d1d8774030db2090d7e550e3b1da8f867438b0ee265d14939d

One-Class SVM:

    758981a86e9440dfdd93ea5483ee980047198623c977fa48ba136683fdbc3a1d

Verify fingerprints before loading. Never load untrusted serialized PyTorch or joblib artifacts.

## Dependencies

The container uses Python 3.13, torch 2.11.0+cpu, torchvision 0.26.0+cpu and dependencies pinned in requirements.txt.

The original Docker build uses an offline Linux AMD64 wheel bundle.

Obtain the verified bundle from the project author or reconstruct a compatible bundle using the pinned dependencies and official PyTorch CPU wheel index.

Place all compatible wheels, including transitive dependencies, in deployment/wheels/.

Windows wheels cannot substitute for Linux wheels.

## Build and run

Run from the repository root after provisioning all required artifacts and wheels.

Docker BuildKit is required.

    docker build --platform linux/amd64 --progress=plain -t pneumonia-api:v2 ./deployment

    docker run --rm -p 8000:8000 pneumonia-api:v2

Open http://localhost:8000/docs

Check http://localhost:8000/ready

## Test prediction

Use only a permitted, non-identifiable research image.

    curl -X POST -F "file=@sample.jpeg" http://localhost:8000/predict

Unsupported images should receive HTTP 422 without classification probabilities.

## Azure configuration

- Azure Container Apps.
- Central India.
- Consumption workload.
- 1 vCPU.
- 2 GiB memory.
- Minimum and maximum replicas: 1.
- Container port: 8000.
- Basic Azure Container Registry.

Recorded deployed image digest:

    sha256:1318d304375ae84d7eb7bcbcab9aff1d77b5f6a60d39ba940a10f377765dfc0a

Startup and readiness probes use /ready.

The liveness probe checks TCP port 8000.

Registry authentication and private Azure configuration files are intentionally excluded.

Use your own authorized cloud resources and secure registry credentials for separate deployments.

## Reproduce the benchmark

Install results/requirements-evaluation.txt.

Configure these environment variables:

- PNEUMONIA_DATASET: authorized chest X-ray dataset root.
- PNEUMONIA_UNSUPPORTED_IMAGE: permitted unsupported test image.

Run from the repository root:

    python results/benchmark_live_api.py

The script targets the recorded public research endpoint and uses three named chest images and one unsupported image.

Changing images may change latency results. Live requests may incur cloud resource usage.

See results/deployment/ for latency, rejection tests, retail prices and estimated costs.

## Limitations

The detector does not certify that accepted inputs are pediatric chest X-rays.

The deployed classifier is one frozen fold-specific model, not the complete five-fold evaluation pipeline.

The public repository does not independently supply all private artifacts required for a complete Docker build.

Production-grade authentication, rate limiting, clinical privacy controls and clinical validation are not established.

Do not upload identifiable patient images.


