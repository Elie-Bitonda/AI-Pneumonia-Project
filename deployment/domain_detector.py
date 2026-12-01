import hashlib
import json
import io
import logging
import warnings
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn
from torchvision import transforms
from torchvision.models import mobilenet_v3_small
from PIL import Image, ImageOps


LOGGER = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).resolve().parent / "input_detector"

EXPECTED_THRESHOLD = -0.4903177755050039
EXPECTED_FEATURE_DIMENSION = 576

DEVICE = torch.device("cpu")


class DomainDetector:

    def __init__(self):
        self.ready = False
        self.error = None
        self.model = None
        self.detector = None
        self.threshold = None
        self.config = None
        self.normalize = None

        try:
            self._load()
            self.ready = True
            LOGGER.info("Input domain detector loaded successfully.")

        except Exception as exc:
            self.error = str(exc)
            LOGGER.exception("Input domain detector failed to load.")

    @staticmethod
    def _verify_hash(path, expected_hash):
        observed_hash = hashlib.sha256(path.read_bytes()).hexdigest()

        if observed_hash != expected_hash.lower():
            raise RuntimeError(
                f"SHA-256 mismatch: {path.name}"
            )

    def _load(self):
        config_path = MODEL_DIR / "detector_config.json"

        with open(config_path, encoding="utf-8") as stream:
            self.config = json.load(stream)

        self.threshold = float(
            self.config["acceptance_threshold"]
        )

        if self.threshold != EXPECTED_THRESHOLD:
            raise RuntimeError("Unexpected acceptance threshold.")

        if self.config["feature_dimension"] != EXPECTED_FEATURE_DIMENSION:
            raise RuntimeError("Unexpected feature dimension.")

        feature_path = (
            MODEL_DIR / self.config["feature_extractor_file"]
        )

        svm_path = MODEL_DIR / self.config["svm_file"]

        self._verify_hash(
            feature_path,
            self.config["feature_extractor_sha256"]
        )

        self._verify_hash(
            svm_path,
            self.config["svm_sha256"]
        )

        self.model = mobilenet_v3_small(weights=None)
        self.model.classifier = nn.Identity()

        state_dict = torch.load(
            feature_path,
            map_location=DEVICE,
            weights_only=True
        )

        self.model.load_state_dict(
            state_dict,
            strict=True
        )

        self.model.to(DEVICE)
        self.model.eval()

        for parameter in self.model.parameters():
            parameter.requires_grad = False

        # Load only our trusted, locally exported artifact.
        self.detector = joblib.load(svm_path)

        self.normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=self.config["normalization_mean"],
                std=self.config["normalization_std"]
            )
        ])

        # Startup verification.
        with torch.inference_mode():
            features = self.model(
                torch.zeros(1, 3, 224, 224, device=DEVICE)
            ).cpu().numpy()

        if features.shape != (1, EXPECTED_FEATURE_DIMENSION):
            raise RuntimeError(
                "Feature extractor dimension mismatch."
            )

        if self.detector.n_features_in_ != EXPECTED_FEATURE_DIMENSION:
            raise RuntimeError(
                "SVM feature dimension mismatch."
            )

        if not np.isfinite(features).all():
            raise RuntimeError(
                "Invalid startup features."
            )

        score = float(
            self.detector.decision_function(features)[0]
        )

        if not np.isfinite(score):
            raise RuntimeError(
                "Invalid startup decision score."
            )

    def _preprocess(self, payload):
        with warnings.catch_warnings():
            warnings.simplefilter(
                "error",
                Image.DecompressionBombWarning
            )

            with Image.open(io.BytesIO(payload)) as source:
                image = ImageOps.exif_transpose(source)
                image = image.convert("L")

                image = ImageOps.pad(
                    image,
                    (224, 224),
                    method=Image.Resampling.BILINEAR,
                    color=0,
                    centering=(0.5, 0.5)
                )

                image = image.convert("RGB")

                return self.normalize(image).unsqueeze(0)

    def predict(self, payload):
        if not self.ready:
            raise RuntimeError(
                "Input domain detector is not ready."
            )

        tensor = self._preprocess(payload).to(DEVICE)

        with torch.inference_mode():
            features = self.model(tensor).cpu().numpy()

        if not np.isfinite(features).all():
            raise RuntimeError(
                "Invalid extracted features."
            )

        score = float(
            self.detector.decision_function(features)[0]
        )

        if not np.isfinite(score):
            raise RuntimeError(
                "Invalid decision score."
            )

        return {
            "accepted": bool(score >= self.threshold),
            "decision_score": score,
            "acceptance_threshold": self.threshold,
            "detector_version": "v1"
        }
