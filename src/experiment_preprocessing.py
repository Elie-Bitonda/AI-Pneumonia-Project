"""I extend image representations without changing the verified Phase 2 path."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import warnings

import numpy as np
from PIL import Image, ImageChops

from .phase2_pipeline import resize_geometry, augment_training, AugmentationConfig
from .transformers import is_filesystem_metadata


@dataclass(frozen=True)
class Geometry:
    strategy: str
    original: tuple
    resized: tuple
    padding: tuple  # left, top, right, bottom
    crop: tuple  # left, top, right, bottom in resized-image coordinates
    padding_fraction: float
    crop_retention_fraction: float


@dataclass
class ImageResult:
    pixels: np.ndarray
    geometry: Geometry
    synthetic_padding: np.ndarray
    augmentation_fill: np.ndarray
    augmentation_parameters: dict


def read_grayscale(path):
    """I retain the baseline readability and identical-channel guards."""
    if is_filesystem_metadata(path):
        raise ValueError("Filesystem metadata is not a radiograph.")
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(path) as check:
            check.verify()
        with Image.open(path) as source:
            source.load()
            if source.mode == "L":
                return source.copy()
            if source.mode == "RGB":
                r, g, b = source.split()
                if ImageChops.difference(r, g).getbbox() or ImageChops.difference(r, b).getbbox():
                    raise ValueError("RGB channels differ.")
                return r.copy()
    raise ValueError("Unreviewed image mode.")


def contrast_image(image, contrast="C1", clip_limit=2.0, tile_grid=(8, 8)):
    if image.mode != "L":
        raise ValueError("Contrast requires uint8 grayscale.")
    if contrast == "C1":
        return image.copy()
    if contrast != "C2":
        raise ValueError("Unknown contrast policy.")
    if not np.isfinite(clip_limit) or clip_limit <= 0 or len(tile_grid) != 2 or any(
            not isinstance(v, int) or v < 1 for v in tile_grid):
        raise ValueError("Invalid CLAHE parameters.")
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("C2 requires the separately approved OpenCV dependency.") from exc
    return Image.fromarray(cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
                           .apply(np.asarray(image, dtype=np.uint8)))


def geometry_image(image, strategy="G1", size=224):
    if image.mode != "L" or not isinstance(size, int) or size < 1:
        raise ValueError("Positive integer canvas and grayscale required.")
    w, h = image.size
    pad = (0, 0, 0, 0)
    if strategy == "G1":
        resized, pad = resize_geometry(w, h, size)
    elif strategy == "G2":
        resized = (size, size)
    elif strategy == "G3":
        scale = max(size / w, size / h)
        resized = (max(size, round(w * scale)), max(size, round(h * scale)))
    else:
        raise ValueError("Unknown geometry.")
    scaled = image.resize(resized, Image.Resampling.BILINEAR)
    mask = np.zeros((size, size), dtype=bool)
    if strategy == "G1":
        result = Image.new("L", (size, size), 0)
        result.paste(scaled, pad[:2])
        mask[:] = True
        mask[pad[1]:pad[1]+resized[1], pad[0]:pad[0]+resized[0]] = False
        crop = (0, 0, *resized)
    elif strategy == "G3":
        left, top = (resized[0]-size)//2, (resized[1]-size)//2
        crop = (left, top, left+size, top+size)
        result = scaled.crop(crop)
    else:
        crop = (0, 0, size, size)
        result = scaled
    retention = size*size/(resized[0]*resized[1]) if strategy == "G3" else 1.0
    metadata = Geometry(strategy, (w, h), resized, pad, crop, float(mask.mean()), retention)
    return result, metadata, mask


def _augmentation(image, padding, policy, seed, role):
    if role != "train":
        raise ValueError("Stochastic augmentation is training-only.")
    if policy not in {"A1", "A2"} or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("A1/A2 and an explicit nonnegative integer seed required.")
    rng = np.random.default_rng(seed)
    angle = float(rng.uniform(-5, 5))
    dx, dy = rng.uniform(-.02, .02, 2) * np.asarray(image.size)
    parameters = {"policy": policy, "seed": int(seed), "rotation_degrees": angle,
                  "translation_pixels": [float(dx), float(dy)]}
    support = Image.new("L", image.size, 255)
    pad_image = Image.fromarray(padding.astype(np.uint8)*255)
    if policy == "A1":
        result = augment_training(image, AugmentationConfig(), seed, role)
        def warp(im, resample):
            return im.rotate(angle, resample=resample, translate=(float(dx), float(dy)),
                             expand=False, fillcolor=0)
        parameters.update({"gamma": 1.0, "scale": 1.0, "shear_degrees": 0.0,
                           "convention": "Phase 2 Pillow rotate; positive counterclockwise"})
    else:
        gamma, scale, shear = float(rng.uniform(.8, 1.2)), float(rng.uniform(.9, 1.1)), float(rng.uniform(-5, 5))
        theta, sh = np.deg2rad(angle), np.deg2rad(shear)
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        forward = rotation @ np.array([[1., np.tan(sh)], [0., 1.]]) * scale
        center = np.asarray(image.size, dtype=float)/2
        inverse = np.linalg.inv(forward)
        offset = center - inverse @ (center + [dx, dy])
        coefficients = (*inverse[0], offset[0], *inverse[1], offset[1])
        def warp(im, resample):
            return im.transform(image.size, Image.Transform.AFFINE, coefficients,
                                resample=resample, fillcolor=0)
        result = warp(image, Image.Resampling.BILINEAR)
        values = np.asarray(result, dtype=np.float32)/255
        result = Image.fromarray(np.rint(np.power(values, gamma)*255).astype(np.uint8))
        parameters.update({"gamma": gamma, "scale": scale, "shear_degrees": shear,
                           "inverse_affine": list(coefficients),
                           "convention": "x right/y down; centered scale, x-shear, clockwise rotation, translation"})
    # Nearest-neighbor provenance masks never infer synthetic fill from intensity.
    valid = np.asarray(warp(support, Image.Resampling.NEAREST)) > 0
    moved_padding = (np.asarray(warp(pad_image, Image.Resampling.NEAREST)) > 0) & valid
    return result, moved_padding, ~valid, parameters


def preprocess(path, *, geometry="G1", contrast="C1", size=224, augmentation=None,
               seed=None, role="evaluation", clip_limit=2.0, tile_grid=(8, 8)):
    if role not in {"train", "validation", "evaluation"}:
        raise ValueError("Unknown role.")
    if augmentation is not None and role != "train":
        raise ValueError("Stochastic augmentation is training-only.")
    native = contrast_image(read_grayscale(path), contrast, clip_limit, tile_grid)
    image, metadata, padding = geometry_image(native, geometry, size)
    fill, parameters = np.zeros((size, size), dtype=bool), {}
    if augmentation is not None:
        image, padding, fill, parameters = _augmentation(image, padding, augmentation, seed, role)
    pixels = np.asarray(image, dtype=np.float32)/np.float32(255)
    return ImageResult(pixels, metadata, padding, fill, parameters)


def load_canonical(root, row, **kwargs):
    root = Path(root).resolve()
    path = (root / row["filepath"]).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Canonical path must remain inside the dataset root.")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256_hash"]:
            raise ValueError("Canonical bytes changed.")
    return preprocess(path, **kwargs)
