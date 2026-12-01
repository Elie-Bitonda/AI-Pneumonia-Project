"""I quantify shortcut-risk regions without claiming clinical localization."""

from dataclasses import dataclass
import numpy as np


def border_mask(shape, width=8):
    if len(shape) != 2 or min(shape) < 1 or not isinstance(width, int) or not 0 < width <= min(shape)//2:
        raise ValueError("Border width must be a positive integer up to half the shorter dimension.")
    mask = np.ones(shape, dtype=bool)
    mask[width:-width, width:-width] = False
    return mask


def region_attribution(attribution, mask):
    """I report positive mass and area-adjusted concentration separately.

    Empty regions or zero positive attribution are undefined (None), not zero.
    A resized CAM is a coarse diagnostic; it is not a segmentation mask.
    """
    values, region = np.asarray(attribution, dtype=float), np.asarray(mask)
    if values.ndim != 2 or values.shape != region.shape or region.dtype != bool or not np.isfinite(values).all():
        raise ValueError("Finite 2D attribution and aligned Boolean mask required.")
    positive = np.maximum(values, 0)
    total, area = float(positive.sum()), float(region.mean())
    if total <= 0 or area == 0:
        return {"mass_fraction": None, "area_fraction": area, "area_adjusted_concentration": None}
    mass = float(positive[region].sum()/total)
    return {"mass_fraction": mass, "area_fraction": area, "area_adjusted_concentration": mass/area}


def shortcut_regions(result, attribution, border_width=8):
    if np.any(result.synthetic_padding & result.augmentation_fill):
        raise ValueError("Synthetic padding and augmentation fill must be disjoint.")
    return {name: region_attribution(attribution, mask) for name, mask in {
        "synthetic_padding": result.synthetic_padding,
        "image_border": border_mask(result.pixels.shape, border_width),
        "augmentation_fill": result.augmentation_fill}.items()}


@dataclass(frozen=True)
class HiResCAMSpec:
    target_layer: str
    border_width: int = 8
    target: str = "predicted_class_logit"
    aug_smooth: bool = False
    eigen_smooth: bool = False


def hirescam(model, target_layer, input_tensor, class_index, *, role="validation"):
    """I accept an existing model/tensor; this interface never downloads weights.

    Layer selection is explicit. Outer XAI is unavailable at this checkpoint.
    Model modes are restored after gradient-based attribution.
    """
    if role not in {"train", "validation"}:
        raise PermissionError("Outer XAI is locked.")
    if not isinstance(class_index, int) or class_index < 0:
        raise ValueError("Explicit nonnegative target class required.")
    from pytorch_grad_cam import HiResCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with HiResCAM(model=model, target_layers=[target_layer]) as cam:
            return cam(input_tensor=input_tensor, targets=[ClassifierOutputTarget(class_index)],
                       aug_smooth=False, eigen_smooth=False)
    finally:
        for module, mode in modes:
            module.training = mode
