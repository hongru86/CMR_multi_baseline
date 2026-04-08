# metrics.py
# Segmentation metrics: per-class Dice and IoU.
#
# All functions accept integer prediction and ground-truth tensors on any device.

import torch
from typing import List


def dice_score(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    smooth: float = 1e-6,
) -> List[float]:
    """
    Compute per-class Dice coefficient.

    Args:
        pred        : (B, H, W) integer class predictions
        target      : (B, H, W) integer ground-truth labels
        num_classes : total number of classes (including background)
        smooth      : Laplace smoothing to avoid division by zero

    Returns:
        List of length `num_classes` with Dice score per class.
    """
    dice_per_class = []
    for c in range(num_classes):
        pred_c   = (pred   == c).float()
        target_c = (target == c).float()
        intersection = (pred_c * target_c).sum()
        union        = pred_c.sum() + target_c.sum()
        dice         = (2.0 * intersection + smooth) / (union + smooth)
        dice_per_class.append(dice.item())
    return dice_per_class


def iou_score(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    smooth: float = 1e-6,
) -> List[float]:
    """
    Compute per-class Intersection-over-Union (Jaccard index).

    Args:
        pred        : (B, H, W) integer class predictions
        target      : (B, H, W) integer ground-truth labels
        num_classes : total number of classes
        smooth      : Laplace smoothing

    Returns:
        List of length `num_classes` with IoU per class.
    """
    iou_per_class = []
    for c in range(num_classes):
        pred_c   = (pred   == c).float()
        target_c = (target == c).float()
        intersection = (pred_c * target_c).sum()
        union        = (pred_c + target_c).clamp(0, 1).sum()
        iou          = (intersection + smooth) / (union + smooth)
        iou_per_class.append(iou.item())
    return iou_per_class


def mean_dice(dice_list: List[float], ignore_background: bool = True) -> float:
    """Return mean Dice, optionally excluding class 0 (background)."""
    scores = dice_list[1:] if ignore_background and len(dice_list) > 1 else dice_list
    return float(sum(scores) / len(scores)) if scores else 0.0


def mean_iou(iou_list: List[float], ignore_background: bool = True) -> float:
    """Return mean IoU, optionally excluding class 0 (background)."""
    scores = iou_list[1:] if ignore_background and len(iou_list) > 1 else iou_list
    return float(sum(scores) / len(scores)) if scores else 0.0
