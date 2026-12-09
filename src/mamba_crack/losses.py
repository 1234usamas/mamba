from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def soft_dice(prediction: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    intersection = (prediction * target).sum(dim=(1, 2, 3))
    denominator = prediction.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return ((2 * intersection + smooth) / (denominator + smooth)).mean()


def soft_erode(values: torch.Tensor) -> torch.Tensor:
    horizontal = -F.max_pool2d(-values, (1, 3), stride=1, padding=(0, 1))
    vertical = -F.max_pool2d(-values, (3, 1), stride=1, padding=(1, 0))
    return torch.minimum(horizontal, vertical)


def soft_open(values: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(soft_erode(values), 3, stride=1, padding=1)


def soft_skeletonize(values: torch.Tensor, iterations: int = 20) -> torch.Tensor:
    skeleton = F.relu(values - soft_open(values))
    eroded = values
    for _ in range(iterations):
        eroded = soft_erode(eroded)
        opened = soft_open(eroded)
        skeleton = skeleton + F.relu(eroded - opened)
    return skeleton


def cldice(prediction: torch.Tensor, target: torch.Tensor, iterations: int = 20) -> torch.Tensor:
    prediction_skeleton = soft_skeletonize(prediction, iterations)
    target_skeleton = soft_skeletonize(target, iterations)
    precision = (prediction_skeleton * target).sum(dim=(1, 2, 3)) / (prediction_skeleton.sum(dim=(1, 2, 3)) + 1e-6)
    sensitivity = (target_skeleton * prediction).sum(dim=(1, 2, 3)) / (target_skeleton.sum(dim=(1, 2, 3)) + 1e-6)
    return (2 * precision * sensitivity / (precision + sensitivity + 1e-6)).mean()


def _luminance(image: torch.Tensor) -> torch.Tensor:
    if image.shape[1] == 1:
        return image
    weights = image.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    return (image * weights).sum(dim=1, keepdim=True)


def _curvature(values: torch.Tensor) -> torch.Tensor:
    """Magnitude of the discrete Laplacian, Equation (10) in Ai et al."""
    dxx = values[:, :, :, 2:] - 2 * values[:, :, :, 1:-1] + values[:, :, :, :-2]
    dyy = values[:, :, 2:, :] - 2 * values[:, :, 1:-1, :] + values[:, :, :-2, :]
    dxx = F.pad(dxx, (1, 1, 0, 0))
    dyy = F.pad(dyy, (0, 0, 1, 1))
    return torch.sqrt(dxx.square() + dyy.square() + 1e-8)


def _unit_mean(values: torch.Tensor) -> torch.Tensor:
    return values / values.mean(dim=(2, 3), keepdim=True).clamp_min(1e-6)


def _gradient_magnitude(values: torch.Tensor) -> torch.Tensor:
    dx = F.pad(values[:, :, :, 1:] - values[:, :, :, :-1], (0, 1, 0, 0))
    dy = F.pad(values[:, :, 1:, :] - values[:, :, :-1, :], (0, 0, 0, 1))
    return torch.sqrt(dx.square() + dy.square() + 1e-8)


class TopologyLoss(nn.Module):
    """Topology segmentation loss plus curvature guidance.

    ``L = L_seg + λ1 L_curvature + λ2 L_reg`` with the paper's operating point
    ``λ1 = 0.35`` and ``λ2 = 0.04``. ``L_seg`` stays the Dice/clDice topology
    term. ``L_curvature`` is per-pixel BCE weighted by image curvature, and
    ``L_reg`` penalizes spatial changes in the predicted curvature so crack
    boundaries stay smooth.
    """

    def __init__(
        self,
        use_cldice: bool = True,
        lambda_curvature: float = 0.0,
        lambda_regularization: float = 0.0,
    ) -> None:
        super().__init__()
        self.use_cldice = use_cldice
        self.lambda_curvature = lambda_curvature
        self.lambda_regularization = lambda_regularization
        self.last_components = {"seg": 0.0, "curvature": 0.0, "regularization": 0.0}

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        image: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dice_loss = 1 - soft_dice(prediction, target)
        segmentation = dice_loss if not self.use_cldice else 0.5 * dice_loss + 0.5 * (1 - cldice(prediction, target))
        curvature_term = prediction.new_zeros(())
        regularization = prediction.new_zeros(())
        if self.lambda_curvature > 0 and image is not None:
            kappa = _unit_mean(_curvature(_luminance(image.detach())))
            pixel_loss = F.binary_cross_entropy(prediction.clamp(1e-6, 1 - 1e-6), target, reduction="none")
            curvature_term = (kappa * pixel_loss).mean()
        if self.lambda_regularization > 0:
            predicted_curvature = _unit_mean(_curvature(prediction))
            regularization = _gradient_magnitude(predicted_curvature).mean()
        self.last_components = {
            "seg": float(segmentation.detach()),
            "curvature": float(curvature_term.detach()),
            "regularization": float(regularization.detach()),
        }
        return segmentation + self.lambda_curvature * curvature_term + self.lambda_regularization * regularization