import numpy as np
import torch

from src.mamba_crack.light import correct_underwater_light, estimate_depth
from src.mamba_crack.losses import TopologyLoss
from src.mamba_crack.model import MambaSegmenter


LIGHT = {
    "enabled": True,
    "depth_cap_m": 5.0,
    "attenuation": [0.28, 0.20, 0.08],
    "scatter": [0.04, 0.08, 0.14],
    "asymmetry": 0.7,
    "scatter_angle_deg": 30.0,
    "max_gain": 5.0,
    "equalize": True,
}


def _segmenter_config(multiscale: bool) -> dict:
    return {
        "model": {
            "in_channels": 3,
            "base_channels": 8,
            "state_size": 4,
            "snake_scan": False,
            "use_dsconv": True,
            "use_multiscale": multiscale,
            "aspp_dilations": [6, 12, 18],
        }
    }


def test_balanced_light_stays_near_the_input():
    image = np.full((16, 16, 3), 0.4, dtype=np.float32)
    corrected = correct_underwater_light(image, LIGHT)
    assert corrected.shape == image.shape
    assert corrected.min() >= 0.0 and corrected.max() <= 1.0
    assert np.abs(corrected - image).mean() < 1e-3


def test_absorbed_red_is_restored_more_than_blue():
    image = np.zeros((24, 24, 3), dtype=np.float32)
    image[..., 0] = 0.05
    image[..., 1] = 0.28
    image[..., 2] = 0.32
    depth = estimate_depth(image, np.asarray(LIGHT["attenuation"], dtype=np.float32), LIGHT["depth_cap_m"])
    assert depth.mean() > 1.0
    corrected = correct_underwater_light(image, LIGHT)
    red_gain = corrected[..., 0].mean() / image[..., 0].mean()
    blue_gain = corrected[..., 2].mean() / image[..., 2].mean()
    assert red_gain > blue_gain
    assert np.isfinite(corrected).all()


def test_curvature_loss_backpropagates():
    prediction = torch.rand(2, 1, 24, 24, requires_grad=True)
    target = torch.zeros(2, 1, 24, 24)
    target[:, :, 8:10, :] = 1
    image = torch.rand(2, 3, 24, 24)
    image[:, :, 8:10, :] = 1
    loss_fn = TopologyLoss(True, lambda_curvature=0.35, lambda_regularization=0.04)
    loss = loss_fn(prediction, target, image)
    loss.backward()
    assert prediction.grad is not None
    assert loss_fn.last_components["curvature"] > 0
    assert loss_fn.last_components["regularization"] > 0


def test_multiscale_segmenter_keeps_resolution_and_learns():
    model = MambaSegmenter(_segmenter_config(True))
    assert model.use_multiscale
    inputs = torch.randn(1, 3, 32, 32)
    prediction = model(inputs)
    assert prediction.shape == (1, 1, 32, 32)
    assert prediction.min() >= 0 and prediction.max() <= 1
    prediction.mean().backward()
    assert model.scale_weights.grad is not None


def test_single_scale_segmenter_still_matches_input_resolution():
    model = MambaSegmenter(_segmenter_config(False))
    assert not model.use_multiscale
    prediction = model(torch.randn(1, 3, 16, 16))
    assert prediction.shape == (1, 1, 16, 16)
