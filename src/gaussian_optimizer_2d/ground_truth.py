from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .renderer import render


@dataclass(frozen=True)
class GroundTruth:
    """Ground truth scene as both a training tensor and a saveable image.

    Attributes:
        tensor: (3, H, W) float tensor in [0, 1] used for loss computation.
        image:  PIL Image equivalent, ready to save to disk.
    """

    tensor: torch.Tensor
    image: Image.Image

    def save(self, path: str | Path) -> None:
        """Save the ground truth image to disk (PNG, JPEG, etc.)."""
        self.image.save(path)


def generate_ground_truth(
    n_gaussians: int,
    height: int,
    width: int,
    device: torch.device = torch.device("cpu"),
) -> GroundTruth:
    """Render a ground truth image from randomly sampled 2D Gaussians.

    Args:
        n_gaussians: Number of Gaussians to place in the scene.
        height: Image height in pixels.
        width: Image width in pixels.
        device: Torch device to use.

    Returns:
        GroundTruth with a float tensor for training and a PIL image for saving.
    """
    with torch.no_grad():
        gaussians = {
            "means":     torch.rand(n_gaussians, 2, device=device),
            "scales":    torch.rand(n_gaussians, 2, device=device) * 0.15 + 0.02,
            "rotations": torch.rand(n_gaussians, 1, device=device) * 2 * torch.pi,
            "opacities": torch.rand(n_gaussians, 1, device=device) * 0.8 + 0.2,
            "colors":    torch.rand(n_gaussians, 3, device=device),
        }
        tensor = render(gaussians, height, width)  # (3, H, W)

    # (3, H, W) float → (H, W, 3) uint8 → PIL
    np_image = (tensor.cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    pil_image = Image.fromarray(np_image)

    return GroundTruth(tensor=tensor, image=pil_image)
