import torch
import torch.nn as nn


class Gaussian2DScene(nn.Module):
    """Learnable scene represented as a collection of 2D Gaussians.

    Each Gaussian is defined by:
      - mean (mu):     (N, 2) center position in image space
      - scale (s):     (N, 2) axis-aligned scale (before rotation)
      - rotation (r):  (N, 1) angle in radians
      - opacity (o):   (N, 1) alpha value in [0, 1]
      - color (c):     (N, 3) RGB color in [0, 1]
    """

    def __init__(self, n_gaussians: int) -> None:
        super().__init__()
        self.n_gaussians = n_gaussians

        self.means = nn.Parameter(torch.zeros(n_gaussians, 2))
        self.scales = nn.Parameter(torch.ones(n_gaussians, 2) * 0.05)
        self.rotations = nn.Parameter(torch.zeros(n_gaussians, 1))
        self.opacities = nn.Parameter(torch.ones(n_gaussians, 1) * 0.5)
        self.colors = nn.Parameter(torch.rand(n_gaussians, 3))

    def forward(self) -> dict[str, torch.Tensor]:
        return {
            "means": self.means,
            "scales": torch.abs(self.scales),
            "rotations": self.rotations,
            "opacities": torch.sigmoid(self.opacities),
            "colors": torch.sigmoid(self.colors),
        }
