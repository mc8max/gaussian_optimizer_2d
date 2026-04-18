import colorsys
import math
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
        params: Source Gaussian parameters used to render this scene.
                Keys: means (N,2), scales (N,2), rotations (N,1),
                      opacities (N,1), colors (N,3).
    """

    tensor: torch.Tensor
    image: Image.Image
    params: dict[str, torch.Tensor]

    def save(self, path: str | Path) -> None:
        """Save the ground truth image to disk (PNG, JPEG, etc.)."""
        self.image.save(path)


# ---------------------------------------------------------------------------
# Public generators
# ---------------------------------------------------------------------------

def generate_ground_truth(
    n_gaussians: int,
    height: int,
    width: int,
    device: torch.device | None = None,
) -> GroundTruth:
    """Render a ground truth image from randomly sampled 2D Gaussians.

    Args:
        n_gaussians: Number of Gaussians to place in the scene.
        height: Image height in pixels.
        width: Image width in pixels.
        device: Torch device to use. Auto-detected if None.

    Returns:
        GroundTruth with a float tensor for training and a PIL image for saving.
    """
    device = _resolve_device(device)
    with torch.no_grad():
        params = {
            "means":     torch.rand(n_gaussians, 2, device=device),
            "scales":    torch.rand(n_gaussians, 2, device=device) * 0.15 + 0.02,
            "rotations": torch.rand(n_gaussians, 1, device=device) * 2 * torch.pi,
            "opacities": torch.rand(n_gaussians, 1, device=device) * 0.8 + 0.2,
            "colors":    torch.rand(n_gaussians, 3, device=device),
        }
    return _render_ground_truth(params, height, width)


def generate_grid_ground_truth(
    n_rows: int = 4,
    n_cols: int = 4,
    height: int = 256,
    width: int = 256,
    device: torch.device | None = None,
) -> GroundTruth:
    """Gaussians arranged in a regular grid with evenly distributed hues.

    Useful for testing whether the optimizer can recover a structured layout
    and per-Gaussian color attribution.

    Args:
        n_rows: Number of grid rows.
        n_cols: Number of grid columns.
        height: Image height in pixels.
        width: Image width in pixels.
        device: Torch device to use. Auto-detected if None.
    """
    device = _resolve_device(device)
    n = n_rows * n_cols
    margin = 0.12

    ys = torch.linspace(margin, 1.0 - margin, n_rows, device=device)
    xs = torch.linspace(margin, 1.0 - margin, n_cols, device=device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

    means     = torch.stack([grid_x.flatten(), grid_y.flatten()], dim=1)
    scales    = torch.full((n, 2), 0.04, device=device)
    rotations = torch.zeros(n, 1, device=device)
    opacities = torch.full((n, 1), 0.9, device=device)
    colors    = _hsv_palette(n, saturation=0.75, value=0.9, device=device)

    params = dict(means=means, scales=scales, rotations=rotations,
                  opacities=opacities, colors=colors)
    return _render_ground_truth(params, height, width)


def generate_rings_ground_truth(
    n_rings: int = 3,
    n_per_ring: int = 12,
    height: int = 256,
    width: int = 256,
    device: torch.device | None = None,
) -> GroundTruth:
    """Gaussians arranged in concentric rings around the image center.

    Each ring is a distinct hue. Rotation of each Gaussian is set tangent to
    its ring, so scales appear as short arcs rather than circular blobs.

    Args:
        n_rings: Number of concentric rings.
        n_per_ring: Gaussians per ring.
        height: Image height in pixels.
        width: Image width in pixels.
        device: Torch device to use. Auto-detected if None.
    """
    device = _resolve_device(device)
    all_means, all_scales, all_rotations, all_opacities, all_colors = [], [], [], [], []

    ring_colors = _hsv_palette(n_rings, saturation=0.8, value=0.95, device=device)
    radii = torch.linspace(0.1, 0.38, n_rings)

    for i, radius in enumerate(radii.tolist()):
        angles = torch.linspace(0, 2 * math.pi, n_per_ring + 1, device=device)[:-1]
        xs = 0.5 + radius * torch.cos(angles)
        ys = 0.5 + radius * torch.sin(angles)
        means = torch.stack([xs, ys], dim=1)

        # tangent rotation: perpendicular to radial direction
        tangent_angles = (angles + math.pi / 2).unsqueeze(1)

        # elongated tangentially, narrow radially
        scale_tan  = radius * math.pi / n_per_ring * 1.1
        scale_rad  = 0.015
        scales     = torch.tensor([[scale_tan, scale_rad]], device=device).expand(n_per_ring, -1)
        opacities  = torch.full((n_per_ring, 1), 0.95, device=device)
        colors     = ring_colors[i].unsqueeze(0).expand(n_per_ring, -1)

        all_means.append(means)
        all_scales.append(scales)
        all_rotations.append(tangent_angles)
        all_opacities.append(opacities)
        all_colors.append(colors)

    params = dict(
        means     = torch.cat(all_means),
        scales    = torch.cat(all_scales),
        rotations = torch.cat(all_rotations),
        opacities = torch.cat(all_opacities),
        colors    = torch.cat(all_colors),
    )
    return _render_ground_truth(params, height, width)


def generate_stripes_ground_truth(
    n_stripes: int = 5,
    height: int = 256,
    width: int = 256,
    device: torch.device | None = None,
) -> GroundTruth:
    """Horizontal color stripes, each made of a row of wide flat Gaussians.

    Tests the optimizer's ability to reconstruct elongated, axis-aligned
    structures and disentangle color across spatial regions.

    Args:
        n_stripes: Number of horizontal stripes.
        height: Image height in pixels.
        width: Image width in pixels.
        device: Torch device to use. Auto-detected if None.
    """
    device = _resolve_device(device)
    n_per_stripe = 6
    margin = 0.08

    stripe_ys  = torch.linspace(margin, 1.0 - margin, n_stripes, device=device)
    stripe_xs  = torch.linspace(0.05, 0.95, n_per_stripe, device=device)
    colors_per = _hsv_palette(n_stripes, saturation=0.7, value=0.9, device=device)

    all_means, all_scales, all_rotations, all_opacities, all_colors = [], [], [], [], []

    for i, y in enumerate(stripe_ys.tolist()):
        means     = torch.stack([stripe_xs, torch.full_like(stripe_xs, y)], dim=1)
        # wide horizontally, narrow vertically → produces stripe bands
        scales    = torch.tensor([[0.18, 0.03]], device=device).expand(n_per_stripe, -1)
        rotations = torch.zeros(n_per_stripe, 1, device=device)
        opacities = torch.full((n_per_stripe, 1), 0.9, device=device)
        colors    = colors_per[i].unsqueeze(0).expand(n_per_stripe, -1)

        all_means.append(means)
        all_scales.append(scales)
        all_rotations.append(rotations)
        all_opacities.append(opacities)
        all_colors.append(colors)

    params = dict(
        means     = torch.cat(all_means),
        scales    = torch.cat(all_scales),
        rotations = torch.cat(all_rotations),
        opacities = torch.cat(all_opacities),
        colors    = torch.cat(all_colors),
    )
    return _render_ground_truth(params, height, width)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _resolve_device(device: torch.device | None) -> torch.device:
    if device is not None:
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _render_ground_truth(
    params: dict[str, torch.Tensor],
    height: int,
    width: int,
) -> GroundTruth:
    """Render params into a GroundTruth (shared by all generators)."""
    device = next(iter(params.values())).device
    with torch.no_grad():
        tensor = render(params, height, width)  # (3, H, W)
    np_image = (tensor.cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return GroundTruth(tensor=tensor, image=Image.fromarray(np_image), params=params)


def _hsv_palette(
    n: int,
    saturation: float = 0.8,
    value: float = 0.9,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Return (n, 3) RGB tensor with evenly spaced hues."""
    device = _resolve_device(device)
    rgb = [colorsys.hsv_to_rgb(i / n, saturation, value) for i in range(n)]
    return torch.tensor(rgb, dtype=torch.float32, device=device)
