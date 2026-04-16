import torch


def render(
    gaussians: dict[str, torch.Tensor],
    height: int,
    width: int,
) -> torch.Tensor:
    """Rasterize a set of 2D Gaussians into an image.

    Coordinates are in normalised [0, 1] image space.
    Blending uses weighted average: each Gaussian's color is weighted by its
    alpha relative to the total alpha at that pixel. Order-independent and
    fully differentiable.

    Args:
        gaussians: Dict with keys means (N,2), scales (N,2), rotations (N,1),
                   opacities (N,1), colors (N,3) — as returned by
                   Gaussian2DScene.forward().
        height: Image height in pixels.
        width: Image width in pixels.

    Returns:
        image: (3, H, W) float tensor in [0, 1].
    """
    means = gaussians["means"]           # (N, 2)
    scales = gaussians["scales"]         # (N, 2)
    rotations = gaussians["rotations"]   # (N, 1)
    opacities = gaussians["opacities"]   # (N, 1)
    colors = gaussians["colors"]         # (N, 3)
    device = means.device

    # Assign each pixel a continuous (x, y) coordinate in [0, 1].
    # These coordinates are later subtracted from Gaussian means to compute
    # per-pixel distances, which drive the Mahalanobis density evaluation.
    ys = torch.linspace(0.0, 1.0, height, device=device)
    xs = torch.linspace(0.0, 1.0, width, device=device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    pixels = torch.stack([grid_x, grid_y], dim=-1)  # (H, W, 2)  — last dim is (x, y)

    # --- per-Gaussian inverse covariance (analytic 2×2) ---
    # Σ = R diag(s²) Rᵀ  →  Σ⁻¹ = R diag(1/s²) Rᵀ
    cos_r = torch.cos(rotations)   # (N, 1)
    sin_r = torch.sin(rotations)   # (N, 1)
    inv_s2 = 1.0 / (scales ** 2 + 1e-8)  # (N, 2)

    # Σ⁻¹ stored as three scalars (symmetric matrix):  [[a, b], [b, c]]
    a = cos_r ** 2 * inv_s2[:, 0:1] + sin_r ** 2 * inv_s2[:, 1:2]   # (N, 1)
    b = sin_r * cos_r * (inv_s2[:, 0:1] - inv_s2[:, 1:2])            # (N, 1)
    c = sin_r ** 2 * inv_s2[:, 0:1] + cos_r ** 2 * inv_s2[:, 1:2]   # (N, 1)

    # --- pixel-Gaussian distance (H, W, N) ---
    # pixels: (H, W, 1, 2)  means: (1, 1, N, 2)
    diff = pixels.unsqueeze(2) - means.unsqueeze(0).unsqueeze(0)  # (H, W, N, 2)
    dx = diff[..., 0]  # (H, W, N)
    dy = diff[..., 1]  # (H, W, N)

    # Mahalanobis²: dᵀ Σ⁻¹ d
    mahal2 = (
        a.squeeze(-1) * dx ** 2
        + 2.0 * b.squeeze(-1) * dx * dy
        + c.squeeze(-1) * dy ** 2
    )  # (H, W, N)
    density = torch.exp(-0.5 * mahal2)  # (H, W, N)

    # --- weighted average blending ---
    # alpha_i = opacity_i * density_i
    alpha = opacities.squeeze(-1) * density  # (H, W, N)

    # sum of alpha-weighted colors across all Gaussians
    weighted = (alpha.unsqueeze(-1) * colors).sum(dim=2)        # (H, W, 3)

    # normalise by total alpha; epsilon guards against division by zero in
    # empty regions where no Gaussian is present
    total_alpha = alpha.sum(dim=2, keepdim=True).clamp(min=1e-8)  # (H, W, 1)
    image = weighted / total_alpha                                  # (H, W, 3)

    return image.clamp(0.0, 1.0).permute(2, 0, 1)  # (3, H, W)
