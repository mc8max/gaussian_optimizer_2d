import torch
import torch.nn as nn
import kornia.metrics as km


class L1SSIMLoss(nn.Module):
    """Combined L1 + SSIM loss.

    loss = alpha * L1 + (1 - alpha) * (1 - SSIM)

    Args:
        alpha:       Weight for the L1 term. Defaults to 0.15 following the
                     3DGS paper convention (heavy SSIM weighting).
        window_size: Size of the Gaussian window used by SSIM. Must be odd.
    """

    def __init__(self, alpha: float = 0.15, window_size: int = 11) -> None:
        super().__init__()
        self.alpha = alpha
        self.window_size = window_size
        self.l1 = nn.L1Loss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute the combined loss.

        Args:
            pred:   (3, H, W) or (B, 3, H, W) predicted image in [0, 1].
            target: (3, H, W) or (B, 3, H, W) target image in [0, 1].

        Returns:
            Scalar loss tensor.
        """
        # km.ssim expects (B, C, H, W)
        if pred.dim() == 3:
            pred = pred.unsqueeze(0)
            target = target.unsqueeze(0)

        l1_loss = self.l1(pred, target)

        # ssim returns a similarity map — higher is better, so invert for loss
        ssim_map = km.ssim(pred, target, window_size=self.window_size)
        ssim_loss = 1.0 - ssim_map.mean()

        return self.alpha * l1_loss + (1.0 - self.alpha) * ssim_loss
