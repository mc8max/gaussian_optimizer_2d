import torch

from .gaussian2d import Gaussian2DScene
from .ground_truth import generate_ground_truth
from .renderer import render


def train(
    n_gaussians: int = 50,
    height: int = 128,
    width: int = 128,
    n_iterations: int = 1000,
    lr: float = 1e-2,
    device: torch.device = torch.device("cpu"),
) -> Gaussian2DScene:
    """Optimize a 2D Gaussian scene to match a ground truth image.

    Args:
        n_gaussians: Number of Gaussians to optimize.
        height: Image height in pixels.
        width: Image width in pixels.
        n_iterations: Number of gradient steps.
        lr: Learning rate.
        device: Torch device to use.

    Returns:
        scene: Optimized Gaussian2DScene.
    """
    ground_truth = generate_ground_truth(n_gaussians, height, width, device=device)
    target = ground_truth.tensor
    scene = Gaussian2DScene(n_gaussians).to(device)
    optimizer = torch.optim.Adam(scene.parameters(), lr=lr)

    for step in range(n_iterations):
        optimizer.zero_grad()
        gaussians = scene()
        image = render(gaussians, height, width)
        loss = torch.nn.functional.mse_loss(image, target)
        loss.backward()
        optimizer.step()

        if step % 100 == 0:
            print(f"step {step:4d}  loss {loss.item():.6f}")

    return scene


if __name__ == "__main__":
    train()
