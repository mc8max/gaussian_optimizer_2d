from enum import Enum

import torch

from .gaussian2d import Gaussian2DScene
from .ground_truth import GroundTruth


class InitLevel(Enum):
    """Difficulty level for initializing a Gaussian2DScene from ground truth.

    EXACT          — Copy ground truth parameters directly.
                     The optimizer starts at the solution; useful as a sanity
                     check (loss should be near zero from step 0).

    NOISY          — Perturb ground truth parameters with small Gaussian noise.
                     The optimizer starts close to the solution; tests fine
                     convergence behaviour.

    POSITIONS_ONLY — Use true Gaussian centers; randomize scales, rotations,
                     opacities, and colors.
                     Tests whether the optimizer can recover appearance given
                     correct structure.

    RANDOM         — Fully random initialization, independent of ground truth.
                     The hardest baseline; tests optimization from scratch.
    """

    EXACT = "exact"
    NOISY = "noisy"
    POSITIONS_ONLY = "positions_only"
    RANDOM = "random"


def initialize_scene(
    ground_truth: GroundTruth,
    level: InitLevel,
    noise_std: float = 0.02,
) -> Gaussian2DScene:
    """Initialize a Gaussian2DScene from a GroundTruth at a given difficulty level.

    Args:
        ground_truth: The target scene produced by generate_ground_truth().
        level: How closely to initialize relative to the ground truth parameters.
        noise_std: Standard deviation of the noise added in NOISY mode.

    Returns:
        A Gaussian2DScene whose parameters are set according to the chosen level.
    """
    params = ground_truth.params
    n = params["means"].shape[0]
    device = params["means"].device

    scene = Gaussian2DScene(n).to(device)

    with torch.no_grad():
        if level == InitLevel.EXACT:
            _load_params(scene, params)

        elif level == InitLevel.NOISY:
            noisy = {k: v + torch.randn_like(v) * noise_std for k, v in params.items()}
            _load_params(scene, noisy)

        elif level == InitLevel.POSITIONS_ONLY:
            scene.means.copy_(params["means"])
            # everything else stays at Gaussian2DScene defaults (random)

        elif level == InitLevel.RANDOM:
            pass  # Gaussian2DScene.__init__ already randomizes all parameters

    return scene


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_params(scene: Gaussian2DScene, params: dict[str, torch.Tensor]) -> None:
    """Copy a parameter dict into a scene's nn.Parameters (in-place, no grad)."""
    scene.means.copy_(params["means"])
    scene.scales.copy_(params["scales"])
    scene.rotations.copy_(params["rotations"])
    # scene stores raw logits; invert sigmoid to recover pre-activation values
    scene.opacities.copy_(_inv_sigmoid(params["opacities"]))
    scene.colors.copy_(_inv_sigmoid(params["colors"]))


def _inv_sigmoid(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = x.clamp(eps, 1.0 - eps)
    return torch.log(x / (1.0 - x))
