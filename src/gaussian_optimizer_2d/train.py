from dataclasses import dataclass, field
from enum import Enum

import torch
import torch.optim.lr_scheduler as lr_sched

from .densification import DensificationState, DensifyConfig, densify
from .gaussian2d import Gaussian2DScene
from .ground_truth import GroundTruth, generate_ground_truth
from .initializer import InitLevel, initialize_scene
from .loss import L1SSIMLoss
from .renderer import render


class LRSchedule(Enum):
    """Learning rate schedule applied over the course of training.

    NONE        — Constant learning rate throughout.
    COSINE      — Cosine annealing from lr down to lr_min over all iterations.
                  Recommended default: allows fast early progress while settling
                  cleanly near the minimum.
    EXPONENTIAL — Multiply lr by lr_decay_gamma each step.
    """

    NONE = "none"
    COSINE = "cosine"
    EXPONENTIAL = "exponential"


@dataclass
class TrainConfig:
    """Hyperparameters for a training run.

    Attributes:
        n_gaussians:     Number of Gaussians to optimize.
        height:          Image height in pixels.
        width:           Image width in pixels.
        n_iterations:    Number of gradient steps.
        lr:              Initial Adam learning rate.
        lr_schedule:     Learning rate schedule. Defaults to COSINE.
        lr_min:          Minimum lr for COSINE schedule.
        lr_decay_gamma:  Multiplicative decay factor for EXPONENTIAL schedule.
        log_every:       Print loss every this many steps. 0 to disable.
        init_level:      How closely the scene is initialised relative to ground truth.
        snapshot_steps:  Steps at which to capture a rendered image. Step 0 and
                         the final step are always captured automatically.
        densify:         Densification config. Pass None to disable.
        device:          Torch device to use.
    """

    n_gaussians: int = 50
    height: int = 128
    width: int = 128
    n_iterations: int = 1000
    lr: float = 1e-2
    lr_schedule: LRSchedule = LRSchedule.COSINE
    lr_min: float = 1e-5
    lr_decay_gamma: float = 0.995
    log_every: int = 100
    init_level: InitLevel = InitLevel.RANDOM
    snapshot_steps: list[int] = field(default_factory=list)
    densify: DensifyConfig | None = field(default_factory=DensifyConfig)
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))


@dataclass
class TrainResult:
    """Output of a completed training run.

    Attributes:
        scene:        The optimized Gaussian2DScene.
        ground_truth: The target that was optimized against.
        losses:       Loss value recorded at each logged step.
        snapshots:    Dict mapping step number to a rendered (3, H, W) tensor.
                      Always contains step 0 and the final step.
    """

    scene: Gaussian2DScene
    ground_truth: GroundTruth
    losses: list[float]
    snapshots: dict[int, torch.Tensor]


def train(
    config: TrainConfig | None = None,
    ground_truth: GroundTruth | None = None,
) -> TrainResult:
    """Optimize a 2D Gaussian scene to match a ground truth image.

    Args:
        config: Training hyperparameters. Uses TrainConfig defaults if None.
        ground_truth: Target scene to optimize against. Generated from config
                      if not provided — useful when comparing multiple runs
                      against the same fixed target.

    Returns:
        TrainResult with the optimized scene, ground truth, loss history,
        and snapshots at requested steps.
    """
    if config is None:
        config = TrainConfig()

    final_step = config.n_iterations - 1
    capture_at = {0, final_step, *config.snapshot_steps}

    if ground_truth is None:
        ground_truth = generate_ground_truth(
            config.n_gaussians, config.height, config.width, device=config.device
        )
    scene = initialize_scene(ground_truth, config.init_level)
    optimizer = torch.optim.Adam(scene.parameters(), lr=config.lr)
    scheduler = _make_scheduler(optimizer, config)
    loss_fn = L1SSIMLoss().to(config.device)

    densify_cfg = config.densify
    densify_state = (
        DensificationState(scene.n_gaussians, config.device)
        if densify_cfg is not None and densify_cfg.enabled
        else None
    )

    losses: list[float] = []
    snapshots: dict[int, torch.Tensor] = {}

    for step in range(config.n_iterations):
        optimizer.zero_grad()
        image = render(scene(), config.height, config.width)
        loss = loss_fn(image, ground_truth.tensor)
        loss.backward()

        # accumulate gradient norms before optimizer clears them
        if densify_state is not None and scene.means.grad is not None:
            densify_state.accumulate(scene.means.grad)

        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        # densification
        if (
            densify_state is not None
            and densify_cfg is not None
            and step > 0
            and step % densify_cfg.every_n_steps == 0
            and scene.n_gaussians < densify_cfg.max_gaussians
        ):
            current_lr = optimizer.param_groups[0]["lr"]
            scene, optimizer, _ = densify(
                scene, optimizer, densify_state, densify_cfg, lr=current_lr
            )
            # set initial_lr so the scheduler can resume from the current position
            for group in optimizer.param_groups:
                group["initial_lr"] = config.lr
            scheduler = _make_scheduler(optimizer, config, last_epoch=step)

        if config.log_every > 0 and step % config.log_every == 0:
            loss_val = loss.item()
            lr_val = optimizer.param_groups[0]["lr"]
            losses.append(loss_val)
            print(f"step {step:4d}  loss {loss_val:.6f}  lr {lr_val:.2e}"
                  f"  n={scene.n_gaussians}")

        if step in capture_at:
            with torch.no_grad():
                snapshots[step] = render(scene(), config.height, config.width).cpu()

    return TrainResult(
        scene=scene,
        ground_truth=ground_truth,
        losses=losses,
        snapshots=snapshots,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _make_scheduler(
    optimizer: torch.optim.Optimizer,
    config: TrainConfig,
    last_epoch: int = -1,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    if config.lr_schedule == LRSchedule.NONE:
        return None
    if config.lr_schedule == LRSchedule.COSINE:
        return lr_sched.CosineAnnealingLR(
            optimizer,
            T_max=config.n_iterations,
            eta_min=config.lr_min,
            last_epoch=last_epoch,
        )
    if config.lr_schedule == LRSchedule.EXPONENTIAL:
        return lr_sched.ExponentialLR(
            optimizer,
            gamma=config.lr_decay_gamma,
            last_epoch=last_epoch,
        )
    raise ValueError(f"Unknown lr_schedule: {config.lr_schedule}")


if __name__ == "__main__":
    train()
