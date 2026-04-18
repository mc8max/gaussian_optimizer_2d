from dataclasses import dataclass, field
from enum import Enum
import time

import torch
import torch.nn as nn
import torch.optim.lr_scheduler as lr_sched

from .densification import DensificationState, DensifyConfig, densify
from .gaussian2d import Gaussian2DScene
from .ground_truth import GroundTruth, generate_ground_truth
from .initializer import InitLevel, initialize_scene
from .loss import L1SSIMLoss
from .renderer import render


class LossType(Enum):
    """Loss function used during training.

    MSE     — Mean squared error. Fast and simple, but treats all pixels
              equally and produces blurry results on ambiguous scenes.
    L1_SSIM — Combined L1 + (1-SSIM) loss following the 3DGS convention
              (alpha=0.15). Captures structural similarity and sharpness.
    """

    MSE     = "mse"
    L1_SSIM = "l1_ssim"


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


def _default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class TrainConfig:
    """Hyperparameters for a training run.

    Attributes:
        n_gaussians:     Number of Gaussians to optimize.
        height:          Image height in pixels.
        width:           Image width in pixels.
        n_iterations:    Number of gradient steps.
        lr:              Initial Adam learning rate.
        loss_type:       Loss function to use. Defaults to L1_SSIM.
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
    loss_type: LossType = LossType.L1_SSIM
    lr_schedule: LRSchedule = LRSchedule.COSINE
    lr_min: float = 1e-5
    lr_decay_gamma: float = 0.995
    log_every: int = 100
    init_level: InitLevel = InitLevel.RANDOM
    snapshot_steps: list[int] = field(default_factory=list)
    densify: DensifyConfig | None = field(default_factory=DensifyConfig)
    device: torch.device = field(default_factory=_default_device)


@dataclass
class TimingStats:
    """Wall-clock timing collected during a training run.

    Attributes:
        total_s:      Total training time in seconds.
        step_times_s: Per-step wall time in seconds (one entry per step).
    """

    total_s: float
    step_times_s: list[float]

    @property
    def mean_ms(self) -> float:
        return (sum(self.step_times_s) / len(self.step_times_s) * 1000) if self.step_times_s else 0.0

    @property
    def min_ms(self) -> float:
        return min(self.step_times_s) * 1000 if self.step_times_s else 0.0

    @property
    def max_ms(self) -> float:
        return max(self.step_times_s) * 1000 if self.step_times_s else 0.0

    @property
    def steps_per_sec(self) -> float:
        return len(self.step_times_s) / self.total_s if self.total_s > 0 else 0.0

    def summary(self) -> str:
        return (
            f"total={self.total_s:.2f}s  "
            f"mean={self.mean_ms:.2f}ms/step  "
            f"min={self.min_ms:.2f}ms  max={self.max_ms:.2f}ms  "
            f"throughput={self.steps_per_sec:.1f} steps/s"
        )


@dataclass
class TrainResult:
    """Output of a completed training run.

    Attributes:
        scene:        The optimized Gaussian2DScene.
        ground_truth: The target that was optimized against.
        losses:       Loss value recorded at each logged step.
        snapshots:    Dict mapping step number to a rendered (3, H, W) tensor.
                      Always contains step 0 and the final step.
        timing:       Wall-clock timing statistics for the run.
    """

    scene: Gaussian2DScene
    ground_truth: GroundTruth
    losses: list[float]
    snapshots: dict[int, torch.Tensor]
    timing: TimingStats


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
    loss_fn = _make_loss(config).to(config.device)
    _render = (
        torch.compile(render, mode="default")
        if hasattr(torch, "compile") and config.device.type == "cuda"
        else render
    )

    densify_cfg = config.densify
    densify_state = (
        DensificationState(scene.n_gaussians, config.device)
        if densify_cfg is not None and densify_cfg.enabled
        else None
    )

    losses: list[float] = []
    snapshots: dict[int, torch.Tensor] = {}
    step_times: list[float] = []
    interval_start = time.perf_counter()
    train_start = interval_start

    for step in range(config.n_iterations):
        step_start = time.perf_counter()

        optimizer.zero_grad()
        image = _render(scene(), config.height, config.width)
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

        step_times.append(time.perf_counter() - step_start)

        if config.log_every > 0 and step % config.log_every == 0:
            loss_val = loss.item()
            lr_val = optimizer.param_groups[0]["lr"]
            losses.append(loss_val)

            interval_steps = step_times[-config.log_every:] if step > 0 else step_times
            interval_elapsed = time.perf_counter() - interval_start
            avg_ms = sum(interval_steps) / len(interval_steps) * 1000
            print(
                f"step {step:4d}  loss {loss_val:.6f}  lr {lr_val:.2e}"
                f"  n={scene.n_gaussians}"
                f"  {avg_ms:.1f}ms/step  {interval_elapsed:.2f}s"
            )
            interval_start = time.perf_counter()

        if step in capture_at:
            with torch.no_grad():
                snapshots[step] = _render(scene(), config.height, config.width).cpu()

    total_s = time.perf_counter() - train_start
    timing = TimingStats(total_s=total_s, step_times_s=step_times)
    print(f"\n[timing] {timing.summary()}")

    return TrainResult(
        scene=scene,
        ground_truth=ground_truth,
        losses=losses,
        snapshots=snapshots,
        timing=timing,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _make_loss(config: TrainConfig) -> nn.Module:
    if config.loss_type == LossType.MSE:
        return nn.MSELoss()
    if config.loss_type == LossType.L1_SSIM:
        return L1SSIMLoss()
    raise ValueError(f"Unknown loss_type: {config.loss_type}")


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
