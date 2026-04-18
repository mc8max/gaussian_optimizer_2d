"""Adaptive densification for Gaussian2DScene.

Mirrors the adaptive density control used in 3D Gaussian Splatting, adapted
for the 2D case.

Rules (triggered every `every_n_steps` steps):
  - High average gradient norm + small scale  →  CLONE
    The Gaussian is in an under-reconstructed region but is already small;
    add a copy nearby to increase coverage.
  - High average gradient norm + large scale  →  SPLIT
    The Gaussian is too coarse; replace it with two smaller children placed
    along its principal axis.
  - Low average gradient norm  →  no action
    The Gaussian is well-placed and does not need densification.
  - Opacity below threshold  →  PRUNE
    The Gaussian has become transparent and contributes nothing to the
    rendered image; it is removed unconditionally before clone/split.

After each densification step the optimizer is rebuilt from scratch.
Adam momentum states are not preserved — this is a known limitation for a 2D
learning project and acceptable given densification happens infrequently.
"""

from dataclasses import dataclass

import torch

from .gaussian2d import Gaussian2DScene


@dataclass
class DensifyConfig:
    """Hyperparameters for adaptive densification.

    Attributes:
        enabled:           Whether densification is active.
        every_n_steps:     Run densification every this many training steps.
        grad_threshold:    Average gradient norm above which a Gaussian is
                           a candidate for clone or split.
        scale_threshold:   Max-scale value separating clone (below) from
                           split (above).
        split_scale_factor: Scale multiplier applied to each split child.
                           Defaults to 1/√2 ≈ 0.707 so the two children
                           together cover roughly the same area as the parent.
        opacity_threshold: Gaussians whose post-activation opacity falls below
                           this value are pruned before clone/split.
        max_gaussians:     Hard cap on total Gaussians. Densification is
                           skipped once this is reached.
    """

    enabled: bool = True
    every_n_steps: int = 100
    grad_threshold: float = 0.002
    scale_threshold: float = 0.05
    split_scale_factor: float = 0.707
    opacity_threshold: float = 0.01
    max_gaussians: int = 500


class DensificationState:
    """Accumulates per-Gaussian gradient norms between densification steps.

    Attributes:
        grad_accum: (N,) running sum of gradient norms since last reset.
        grad_count: Number of steps accumulated so far.
    """

    def __init__(self, n_gaussians: int, device: torch.device) -> None:
        self.grad_accum = torch.zeros(n_gaussians, device=device)
        self.grad_count = 0

    def accumulate(self, means_grad: torch.Tensor) -> None:
        """Add the current step's gradient norms to the accumulator.

        Args:
            means_grad: (N, 2) gradient tensor from scene.means.grad.
        """
        self.grad_accum += means_grad.detach().norm(dim=-1)
        self.grad_count += 1

    @property
    def avg_grad_norm(self) -> torch.Tensor:
        """(N,) average gradient norm per Gaussian."""
        return self.grad_accum / max(self.grad_count, 1)

    def reset(self, n_gaussians: int, device: torch.device) -> None:
        """Reset accumulators, typically called after a densification step."""
        self.grad_accum = torch.zeros(n_gaussians, device=device)
        self.grad_count = 0


def densify(
    scene: Gaussian2DScene,
    optimizer: torch.optim.Adam,
    state: DensificationState,
    config: DensifyConfig,
    lr: float,
) -> tuple[Gaussian2DScene, torch.optim.Adam, int]:
    """Run one densification step: clone under-sampled and split over-sized Gaussians.

    Args:
        scene:     Current scene whose parameters will be grown.
        optimizer: Current Adam optimizer (will be replaced).
        state:     Accumulated gradient state since the last densification.
        config:    Densification hyperparameters.
        lr:        Learning rate for the rebuilt optimizer.

    Returns:
        (new_scene, new_optimizer, n_added) where n_added is the total number
        of Gaussians added (cloned + split children minus split parents).
    """
    device = scene.means.device
    avg_grad = state.avg_grad_norm  # (N,)

    # raw (pre-activation) parameter tensors
    means     = scene.means.detach()      # (N, 2)
    scales    = scene.scales.detach()     # (N, 2)
    rotations = scene.rotations.detach()  # (N, 1)
    opacities = scene.opacities.detach()  # (N, 1)
    colors    = scene.colors.detach()     # (N, 3)

    # --- pruning: remove Gaussians with near-zero opacity ---
    # Use post-activation opacity (sigmoid) to compare against the threshold.
    alive = torch.sigmoid(opacities).squeeze(-1) >= config.opacity_threshold
    n_pruned = int((~alive).sum())
    if n_pruned > 0:
        means, scales, rotations, opacities, colors = (
            means[alive], scales[alive], rotations[alive],
            opacities[alive], colors[alive],
        )
        avg_grad = avg_grad[alive]

    max_scale = torch.abs(scales).max(dim=-1).values  # (N,)
    high_grad = avg_grad > config.grad_threshold

    clone_mask = high_grad & (max_scale <  config.scale_threshold)
    split_mask = high_grad & (max_scale >= config.scale_threshold)

    new_means, new_scales, new_rotations, new_opacities, new_colors = \
        _clone(means, scales, rotations, opacities, colors, clone_mask)

    (split_means, split_scales, split_rotations,
     split_opacities, split_colors) = \
        _split(means, scales, rotations, opacities, colors,
               split_mask, config.split_scale_factor)

    # keep all originals except those that were split (replaced by children)
    keep = ~split_mask
    merged = {
        "means":     torch.cat([means[keep],     new_means,     split_means],     dim=0),
        "scales":    torch.cat([scales[keep],    new_scales,    split_scales],    dim=0),
        "rotations": torch.cat([rotations[keep], new_rotations, split_rotations], dim=0),
        "opacities": torch.cat([opacities[keep], new_opacities, split_opacities], dim=0),
        "colors":    torch.cat([colors[keep],    new_colors,    split_colors],    dim=0),
    }

    # net growth: each clone adds 1, each split adds 1 (2 children - 1 parent)
    n_added = int(clone_mask.sum()) + int(split_mask.sum())

    # collect old Adam state before replacing tensors (state is keyed by tensor id)
    old_params = list(scene.parameters())
    old_adam_state = [optimizer.state.get(p, {}) for p in old_params]

    scene.replace_tensors({k: v.clone() for k, v in merged.items()})

    new_optimizer = torch.optim.Adam(scene.parameters(), lr=lr)
    _transfer_optimizer_state(
        new_optimizer, old_adam_state,
        alive, keep, clone_mask, split_mask,
    )
    state.reset(scene.n_gaussians, device)

    n_cloned = int(clone_mask.sum())
    n_split  = int(split_mask.sum())
    print(f"  [densify] pruned={n_pruned}  cloned={n_cloned}  split={n_split}  "
          f"total={scene.n_gaussians}")

    return scene, new_optimizer, n_cloned + n_split


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _transfer_optimizer_state(
    new_optimizer: torch.optim.Adam,
    old_states: list[dict],
    alive: torch.Tensor,
    keep: torch.Tensor,
    clone_mask: torch.Tensor,
    split_mask: torch.Tensor,
) -> None:
    """Copy Adam moment tensors into the new optimizer, respecting densification.

    Layout of the new parameter tensors after densification:
        [surviving originals | clones | split children (2 per parent)]

    Policy per group:
      - Surviving originals: preserve exp_avg and exp_avg_sq exactly.
      - Clones:              copy parent's moments (same starting point).
      - Split children:      zero moments (new position, fresh accumulation).

    The step counter is copied from the old state so the adaptive lr scale
    (which depends on step count) remains consistent for surviving Gaussians.

    Args:
        new_optimizer: Freshly created Adam with new scene parameters.
        old_states:    List of per-parameter Adam state dicts from the old
                       optimizer, in the same order as scene.parameters().
        alive:         Bool mask (size N) of Gaussians that survived pruning.
                       Applied first to reduce old states from N → M before
                       keep/clone_mask/split_mask (which are M-sized) are used.
        keep:          Bool mask (size M) of surviving original Gaussians.
        clone_mask:    Bool mask (size M) of Gaussians that were cloned.
        split_mask:    Bool mask (size M) of Gaussians that were split.
    """
    for new_param, old_state in zip(new_optimizer.param_groups[0]["params"], old_states):
        if not old_state:
            continue  # parameter had no accumulated state yet

        # prune first: reduce (N, ...) → (M, ...) to match post-prune masks
        exp_avg    = old_state["exp_avg"][alive]     # (M, ...)
        exp_avg_sq = old_state["exp_avg_sq"][alive]  # (M, ...)
        step       = old_state["step"]

        n_split = int(split_mask.sum())

        new_exp_avg = torch.cat([
            exp_avg[keep],                              # surviving originals
            exp_avg[clone_mask],                        # clones — copy parent
            torch.zeros_like(exp_avg[:1]).expand(2 * n_split, *exp_avg.shape[1:]),  # split children
        ], dim=0)

        new_exp_avg_sq = torch.cat([
            exp_avg_sq[keep],
            exp_avg_sq[clone_mask],
            torch.zeros_like(exp_avg_sq[:1]).expand(2 * n_split, *exp_avg_sq.shape[1:]),
        ], dim=0)

        new_optimizer.state[new_param] = {
            "step":        step,
            "exp_avg":     new_exp_avg,
            "exp_avg_sq":  new_exp_avg_sq,
        }


def _clone(
    means: torch.Tensor,
    scales: torch.Tensor,
    rotations: torch.Tensor,
    opacities: torch.Tensor,
    colors: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Return parameter tensors for cloned Gaussians.

    Clones are placed with a small random offset from the parent center.
    """
    if not mask.any():
        device = means.device
        empty = lambda cols: torch.zeros(0, cols, device=device)
        return (empty(2), empty(2), empty(1), empty(1), empty(3))

    offset = torch.randn_like(means[mask]) * torch.abs(scales[mask]) * 0.3
    return (
        means[mask] + offset,
        scales[mask].clone(),
        rotations[mask].clone(),
        opacities[mask].clone(),
        colors[mask].clone(),
    )


def _split(
    means: torch.Tensor,
    scales: torch.Tensor,
    rotations: torch.Tensor,
    opacities: torch.Tensor,
    colors: torch.Tensor,
    mask: torch.Tensor,
    scale_factor: float,
) -> tuple[torch.Tensor, ...]:
    """Return parameter tensors for split Gaussians (2 children per parent).

    Children are placed along the parent's principal axis (the direction of
    its largest scale), separated by one standard deviation each side.
    Their scales are reduced by scale_factor.
    """
    if not mask.any():
        device = means.device
        empty = lambda cols: torch.zeros(0, cols, device=device)
        return (empty(2), empty(2), empty(1), empty(1), empty(3))

    m = means[mask]      # (M, 2)
    s = scales[mask]     # (M, 2)
    r = rotations[mask]  # (M, 1)

    # principal axis: column 0 of the rotation matrix (direction of scale_x)
    cos_r = torch.cos(r)  # (M, 1)
    sin_r = torch.sin(r)  # (M, 1)
    axis = torch.cat([cos_r, sin_r], dim=-1)  # (M, 2)

    # offset along principal axis by one standard deviation
    step = torch.abs(s[:, 0:1]) * axis  # (M, 2)
    child_a = m + step
    child_b = m - step

    new_means     = torch.cat([child_a, child_b], dim=0)                         # (2M, 2)
    new_scales    = torch.cat([s, s], dim=0) * scale_factor                      # (2M, 2)
    new_rotations = torch.cat([r, r], dim=0)                                     # (2M, 1)
    new_opacities = torch.cat([opacities[mask], opacities[mask]], dim=0)         # (2M, 1)
    new_colors    = torch.cat([colors[mask],    colors[mask]],    dim=0)         # (2M, 3)

    return new_means, new_scales, new_rotations, new_opacities, new_colors
