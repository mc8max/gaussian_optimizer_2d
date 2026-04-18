# Full Training Evaluation

Evaluation of the 2D Gaussian optimizer on all four structured ground truth
scenes using the full pipeline: **L1+SSIM loss + cosine LR + adaptive densification**.

Notebook: `notebooks/full_training.ipynb`

---

## Setup

| Parameter | Value |
|---|---|
| Iterations | 10 000 |
| Learning rate | 1e-2 (cosine schedule → 0) |
| Loss | L1 + SSIM (α = 0.15) |
| Init | Random (fully independent of ground truth) |
| Densification | Every 500 steps, max 500 Gaussians |
| Starting Gaussians | 20 |
| Image size | 256 × 256 |
| Seed | 42 |

---

## Results summary

| Scene | Final loss | Total time | ms / step | Steps / s | Final N |
|---|---|---|---|---|---|
| random | 0.000018 | 488 s | 48.8 | 20.5 | 277 |
| grid | 0.000030 | 799 s | 79.9 | 12.5 | 503 |
| rings | 0.042441 | 501 s | 50.1 | 20.0 | 305 |
| stripes | 0.000028 | 533 s | 53.2 | 18.8 | 433 |

Random, grid, and stripes all converge to a final loss below 0.0001.
Rings is a clear outlier — its loss plateaus near 0.042, roughly **1400× higher**
than the best-performing scene.

---

## Per-scene analysis

### Random

The easiest scene for the optimizer. Loss drops sharply in the first 2 000 steps
and converges smoothly to near-zero. Densification is split-dominated throughout:
the scene grows coarser Gaussians early, then splits them into finer ones.
After step 7 000 no more splits occur, signalling that the scene has reached the
resolution needed to represent the target. Final count: 277 Gaussians.

### Grid

The optimizer eventually reconstructs the regular grid well (final loss 0.000030),
but takes **64 % longer** than random (799 s vs 488 s). Two factors drive this:

1. The grid reaches the 500-Gaussian cap at step 5 500, so every step from that
   point pays the maximum per-step compute cost (~125 ms/step vs ~70 ms for random
   at the same stage).
2. The densification pattern shifts from splits to a mix of heavy cloning and
   splitting (up to 19 clones per interval at step 4 500). This indicates that
   many small Gaussians already in the right place need nearby copies to fill in
   sharp color boundaries between grid cells.

### Rings

The hardest scene by a large margin. Loss stalls around **0.042** from step 4 500
onward and never meaningfully improves despite 5 500 more steps. Two structural
properties make the rings scene fundamentally difficult:

- **Dark background / foreground contrast.** The rings are rendered as colored
  arcs on a black background. The optimizer cannot represent pure black regions
  because the renderer uses weighted-average blending — every pixel receives a
  contribution from all nearby Gaussians. There is no mechanism to render
  hard-zero opacity in empty space, so the black gaps between rings and the dark
  center spot cannot be faithfully reconstructed.

- **Thin curved structures.** Each ring arc requires precise alignment of
  rotation and scale. Small errors in rotation cause arc endpoints to bleed into
  adjacent dark regions, which the loss heavily penalises via SSIM's structural
  sensitivity.

The densification log reflects this saturation: after step 4 000 the scene
switches from splits to almost exclusively clones (31–38 clones, 0 splits per
interval), meaning the optimizer is adding more Gaussians at existing locations
rather than refining scale — a sign that it is stuck in a local minimum and
adding coverage without improving structure.

### Stripes

Stripes converge well (final loss 0.000028) and exhibit a distinctive
densification pattern: **splits only, no clones**, throughout the entire run.
This reflects the structure of the scene: the horizontal bands are large
flat Gaussians with high scale, so every densification step finds high-gradient
large-scale candidates to split. The Gaussian count grows continuously from 30
to 433, still splitting at the final step. This suggests the stripe scene could
benefit from more iterations or a higher Gaussian cap to reach full convergence.

---

## Densification behaviour

| Scene | Dominant action | Interpretation |
|---|---|---|
| random | Splits early → quiet after step 7k | Scene resolved; no more refinement needed |
| grid | Splits then heavy cloning | Reaches fine structure; fills boundaries with copies |
| rings | Splits then almost all cloning | Stuck; adding Gaussians near existing ones with no improvement |
| stripes | Splits only throughout | Large-scale structure; continuous subdivision needed |

---

## Timing

Per-step wall time is proportional to the number of active Gaussians, since the
renderer evaluates all N Gaussians at all H × W pixels. The first step of each
run is slower due to Python/module initialisation.

Grid reaches the 500-Gaussian cap earliest (~step 5 500) and spends the last
4 500 steps at ~125 ms/step — more than double the cost of random at the same
stage. The other scenes grow more gradually and never hit the cap.

---

## Limitations and directions

- **Rings / dark regions.** Weighted-average blending cannot produce zero
  intensity at occluded pixels. Alpha-compositing (front-to-back Porter-Duff)
  would allow Gaussians to block background light and is the approach used in
  3D Gaussian Splatting. This is the most impactful open issue.

- **Gaussian cap.** Grid hits 500 Gaussians before convergence. Raising
  `max_gaussians` or tuning the split threshold would allow finer reconstruction
  at the cost of higher per-step compute.

- **Stripes keep splitting.** The scene never stabilises within 10 000 steps.
  Longer training or a coarser densification interval may be needed to let
  the optimizer settle after each growth step.
