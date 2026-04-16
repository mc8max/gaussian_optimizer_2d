# Gaussian Blending Modes

When rasterizing a set of 2D Gaussians into an image, multiple Gaussians can
overlap at the same pixel. The blending mode decides how their colors and
opacities are combined into a single pixel value.

---

## The ordering problem

In front-to-back compositing, the final pixel color depends on the order in
which Gaussians are processed. A Gaussian listed earlier occludes those behind
it via the transmittance accumulator, even if all Gaussians have identical
opacity and density at that pixel. In 3D this is resolved by sorting Gaussians
by depth from the camera. In 2D there is no depth, so any ordering is
arbitrary — which raises the question of whether compositing is the right model
at all.

---

## Approach 1: Front-to-back alpha compositing (current)

Each Gaussian is layered on top of the canvas using a running transmittance
that tracks how much "room" is left at each pixel.

```python
for i in range(N):
    contrib = transmittance * alpha[..., i]
    image += contrib.unsqueeze(-1) * colors[i]
    transmittance = transmittance * (1.0 - alpha[..., i])
```

**Pros**
- Models physical occlusion: a foreground Gaussian blocks background ones.
- Standard in volume rendering and 3DGS — well understood behaviour.
- Total accumulated alpha is bounded in [0, 1] by construction; no clamping needed for alpha.

**Cons**
- Order-dependent: swapping two Gaussians produces a different image.
- In 2D there is no depth to justify a canonical ordering — the order is arbitrary.
- The optimizer may exploit ordering rather than learning meaningful parameters.

**Impact on the PyTorch optimizer**

The sequential loop has two consequences for gradient-based optimization:

- *Slow backward pass.* PyTorch builds a computation graph through every loop
  iteration. With N Gaussians, backprop must walk N chained `transmittance`
  multiplications one step at a time — it cannot parallelise across Gaussians.

- *Unequal gradient flow.* `transmittance` at step `i` depends on all
  `alpha[..., 0]` through `alpha[..., i-1]`. The gradient of the loss with
  respect to `alpha[..., 0]` therefore flows back through the entire remaining
  chain (length N), while the gradient for `alpha[..., N-1]` flows back through
  a chain of length 1. Early Gaussians accumulate gradients from every
  subsequent step; late Gaussians receive short, clean gradients. This asymmetry
  can make optimization uneven across Gaussians.

The original 3DGS paper avoids both issues by implementing the rasterizer as a
custom CUDA kernel with an analytic backward pass, bypassing PyTorch autograd
entirely for the compositing loop. For this 2D project the loop is acceptable
for small N but is the main bottleneck if N scales up.

---

## Approach 2: Additive blending

All Gaussian contributions are summed independently and clamped to [0, 1].
No ordering is involved.

```python
image = (alpha.unsqueeze(-1) * colors).sum(dim=2).clamp(0, 1)
```

**Pros**
- Fully order-independent: every Gaussian is treated equally.
- Simple and fast — no sequential loop required, fully vectorised.

**Cons**
- Colors accumulate without bound before clamping; dense overlapping regions
  blow out to white and lose information.
- The clamping is non-differentiable at saturation, which can stall gradients
  in those regions during optimization.

**Impact on the PyTorch optimizer**

- *Equal gradient flow.* Every Gaussian contributes independently — no chain
  dependency. The gradient for each Gaussian passes through a single term,
  so all Gaussians receive equally clean gradients regardless of their index.

- *Blind at saturation.* Where many Gaussians overlap, the pre-clamp sum
  exceeds 1 and the `clamp` kills the gradient entirely. The optimizer goes
  blind in exactly the regions with the most overlap — the opposite of what
  is wanted.

---

## Approach 3: Weighted average

Each Gaussian's color is weighted by its alpha relative to the total alpha at
that pixel, so contributions sum to exactly 1.

```python
weighted = (alpha.unsqueeze(-1) * colors).sum(dim=2)       # (H, W, 3)
total_alpha = alpha.sum(dim=2, keepdim=True).clamp(min=1e-8)
image = (weighted / total_alpha).clamp(0, 1)
```

**Pros**
- Order-independent: every Gaussian is treated symmetrically.
- Output is naturally bounded; no blow-out from accumulation.
- Differentiable everywhere (the clamp on `total_alpha` only guards division by zero).

**Cons**
- Cannot model occlusion: a fully opaque foreground Gaussian does not block
  background ones — they all contribute proportionally.
- In sparse regions where total alpha is near zero the result is undefined and
  falls back to whatever the epsilon clamp produces.
- The normalisation conflates opacity (how much a Gaussian contributes) with
  color weighting, which can produce washed-out results.

**Impact on the PyTorch optimizer**

- *Equal gradient flow.* Fully vectorised with no sequential dependency.
  Every Gaussian's gradient passes through the same normalisation operation,
  so gradient flow is symmetric and equal across all Gaussians regardless of
  index.

- *Differentiable everywhere.* No saturation clamp on the output — gradients
  are well-defined across the entire image. The epsilon guard on `total_alpha`
  only activates in empty regions where no Gaussian is present, so it never
  interferes with meaningful optimization.

---

## Summary

| | Order-dependent | Handles occlusion | Differentiable | Blow-out risk | Equal gradient flow |
|---|---|---|---|---|---|
| Front-to-back | yes | yes | yes | no | no — O(N) for early, O(1) for late |
| Additive | no | no | partial (clamp) | yes | yes — but blind at saturation |
| Weighted average | no | no | yes | no | yes |

For this 2D project, **weighted average** is the most principled choice since
there is no depth to justify occlusion. **Front-to-back compositing** is kept
as the default because it matches the 3DGS convention and makes it easier to
compare behaviour with the 3D case.
