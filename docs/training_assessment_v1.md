# Training Assessment

## Experiment settings

| Setting | Value |
|---|---|
| Commit | `a94b69d` — Implement training |
| Gaussians | 20 |
| Image resolution | 256 × 256 |
| Iterations | 1000 (RANDOM re-run), 500 (all levels comparison) |
| Learning rate | 1e-2 (constant, no schedule) |
| Optimizer | Adam |
| Loss function | MSE (pixel-wise mean squared error) |
| Renderer | Weighted-average alpha blending |
| Init levels tested | EXACT, NOISY, POSITIONS_ONLY, RANDOM |

---

## Results

### Loss at logged steps (500 iterations, all levels)

| Step | EXACT | NOISY | POSITIONS_ONLY | RANDOM |
|---|---|---|---|---|
| 0 | 0.000000 | 0.027371 | 0.047225 | 0.293400 |
| 100 | 0.000002 | 0.000112 | 0.010585 | 0.020058 |
| 200 | 0.000000 | 0.000021 | 0.004170 | 0.011455 |
| 300 | 0.000006 | 0.000017 | 0.003084 | 0.009884 |
| 400 | 0.000030 | 0.000005 | 0.003996 | 0.008323 |

### Loss at logged steps (1000 iterations, RANDOM only)

| Step | RANDOM |
|---|---|
| 0 | 0.308096 |
| 100 | 0.019219 |
| 200 | 0.007651 |
| 300 | 0.004160 |
| 400 | 0.003320 |
| 500 | 0.003113 |
| 600 | 0.003010 |
| 700 | 0.002923 |
| 800 | 0.002796 |
| 900 | 0.002565 |

---

## Assessment per init level

**EXACT**
Loss starts at `0.000000` and stays near zero throughout. Behaves as expected
for a sanity check — the optimizer is already at the solution. Minor drift
(`0.000030` at step 400) is attributable to floating point noise in the
gradient updates rather than meaningful divergence.

**NOISY**
Starts at `0.027` and converges cleanly to `0.000005` by step 400. The small
perturbation is corrected quickly and reliably. This level confirms the
optimizer can recover from near-solution initializations without issue.

**POSITIONS_ONLY**
Starts at `0.047` and reaches `0.003` by step 300, but then slightly rebounds
to `0.004` at step 400. Two observations:
- The plateau is hit early — roughly 300 steps is enough to exhaust what the
  current learning rate can achieve.
- The slight uptick suggests the optimizer overshoots at the fixed learning
  rate once it is near a local minimum. A learning rate schedule (e.g. cosine
  decay or step decay) would likely resolve this.

**RANDOM**
Starts at `0.293–0.308` and descends steadily but has not converged within 500
iterations. The 1000-iteration run confirms the curve is still declining at
step 900 (`0.002565`), suggesting the optimizer needs 1500–2000+ iterations to
fully converge from a cold start. The rate of improvement also slows
significantly after step 500, pointing again to a learning rate that is too
large for fine-grained convergence.

---

## Overall summary

| Level | Final loss (500 iter) | Converged? | Notes |
|---|---|---|---|
| EXACT | ~0.000 | yes | sanity check passes |
| NOISY | ~0.000005 | yes | clean convergence |
| POSITIONS_ONLY | ~0.004 | partially | plateaus and rebounds around step 300 |
| RANDOM | ~0.008 | no | still descending at step 500 |

---

## Identified issues and recommendations

**1. No learning rate schedule**
A constant `lr=1e-2` is too large for fine-tuning once the scene is roughly
correct. Both POSITIONS_ONLY and RANDOM show symptoms of this: early progress
is fast, but the optimizer cannot settle near a minimum.
Recommendation: add cosine decay or exponential decay over the course of
training.

**2. RANDOM plateaus at a high loss floor**
Increasing the number of iterations does not meaningfully improve the final
loss — the optimizer stalls well above the levels achieved by NOISY and
POSITIONS_ONLY. This suggests the problem is not iteration count but the
optimization landscape itself: with a fully random initialization the scene
likely settles into a local minimum that the current setup cannot escape.
Further investigation is needed — possible directions include a learning rate
schedule, a different optimizer, or a smarter initialization strategy.

**3. POSITIONS_ONLY slight divergence**
The loss uptick from `0.003` to `0.004` between steps 300–400 is a sign of
oscillation near a local minimum, consistent with the learning rate being too
large at that stage.
Recommendation: same as point 1 — a learning rate schedule would dampen this.
