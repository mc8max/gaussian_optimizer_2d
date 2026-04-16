# gaussian-optimizer-2d

A minimal PyTorch project for optimizing a 2D Gaussian scene against a
procedurally generated ground truth. Built as a learning tool to understand
differentiable rendering and gradient-based scene optimization before stepping
into full 3D Gaussian Splatting.

## Features

- **2D Gaussian scene model** — learnable parameters per Gaussian: position,
  scale, rotation, opacity, and color.
- **Differentiable renderer** — rasterizes Gaussians onto a pixel grid using
  weighted-average alpha blending; fully vectorised, no sequential loop.
- **Ground truth generator** — renders a fixed random scene and exposes it as
  both a training tensor and a saveable PIL image.
- **Initializer with difficulty levels** — initialize the scene at four levels
  relative to the ground truth, from trivial (`EXACT`) to hard (`RANDOM`),
  to stress-test optimizer convergence from different starting points.
- **Training loop** — Adam optimizer with configurable hyperparameters,
  loss logging, and mid-run image snapshots.
- **Notebooks** — interactive demos for ground truth generation and training
  visualization across all init levels.

## Project structure

```
gaussian_optimizer_2d/
├── src/
│   └── gaussian_optimizer_2d/
│       ├── gaussian2d.py     # Learnable Gaussian2DScene (nn.Module)
│       ├── ground_truth.py   # GroundTruth dataclass + generator
│       ├── initializer.py    # InitLevel enum + initialize_scene()
│       ├── renderer.py       # render() — weighted-average rasterizer
│       └── train.py          # TrainConfig, TrainResult, train()
├── notebooks/
│   ├── ground_truth_demo.ipynb   # Generate and display a ground truth scene
│   └── training_demo.ipynb       # Train all init levels, compare results
├── tests/
├── docs/
│   └── rendering_blending_modes.md  # Analysis of blending approaches
├── pyproject.toml
└── Makefile
```

## Setup

```bash
make install
```

For notebooks, install dev dependencies:

```bash
uv sync --extra dev
```

## Usage

**Run training from the command line:**

```bash
make run
```

**Use the API:**

```python
from src.gaussian_optimizer_2d.train import train, TrainConfig
from src.gaussian_optimizer_2d.initializer import InitLevel

result = train(TrainConfig(
    n_gaussians=20,
    height=256,
    width=256,
    n_iterations=500,
    init_level=InitLevel.RANDOM,
))
result.ground_truth.save("ground_truth.png")
```

**Open a notebook:**

```bash
uv run jupyter notebook notebooks/training_demo.ipynb
```

## Init levels

| Level | Description |
|---|---|
| `EXACT` | Copy ground truth params — loss ≈ 0 from step 0 |
| `NOISY` | Perturb true params with small noise |
| `POSITIONS_ONLY` | True Gaussian centers, random appearance |
| `RANDOM` | Fully random, independent of ground truth |
