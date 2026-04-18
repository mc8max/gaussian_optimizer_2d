import torch


def resolve_device(device: torch.device | None = None) -> torch.device:
    """Return `device` if given, otherwise auto-select CUDA → MPS → CPU."""
    if device is not None:
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
