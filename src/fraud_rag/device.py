"""Chooses between GPU and CPU."""

import torch


def resolve_device(setting: str) -> str:
    if setting != "auto":
        return setting
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_dtype(device: str) -> torch.dtype:
    """Half precision saves GPU memory; CPUs are faster with full precision."""
    return torch.float16 if device.startswith("cuda") else torch.float32
