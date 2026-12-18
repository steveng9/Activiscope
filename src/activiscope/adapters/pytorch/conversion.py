"""Converting PyTorch values into the NumPy arrays the core works with."""

import numpy as np
import torch

# NumPy has no bfloat16 type, so these are widened to float32 before converting.
_WIDEN_FOR_NUMPY = {torch.bfloat16: torch.float32}


def to_numpy(value: object) -> np.ndarray:
    """Return an independent NumPy copy of a tensor.

    The copy matters. Without it, the array would share memory with the tensor, and a later
    in-place operation in the same forward pass (such as ``nn.ReLU(inplace=True)``) would
    silently rewrite values already recorded.

    Raises:
        TypeError: If ``value`` is not a tensor. Modules that return tuples or dicts (such as
            ``nn.LSTM``) are not supported yet.
    """
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"expected a torch.Tensor, got {type(value).__qualname__}")
    dtype = _WIDEN_FOR_NUMPY.get(value.dtype, value.dtype)
    return value.detach().to(device="cpu", dtype=dtype, copy=True).numpy()
