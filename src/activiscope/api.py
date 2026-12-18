"""The functions most users call directly, re-exported from the package root."""

from typing import Any

from activiscope.adapters import adapter_for
from activiscope.core import Recording


def record(model: Any, inputs: Any) -> Recording:
    """Run one forward pass through ``model`` and record what every module produced.

    The framework is detected from the model itself, so the same call works for any model type
    Activiscope supports (currently PyTorch).

    Args:
        model: The model to observe, such as a ``torch.nn.Module``.
        inputs: One batch of inputs, in whatever form the model's forward pass accepts.

    Returns:
        The recording of the forward pass.

    Raises:
        UnsupportedModelError: If no adapter recognizes the model's framework.
    """
    return adapter_for(model).record(inputs)
