"""Adapters translate each deep-learning framework's models into Activiscope's core structures.

Each framework gets its own subpackage (``pytorch`` today; ``tensorflow`` could follow) holding a
:class:`ModelAdapter` subclass. The registry picks the right adapter for a model and imports its
framework only at that moment, so ``import activiscope`` never requires PyTorch or TensorFlow.
"""

from activiscope.adapters.base import ModelAdapter
from activiscope.adapters.registry import adapter_for

__all__ = ["ModelAdapter", "adapter_for"]
