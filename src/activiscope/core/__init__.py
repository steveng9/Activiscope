"""Framework-independent data structures.

Nothing in this package imports PyTorch, TensorFlow or any other deep-learning framework. Adapters
translate each framework's models into these structures, and everything downstream (analysis,
the server, the browser view) works only with these.
"""

from activiscope.core.activation import ActivationRecord
from activiscope.core.recording import Recording

__all__ = ["ActivationRecord", "Recording"]
