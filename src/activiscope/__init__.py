"""Activiscope: a zoomable instrument for watching what happens inside neural networks.

The main entry point is :func:`record`, which runs one forward pass through a model and returns a
:class:`Recording` of what every module produced::

    import activiscope

    recording = activiscope.record(model, inputs)
    print(recording.summary())
"""

from importlib.metadata import PackageNotFoundError, version

from activiscope.api import record
from activiscope.core import ActivationRecord, Recording
from activiscope.errors import ActiviscopeError, UnsupportedModelError

try:
    __version__ = version("activiscope")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0.0.0"

__all__ = [
    "ActivationRecord",
    "ActiviscopeError",
    "Recording",
    "UnsupportedModelError",
    "__version__",
    "record",
]
