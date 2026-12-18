"""Exceptions raised by Activiscope.

Every exception derives from :class:`ActiviscopeError`, so callers can catch all of them at once.
"""


class ActiviscopeError(Exception):
    """Base class for every error Activiscope raises on purpose."""


class UnsupportedModelError(ActiviscopeError, TypeError):
    """Raised when no adapter recognizes the framework a model was built with."""
