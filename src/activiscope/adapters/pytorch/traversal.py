"""Walking the tree of modules inside a PyTorch model."""

from collections.abc import Iterator

from torch import nn


def is_leaf(module: nn.Module) -> bool:
    """Return True if ``module`` has no submodules."""
    return next(module.children(), None) is None


def leaf_modules(model: nn.Module) -> Iterator[tuple[str, nn.Module]]:
    """Yield ``(name, module)`` for every leaf module in ``model``, in registration order.

    Names are dotted paths such as ``"encoder.layers.0"``. A module registered under two names is
    yielded once, under its first name.
    """
    return ((name, module) for name, module in model.named_modules() if is_leaf(module))
