"""Choosing the adapter for a model.

To support a new framework, write its adapter subpackage and add one :class:`AdapterEntry` to
``_ENTRIES``. Nothing else in Activiscope needs to change.
"""

from collections.abc import Callable
from dataclasses import dataclass

from activiscope.adapters.base import ModelAdapter
from activiscope.errors import UnsupportedModelError


@dataclass(frozen=True)
class AdapterEntry:
    """How to recognize one framework's models, and how to load its adapter.

    Attributes:
        framework: Human-readable framework name, used in error messages.
        recognizes: Returns True for models built with this framework. It must not import the
            framework, so that checking a model never pulls in a framework the user lacks.
        load: Imports and returns the adapter class. Called only once a model is recognized.
    """

    framework: str
    recognizes: Callable[[object], bool]
    load: Callable[[], type[ModelAdapter]]


def defined_in(*packages: str) -> Callable[[object], bool]:
    """Build a predicate that recognizes models whose classes come from the given packages.

    The predicate is True when the model's class, or any class it inherits from, was defined
    inside one of the given top-level packages.

    A user's ``class MyNet(torch.nn.Module)`` lives in the user's own module, but its parent
    ``Module`` lives in ``torch``, so ``defined_in("torch")`` recognizes it.
    """
    return lambda model: any(
        cls.__module__.partition(".")[0] in packages for cls in type(model).__mro__
    )


def _load_torch_adapter() -> type[ModelAdapter]:
    from activiscope.adapters.pytorch import TorchAdapter

    return TorchAdapter


_ENTRIES: tuple[AdapterEntry, ...] = (
    AdapterEntry("PyTorch", recognizes=defined_in("torch"), load=_load_torch_adapter),
)


def adapter_for(model: object) -> ModelAdapter:
    """Return an adapter wrapping ``model``, chosen by the framework the model was built with.

    Raises:
        UnsupportedModelError: If no registered adapter recognizes the model.
    """
    entry = next((entry for entry in _ENTRIES if entry.recognizes(model)), None)
    if entry is None:
        supported = ", ".join(entry.framework for entry in _ENTRIES)
        raise UnsupportedModelError(
            f"cannot observe a {type(model).__qualname__}; supported frameworks: {supported}"
        )
    return entry.load()(model)
