"""The interface every framework adapter implements."""

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from activiscope.core import Recording

ModelT = TypeVar("ModelT")
InputT = TypeVar("InputT")


class ModelAdapter(ABC, Generic[ModelT, InputT]):
    """Wraps one model from one framework and answers Activiscope's questions about it.

    Subclasses do all of their framework-specific work internally and return only core
    structures, so code outside ``activiscope.adapters`` never sees a framework type.

    Args:
        model: The model to wrap.
    """

    def __init__(self, model: ModelT) -> None:
        self._model = model

    @property
    def model(self) -> ModelT:
        """The wrapped model."""
        return self._model

    @abstractmethod
    def record(self, inputs: InputT) -> Recording:
        """Run one forward pass on ``inputs`` and record what every module produced."""
