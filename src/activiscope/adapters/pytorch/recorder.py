"""Capturing module outputs with PyTorch forward hooks."""

from collections.abc import Iterable
from types import TracebackType

import torch
from torch import nn
from torch.utils.hooks import RemovableHandle

from activiscope.adapters.pytorch.conversion import to_numpy
from activiscope.core import ActivationRecord


class OutputRecorder:
    """Attaches a forward hook to each given module and records every output it produces.

    A forward hook is a function PyTorch calls right after a module's ``forward`` returns. Use the
    recorder as a context manager, so the hooks are removed when the block ends, even if the
    forward pass raises::

        with OutputRecorder(leaf_modules(model)) as recorder:
            model(inputs)
        recorder.records  # one ActivationRecord per module call

    Args:
        modules: ``(name, module)`` pairs to observe.
    """

    def __init__(self, modules: Iterable[tuple[str, nn.Module]]) -> None:
        self._modules = tuple(modules)
        self._handles: list[RemovableHandle] = []
        self._records: list[ActivationRecord] = []

    @property
    def records(self) -> tuple[ActivationRecord, ...]:
        """The records captured so far, in execution order."""
        return tuple(self._records)

    def __enter__(self) -> "OutputRecorder":
        self._handles = [
            module.register_forward_hook(
                lambda module, _inputs, output, name=name: self._capture(name, module, output)
            )
            for name, module in self._modules
        ]
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _capture(self, name: str, module: nn.Module, output: torch.Tensor) -> None:
        self._records.append(
            ActivationRecord(
                step=len(self._records),
                name=name,
                kind=type(module).__name__,
                output=to_numpy(output),
            )
        )
