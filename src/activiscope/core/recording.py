"""The record of one complete forward pass."""

from collections.abc import Iterable, Sequence
from typing import overload

import numpy as np

from activiscope.core.activation import ActivationRecord
from activiscope.core.formatting import format_table


class Recording(Sequence[ActivationRecord]):
    """Everything observed during one forward pass, in the order it happened.

    A recording behaves like a read-only list of :class:`ActivationRecord`, indexed by step. It can
    also be indexed by module name::

        recording[0]            # the first module call
        recording["layers.0"]   # the call to the module named "layers.0"
        "layers.0" in recording # True

    Because the forward pass is stored in full, stepping forward or backward through it is only a
    matter of moving an index; nothing is recomputed.

    Args:
        inputs: The batch fed to the model.
        outputs: What the model returned for that batch.
        records: One record per module call, in execution order.
    """

    def __init__(
        self,
        inputs: np.ndarray,
        outputs: np.ndarray,
        records: Iterable[ActivationRecord],
    ) -> None:
        self._inputs = inputs
        self._outputs = outputs
        self._records = tuple(records)
        self._steps_by_name = _index_steps_by_name(self._records)

    @property
    def inputs(self) -> np.ndarray:
        """The batch fed to the model."""
        return self._inputs

    @property
    def outputs(self) -> np.ndarray:
        """What the model returned for the batch."""
        return self._outputs

    @property
    def names(self) -> tuple[str, ...]:
        """Names of the modules that ran, each listed once, in the order they first ran."""
        return tuple(self._steps_by_name)

    def calls(self, name: str) -> tuple[ActivationRecord, ...]:
        """Return every record of the module called ``name``, in execution order.

        Raises:
            KeyError: If no module with that name ran.
        """
        return tuple(self._records[step] for step in self._steps_for(name))

    def summary(self) -> str:
        """Return a table listing each module call with its step, name, kind and output shape."""
        rows = [(r.step, r.name, r.kind, r.shape) for r in self._records]
        return format_table(("step", "name", "kind", "shape"), rows)

    @overload
    def __getitem__(self, key: int) -> ActivationRecord: ...
    @overload
    def __getitem__(self, key: str) -> ActivationRecord: ...
    @overload
    def __getitem__(self, key: slice) -> tuple[ActivationRecord, ...]: ...

    def __getitem__(
        self, key: int | str | slice
    ) -> ActivationRecord | tuple[ActivationRecord, ...]:
        """Look up a record by step, by module name, or a range of records by slice.

        Raises:
            KeyError: If ``key`` names a module that did not run, or one that ran more than once
                (use :meth:`calls` for those).
        """
        if isinstance(key, str):
            return self._only_call(key)
        return self._records[key]

    def __len__(self) -> int:
        return len(self._records)

    def __contains__(self, item: object) -> bool:
        if isinstance(item, str):
            return item in self._steps_by_name
        return item in self._records

    def __repr__(self) -> str:
        return f"Recording({len(self)} module calls, inputs of shape {self._inputs.shape})"

    def _steps_for(self, name: str) -> tuple[int, ...]:
        try:
            return self._steps_by_name[name]
        except KeyError:
            raise KeyError(
                f"no module named {name!r} ran; modules that ran: {self.names}"
            ) from None

    def _only_call(self, name: str) -> ActivationRecord:
        steps = self._steps_for(name)
        if len(steps) > 1:
            raise KeyError(
                f"module {name!r} ran {len(steps)} times (steps {steps}); "
                f"use recording.calls({name!r}) to get all of them"
            )
        return self._records[steps[0]]


def _index_steps_by_name(records: Sequence[ActivationRecord]) -> dict[str, tuple[int, ...]]:
    """Map each module name to the steps at which it ran. Dicts keep first-seen order."""
    steps: dict[str, list[int]] = {}
    for record in records:
        steps.setdefault(record.name, []).append(record.step)
    return {name: tuple(found) for name, found in steps.items()}
