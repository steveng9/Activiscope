"""The record of a single module call."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ActivationRecord:
    """What one module produced during one call in a forward pass.

    A module called twice in the same forward pass (for example, one ReLU reused after two
    layers) produces two records with the same ``name`` and different ``step`` values.

    Attributes:
        step: Position of this call in execution order, counting from 0.
        name: Dotted path of the module inside the model, such as ``"layers.0"``.
        kind: Class name of the module, such as ``"Linear"`` or ``"ReLU"``.
        output: The values the module produced, as a NumPy array whose first axis is the batch.
    """

    step: int
    name: str
    kind: str
    output: np.ndarray

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the output, batch axis included."""
        return self.output.shape
