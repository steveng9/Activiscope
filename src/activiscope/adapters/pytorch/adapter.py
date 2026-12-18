"""The adapter for ``torch.nn.Module`` models."""

import torch
from torch import nn

from activiscope.adapters.base import ModelAdapter
from activiscope.adapters.pytorch.conversion import to_numpy
from activiscope.adapters.pytorch.recorder import OutputRecorder
from activiscope.adapters.pytorch.traversal import leaf_modules
from activiscope.core import Recording


class TorchAdapter(ModelAdapter[nn.Module, torch.Tensor]):
    """Observes a PyTorch model.

    Recording leaves the model unchanged: it adds no lasting hooks and does not switch between
    training and evaluation mode. Call ``model.eval()`` first if the model has dropout or batch
    normalization and you want the behavior it has at inference time.
    """

    def record(self, inputs: torch.Tensor) -> Recording:
        """Run one forward pass on ``inputs`` and record the output of every leaf module.

        A leaf module is one with no submodules, such as ``nn.Linear`` or ``nn.ReLU``. Containers
        such as ``nn.Sequential`` are skipped, since their outputs repeat their last leaf's.
        Operations written as plain function calls inside ``forward`` (``torch.relu(x)``, ``x + y``)
        are not modules and are not recorded yet.
        """
        with OutputRecorder(leaf_modules(self.model)) as recorder, torch.no_grad():
            outputs = self.model(inputs)
        return Recording(
            inputs=to_numpy(inputs), outputs=to_numpy(outputs), records=recorder.records
        )
