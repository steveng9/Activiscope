# Activiscope

Activiscope is an instrument for looking inside neural networks. The goal is a view you can zoom: from a model's overall architecture, into its modules and layers, down to individual neurons and the values passing through them, while you choose the inputs and step through a forward pass.

The project is at its first step. Today, Activiscope records everything a PyTorch model's modules produce during one forward pass and lets you look up each value by step or by module name. The browser view, path analysis and support for other frameworks come next (see [docs/architecture.md](docs/architecture.md)).

## Install

Activiscope is not on PyPI yet. To install it from source:

```bash
git clone https://github.com/steveng9/Activiscope.git
cd Activiscope
python -m venv .venv && source .venv/bin/activate
pip install -e ".[torch,dev]"
```

The `torch` extra installs PyTorch. The core package needs only NumPy.

## Example

```python
import torch
from torch import nn
import activiscope

model = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 2))
recording = activiscope.record(model, torch.tensor([[0.0, 1.0]]))

print(recording.summary())
# step  name  kind    shape
# 0     0     Linear  (1, 8)
# 1     1     ReLU    (1, 8)
# 2     2     Linear  (1, 2)

recording["1"].output  # the 8 hidden activations, as a NumPy array
```

`examples/two_moons.py` trains a 2→8→8→2 network to separate two interleaved crescents of points, then records one point from each class and counts how many neurons in the last hidden layer each one activates:

```bash
python examples/two_moons.py
```

## UI sketch

`prototypes/ui-sketch/index.html` is a clickable prototype of the planned browser view, built on the two-moons network. Open it in a browser; nothing needs to run. See its [README](prototypes/ui-sketch/README.md).

## How it works

`activiscope.record` looks at the model's class to work out which framework built it, then hands the model to that framework's adapter. The PyTorch adapter attaches a forward hook (a callback PyTorch runs after a module's `forward` returns) to every leaf module, meaning every module with no submodules, such as `nn.Linear` or `nn.ReLU`. It then runs the forward pass and removes the hooks. Each hook copies its module's output into a NumPy array.

The result is a `Recording`: an ordered list of `ActivationRecord`s, one per module call. Because the whole forward pass is stored, stepping forward or backward through it means moving an index, without recomputing anything.

Everything after the adapter works on NumPy arrays and never imports PyTorch. Adding TensorFlow means writing one more adapter.

## Development

```bash
pytest          # run the tests
ruff check .    # lint
ruff format .   # format
```

## License

MIT. See [LICENSE](LICENSE).
