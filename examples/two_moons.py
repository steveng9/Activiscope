"""Train a tiny MLP on a two-class task, then record what happens inside it.

The data is "two moons": two interleaved crescents of 2-D points, one per class. A straight line
cannot separate them, so the network has to bend its decision boundary, which gives the hidden
neurons something to do.

Run from the repository root:

    python examples/two_moons.py
"""

import numpy as np
import torch
from torch import nn

import activiscope


def two_moons(n_per_class: int, noise: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``n_per_class`` noisy points on each of two interleaved half circles."""
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0, np.pi, size=(2, n_per_class))
    upper = np.stack([np.cos(angles[0]), np.sin(angles[0])], axis=1)
    lower = np.stack([1 - np.cos(angles[1]), 0.5 - np.sin(angles[1])], axis=1)
    points = np.concatenate([upper, lower]) + rng.normal(scale=noise, size=(2 * n_per_class, 2))
    labels = np.repeat([0, 1], n_per_class)
    return torch.tensor(points, dtype=torch.float32), torch.tensor(labels)


def build_mlp() -> nn.Module:
    """2 inputs -> 8 hidden -> 8 hidden -> 2 output logits."""
    return nn.Sequential(
        nn.Linear(2, 8),
        nn.ReLU(),
        nn.Linear(8, 8),
        nn.ReLU(),
        nn.Linear(8, 2),
    )


def train(model: nn.Module, points: torch.Tensor, labels: torch.Tensor, epochs: int) -> None:
    """Full-batch training with Adam and cross-entropy loss."""
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss_fn(model(points), labels).backward()
        optimizer.step()


def main() -> None:
    torch.manual_seed(0)
    points, labels = two_moons(n_per_class=200, noise=0.1, seed=0)
    model = build_mlp()
    train(model, points, labels, epochs=300)

    accuracy = (model(points).argmax(dim=1) == labels).float().mean().item()
    print(f"training accuracy: {accuracy:.1%}\n")

    # One point from the middle of each crescent.
    examples = torch.tensor([[0.0, 1.0], [1.0, -0.5]])
    recording = activiscope.record(model.eval(), examples)

    print(recording.summary(), "\n")
    for i, label in enumerate(("upper moon (class 0)", "lower moon (class 1)")):
        hidden = recording["3"].output[i]  # second ReLU: the last hidden layer
        print(f"{label}: {np.count_nonzero(hidden)} of {hidden.size} last-layer neurons active")
        print(f"  logits {recording.outputs[i].round(2)}")


if __name__ == "__main__":
    main()
