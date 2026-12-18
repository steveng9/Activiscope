import numpy as np
import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

import activiscope  # noqa: E402
from activiscope.adapters.pytorch import TorchAdapter  # noqa: E402


@pytest.fixture
def mlp() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(2, 4), nn.ReLU(), nn.Linear(4, 3))


@pytest.fixture
def inputs() -> torch.Tensor:
    return torch.tensor([[1.0, -2.0], [0.5, 0.25]])


def test_record_chooses_the_torch_adapter(mlp, inputs):
    recording = activiscope.record(mlp, inputs)
    assert recording.names == ("0", "1", "2")
    assert [r.kind for r in recording] == ["Linear", "ReLU", "Linear"]


def test_recorded_values_match_a_manual_forward_pass(mlp, inputs):
    recording = TorchAdapter(mlp).record(inputs)
    with torch.no_grad():
        hidden = mlp[0](inputs)
        expected = [hidden, hidden.relu(), mlp[2](hidden.relu())]
    for record, tensor in zip(recording, expected, strict=True):
        np.testing.assert_allclose(record.output, tensor.numpy(), rtol=1e-6)
    np.testing.assert_array_equal(recording.inputs, inputs.numpy())
    np.testing.assert_array_equal(recording.outputs, recording[-1].output)


def test_hooks_are_removed_after_recording(mlp, inputs):
    activiscope.record(mlp, inputs)
    assert all(not module._forward_hooks for module in mlp.modules())


def test_hooks_are_removed_even_when_the_forward_pass_fails(mlp):
    with pytest.raises(RuntimeError):
        activiscope.record(mlp, torch.zeros(1, 5))  # wrong input width
    assert all(not module._forward_hooks for module in mlp.modules())


def test_a_reused_module_is_recorded_once_per_call(inputs):
    class SharedActivation(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1, self.fc2, self.act = nn.Linear(2, 4), nn.Linear(4, 4), nn.ReLU()

        def forward(self, x):
            return self.act(self.fc2(self.act(self.fc1(x))))

    recording = activiscope.record(SharedActivation(), inputs)
    assert [r.name for r in recording] == ["fc1", "act", "fc2", "act"]
    assert [r.step for r in recording.calls("act")] == [1, 3]


def test_in_place_operations_do_not_rewrite_earlier_records(inputs):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(2, 4), nn.ReLU(inplace=True))
    recording = activiscope.record(model, inputs)
    pre_activation = recording["0"].output
    assert (pre_activation < 0).any(), "fixture should produce some negative pre-activations"
    np.testing.assert_array_equal(recording["1"].output, np.maximum(pre_activation, 0))
