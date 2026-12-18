import numpy as np
import pytest

from activiscope import ActivationRecord, Recording


def make_record(step: int, name: str, kind: str = "Linear") -> ActivationRecord:
    return ActivationRecord(step=step, name=name, kind=kind, output=np.full((1, 3), step))


@pytest.fixture
def recording() -> Recording:
    # "act" runs twice, as a shared activation module would.
    names = ["fc1", "act", "fc2", "act"]
    return Recording(
        inputs=np.zeros((1, 2)),
        outputs=np.ones((1, 3)),
        records=[make_record(step, name) for step, name in enumerate(names)],
    )


def test_behaves_like_a_sequence_of_records(recording):
    assert len(recording) == 4
    assert [r.step for r in recording] == [0, 1, 2, 3]
    assert recording[-1].name == "act"
    assert [r.name for r in recording[1:3]] == ["act", "fc2"]


def test_looks_up_a_record_by_module_name(recording):
    assert recording["fc2"].step == 2
    assert "fc1" in recording
    assert "missing" not in recording


def test_names_lists_each_module_once_in_first_run_order(recording):
    assert recording.names == ("fc1", "act", "fc2")


def test_calls_returns_every_run_of_a_module(recording):
    assert [r.step for r in recording.calls("act")] == [1, 3]


def test_name_lookup_refuses_to_guess_between_repeated_calls(recording):
    with pytest.raises(KeyError, match="ran 2 times"):
        recording["act"]


def test_unknown_name_raises_a_helpful_key_error(recording):
    with pytest.raises(KeyError, match="no module named 'missing'"):
        recording["missing"]


def test_summary_lists_every_call(recording):
    lines = recording.summary().splitlines()
    assert lines[0].split() == ["step", "name", "kind", "shape"]
    assert len(lines) == 1 + len(recording)
