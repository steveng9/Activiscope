import pytest

import activiscope
from activiscope.adapters.registry import defined_in


class Parent:
    pass


class Child(Parent):
    pass


def test_defined_in_checks_parent_classes_too():
    # Both classes live in this test module, whose top-level package is "tests" or this file.
    package = Child.__module__.partition(".")[0]
    assert defined_in(package)(Child())
    assert not defined_in("torch")(Child())


def test_unknown_model_types_are_rejected_with_a_clear_error():
    with pytest.raises(activiscope.UnsupportedModelError, match="supported frameworks: PyTorch"):
        activiscope.record(object(), inputs=None)
