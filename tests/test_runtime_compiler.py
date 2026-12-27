# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned torch-compile helpers used in modeling forward paths."""

import pytest
import torch

from gptqmodel.models.ports.runtime import (
    is_torchdynamo_compiling,
    is_tracing,
    torch_compilable_check,
    torch_int,
)


def test_is_torchdynamo_compiling_is_false_outside_a_graph():
    assert isinstance(is_torchdynamo_compiling(), bool)
    assert is_torchdynamo_compiling() is False


def test_torch_int_returns_a_python_int_in_eager_mode():
    value = torch_int(torch.tensor(7))
    assert type(value) is int
    assert value == 7
    assert torch_int(3.9) == 3


def test_torch_compilable_check_accepts_bool_and_tensor_conditions():
    torch_compilable_check(True, "unused")
    torch_compilable_check(lambda: True, "unused")
    torch_compilable_check(torch.tensor([True, True]), "unused")


def test_torch_compilable_check_raises_with_the_message():
    with pytest.raises(ValueError, match="must be positive"):
        torch_compilable_check(False, "must be positive")
    with pytest.raises(ValueError, match="must be positive"):
        torch_compilable_check(torch.tensor([True, False]), "must be positive")


def test_torch_compilable_check_raises_the_requested_error_type():
    with pytest.raises(AssertionError, match="nope"):
        torch_compilable_check(False, "nope", error_type=AssertionError)


def test_torch_compilable_check_traces_under_torch_compile():
    def forward(x):
        torch_compilable_check(x.sum() > 0, "must be positive")
        return x + 1

    compiled = torch.compile(forward, backend="eager", fullgraph=True)
    assert torch.equal(compiled(torch.ones(3)), torch.full((3,), 2.0))


def test_is_tracing_is_false_outside_a_trace():
    assert is_tracing() is False
    assert is_tracing(torch.ones(2)) is False


def test_is_tracing_detects_fake_tensors():
    from torch._subclasses.fake_tensor import FakeTensorMode

    eager = torch.ones(2)
    with FakeTensorMode():
        fake = torch.ones(2)
        assert is_tracing(fake) is True
    assert is_tracing(eager) is False


def test_is_tracing_matches_the_framework():
    from transformers.utils.import_utils import is_tracing as framework_is_tracing

    eager = torch.ones(2)
    assert is_tracing(eager) == framework_is_tracing(eager)
    assert is_tracing() == framework_is_tracing()
