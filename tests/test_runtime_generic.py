# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned enums and helpers from ``transformers.utils.generic``."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from transformers.utils.generic import PaddingStrategy as FrameworkPaddingStrategy
from transformers.utils.generic import TensorType as FrameworkTensorType

from gptqmodel.models.ports.runtime import (
    ExplicitEnum,
    PaddingStrategy,
    TensorType,
    is_flash_attention_requested,
    maybe_autocast,
    to_py_obj,
)


def test_tensor_type_matches_the_framework_enum_values():
    assert [(member.name, member.value) for member in TensorType] == [
        (member.name, member.value) for member in FrameworkTensorType
    ]
    registry = FrameworkTensorType._value2member_map_
    for member in TensorType:
        assert registry[member.value] is FrameworkTensorType(member)
        assert member == member.value


def test_padding_strategy_matches_the_framework_enum_values():
    assert [(member.name, member.value) for member in PaddingStrategy] == [
        (member.name, member.value) for member in FrameworkPaddingStrategy
    ]
    for member in PaddingStrategy:
        assert FrameworkPaddingStrategy(member) == member


def test_explicit_enum_reports_the_valid_values():
    class _Colour(ExplicitEnum):
        RED = "red"
        BLUE = "blue"

    with pytest.raises(ValueError, match="green is not a valid _Colour"):
        _Colour("green")
    assert _Colour("red") is _Colour.RED


def test_is_flash_attention_requested_reads_the_config_flag():
    assert is_flash_attention_requested(SimpleNamespace(_attn_implementation="flash_attention_2"))
    assert not is_flash_attention_requested(SimpleNamespace(_attn_implementation="sdpa"))
    assert not is_flash_attention_requested(SimpleNamespace(_attn_implementation=None))


def test_is_flash_attention_requested_accepts_a_direct_name_and_versions():
    assert is_flash_attention_requested(requested_attention_implementation="flash_attention_2")
    assert not is_flash_attention_requested(requested_attention_implementation="eager")
    assert is_flash_attention_requested(requested_attention_implementation="flash_attention_2", version=2)
    assert not is_flash_attention_requested(requested_attention_implementation="flash_attention_2", version=3)
    assert is_flash_attention_requested(requested_attention_implementation="flash_attention_2", version=[1, 3]) is False


def test_is_flash_attention_requested_rejects_ambiguous_input():
    with pytest.raises(ValueError, match="ambiguous"):
        is_flash_attention_requested(SimpleNamespace(_attn_implementation="flash_attention_2"), "flash_attention_2")


def test_maybe_autocast_is_a_no_op_when_disabled():
    with maybe_autocast("cpu", enabled=False):
        assert torch.is_autocast_enabled("cpu") is False


def test_maybe_autocast_enters_autocast_when_enabled():
    with maybe_autocast("cpu", dtype=torch.bfloat16, enabled=True):
        assert torch.is_autocast_enabled("cpu")


def test_maybe_autocast_skips_meta_tensors():
    # ``meta`` is not a valid autocast device, so the helper must return a no-op context.
    assert isinstance(maybe_autocast("meta", enabled=True), nullcontext)


def test_to_py_obj_converts_containers_and_tensors():
    assert to_py_obj(3) == 3
    assert to_py_obj(3.5) == 3.5
    assert to_py_obj((1, 2)) == [1, 2]
    assert to_py_obj({"a": torch.tensor([1, 2])}) == {"a": [1, 2]}
    assert to_py_obj(torch.tensor([[1, 2], [3, 4]])) == [[1, 2], [3, 4]]
    assert to_py_obj("text") == "text"
