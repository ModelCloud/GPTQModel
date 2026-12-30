# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""The native capture handed to GPTQ shares read-only tensor storage.

``ModuleLooper`` used to ``copy.deepcopy`` the completed native capture for the
following GPTQ/AWQ processor, duplicating every hidden state, attention mask and
position tensor for the whole replay.  The processors need independent list and
dict containers, but the captured tensor contents are read-only.  These tests
pin the container independence and the single-storage lifetime.
"""

from __future__ import annotations

import copy
import types

import pytest
import torch

from gptqmodel.looper.input_cache import CapturedAttnMasks, InputCache


def _fixture(device="cpu", dtype=torch.float16):
    torch.manual_seed(2026)
    hidden = torch.randn(2, 8, 16, dtype=dtype, device=device)
    # Bitwise edge cases that ``torch.equal`` alone would not pin.
    hidden[0, 0, 0] = float("nan")
    hidden[0, 0, 1] = float("inf")
    hidden[0, 0, 2] = -0.0
    second = hidden.clone()
    mask = torch.zeros(2, 2, 8, 8, dtype=torch.bool, device=device)
    keep = torch.ones(2, 8, dtype=torch.bool, device=device)
    positions = torch.arange(8, device=device, dtype=torch.long).expand(2, 8).clone()
    masks = CapturedAttnMasks()
    masks.capture(mask, keep)
    cache = InputCache(
        layer_inputs=[[hidden], [second]],
        layer_input_kwargs=[
            {"attention_mask": {"nested": [mask]}, "position_ids": positions},
            {"attention_mask": None},
        ],
        position_ids=[positions, None],
        attention_masks=masks,
        branch_first_layer_inputs={
            0: InputCache(
                layer_inputs=[[hidden]],
                layer_input_kwargs=[{"position_ids": positions}],
                position_ids=[positions],
                attention_masks=CapturedAttnMasks(),
            )
        },
    )
    return cache, hidden, second, mask, keep, positions


def _tensor_bytes(tensor):
    return tensor.detach().reshape(-1).contiguous().view(torch.uint8)


def test_consumer_copy_shares_storage_with_independent_containers():
    cache, hidden, second, mask, keep, positions = _fixture()
    replica = cache.copy_for_consumer()

    assert replica is not cache
    assert replica.layer_inputs is not cache.layer_inputs
    assert replica.layer_inputs[0] is not cache.layer_inputs[0]
    assert replica.layer_input_kwargs is not cache.layer_input_kwargs
    assert replica.layer_input_kwargs[0] is not cache.layer_input_kwargs[0]
    assert (
        replica.layer_input_kwargs[0]["attention_mask"]
        is not cache.layer_input_kwargs[0]["attention_mask"]
    )
    assert replica.attention_masks is not cache.attention_masks
    assert replica.branch_first_layer_inputs is not cache.branch_first_layer_inputs
    assert replica.branch_first_layer_inputs[0] is not cache.branch_first_layer_inputs[0]

    # Every tensor is a distinct Python object sharing the source storage.
    pairs = [
        (cache.layer_inputs[0][0], replica.layer_inputs[0][0]),
        (cache.layer_inputs[1][0], replica.layer_inputs[1][0]),
        (cache.position_ids[0], replica.position_ids[0]),
        (
            cache.layer_input_kwargs[0]["attention_mask"]["nested"][0],
            replica.layer_input_kwargs[0]["attention_mask"]["nested"][0],
        ),
        (
            cache.attention_masks[0],
            replica.attention_masks[0],
        ),
        (
            cache.attention_masks.keep_for_batch(cache.attention_masks, 0),
            replica.attention_masks.keep_for_batch(replica.attention_masks, 0),
        ),
        (
            cache.branch_first_layer_inputs[0].layer_inputs[0][0],
            replica.branch_first_layer_inputs[0].layer_inputs[0][0],
        ),
    ]
    for source, alias in pairs:
        assert alias is not source
        assert alias.untyped_storage().data_ptr() == source.untyped_storage().data_ptr()
        assert torch.equal(_tensor_bytes(alias), _tensor_bytes(source))

    # Repeated references in the source keep the same alias inside the copy.
    assert replica.src_inputs[0][0] is replica.layer_inputs[0][0]
    assert replica.layer_input_kwargs[0]["position_ids"] is replica.position_ids[0]
    assert replica.position_ids[0] is not cache.position_ids[0]

    # Replacing a container slot in one stream cannot move the other stream.
    replacement = torch.zeros_like(hidden)
    replica.layer_inputs[0][0] = replacement
    replica.layer_input_kwargs[0]["new"] = object()
    assert cache.layer_inputs[0][0] is hidden
    assert "new" not in cache.layer_input_kwargs[0]
    assert hidden.untyped_storage().data_ptr() != replacement.untyped_storage().data_ptr()


def _storage_bytes(*caches):
    """Unique tensor storage bytes reachable from the supplied caches."""

    seen = {}

    def visit(value):
        if isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            seen[storage.data_ptr()] = storage.nbytes()
        elif isinstance(value, InputCache):
            for field in (
                value.layer_inputs,
                value.layer_input_kwargs,
                value.position_ids,
                value.attention_masks,
                value.src_inputs,
                value.branch_first_layer_inputs,
            ):
                visit(field)
        elif isinstance(value, CapturedAttnMasks):
            for mask, keep in value._entries:
                visit(mask)
                visit(keep)
        elif isinstance(value, dict):
            for key, item in value.items():
                visit(key)
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    for cache in caches:
        visit(cache)
    return sum(seen.values())


def test_consumer_copy_does_not_duplicate_tensor_storage():
    cache, *_ = _fixture()
    source_bytes = _storage_bytes(cache)
    replica = cache.copy_for_consumer()

    assert _storage_bytes(replica) == source_bytes
    assert _storage_bytes(cache, replica) == source_bytes

    # The old deepcopy path allocated a second full capture.  Keep that
    # comparison explicit so a regression that reintroduces it is visible.
    copied = copy.deepcopy(cache)
    assert _storage_bytes(cache, copied) == 2 * source_bytes


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_consumer_copy_preserves_bitwise_values(dtype, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    cache, *_ = _fixture(device=device, dtype=dtype)
    replica = cache.copy_for_consumer()
    for source, alias in zip(
        _walk_tensors(cache),
        _walk_tensors(replica),
    ):
        assert alias.dtype is source.dtype
        assert alias.device == source.device
        assert torch.equal(_tensor_bytes(alias), _tensor_bytes(source))


def _walk_tensors(cache):
    result = []

    def visit(value):
        if isinstance(value, torch.Tensor):
            result.append(value)
        elif isinstance(value, InputCache):
            for field in (
                value.layer_inputs,
                value.layer_input_kwargs,
                value.position_ids,
                value.attention_masks,
                value.src_inputs,
                value.branch_first_layer_inputs,
            ):
                visit(field)
        elif isinstance(value, CapturedAttnMasks):
            for mask, keep in value._entries:
                visit(mask)
                visit(keep)
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    visit(cache)
    return result


def test_consumer_copy_accepts_plain_sequence_metadata():
    cache = InputCache(
        layer_inputs=[[torch.randn(4)]],
        layer_input_kwargs=[{"position_ids": (torch.arange(4), torch.ones(4))}],
        position_ids=[None],
        attention_masks=types.SimpleNamespace(),
    )
    # Unknown non-tensor leaves keep deepcopy behavior rather than failing.
    replica = cache.copy_for_consumer()
    assert replica.layer_inputs[0][0] is not cache.layer_inputs[0][0]
    assert replica.layer_inputs[0][0].untyped_storage().data_ptr() == (
        cache.layer_inputs[0][0].untyped_storage().data_ptr()
    )
    assert isinstance(replica.attention_masks, types.SimpleNamespace)
    assert replica.attention_masks is not cache.attention_masks
