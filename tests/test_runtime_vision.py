# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned vision precompute helpers match the framework bit-for-bit."""

import pytest
import torch
import transformers.vision_utils as framework

from gptqmodel.models.ports.runtime import vision


GRIDS = torch.tensor([[1, 4, 6], [2, 2, 2]])
LARGE_GRID = torch.tensor([[1, 8, 8]])


@pytest.mark.parametrize("merge_temporal", [False, True])
def test_cu_seqlens_matches(merge_temporal):
    expected = framework.get_vision_cu_seqlens(GRIDS, merge_temporal=merge_temporal)
    actual = vision.get_vision_cu_seqlens(GRIDS, merge_temporal=merge_temporal)
    assert torch.equal(actual, expected)
    assert actual.dtype == expected.dtype


@pytest.mark.parametrize("include_temporal", [False, True])
@pytest.mark.parametrize("merge_size", [1, 2])
def test_position_ids_match(include_temporal, merge_size):
    expected = framework.get_vision_position_ids(GRIDS, merge_size, include_temporal=include_temporal)
    actual = vision.get_vision_position_ids(GRIDS, merge_size, include_temporal=include_temporal)
    assert torch.equal(actual, expected)


def test_position_ids_accept_a_per_image_merge_size():
    merge_sizes = torch.tensor([2, 1])
    expected = framework.get_vision_position_ids(GRIDS, merge_sizes)
    actual = vision.get_vision_position_ids(GRIDS, merge_sizes)
    assert torch.equal(actual, expected)


def test_window_index_matches():
    expected = framework.get_vision_window_index(GRIDS, 2, 4, 2)
    actual = vision.get_vision_window_index(GRIDS, 2, 4, 2)
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])
    assert actual[1].dtype == expected[1].dtype


@pytest.mark.parametrize("mode", ["bilinear", "bicubic"])
@pytest.mark.parametrize("align_corners", [False, True])
@pytest.mark.parametrize("padding", ["border", "zeros"])
@pytest.mark.parametrize("merge_size", [1, 2])
def test_interpolation_indices_and_weights_match(mode, align_corners, padding, merge_size):
    expected = framework.get_vision_interpolation_indices_and_weights(
        LARGE_GRID, 12, mode=mode, align_corners=align_corners, spatial_merge_size=merge_size, padding=padding
    )
    actual = vision.get_vision_interpolation_indices_and_weights(
        LARGE_GRID, 12, mode=mode, align_corners=align_corners, spatial_merge_size=merge_size, padding=padding
    )
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])


def test_interpolation_rejects_an_unknown_mode():
    with pytest.raises(ValueError, match="Unsupported interpolation mode"):
        vision.get_vision_interpolation_indices_and_weights(LARGE_GRID, 12, mode="nearest")


def test_nearest_position_ids_and_merged_shape_match():
    sizes = torch.tensor([[3, 5], [2, 2]])
    assert torch.equal(
        vision.get_vision_nearest_position_ids(sizes, 8),
        framework.get_vision_nearest_position_ids(sizes, 8),
    )
    target = torch.tensor([[16, 24]])
    assert vision.get_vision_merged_shape(target, (2, 2)) == framework.get_vision_merged_shape(target, (2, 2))


class _FlashConfig:
    _attn_implementation = "flash_attention_2"


class _SdpaConfig:
    _attn_implementation = "sdpa"


def test_max_seqlen_matches_the_framework():
    cu_seqlens = vision.get_vision_cu_seqlens(GRIDS)
    assert vision.get_max_seqlen(cu_seqlens, _FlashConfig()) == framework.get_max_seqlen(
        cu_seqlens, _FlashConfig()
    )
    assert vision.get_max_seqlen(cu_seqlens, _SdpaConfig()) is None
    assert framework.get_max_seqlen(cu_seqlens, _SdpaConfig()) is None


def test_attention_seqlens_match():
    expected = framework.get_vision_attention_seqlens(GRIDS, _SdpaConfig())
    actual = vision.get_vision_attention_seqlens(GRIDS, _SdpaConfig())
    assert torch.equal(actual[0], expected[0])
    assert actual[1] == expected[1]


def test_precomputed_kwargs_are_popped_like_the_framework():
    sentinel = torch.zeros(3, dtype=torch.long)
    for kwargs in ({"position_ids": sentinel}, {"cu_seqlens": sentinel}, {"max_seqlen": 7}):
        package_kwargs, framework_kwargs = dict(kwargs), dict(kwargs)
        if "position_ids" in kwargs:
            assert torch.equal(
                vision.get_vision_position_ids(GRIDS, 2, kwargs=package_kwargs),
                framework.get_vision_position_ids(GRIDS, 2, kwargs=framework_kwargs),
            )
        elif "cu_seqlens" in kwargs:
            assert torch.equal(
                vision.get_vision_cu_seqlens(GRIDS, kwargs=package_kwargs),
                framework.get_vision_cu_seqlens(GRIDS, kwargs=framework_kwargs),
            )
        else:
            assert vision.get_max_seqlen(sentinel, _SdpaConfig(), kwargs=package_kwargs) == 7
            assert framework.get_max_seqlen(sentinel, _SdpaConfig(), kwargs=framework_kwargs) == 7
        assert package_kwargs == framework_kwargs


def test_precomputed_interpolation_tensors_are_returned_untouched():
    indices = torch.arange(4).reshape(2, 2)
    weights = torch.ones(2, 2)
    kwargs = {"interp_indices": indices, "interp_weights": weights}
    assert vision.get_vision_interpolation_indices_and_weights(LARGE_GRID, 12, kwargs=kwargs) == (
        indices,
        weights,
    )
    assert kwargs == {}
