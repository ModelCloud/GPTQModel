# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned image transforms match the framework behavior."""

import ast
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import image_transforms as framework

from gptqmodel.models.ports.runtime import (
    ChannelDimension,
    PaddingMode,
    center_crop,
    center_to_corners_format,
    convert_to_rgb,
    corners_to_center_format,
    divide_to_patches,
    flip_channel_order,
    get_resize_output_image_size,
    get_size_with_aspect_ratio,
    group_images_by_shape,
    id_to_rgb,
    normalize,
    pad,
    reorder_images,
    rescale,
    resize,
    rgb_to_id,
    safe_squeeze,
    split_to_tiles,
    to_channel_dimension_format,
    to_pil_image,
)


def test_channel_dimension_conversion_matches_the_framework():
    image = np.arange(3 * 4 * 5, dtype=np.uint8).reshape(3, 4, 5)
    for target in (ChannelDimension.FIRST, ChannelDimension.LAST):
        ours = to_channel_dimension_format(image, target)
        theirs = framework.to_channel_dimension_format(image, target)
        assert np.array_equal(ours, theirs)
        assert np.array_equal(
            to_channel_dimension_format(ours, ChannelDimension.FIRST),
            framework.to_channel_dimension_format(theirs, ChannelDimension.FIRST),
        )
    tensor = torch.arange(3 * 4 * 5).reshape(3, 4, 5)
    assert torch.equal(
        to_channel_dimension_format(tensor, ChannelDimension.LAST),
        framework.to_channel_dimension_format(tensor, ChannelDimension.LAST),
    )


def test_resize_helpers_match_the_framework():
    image = np.arange(3 * 16 * 20, dtype=np.uint8).reshape(3, 16, 20)
    for size in ((8, 10), (20, 16)):
        assert np.array_equal(resize(image, size), framework.resize(image, size))
    for size in ((8, 10), 12, (12,)):
        assert get_resize_output_image_size(image, size) == framework.get_resize_output_image_size(image, size)
    assert get_size_with_aspect_ratio((16, 20), 8) == framework.get_size_with_aspect_ratio((16, 20), 8)
    assert np.array_equal(rescale(image, 1 / 255), framework.rescale(image, 1 / 255))


def test_to_pil_image_matches_the_framework():
    image = np.arange(3 * 8 * 8, dtype=np.uint8).reshape(3, 8, 8)
    assert np.array_equal(np.asarray(to_pil_image(image)), np.asarray(framework.to_pil_image(image)))
    unit = image.astype(np.float32) / 255.0
    assert np.array_equal(np.asarray(to_pil_image(unit)), np.asarray(framework.to_pil_image(unit)))


def test_pad_and_padding_mode_match_the_framework():
    image = np.arange(3 * 6 * 6, dtype=np.uint8).reshape(3, 6, 6)
    for mode in PaddingMode:
        assert mode.value == getattr(framework.PaddingMode, mode.name).value
        assert np.array_equal(
            pad(image, ((1, 2), (3, 1)), mode=mode),
            framework.pad(image, ((1, 2), (3, 1)), mode=getattr(framework.PaddingMode, mode.name)),
        )
    assert np.array_equal(
        pad(image, 2, constant_values=1),
        framework.pad(image, 2, constant_values=1),
    )


def test_normalize_matches_the_framework():
    image = np.arange(3 * 4 * 5, dtype=np.uint8).reshape(3, 4, 5)
    for data_format in (None, ChannelDimension.LAST):
        for mean, std in ((0.5, 0.5), ([0.1, 0.2, 0.3], [0.4, 0.5, 0.6])):
            ours = normalize(image, mean, std, data_format=data_format)
            theirs = framework.normalize(image, mean, std, data_format=data_format)
            assert np.allclose(ours, theirs)
    channels_last = image.transpose(1, 2, 0)
    assert np.allclose(
        normalize(channels_last, 0.5, 0.5, input_data_format=ChannelDimension.LAST),
        framework.normalize(channels_last, 0.5, 0.5, input_data_format=ChannelDimension.LAST),
    )
    with pytest.raises(TypeError):
        normalize([1, 2, 3], 0.5, 0.5)
    with pytest.raises(ValueError):
        normalize(image, [0.1, 0.2], 0.5)
    with pytest.raises(ValueError):
        normalize(image, 0.5, [0.1, 0.2])


def test_center_crop_matches_the_framework():
    image = np.arange(3 * 8 * 10, dtype=np.uint8).reshape(3, 8, 10)
    for size in ((4, 6), (12, 14)):
        for data_format in (None, ChannelDimension.LAST):
            ours = center_crop(image, size, data_format=data_format)
            theirs = framework.center_crop(image, size, data_format=data_format)
            assert np.array_equal(ours, theirs)
    with pytest.raises(ValueError):
        center_crop(image, (4,))
    with pytest.raises(TypeError):
        center_crop([[1, 2]], (4, 4))


def test_convert_to_rgb_and_flip_channel_order_match_the_framework():
    rgb = Image.fromarray(np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3))
    rgba = Image.fromarray(np.arange(4 * 5 * 4, dtype=np.uint8).reshape(4, 5, 4))
    for image in (rgb, rgba):
        for return_numpy in (False, True):
            ours = convert_to_rgb(image, return_numpy=return_numpy)
            theirs = framework.convert_to_rgb(image, return_numpy=return_numpy)
            if return_numpy:
                assert np.array_equal(ours, theirs)
            else:
                assert np.array_equal(np.asarray(ours), np.asarray(theirs))

    array = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    assert np.array_equal(convert_to_rgb(array, return_numpy=True), framework.convert_to_rgb(array, return_numpy=True))
    gray = np.arange(4 * 5, dtype=np.uint8).reshape(4, 5, 1)
    assert np.array_equal(convert_to_rgb(gray, return_numpy=True), framework.convert_to_rgb(gray, return_numpy=True))
    rgba_array = np.concatenate([array, np.full((4, 5, 1), 128, dtype=np.uint8)], axis=-1)
    assert np.array_equal(
        convert_to_rgb(rgba_array, return_numpy=True), framework.convert_to_rgb(rgba_array, return_numpy=True)
    )

    for data_format in (None, ChannelDimension.LAST, ChannelDimension.FIRST):
        ours = flip_channel_order(array, data_format=data_format)
        theirs = framework.flip_channel_order(array, data_format=data_format)
        assert np.array_equal(ours, theirs)
    first = array.transpose(2, 0, 1)
    assert np.array_equal(
        flip_channel_order(first, input_data_format=ChannelDimension.FIRST),
        framework.flip_channel_order(first, input_data_format=ChannelDimension.FIRST),
    )


def test_bbox_and_panoptic_helpers_match_the_framework():
    bboxes = np.array([[10.0, 20.0, 4.0, 6.0], [1.0, 2.0, 3.0, 4.0]])
    assert np.array_equal(center_to_corners_format(bboxes), framework.center_to_corners_format(bboxes))
    corners = center_to_corners_format(bboxes)
    assert np.array_equal(corners_to_center_format(corners), framework.corners_to_center_format(corners))
    tensor = torch.tensor(bboxes)
    assert torch.equal(center_to_corners_format(tensor), framework.center_to_corners_format(tensor))
    assert torch.equal(corners_to_center_format(torch.tensor(corners)), framework.corners_to_center_format(torch.tensor(corners)))

    color = np.array([10, 20, 30], dtype=np.int32)
    assert rgb_to_id(color) == framework.rgb_to_id(color)
    ids = np.array([[1, 256], [65536, 7]])
    assert np.array_equal(id_to_rgb(ids), framework.id_to_rgb(ids))
    assert id_to_rgb(65537) == framework.id_to_rgb(65537)


def test_safe_squeeze_matches_the_framework():
    array = np.zeros((1, 3, 1))
    for axis in (None, 0, 1, 2):
        ours = safe_squeeze(array, axis=axis)
        theirs = framework.safe_squeeze(array, axis=axis)
        assert ours.shape == theirs.shape
    tensor = torch.zeros(1, 3, 1)
    for axis in (None, 0, 1):
        assert torch.equal(safe_squeeze(tensor, axis=axis), framework.safe_squeeze(tensor, axis=axis))


def test_divide_and_tile_helpers_match_the_framework():
    image = np.arange(3 * 8 * 8, dtype=np.uint8).reshape(3, 8, 8)
    ours = divide_to_patches(image, 4)
    theirs = framework.divide_to_patches(image, 4)
    assert len(ours) == len(theirs)
    for left, right in zip(ours, theirs):
        assert np.array_equal(left, right)

    tensor = torch.arange(2 * 3 * 8 * 8).reshape(2, 3, 8, 8)
    assert torch.equal(split_to_tiles(tensor, 2, 2), framework.split_to_tiles(tensor, 2, 2))


def test_group_and_reorder_images_match_the_framework():
    tensors = [torch.randn(3, 4, 4), torch.randn(3, 4, 4), torch.randn(3, 2, 2)]
    for disable_grouping in (True, False):
        grouped, index = group_images_by_shape(tensors, disable_grouping=disable_grouping)
        expected, expected_index = framework.group_images_by_shape(tensors, disable_grouping=disable_grouping)
        assert grouped.keys() == expected.keys()
        for key in grouped:
            assert torch.equal(grouped[key], expected[key])
        assert index == expected_index
        restored = reorder_images(grouped, index)
        expected_restored = framework.reorder_images(expected, expected_index)
        assert all(torch.equal(a, b) for a, b in zip(restored, expected_restored))

    nested = [[torch.randn(3, 4, 4)], [], [torch.randn(3, 2, 2)]]
    grouped, index = group_images_by_shape(nested, disable_grouping=True, is_nested=True)
    restored = reorder_images(grouped, dict(index), is_nested=True)
    assert [len(row) for row in restored] == [1, 0, 1]
    assert torch.equal(restored[0][0], nested[0][0])
    assert torch.equal(restored[2][0], nested[2][0])


def test_ports_do_not_import_image_transforms_from_transformers():
    offenders = []
    for path in sorted(Path("gptqmodel/models/ports").rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "transformers.image_transforms":
                offenders.append(f"{path}:{node.lineno}")
    assert offenders == []
