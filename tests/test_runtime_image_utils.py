# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned image helpers match the framework behavior."""

import ast
import base64
import io
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import image_utils as framework

from gptqmodel.models.ports.runtime import (
    ChannelDimension,
    ImageType,
    PILImageResampling,
    concatenate_list,
    get_channel_dimension_axis,
    get_image_size,
    get_image_type,
    infer_channel_dimension_format,
    is_batched,
    is_pil_image,
    is_scaled_image,
    is_valid_image,
    is_valid_list_of_images,
    load_image,
    make_flat_list_of_images,
    make_list_of_images,
    make_nested_list_of_images,
    to_numpy_array,
    valid_images,
    validate_kwargs,
    validate_preprocess_arguments,
)


def _normalize(value):
    if isinstance(value, (list, tuple)):
        return [_normalize(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.tolist()
    return value


def test_image_types_and_predicates_match_the_framework():
    array = np.zeros((3, 8, 8), dtype=np.uint8)
    pil = Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8))
    tensor = torch.zeros(3, 8, 8)
    for value in (array, pil, tensor):
        assert get_image_type(value) == framework.get_image_type(value)
        assert is_valid_image(value) == bool(framework.is_valid_image(value))
        assert is_pil_image(value) == framework.is_pil_image(value)
        assert to_numpy_array(value).tolist() == framework.to_numpy_array(value).tolist()
    assert ImageType.PIL == framework.ImageType.PIL
    assert PILImageResampling.BILINEAR == framework.PILImageResampling.BILINEAR


def test_image_batching_helpers_match_the_framework():
    array = np.zeros((3, 8, 8), dtype=np.uint8)
    pil = Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8))
    cases = (array, [array, array], [pil, pil], [[array], [array]], array[None], pil)
    for value in cases:
        for name, helper in (
            ("make_flat_list_of_images", make_flat_list_of_images),
            ("make_nested_list_of_images", make_nested_list_of_images),
        ):
            ours = _normalize(helper(value))
            theirs = _normalize(getattr(framework, name)(value))
            assert ours == theirs, (name, value)
        try:
            ours = _normalize(make_list_of_images(value))
        except ValueError as error:
            ours = str(error)
        try:
            theirs = _normalize(framework.make_list_of_images(value))
        except ValueError as error:
            theirs = str(error)
        assert ours == theirs


def test_list_and_predicate_helpers_match_the_framework():
    array = np.zeros((3, 8, 8), dtype=np.uint8)
    assert is_batched([array]) == framework.is_batched([array])
    assert is_batched(array) == framework.is_batched(array)
    assert valid_images([array, array]) == framework.valid_images([array, array])
    assert valid_images(array) == framework.valid_images(array)
    assert is_valid_list_of_images([array]) == bool(framework.is_valid_list_of_images([array]))
    assert is_scaled_image(array) == framework.is_scaled_image(array)
    assert np.array_equal(concatenate_list([array, array]), framework.concatenate_list([array, array]))
    assert concatenate_list([[1], [2]]) == framework.concatenate_list([[1], [2]])


def test_image_size_and_channel_dimension_match_the_framework():
    array = np.zeros((3, 8, 6), dtype=np.uint8)
    pil = Image.fromarray(np.zeros((6, 8, 3), dtype=np.uint8))
    assert get_image_size(array) == framework.get_image_size(array)
    assert get_image_size(pil) == framework.get_image_size(pil)
    for image in (array, array.transpose(1, 2, 0)):
        assert infer_channel_dimension_format(image) == framework.infer_channel_dimension_format(image)
        assert get_channel_dimension_axis(image) == framework.get_channel_dimension_axis(image)
    assert ChannelDimension.FIRST == framework.ChannelDimension.FIRST


def test_load_image_from_base64_and_pil(tmp_path):
    pil = Image.fromarray(np.zeros((8, 6, 3), dtype=np.uint8))
    buffer = io.BytesIO()
    pil.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode()
    for value in (pil, f"data:image/png;base64,{encoded}"):
        loaded = load_image(value)
        expected = framework.load_image(value)
        assert loaded.size == expected.size
        assert np.array_equal(np.asarray(loaded), np.asarray(expected))


def test_validate_kwargs_and_preprocess_arguments(caplog):
    validate_kwargs(["a", "b"], ["a", "b"])
    with caplog.at_level("WARNING"):
        validate_kwargs(["a"], ["a", "b"])
    assert "Unused or unrecognized kwargs: b" in caplog.text
    with pytest.raises(ValueError):
        validate_preprocess_arguments(do_rescale=True)
    with pytest.raises(ValueError):
        validate_preprocess_arguments(do_normalize=True, image_mean=[0.0])
    validate_preprocess_arguments(do_rescale=True, rescale_factor=1 / 255, do_resize=True, size={"height": 1}, resample=1)


def test_ports_only_import_size_dict_from_transformers_image_utils():
    offenders = []
    for path in sorted(Path("gptqmodel").rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "transformers.image_utils":
                for alias in node.names:
                    if alias.name != "SizeDict":
                        offenders.append(f"{path}:{node.lineno}:{alias.name}")
    assert offenders == []
