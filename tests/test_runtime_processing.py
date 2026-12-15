# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned processor kwargs and validators match the framework behavior."""

import ast
from pathlib import Path

import pytest
from transformers import processing_utils as framework
from transformers.utils import type_validators as framework_validators

from gptqmodel.models.ports.runtime import (
    _UNMARKED,
    AudioKwargs,
    ImagesKwargs,
    MultiModalData,
    OmniModalProcessingKwargs,
    ProcessingKwargs,
    TextKwargs,
    VideosKwargs,
)
from gptqmodel.models.ports.runtime import type_validators as ours_validators


def test_processor_kwargs_annotations_match_the_framework():
    pairs = (
        (TextKwargs, framework.TextKwargs),
        (ImagesKwargs, framework.ImagesKwargs),
        (VideosKwargs, framework.VideosKwargs),
        (AudioKwargs, framework.AudioKwargs),
        (ProcessingKwargs, framework.ProcessingKwargs),
        (OmniModalProcessingKwargs, framework.OmniModalProcessingKwargs),
    )
    for ours, theirs in pairs:
        assert list(ours.__annotations__) == list(theirs.__annotations__)
        assert set(ours.__required_keys__) == set(theirs.__required_keys__)
        assert set(ours.__optional_keys__) == set(theirs.__optional_keys__)
    assert ProcessingKwargs._defaults == framework.ProcessingKwargs._defaults == {}
    assert _UNMARKED == framework._UNMARKED


def test_multimodal_data_matches_the_framework():
    for kwargs in (
        {},
        {"num_image_tokens": [2, 3]},
        {"num_image_tokens": [2], "num_video_tokens": [4], "num_audio_tokens": [1], "num_image_patches": [5]},
    ):
        ours = MultiModalData(**kwargs)
        theirs = framework.MultiModalData(**kwargs)
        assert vars(ours) == vars(theirs)
        for key in kwargs:
            assert (key in ours) == (key in theirs)
            assert ours[key] == theirs[key]


@pytest.mark.parametrize(
    ("name", "values"),
    (
        ("positive_any_number", [None, 0, 1, 2.5, -1, "x"]),
        ("positive_int", [None, 0, 1, -1, 1.5, "x"]),
        ("padding_validator", [None, True, False, "longest", "max_length", "do_not_pad", "bogus", 1]),
        (
            "truncation_validator",
            [None, True, False, "only_first", "only_second", "longest_first", "do_not_truncate", "bogus", 1],
        ),
        ("image_size_validator", [None, 10, {"height": 1, "width": 2}, {"bogus": 1}]),
        ("device_validator", [None, "cpu", "cuda:0", "bogus", -1, 0, 1.5]),
        ("resampling_validator", [None, 0, 5, 6, -1, "bilinear"]),
        ("tensor_type_validator", [None, "pt", "np", "mlx", "tf"]),
        ("video_metadata_validator", [None, {"fps": 2.0}, {"bogus": 1}]),
    ),
)
def test_validators_match_the_framework(name, values):
    ours = getattr(ours_validators, name)
    theirs = getattr(framework_validators, name)
    for value in values:
        try:
            ours(value)
            ours_error = None
        except ValueError as error:
            ours_error = str(error)
        try:
            theirs(value)
            theirs_error = None
        except ValueError as error:
            theirs_error = str(error)
        assert ours_error == theirs_error, (name, value)


def test_ports_only_import_processors_from_transformers_processing_utils():
    allowed = {"ProcessorMixin", "BatchFeature", "OmniModalProcessorMixin"}
    offenders = []
    for path in sorted(Path("gptqmodel").rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "transformers.processing_utils":
                for alias in node.names:
                    if alias.name not in allowed:
                        offenders.append(f"{path}:{node.lineno}:{alias.name}")
    assert offenders == []
