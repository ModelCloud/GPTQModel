# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned processing bases and size helpers match the framework behavior."""

import ast
from pathlib import Path

import numpy as np
import pytest
from transformers import (
    feature_extraction_sequence_utils as framework_sequence,
)
from transformers import (
    feature_extraction_utils as framework_features,
)
from transformers import (
    image_processing_backends as framework_backends,
)
from transformers import (
    image_processing_base as framework_base,
)
from transformers import (
    image_processing_utils as framework_utils,
)
from transformers import image_utils as framework_image_utils
from transformers import processing_utils as framework_processing
from transformers import (
    video_processing_utils as framework_video,
)

from gptqmodel.models.ports import runtime
from gptqmodel.models.ports.runtime import image_processing as ours


def test_seams_preserve_framework_compatibility():
    assert runtime.BatchFeature is not framework_features.BatchFeature
    assert issubclass(runtime.ProcessorMixin, framework_processing.ProcessorMixin)
    assert runtime.ProcessorMixin is not framework_processing.ProcessorMixin
    assert issubclass(runtime.OmniModalProcessorMixin, framework_processing.OmniModalProcessorMixin)
    assert runtime.OmniModalProcessorMixin is not framework_processing.OmniModalProcessorMixin
    assert runtime.BaseImageProcessor is framework_utils.BaseImageProcessor
    assert runtime.ImageProcessingMixin is framework_base.ImageProcessingMixin
    assert runtime.TorchvisionBackend is framework_backends.TorchvisionBackend
    assert runtime.PilBackend is framework_backends.PilBackend
    assert runtime.BaseVideoProcessor is framework_video.BaseVideoProcessor
    assert runtime.FeatureExtractionMixin is not framework_features.FeatureExtractionMixin
    assert runtime.SequenceFeatureExtractor is not framework_sequence.SequenceFeatureExtractor
    assert runtime.SizeDict is framework_image_utils.SizeDict


@pytest.mark.parametrize(
    ("size", "kwargs"),
    (
        (224, {}),
        ((224, 320), {}),
        ((224, 320), {"height_width_order": False}),
        (224, {"default_to_square": False}),
        (224, {"default_to_square": False, "max_size": 1024}),
        (None, {"default_to_square": False, "max_size": 1024}),
        ({"height": 10, "width": 20}, {}),
    ),
)
def test_get_size_dict_matches_the_framework(size, kwargs):
    assert ours.get_size_dict(size, **kwargs) == framework_utils.get_size_dict(size, **kwargs)


def test_size_dict_helpers_match_the_framework():
    for size in ({"height": 10, "width": 20}, {"shortest_edge": 10}, {"bogus": 1}):
        assert ours.is_valid_size_dict(size) == framework_utils.is_valid_size_dict(size)
    for size in (224, (224, 320), None, "bad"):
        try:
            expected = framework_utils.convert_to_size_dict(size)
            expected_error = None
        except ValueError as error:
            expected, expected_error = None, str(error)
        try:
            actual = ours.convert_to_size_dict(size)
            actual_error = None
        except ValueError as error:
            actual, actual_error = None, str(error)
        assert actual == expected
        assert actual_error == expected_error


def test_resolution_helpers_match_the_framework():
    for original, candidates in (
        ((100, 200), [(50, 50), (100, 100), (200, 300)]),
        ((640, 480), [(320, 320), (480, 640)]),
    ):
        assert ours.select_best_resolution(original, candidates) == framework_utils.select_best_resolution(
            original, candidates
        )

    image = np.zeros((3, 16, 20), dtype=np.uint8)
    for target in ((8, 10), (32, 10)):
        assert ours.get_patch_output_size(image, target, "channels_first") == framework_utils.get_patch_output_size(
            image, target, "channels_first"
        )


def test_ports_do_not_import_processing_bases_from_transformers():
    banned = {
        "transformers.image_processing_utils",
        "transformers.image_processing_base",
        "transformers.image_processing_backends",
        "transformers.video_processing_utils",
        "transformers.feature_extraction_utils",
        "transformers.feature_extraction_sequence_utils",
    }
    offenders = []
    for path in sorted(Path("gptqmodel").rglob("*.py")):
        if "gptqmodel/models/ports/runtime/" in path.as_posix():
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module in banned:
                offenders.append(f"{path}:{node.lineno}:{node.module}")
    assert offenders == []
