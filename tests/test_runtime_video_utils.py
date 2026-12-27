# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned video helpers match the framework behavior."""

import ast
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import video_utils as framework

from gptqmodel.models.ports.runtime import (
    ChannelDimension,
    VideoMetadata,
    group_videos_by_shape,
    infer_channel_dimension_format,
    is_batched_video,
    is_valid_video,
    make_batched_metadata,
    make_batched_videos,
    reorder_videos,
)


def test_channel_dimension_matches_the_framework():
    assert ChannelDimension.FIRST == framework.ChannelDimension.FIRST
    assert ChannelDimension.LAST == framework.ChannelDimension.LAST
    for array in (
        np.zeros((3, 8, 8), dtype=np.uint8),
        np.zeros((8, 8, 3), dtype=np.uint8),
        np.zeros((2, 3, 8, 8), dtype=np.uint8),
        np.zeros((2, 8, 8, 3), dtype=np.uint8),
    ):
        assert infer_channel_dimension_format(array) == framework.infer_channel_dimension_format(array)


def test_video_metadata_matches_the_framework():
    ours = VideoMetadata(total_num_frames=10, fps=2.0, frames_indices=[0, 2, 4])
    theirs = framework.VideoMetadata(total_num_frames=10, fps=2.0, frames_indices=[0, 2, 4])
    assert ours.timestamps == theirs.timestamps
    assert ours.sampled_fps == theirs.sampled_fps
    assert list(ours) == list(theirs)
    assert len(ours) == len(theirs)
    ours.update({"fps": 4.0, "unknown": 1})
    theirs.update({"fps": 4.0, "unknown": 1})
    assert ours.fps == theirs.fps == 4.0


def test_group_and_reorder_videos():
    videos = [torch.randn(4, 3, 8, 8), torch.randn(4, 3, 8, 8), torch.randn(2, 3, 4, 4)]
    grouped, index = group_videos_by_shape(videos)
    assert len(grouped) == 2
    assert list(index) == [0, 1, 2]
    restored = reorder_videos(grouped, index)
    for actual, expected in zip(restored, videos):
        assert torch.equal(actual, expected)


def test_make_batched_videos_matches_the_framework():
    tensor_4d = torch.randn(3, 4, 4)
    tensor_5d = torch.randn(2, 3, 4, 4)
    frames = [Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)) for _ in range(3)]
    nested = [frames, frames]
    for value in (tensor_4d, tensor_5d, frames, nested):
        ours = make_batched_videos(value)
        theirs = framework.make_batched_videos(value)
        assert len(ours) == len(theirs)
        for left, right in zip(ours, theirs):
            if isinstance(left, torch.Tensor):
                assert torch.equal(left, right)
            else:
                assert np.array_equal(left, right)


def test_make_batched_metadata_matches_the_framework():
    videos = [torch.zeros(3, 4, 4), torch.zeros(2, 4, 4)]
    for metadata in (
        None,
        {"total_num_frames": 3, "fps": 2.0},
        [{"total_num_frames": 3}, {"total_num_frames": 2}],
        [[{"total_num_frames": 3}], [{"total_num_frames": 2}]],
    ):
        if isinstance(metadata, dict):
            videos = [torch.zeros(3, 4, 4)]
        else:
            videos = [torch.zeros(3, 4, 4), torch.zeros(2, 4, 4)]
        ours = make_batched_metadata(videos, metadata)
        theirs = framework.make_batched_metadata(videos, metadata)
        assert [vars(item) for item in ours] == [vars(item) for item in theirs]

    with pytest.raises(ValueError, match="entries"):
        make_batched_metadata([torch.zeros(3, 4, 4), torch.zeros(2, 4, 4)], [{"total_num_frames": 3}])


def test_valid_video_checks_match_the_framework():
    valid = [torch.zeros(4, 8, 8), torch.zeros(4, 8, 8)]
    batched = torch.zeros(2, 4, 8, 8)
    for value in (valid, batched, torch.zeros(4, 8, 8), np.zeros((4, 8, 8, 3))):
        assert is_valid_video(value) == bool(framework.is_valid_video(value))
        assert is_batched_video(value) == framework.is_batched_video(value)


def test_ports_do_not_import_video_helpers_from_transformers():
    offenders = []
    for path in sorted(Path("gptqmodel/models/ports").rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "transformers.video_utils":
                offenders.append(f"{path}:{node.lineno}")
    assert offenders == []
