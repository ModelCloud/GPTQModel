# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Qwen3-VL video calibration must not re-sample qwen-vl-utils frames (#6203).

``qwen_vl_utils.fetch_video`` samples the clip and returns the video metadata
that carries the real fps/frame indices. ``prepare_dataset`` must request and
forward both, otherwise the Qwen3-VL video processor samples the frames again
with its default ``do_sample_frames=True`` path and assumes 24 fps.
"""

from types import SimpleNamespace

import torch
from torch import nn

from gptqmodel.models.definitions import base_qwen3_vl
from gptqmodel.models.definitions.base_qwen3_vl import BaseQwen3VLGPTQ


class _FakeVideoProcessor:
    """Processor that records the kwargs calibration forwards to it."""

    videos_kwargs = {"return_metadata": True}

    def __init__(self, patch_size=16):
        self.image_processor = SimpleNamespace(patch_size=patch_size)
        self.video_processor = SimpleNamespace(patch_size=patch_size)
        self.calls = []

    def apply_chat_template(self, conversations, **kwargs):
        return "Describe the video."

    def __call__(
        self,
        *,
        text,
        images=None,
        videos=None,
        padding=True,
        return_tensors="pt",
        **kwargs,
    ):
        self.calls.append(
            {
                "text": text,
                "images": images,
                "videos": videos,
                "padding": padding,
                "return_tensors": return_tensors,
                **kwargs,
            }
        )
        return {
            "input_ids": torch.ones((1, 4), dtype=torch.long),
            "pixel_values_videos": torch.zeros((1, 3, 2, 16, 16)),
            "video_grid_thw": torch.tensor([[8, 24, 24]]),
        }


def _make_model(processor):
    model = object.__new__(BaseQwen3VLGPTQ)
    nn.Module.__init__(model)
    model.processor = processor
    return model


def _conversation():
    return [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": "clip.mp4"},
                {"type": "text", "text": "Describe the video."},
            ],
        }
    ]


def _install_fake_fetch_video(monkeypatch):
    calls = []
    video = torch.zeros((16, 3, 64, 64))
    metadata = {
        "fps": 2.0,
        "frames_indices": list(range(16)),
        "total_num_frames": 16,
    }

    def fake_fetch_video(
        ele,
        image_patch_size=14,
        return_video_sample_fps=False,
        return_video_metadata=False,
    ):
        calls.append(
            {
                "ele": ele,
                "image_patch_size": image_patch_size,
                "return_video_sample_fps": return_video_sample_fps,
                "return_video_metadata": return_video_metadata,
            }
        )
        if return_video_metadata:
            return (video, metadata), 2.0
        return video, 2.0

    monkeypatch.setattr(base_qwen3_vl, "_load_fetch_video", lambda: fake_fetch_video)
    return calls, video, metadata


def test_qwen3_vl_prepare_dataset_forwards_video_metadata_and_kwargs(monkeypatch):
    fetch_calls, video, metadata = _install_fake_fetch_video(monkeypatch)
    processor = _FakeVideoProcessor()

    batches = _make_model(processor).prepare_dataset([_conversation()], batch_size=1)

    assert len(batches) == 1
    assert len(processor.calls) == 1
    call = processor.calls[0]
    # The processor must not take its default second sampling pass.
    assert call.get("do_sample_frames") is False
    # Real timestamps come from the metadata qwen-vl-utils already built.
    assert call.get("video_metadata") == [metadata]
    # All 16 frames qwen-vl-utils sampled must reach the processor.
    assert call["videos"] is not None
    assert len(call["videos"]) == 1
    assert torch.equal(call["videos"][0], video)
    # fps is only needed for the legacy qwen2.5-VL path without metadata; with
    # metadata the processor derives the timestamps from frames_indices.
    assert "fps" not in call
    assert fetch_calls == [
        {
            "ele": {"type": "video", "video": "clip.mp4"},
            "image_patch_size": 16,
            "return_video_sample_fps": True,
            "return_video_metadata": True,
        }
    ]


def test_qwen3_vl_prepare_dataset_uses_processor_patch_size_for_video(monkeypatch):
    fetch_calls, _video, _metadata = _install_fake_fetch_video(monkeypatch)

    _make_model(_FakeVideoProcessor(patch_size=16)).prepare_dataset(
        [_conversation()], batch_size=1
    )

    assert [call["image_patch_size"] for call in fetch_calls] == [16]


def test_qwen3_vl_process_vision_info_returns_reference_video_contract(monkeypatch):
    fetch_calls, video, metadata = _install_fake_fetch_video(monkeypatch)

    image_inputs, video_inputs, video_kwargs = BaseQwen3VLGPTQ.process_vision_info(
        [_conversation()],
        return_video_kwargs=True,
        return_video_metadata=True,
        image_patch_size=16,
    )

    assert image_inputs is None
    assert video_kwargs == {"do_sample_frames": False}
    assert fetch_calls[0]["image_patch_size"] == 16
    assert len(video_inputs) == 1
    assert video_inputs[0][0] is video
    assert video_inputs[0][1] == metadata


def test_qwen3_vl_prepare_dataset_keeps_legacy_video_contract(monkeypatch):
    """Processors that do not ask for metadata still receive raw frames."""

    fetch_calls, video, _metadata = _install_fake_fetch_video(monkeypatch)
    processor = _FakeVideoProcessor()
    processor.videos_kwargs = {}

    _make_model(processor).prepare_dataset([_conversation()], batch_size=1)

    assert fetch_calls[0]["return_video_metadata"] is False
    call = processor.calls[0]
    assert len(call["videos"]) == 1
    assert torch.equal(call["videos"][0], video)
    assert "video_metadata" not in call
    assert "do_sample_frames" not in call
