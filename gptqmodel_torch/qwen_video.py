# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepare decoded RGB clips for the standalone Qwen vision and language models."""

import math

import torch

from .checkpoint_metadata import checkpoint_config
from .clip_image import _RESAMPLE_MODES, _normalize_rgb, _resize_rgb, _rgb_normalization
from .model_config import _positive_float, _positive_int
from .qwen_tokenizer import _load_qwen_marker_tokenizer
from .vision_patches import aligned_image_size, frame_patch_rows


_VIDEO_MARKER = "<|video_pad|>"
_VISION_START, _VISION_END = "<|vision_start|>", "<|vision_end|>"
_TIMESTAMPED = {"qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe", "sensenova_loop"}
_MODELS = _TIMESTAMPED | {"qwen2_vl", "qwen2_5_vl"}


def _frame_indices(total, source_fps, count, fps, minimum, maximum, temporal, *, timestamped):
    if count is None and fps is not None:
        ratio = total / source_fps * fps
        limit = min(maximum, total)
        if timestamped:
            count = int(min(max(ratio, minimum), limit))
        else:
            count = int(min(max(ratio, minimum), limit) / temporal) * temporal
    elif count is not None and not timestamped:
        count = round(count / temporal) * temporal
    if count is None:
        if not timestamped:
            return torch.arange(total)
        count = min(max(total, minimum), maximum)
    if count < 1 or (not timestamped and count > total):
        raise ValueError("The requested video sampling count cannot be drawn from the decoded clip")
    if not timestamped:
        return torch.arange(0, total, total / count).long()
    if count == 1:
        return torch.zeros(1, dtype=torch.long)
    uniform = torch.arange(count, dtype=torch.float64) * ((total - 1) / (count - 1))
    uniform[-1] = total - 1
    return uniform.round().long()


def _video_patch_rows(frames, patch, merge, temporal):
    if extra := -frames.size(0) % temporal:
        frames = torch.cat((frames, frames[-1:].expand(extra, -1, -1, -1)))
    frame_groups = frames.unflatten(0, (-1, temporal)).transpose(1, 2).flatten(1, 2)
    return frame_patch_rows(frame_groups, patch, merge)


class QwenVLVideoProcessor:
    """Prepare uint8 RGB frame tensors and replace video markers in one rendered prompt."""

    @classmethod
    def from_checkpoint(cls, directory):
        model = checkpoint_config(directory)
        if model.get("model_type") not in _MODELS or not isinstance(model.get("vision_config"), dict):
            raise ValueError("Expected a supported Qwen-VL or SenseNova Loop vision-language checkpoint")
        config = checkpoint_config(directory, "processor_config.json", optional=True) or {}
        video = config.get("video_processor")
        if video is None:
            video = checkpoint_config(directory, "video_preprocessor_config.json", optional=True)
        if video is None:
            video = checkpoint_config(directory, "preprocessor_config.json")
        tokenizer = _load_qwen_marker_tokenizer(directory, _VIDEO_MARKER, model["video_token_id"])
        return cls(tokenizer, model, video)

    def __init__(self, tokenizer, model, video):
        if not isinstance(video, dict):
            raise ValueError("Expected a video processor configuration object")
        self.tokenizer = tokenizer
        self.video_token_id = model["video_token_id"]
        if tokenizer.encode(_VIDEO_MARKER, add_special_tokens=False) != [self.video_token_id]:
            raise ValueError("Qwen-VL tokenizer and video_token_id disagree")
        self.timestamped = model["model_type"] in _TIMESTAMPED
        self.emit_seconds_per_grid = model["model_type"] == "qwen2_5_vl"
        processor = "Qwen3VLVideoProcessor" if self.timestamped else "Qwen2VLVideoProcessor"
        if video.get("video_processor_type", processor) != processor:
            raise ValueError("Video preprocessing metadata does not match this Qwen model family")
        vision = model["vision_config"]
        self.patch = _positive_int(vision.get("patch_size", 16 if self.timestamped else 14), "patch_size")
        self.merge = _positive_int(vision.get("spatial_merge_size", 2), "spatial_merge_size")
        self.temporal = _positive_int(vision.get("temporal_patch_size", 2), "temporal_patch_size")
        for name, expected in (("patch_size", self.patch), ("merge_size", self.merge), ("temporal_patch_size", self.temporal)):
            if video.get(name, expected) != expected:
                raise ValueError(f"Video processor {name} must match the vision encoder")
        if vision.get("in_channels", vision.get("in_chans", 3)) != 3:
            raise ValueError("Video preprocessing requires an RGB vision encoder")
        self.resize = video.get("do_resize", True)
        self.mode = _RESAMPLE_MODES.get(video.get("resample", 3))
        size = video.get("size") or {}
        if not isinstance(size, dict) or (self.resize and self.mode is None):
            raise ValueError("Invalid Qwen-VL video resize settings")
        default_low = 128 * (32 if self.timestamped else 28)**2
        default_high = (32 if self.timestamped else 28)**2 * 768
        self.min_pixels = _positive_int(video.get("min_pixels", size.get("shortest_edge", default_low)), "min_pixels")
        self.max_pixels = _positive_int(video.get("max_pixels", size.get("longest_edge", default_high)), "max_pixels")
        if self.min_pixels > self.max_pixels:
            raise ValueError("Video minimum pixel budget cannot exceed its maximum")
        self.cap_pixels = video.get("cap_pixels_per_frame") or False
        self.max_video_tokens = _positive_int(video.get("max_video_tokens", 768 if self.timestamped else 128000), "max_video_tokens")
        self.sample = video.get("do_sample_frames", self.timestamped)
        self.min_frames = _positive_int(video.get("min_frames", 4), "min_frames")
        self.max_frames = _positive_int(video.get("max_frames", 768), "max_frames")
        if self.min_frames > self.max_frames:
            raise ValueError("Video minimum frame count cannot exceed its maximum")
        self.fps = video.get("fps", 2 if self.timestamped else None)
        self.count = video.get("num_frames")
        normalize_defaults = {"image_mean": (0.5,) * 3, "image_std": (0.5,) * 3} if self.timestamped else {}
        self.normalization = _rgb_normalization({**normalize_defaults, **video})

    def _resize(self, frames, *, cap, video_tokens):
        count, _, height, width = frames.shape
        block = self.patch * self.merge
        low, high = self.min_pixels, self.max_pixels
        area_multiplier = 1
        if self.timestamped:
            if count < self.temporal:
                raise ValueError("Timestamped video resizing requires at least one complete temporal patch")
            if min(height, width) < block:
                scale = block / min(height, width)
                height, width = int(height * scale), int(width * scale)
            if cap:
                per_frame = max(min(video_tokens * block**2, high // count), int(low * 1.05))
                high = per_frame * count
            area_multiplier = count + -count % self.temporal
        elif cap:
            total = int(video_tokens * block**2 * 0.9)
            high = max(min(high, total * self.temporal // count), int(low * 1.05))
        target = aligned_image_size(height, width, block, low, high, area_multiplier=area_multiplier)
        return _resize_rgb(frames, target, self.mode)

    def _clip(self, frames, source_fps, count, fps, sample, cap, video_tokens):
        if not isinstance(frames, torch.Tensor) or frames.dtype != torch.uint8 or frames.ndim != 4 or frames.size(1) != 3:
            raise ValueError("Expected a uint8 RGB clip in [frames, channels, height, width] order")
        if not frames.size(0) or not min(frames.shape[-2:]):
            raise ValueError("Video frames and spatial dimensions must be nonempty")
        total = frames.size(0)
        indices = (_frame_indices(total, source_fps, count, fps, self.min_frames, self.max_frames, self.temporal,
                                  timestamped=self.timestamped) if sample else torch.arange(total))
        frames = frames.cpu().index_select(0, indices)
        if self.resize:
            frames = self._resize(frames, cap=cap, video_tokens=video_tokens)
        patches, grid = _video_patch_rows(_normalize_rgb(frames, *self.normalization), self.patch, self.merge, self.temporal)
        temporal, height, width = grid
        span = _VIDEO_MARKER * (height * width // self.merge**2)
        if not self.timestamped:
            seconds = self.temporal / (indices.numel() / total * source_fps)
            return patches, grid, span * temporal, seconds
        times = [i / source_fps for i in indices.tolist()]
        times.extend([times[-1]] * (-len(times) % self.temporal))
        replacement = "".join(
            f"<{(times[i] + times[i + self.temporal - 1]) / 2:.1f} seconds>{_VISION_START}{span}{_VISION_END}"
            for i in range(0, len(times), self.temporal)
        )
        return patches, grid, replacement, None

    def __call__(self, text, *, videos=None, source_fps=None, num_frames=None, fps=None, do_sample_frames=None,
                 cap_pixels_per_frame=None, max_video_tokens=None, add_special_tokens=True):
        """Return input IDs, packed video patches, their grid and timing metadata for dispatch."""
        if not isinstance(text, str):
            raise TypeError("Expected one rendered Qwen-VL prompt string")
        if self.timestamped:
            text = text.replace(_VISION_START + _VIDEO_MARKER + _VISION_END, _VIDEO_MARKER)
        segments = text.split(_VIDEO_MARKER)
        clips = videos if isinstance(videos, (list, tuple)) else (() if videos is None else (videos,))
        if len(clips) != len(segments) - 1:
            raise ValueError("Supply one decoded clip per Qwen-VL video marker, in prompt order")
        rates = source_fps if isinstance(source_fps, (list, tuple)) else (source_fps,) * len(clips)
        if len(rates) != len(clips):
            raise ValueError("Supply one source FPS per decoded clip")
        if num_frames is not None and fps is not None:
            raise ValueError("Choose either a frame count or a sampling FPS")
        sample = self.sample if do_sample_frames is None else do_sample_frames
        count = None if fps is not None else (num_frames if num_frames is not None else self.count)
        rate = None if count is not None else (fps if fps is not None else self.fps)
        count = None if count is None else _positive_int(count, "num_frames")
        rate = None if rate is None else _positive_float(rate, "fps")
        cap = self.cap_pixels if cap_pixels_per_frame is None else cap_pixels_per_frame
        video_tokens = self.max_video_tokens if max_video_tokens is None else _positive_int(max_video_tokens, "max_video_tokens")
        result = {}
        expected = 0
        if clips:
            if sample and rate is not None and not self.timestamped and None in rates:
                raise ValueError("Qwen2-VL and Qwen2.5-VL video FPS sampling requires a source FPS")
            values = (self._clip(clip, 24 if original is None else _positive_float(original, "source_fps"),
                                 count, rate, sample, cap, video_tokens) for clip, original in zip(clips, rates, strict=True))
            patches, grids, replacements, seconds = zip(*values, strict=True)
            result["pixel_values_videos"] = patches[0] if len(patches) == 1 else torch.cat(patches)
            result["video_grid_thw"] = torch.tensor(grids, dtype=torch.long)
            if self.emit_seconds_per_grid:
                result["second_per_grid_ts"] = torch.tensor(seconds, dtype=torch.float32)
            expected = sum(math.prod(grid) // self.merge**2 for grid in grids)
            text = "".join(part + replacement for part, replacement in zip(segments[:-1], replacements, strict=True)) + segments[-1]
        tokens = self.tokenizer.encode(text, add_special_tokens=add_special_tokens)
        if tokens.count(self.video_token_id) != expected:
            raise ValueError("The tokenizer must encode each expanded Qwen-VL video marker as one token")
        ids = torch.tensor([tokens], dtype=torch.long)
        return {**result, "input_ids": ids, "attention_mask": torch.ones_like(ids),
                "mm_token_type_ids": (ids == self.video_token_id).long() * 2}
