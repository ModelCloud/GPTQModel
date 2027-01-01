# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Pack visual patches and expand media slots before Tokenicer encodes the prompt."""

import torch

from ..native.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor, smart_resize
from ..native.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor, Qwen2VLVideoProcessorInitKwargs
from ..runtime import BatchFeature, MultiModalData, ProcessorMixin
from ..runtime.image_utils import SizeDict


class VideoLlama3ImageProcessor(Qwen2VLImageProcessor):
    image_mean = (0.5, 0.5, 0.5)
    image_std = (0.5, 0.5, 0.5)
    size = {"shortest_edge": 56**2, "longest_edge": 28**2 * 1280}
    temporal_patch_size = 1
    merge_size = 1
    model_input_names = ["pixel_values", "image_grid_thw", "image_merge_sizes"]

    def _preprocess(self, images, merge_size, return_tensors=None, **kwargs):
        result = super()._preprocess(images, merge_size=merge_size, return_tensors=None, **kwargs)
        result["image_merge_sizes"] = torch.full_like(result["image_grid_thw"][:, 0], merge_size)
        return BatchFeature(result, tensor_type=return_tensors)


class VideoLlama3VideoKwargs(Qwen2VLVideoProcessorInitKwargs, total=False):
    use_token_compression: bool


class VideoLlama3VideoProcessor(Qwen2VLVideoProcessor):
    image_mean = (0.5, 0.5, 0.5)
    image_std = (0.5, 0.5, 0.5)
    temporal_patch_size = 1
    max_frames = 180
    cap_pixels_per_frame = False
    use_token_compression = True
    return_metadata = True
    model_input_names = ["pixel_values_videos", "video_grid_thw", "video_merge_sizes", "video_compression_mask"]
    valid_kwargs = VideoLlama3VideoKwargs

    @staticmethod
    def _frame_size(size, frames):
        return SizeDict(shortest_edge=size.shortest_edge, longest_edge=size.longest_edge // frames)

    def resize(self, videos, size, resample, factor, **kwargs):
        return super().resize(
            videos, self._frame_size(size, videos.shape[1]), resample, factor, cap_pixels_per_frame=False,
        )

    def _preprocess(self, videos, merge_size, use_token_compression=True, return_tensors=None, **kwargs):
        result = super()._preprocess(videos, merge_size=merge_size, return_tensors=None, **kwargs)
        grids = result["video_grid_thw"]
        result["video_merge_sizes"] = torch.full_like(grids[:, 0], merge_size)
        packed = result["pixel_values_videos"]
        clips = packed.split(grids.prod(dim=-1).tolist())
        masks = []
        for clip, (frames, height, width) in zip(clips, grids.tolist()):
            tokens_per_frame = height * width // merge_size**2
            keep = torch.ones((frames, tokens_per_frame), dtype=torch.bool, device=clip.device)
            if use_token_compression and frames > 1:
                vectors = clip.reshape(frames, tokens_per_frame, -1)
                # Unscaled byte frames need signed differences and a floating-point mean.
                if not vectors.is_floating_point():
                    vectors = vectors.float()
                keep[1:] = vectors.diff(dim=0).abs().mean(dim=-1) * 255.0 > 0.1
                # Preserve one token even in repeated or static frames.
                keep[:, 0] |= ~keep.any(dim=-1)
            masks.append(keep.flatten())
        result["video_compression_mask"] = torch.cat(masks)
        return BatchFeature(result, tensor_type=return_tensors)

    def get_num_of_video_patches(self, num_frames, height, width, videos_kwargs=None):
        options = self._merge_and_standardize_kwargs(**(videos_kwargs or {}))
        patch, merge = options["patch_size"], options["merge_size"]
        temporal = options["temporal_patch_size"]
        frame_size = self._frame_size(options["size"], num_frames)
        if options["do_resize"]:
            height, width = smart_resize(height, width, patch * merge, frame_size.shortest_edge, frame_size.longest_edge)
        return ((num_frames + temporal - 1) // temporal) * (height // patch) * (width // patch)


class VideoLlama3Processor(ProcessorMixin):
    text_kwargs = {"return_token_type_ids": False}
    videos_kwargs = {"return_metadata": True}

    def __init__(self, image_processor=None, tokenizer=None, video_processor=None, chat_template=None, **kwargs):
        self.image_token = getattr(tokenizer, "image_token", "<|image_pad|>")
        self.video_token = getattr(tokenizer, "video_token", "<|video_pad|>")
        self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)
        self.video_token_id = tokenizer.convert_tokens_to_ids(self.video_token)
        super().__init__(image_processor, tokenizer, video_processor, chat_template=chat_template)

    def replace_image_token(self, image_inputs, image_idx, **kwargs):
        grid = image_inputs["image_grid_thw"][image_idx]
        merge = image_inputs["image_merge_sizes"][image_idx]
        return self.image_token * (int(grid.prod()) // int(merge)**2)

    def replace_video_token(self, video_inputs, video_idx, **kwargs):
        grids, merges = video_inputs["video_grid_thw"], video_inputs["video_merge_sizes"]
        counts = (grids.prod(dim=-1) // merges.square()).tolist()
        frames = int(grids[video_idx, 0])
        keep = video_inputs["video_compression_mask"].split(counts)[video_idx]
        per_frame = keep.reshape(frames, -1).sum(dim=-1).tolist()
        metadata = video_inputs.get("video_metadata")
        if metadata is None or metadata[video_idx].fps is None:
            indices = None if metadata is None else metadata[video_idx].frames_indices
            timestamps = range(frames) if indices is None else indices
        else:
            timestamps = metadata[video_idx].timestamps
        if len(timestamps) != frames:
            raise ValueError("Video timestamps must match the number of encoded frames")
        return ",".join(f"Time {time:.1f}s:{self.video_token * count}" for time, count in zip(timestamps, per_frame))

    def _get_num_multimodal_tokens(self, image_sizes=None, video_sizes=None, **kwargs):
        options = self._merge_kwargs(**kwargs)
        counts = {}
        if image_sizes is not None:
            image_kwargs = options["images_kwargs"]
            merge = image_kwargs.get("merge_size", self.image_processor.merge_size)
            patches = [self.image_processor.get_number_of_image_patches(*size, image_kwargs) for size in image_sizes]
            counts.update(num_image_patches=patches, num_image_tokens=[count // merge**2 for count in patches])
        if video_sizes is not None:
            video_kwargs = options["videos_kwargs"]
            merge = video_kwargs.get("merge_size", self.video_processor.merge_size)
            patches = [self.video_processor.get_num_of_video_patches(*size, video_kwargs) for size in video_sizes]
            counts["num_video_tokens"] = [count // merge**2 for count in patches]
        return MultiModalData(**counts)

    def post_process_image_text_to_text(self, generated_outputs, skip_special_tokens=True,
                                        clean_up_tokenization_spaces=False, **kwargs):
        return self.batch_decode(generated_outputs, skip_special_tokens=skip_special_tokens,
                                 clean_up_tokenization_spaces=clean_up_tokenization_spaces, **kwargs)
