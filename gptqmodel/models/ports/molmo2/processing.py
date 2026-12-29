# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch

from ..molmo3.image_processing_molmo2 import Molmo2ImageProcessor as SharedMolmoImageProcessor
from ..molmo3.video_processing_molmo3 import Molmo3VideoProcessor
from ..runtime import ProcessorMixin


class Molmo2ImageProcessor(SharedMolmoImageProcessor):
    model_input_names = [name for name in SharedMolmoImageProcessor.model_input_names if name != "image_position_ids"]

    def _preprocess(self, *args, return_tensors=None, **kwargs):
        batch = super()._preprocess(*args, **kwargs)
        batch.pop("image_position_ids")
        batch["image_token_pooling"] = batch["image_token_pooling"].to(torch.int32)
        return batch.convert_to_tensors(return_tensors)


class Molmo2VideoProcessor(Molmo3VideoProcessor):
    num_frames = 64
    model_input_names = ["pixel_values_videos", "video_token_pooling", "video_grids"]

    def _preprocess(self, *args, **kwargs):
        batch = super()._preprocess(*args, **kwargs)
        batch.pop("video_position_ids")
        return batch

    def sample_frames(self, metadata, num_frames=None, fps=None, max_fps=None, **kwargs):
        if fps is not None and num_frames is not None:
            raise ValueError("Specify either num_frames or fps")
        cap = self.max_fps if max_fps is None else max_fps
        metadata.fps = metadata.fps or fps or cap
        length = metadata.total_num_frames
        metadata.duration = metadata.duration or length / metadata.fps
        if fps is not None:
            count = max(1, min(length, int(metadata.duration * fps)))
            return torch.arange(count) * length // count
        limit = self.num_frames if num_frames is None else num_frames
        if cap is None or length / metadata.fps > (limit - 1) / cap:
            return torch.linspace(0, length - 1, min(limit, length), dtype=torch.float64).long()
        regular = torch.arange(0, length - 1, metadata.fps / cap, dtype=torch.float64)
        return torch.cat((regular, regular.new_tensor([length - 1]))).round().long().unique()


class Molmo2Processor(ProcessorMixin):
    return_mm_token_type_ids = True
    videos_kwargs = {"return_metadata": True}

    def __init__(
        self, image_processor=None, video_processor=None, tokenizer=None, chat_template=None,
        image_use_col_tokens=True, use_single_crop_col_tokens=None, use_single_crop_start_token=True,
        video_use_col_tokens=False, use_frame_special_tokens=True, **kwargs,
    ):
        self.image_use_col_tokens = image_use_col_tokens
        self.use_single_crop_col_tokens = use_single_crop_col_tokens
        self.use_single_crop_start_token = use_single_crop_start_token
        self.video_use_col_tokens = video_use_col_tokens
        self.use_frame_special_tokens = use_frame_special_tokens
        super().__init__(
            image_processor=image_processor, video_processor=video_processor, tokenizer=tokenizer,
            chat_template=chat_template,
        )
        self.image_token = getattr(tokenizer, "image_token", "<|image|>")
        self.video_token = getattr(tokenizer, "video_token", "<|video|>")
        self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)
        self.video_token_id = tokenizer.convert_tokens_to_ids(self.video_token)
        self.image_token_ids = tokenizer.convert_tokens_to_ids([
            "<im_patch>", "<im_col>", "<im_start>", "<low_res_im_start>", "<frame_start>",
            "<im_end>", "<frame_end>", "<im_low>",
        ])

    @property
    def model_input_names(self):
        return [*super().model_input_names, "mm_token_type_ids"]

    def __call__(self, images=None, text=None, videos=None, **kwargs):
        if images is not None and videos is not None:
            raise ValueError("Molmo2 accepts one visual modality per batch")
        if text is not None:
            prompts = [text] if isinstance(text, str) else text
            bos = self.tokenizer.bos_token or self.tokenizer.eos_token
            if bos is not None:
                text = [prompt if prompt.startswith(bos) else bos + prompt for prompt in prompts]
        return super().__call__(images=images, text=text, videos=videos, **kwargs)

    def validate_inputs(self, images=None, text=None, videos=None, audio=None, **kwargs):
        super().validate_inputs(images=images, text=text, videos=videos, audio=audio, **kwargs)
        if videos is not None and text is not None and any(prompt.count(self.video_token) > 1 for prompt in text):
            raise ValueError("Molmo2 accepts one video per prompt")

    @staticmethod
    def _visual_grid(rows, cols, start, end, columns):
        return start + ("<im_patch>" * cols + ("<im_col>" if columns else "")) * rows + end

    def replace_image_token(self, image_inputs, image_idx, **kwargs):
        low_h, low_w, high_h, high_w = map(int, image_inputs["image_grids"][image_idx])
        single_col = self.use_single_crop_col_tokens
        low = self._visual_grid(
            low_h, low_w, "<low_res_im_start>" if self.use_single_crop_start_token else "<im_start>", "<im_end>",
            self.image_use_col_tokens if single_col is None else single_col,
        )
        high = self._visual_grid(high_h, high_w, "<im_start>", "<im_end>", self.image_use_col_tokens)
        return low + high

    def replace_video_token(self, video_inputs, video_idx, **kwargs):
        frames, height, width = map(int, video_inputs["video_grids"][video_idx])
        metadata = video_inputs["video_metadata"][video_idx]
        indices = metadata.frames_indices if metadata.frames_indices is not None else range(frames)
        fps = metadata.fps or self.video_processor.max_fps
        start, end = ("<frame_start>", "<frame_end>") if self.use_frame_special_tokens else ("<im_start>", "<im_end>")
        view = self._visual_grid(height, width, start, end, self.video_use_col_tokens)
        return " ".join(f"{index / fps:.1f} {view}" for index in indices)
