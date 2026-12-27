# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepare Video-LLaVA images, frames, and their separate prompt slots."""

from gptqmodel_torch.llava_config import llava_image_token_count

from ..native.clip.image_processing_pil_clip import CLIPImageProcessorPil
from ..runtime import OPENAI_CLIP_MEAN, OPENAI_CLIP_STD, PILImageResampling, ProcessorMixin
from ..runtime.video_processing_utils import BaseVideoProcessor


class VideoLlavaVideoProcessor(BaseVideoProcessor):
    resample = PILImageResampling.BICUBIC
    image_mean = OPENAI_CLIP_MEAN
    image_std = OPENAI_CLIP_STD
    size = {"shortest_edge": 224}
    crop_size = {"height": 224, "width": 224}
    default_to_square = False
    do_resize = True
    do_center_crop = True
    do_rescale = True
    do_normalize = True
    do_convert_rgb = True
    do_sample_frames = False


class VideoLlavaProcessor(ProcessorMixin):
    def __init__(self, image_processor, video_processor, tokenizer, patch_size=14,
                 vision_feature_select_strategy="default", image_token="<image>", video_token="<video>",
                 num_additional_image_tokens=1, chat_template=None, **kwargs):
        super().__init__(image_processor=image_processor, video_processor=video_processor, tokenizer=tokenizer,
                         chat_template=chat_template)
        self.patch_size = patch_size
        self.vision_feature_select_strategy = vision_feature_select_strategy
        self.image_token = image_token
        self.video_token = video_token
        self.image_token_id = tokenizer.convert_tokens_to_ids(image_token)
        self.video_token_id = tokenizer.convert_tokens_to_ids(video_token)
        self.num_additional_image_tokens = num_additional_image_tokens

    @classmethod
    def load(cls, src, *, tokenizer=None, config=None, image_processor=None, video_processor=None, auth: str | None = None, **kwargs):
        from ..native.auto import _hub_options

        hub_options = _hub_options(auth, kwargs)
        if image_processor is None:
            image_processor = CLIPImageProcessorPil.load(src, **hub_options)
        if video_processor is None:
            video_processor = VideoLlavaVideoProcessor.load(src, **hub_options)
        if config is not None:
            kwargs.setdefault("patch_size", config.vision_config.patch_size)
            kwargs.setdefault("vision_feature_select_strategy", config.vision_feature_select_strategy)
        return super().load(src, auth=auth, tokenizer=tokenizer, image_processor=image_processor,
                            video_processor=video_processor, **kwargs)

    def replace_image_token(self, image_inputs, image_idx, **kwargs):
        height, width = image_inputs["pixel_values"][image_idx].shape[-2:]
        count = llava_image_token_count(height, width, self.patch_size, self.num_additional_image_tokens,
                                        self.vision_feature_select_strategy)
        return self.image_token * count

    def replace_video_token(self, video_inputs, video_idx, **kwargs):
        clip = video_inputs["pixel_values_videos"][video_idx]
        height, width = clip.shape[-2:]
        per_frame = llava_image_token_count(height, width, self.patch_size, self.num_additional_image_tokens, "full")
        return self.video_token * (len(clip) * per_frame)
