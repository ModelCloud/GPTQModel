# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Pair Tokenicer's instruction and language tokenizers with BLIP image inputs."""

from pathlib import PurePosixPath

from ..blip2.processing import Blip2Processor
from ..native.auto import NativeTokenizer
from ..runtime import OPENAI_CLIP_MEAN, OPENAI_CLIP_STD, BatchFeature, PILImageResampling
from ..runtime.video_processing_utils import BaseVideoProcessor
from .configuration import InstructBlipConfig, InstructBlipVideoConfig


class InstructBlipVideoVideoProcessor(BaseVideoProcessor):
    size = {"height": 224, "width": 224}
    default_to_square = True
    resample = PILImageResampling.BICUBIC
    image_mean = OPENAI_CLIP_MEAN
    image_std = OPENAI_CLIP_STD
    do_resize = True
    do_rescale = True
    do_normalize = True
    do_convert_rgb = True
    do_sample_frames = False


class InstructBlipProcessor(Blip2Processor):
    config_class = InstructBlipConfig

    def __init__(
        self, image_processor, tokenizer, qformer_tokenizer, num_query_tokens, image_token_id, video_token_id=None,
        *, video_processor=None, **kwargs,
    ):
        if video_processor is None:
            video_processor = InstructBlipVideoVideoProcessor.from_dict(image_processor.to_dict())
        super().__init__(
            image_processor, tokenizer, num_query_tokens, image_token_id,
            qformer_tokenizer=qformer_tokenizer, video_processor=video_processor, **kwargs,
        )
        if video_token_id is not None and tokenizer.convert_tokens_to_ids("<video>") != video_token_id:
            raise ValueError("InstructBLIP tokenizer video token disagrees with the model configuration")
        self.video_token_id = video_token_id

    @classmethod
    def load(cls, src, config=None, **kwargs):
        if config is None:
            config = cls.config_class.load(src, **cls._component_options(kwargs))
        kwargs["video_token_id"] = config.video_token_id
        return super().load(src, config=config, **kwargs)

    def __call__(self, images=None, text=None, *, videos=None, **kwargs):
        if videos is None:
            return super().__call__(images=images, text=text, **kwargs)
        if images is not None:
            raise ValueError("Pass images or videos to InstructBLIP in separate batches")
        if self.video_token_id is None:
            raise ValueError("InstructBLIP video generation requires a configured video token")
        if isinstance(videos, (list, tuple)) and not videos:
            raise ValueError("InstructBLIP requires a nonempty video batch")
        options = self._merge_kwargs(tokenizer_init_kwargs=self.tokenizer.init_kwargs, **kwargs)
        text_options = options["text_kwargs"]
        return_tensors = text_options.pop("return_tensors", None)
        video_options = {**options["videos_kwargs"], "return_tensors": None}
        clips = self.video_processor(videos, **video_options)["pixel_values_videos"]
        lengths = {len(clip) for clip in clips}
        if len(lengths) != 1 or 0 in lengths:
            raise ValueError("InstructBLIP requires a nonempty batch with the same frame count per video")
        inputs = self._process_text(text, text_options, "<video>", self.num_query_tokens * lengths.pop())
        if text is not None and len(inputs["input_ids"]) != len(clips):
            raise ValueError("InstructBLIP requires one text prompt per video")
        inputs["pixel_values"] = clips
        return BatchFeature(inputs, tensor_type=return_tensors)

    @classmethod
    def _load_tokenizer(cls, sub_processor_type, src, subfolder="", **kwargs):
        if sub_processor_type == "qformer_tokenizer":
            options = cls._component_options(kwargs)
            options.pop("config", None)
            options.pop("model_type", None)
            selected = str(PurePosixPath(subfolder or "") / sub_processor_type)
            return NativeTokenizer.load(src, subfolder=selected, **options)
        return super()._load_tokenizer(sub_processor_type, src, subfolder=subfolder, **kwargs)

    def _query_tokens(self, prompts, text_options):
        query = self.qformer_tokenizer(prompts, **{**text_options, "return_attention_mask": True})
        return {"qformer_input_ids": query.input_ids, "qformer_attention_mask": query.attention_mask}

    @property
    def model_input_names(self):
        names = [*self.tokenizer.model_input_names, *self.image_processor.model_input_names,
                 "qformer_input_ids", "qformer_attention_mask"]
        return list(dict.fromkeys(names))


class InstructBlipVideoProcessor(InstructBlipProcessor):
    config_class = InstructBlipVideoConfig

    def __call__(self, images=None, text=None, *, videos=None, **kwargs):
        # The published video recipe historically calls its frame input images.
        if images is not None and videos is not None:
            raise ValueError("Pass a single video input to InstructBLIPVideo")
        return super().__call__(text=text, videos=videos if videos is not None else images, **kwargs)
