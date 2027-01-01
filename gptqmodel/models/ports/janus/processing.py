# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from torchvision.transforms.v2 import functional as vision

from ..native.deepseek_vl.processing_deepseek_vl import DeepseekVLProcessor
from ..runtime import BatchFeature, PILImageResampling, SizeDict, TorchvisionBackend
from ..runtime.processing import ImagesKwargs


_SYSTEM_PROMPT = (
    "You are a helpful language and vision assistant. "
    "You are able to understand the visual content that the user provides, "
    "and assist the user with a variety of tasks using natural language.\n\n"
)


class JanusImageKwargs(ImagesKwargs, total=False):
    min_size: int
    background_color: list[int]


class JanusImageProcessor(TorchvisionBackend):
    valid_kwargs = JanusImageKwargs
    model_input_names = ["pixel_values"]
    size = {"height": 384, "width": 384}
    background_color = [127] * 3
    min_size = 14
    image_mean = [0.5] * 3
    image_std = [0.5] * 3
    resample = PILImageResampling.BICUBIC
    do_resize = True
    do_pad = True
    do_rescale = True
    do_normalize = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if kwargs.get("background_color") is None:
            mean = self.image_mean
            if isinstance(mean, (int, float)):
                mean = [mean] * 3
            self.background_color = [int(value * 255) for value in mean] if mean is not None else [127] * 3

    def _preprocess(
        self, images, *, do_resize, size, min_size, resample, do_rescale, rescale_factor,
        do_normalize, image_mean, image_std, do_pad, background_color, return_tensors, **kwargs,
    ):
        if size.height != size.width or min_size <= 0 or min_size > size.height:
            raise ValueError("Janus requires a square target size and a positive minimum side")
        processed = []
        for image in images:
            height, width = image.shape[-2:]
            if do_resize:
                scale = size.height / max(height, width)
                height, width = (max(round(side * scale), min_size) for side in (height, width))
                image = self.resize(image, SizeDict(height=height, width=width), resample=resample)
            if do_pad and height != width:
                horizontal = max(0, height - width)
                vertical = max(0, width - height)
                padding = [horizontal // 2, vertical // 2, (horizontal + 1) // 2, (vertical + 1) // 2]
                image = vision.pad(image, padding, fill=list(background_color))
            processed.append(self.rescale_and_normalize(
                image, do_rescale, rescale_factor, do_normalize, image_mean, image_std,
            ))
        return BatchFeature({"pixel_values": processed}, tensor_type=return_tensors)


class JanusProcessor(DeepseekVLProcessor):
    text_kwargs = {"padding_side": "left", "return_tensors": "pt"}

    def __init__(
        self, image_processor, tokenizer, chat_template=None, num_image_tokens=576,
        use_default_system_prompt=False,
    ):
        super().__init__(
            image_processor=image_processor, tokenizer=tokenizer, chat_template=chat_template,
            num_image_tokens=num_image_tokens,
        )
        self.image_start_token = tokenizer.boi_token
        self.image_end_token = tokenizer.eoi_token
        self.use_default_system_prompt = use_default_system_prompt

    def __call__(self, text=None, images=None, *, generation_mode="text", **kwargs):
        if generation_mode != "text":
            raise ValueError("Janus supports text generation from text and images")
        if text is not None and self.use_default_system_prompt:
            prompts = [text] if isinstance(text, str) else text
            text = [_SYSTEM_PROMPT + prompt for prompt in prompts]
        return super().__call__(text=text, images=images, **kwargs)

    def replace_image_token(self, image_inputs, image_idx, **kwargs):
        return self.image_start_token + self.image_token * self.num_image_tokens + self.image_end_token
