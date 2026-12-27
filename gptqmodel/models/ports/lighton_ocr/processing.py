# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""LightOnOCR image prompts use contiguous slots for merged Pixtral patches."""

from ..native.pixtral.image_processing_pixtral import PixtralImageProcessor
from ..runtime import ProcessorMixin


class LightOnOcrProcessor(ProcessorMixin):
    text_kwargs = {"return_tensors": "pt"}
    images_kwargs = {"do_pad": True, "return_tensors": "pt"}

    def __init__(
        self,
        image_processor,
        tokenizer,
        patch_size=14,
        spatial_merge_size=2,
        image_token="<|image_pad|>",
        chat_template=None,
        **kwargs,
    ):
        super().__init__(image_processor=image_processor, tokenizer=tokenizer, chat_template=chat_template)
        self.patch_size = patch_size
        self.spatial_merge_size = spatial_merge_size
        self.image_token = image_token
        self.image_token_id = tokenizer.convert_tokens_to_ids(image_token)

    @classmethod
    def load(cls, src, auth: str | None = None, **kwargs):
        from ..native.auto import _hub_options

        image_processor = kwargs.pop("image_processor", None)
        hub_options = _hub_options(auth, kwargs)
        if image_processor is None:
            image_processor = PixtralImageProcessor.load(src, **hub_options)
        return super().load(src, auth=auth, image_processor=image_processor, **kwargs)

    @property
    def image_token_ids(self):
        return [self.image_token_id]

    def replace_image_token(self, image_inputs, image_idx, **kwargs):
        stride = self.patch_size * self.spatial_merge_size
        height, width = image_inputs["image_sizes"][image_idx]
        count = (height // stride) * (width // stride)
        if count < 1:
            raise ValueError(f"LightOnOCR needs at least one {stride} by {stride} image patch group")
        return self.image_token * count
