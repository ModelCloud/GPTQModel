# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..runtime import MultiModalData, ProcessorMixin


class QianfanOCRProcessor(ProcessorMixin):
    text_kwargs = {"padding_side": "left"}
    images_kwargs = {"crop_to_patches": True}

    def __init__(
        self, image_processor, tokenizer, image_seq_length=256, chat_template=None,
        image_placeholder_token="<image>", start_image_token="<img>", end_image_token="</img>",
        context_image_token="<IMG_CONTEXT>",
    ):
        super().__init__(image_processor=image_processor, tokenizer=tokenizer, chat_template=chat_template)
        self.image_seq_length = image_seq_length
        self.image_placeholder_token = image_placeholder_token
        self.start_image_token = start_image_token
        self.end_image_token = end_image_token
        self.context_image_token = context_image_token
        self.image_token = context_image_token
        self.image_token_id = tokenizer.convert_tokens_to_ids(context_image_token)
        self.start_image_token_id = tokenizer.convert_tokens_to_ids(start_image_token)
        self.end_image_token_id = tokenizer.convert_tokens_to_ids(end_image_token)

    def _image_prompt_token(self):
        return self.image_placeholder_token

    @property
    def image_token_ids(self):
        return [self.image_token_id, self.start_image_token_id, self.end_image_token_id]

    @property
    def unused_input_names(self):
        return ["num_patches"]

    def validate_inputs(self, images=None, text=None, videos=None, audio=None, **kwargs):
        if text is None:
            raise ValueError("Qianfan-OCR requires text.")
        if videos is not None or audio is not None:
            raise ValueError("Qianfan-OCR accepts images and text.")
        super().validate_inputs(images=images, text=text, **kwargs)

    def replace_image_token(self, image_inputs, image_idx, **kwargs):
        count = self.image_seq_length * image_inputs["num_patches"][image_idx]
        return self.start_image_token + self.image_token * count + self.end_image_token

    def _get_num_multimodal_tokens(self, image_sizes=None, **kwargs):
        if image_sizes is None:
            return MultiModalData()
        image_options = self._merge_kwargs(**kwargs)["images_kwargs"]
        patches = [
            self.image_processor.get_number_of_image_patches(height, width, image_options)
            for height, width in image_sizes
        ]
        return MultiModalData(
            num_image_tokens=[self.image_seq_length * count for count in patches],
            num_image_patches=patches,
        )
