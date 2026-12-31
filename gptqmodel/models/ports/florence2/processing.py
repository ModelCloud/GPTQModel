# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepare image slots and task prompts using the Florence-2 tokenizer assets."""

import pcre

from ...processing import save_tokenizer
from ..native.clip.image_processing_clip import CLIPImageProcessor
from ..runtime import BatchFeature, ProcessorMixin
from .configuration import Florence2Config


_TASKS = {
    "<OCR>": "What is the text in the image?",
    "<OCR_WITH_REGION>": "What is the text in the image, with regions?",
    "<CAPTION>": "What does the image describe?",
    "<DETAILED_CAPTION>": "Describe in detail what is shown in the image.",
    "<MORE_DETAILED_CAPTION>": "Describe with a paragraph what is shown in the image.",
    "<OD>": "Locate the objects with category name in the image.",
    "<DENSE_REGION_CAPTION>": "Locate the objects in the image, with their descriptions.",
    "<REGION_PROPOSAL>": "Locate the region proposals in the image.",
}
_CONDITIONAL_TASKS = {
    "<CAPTION_TO_PHRASE_GROUNDING>": "Locate the phrases in the caption: {}",
    "<REFERRING_EXPRESSION_SEGMENTATION>": "Locate {} in the image with mask",
    "<REGION_TO_SEGMENTATION>": "What is the polygon mask of region {}",
    "<OPEN_VOCABULARY_DETECTION>": "Locate {} in the image.",
    "<REGION_TO_CATEGORY>": "What is the region {}?",
    "<REGION_TO_DESCRIPTION>": "What does the region {} describe?",
    "<REGION_TO_OCR>": "What text is in the region {}?",
}
_LOCATION_RUN = pcre.compile(r"(?:<loc_[0-9]+>)+")
_LOCATION = pcre.compile(r"<loc_([0-9]+)>")
_TAG = pcre.compile(r"</?(?:od|obj|poly|sep|ground|box|seg|ocr)>")
_BOX_TASKS = {"<OD>", "<DENSE_REGION_CAPTION>", "<REGION_PROPOSAL>"}


def _prompt(text):
    for task, prompt in _TASKS.items():
        if task in text:
            if text != task:
                raise ValueError(f"Florence-2 task {task} requires an isolated task token")
            return prompt
    for task, template in _CONDITIONAL_TASKS.items():
        if task in text:
            return template.format(text.replace(task, "", 1).strip())
    return text


class Florence2ImageProcessor(CLIPImageProcessor):
    do_convert_rgb = True
    do_center_crop = False
    size = {"height": 768, "width": 768}
    image_mean = [0.485, 0.456, 0.406]
    image_std = [0.229, 0.224, 0.225]


class Florence2Processor(ProcessorMixin):
    def __init__(self, image_processor, tokenizer, *, image_token_id, patch_geometry):
        super().__init__(image_processor, tokenizer)
        self.image_token_id = image_token_id
        self.patch_geometry = patch_geometry
        if image_token_id is not None and tokenizer.convert_tokens_to_ids("<image>") != image_token_id:
            raise ValueError("Florence-2 tokenizer image token does not match the checkpoint configuration")

    @classmethod
    def load(cls, src, tokenizer=None, config=None, **kwargs):
        from ....utils.loading import load_tokenizer

        if config is None:
            config = Florence2Config.load(src, **kwargs)
        if tokenizer is None:
            tokenizer = load_tokenizer(src, model_config=config, **kwargs)
        vision = config.vision_config
        return cls(
            Florence2ImageProcessor.load(src, **kwargs), tokenizer, image_token_id=config.image_token_id,
            patch_geometry=tuple(zip(vision.patch_size, vision.patch_stride, vision.patch_padding, strict=True)),
        )

    def save(self, dst, **kwargs):
        self.image_processor.save(dst, **kwargs)
        return save_tokenizer(self.tokenizer, dst, **kwargs)

    def _image_slots(self, height, width):
        for kernel, stride, padding in self.patch_geometry:
            height = (height + 2 * padding - kernel) // stride + 1
            width = (width + 2 * padding - kernel) // stride + 1
        return height * width + 1

    def __call__(self, images=None, text=None, *, return_tensors="pt", padding=False, truncation=False,
                 max_length=None, **image_options):
        if images is None and text is None:
            raise ValueError("Supply Florence-2 images or text")
        pixels = None if images is None else self.image_processor(images, return_tensors="pt", **image_options)
        prompts = [text] if isinstance(text, str) else text
        if prompts is None:
            prompts = [""] * len(pixels.pixel_values)
        prompts = [_prompt(prompt) for prompt in prompts]
        if pixels is not None and len(prompts) != len(pixels.pixel_values):
            raise ValueError("Supply one Florence-2 prompt per image")
        with_slots = pixels is not None and self.image_token_id is not None
        if with_slots:
            slots = self._image_slots(*pixels.pixel_values.shape[-2:])
            prefix = "<image>" * slots + self.tokenizer.bos_token
            prompts = [prefix + prompt + self.tokenizer.eos_token for prompt in prompts]
        encoded = self.tokenizer(
            prompts, add_special_tokens=not with_slots, return_token_type_ids=False,
            padding=padding, truncation=truncation, max_length=max_length, return_tensors=return_tensors,
        )
        return BatchFeature({**encoded, **(pixels or {})}, tensor_type=return_tensors)

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)

    def post_process_generation(self, text=None, sequence=None, task=None, image_size=None):
        if (text is None) == (sequence is None):
            raise ValueError("Supply decoded text or one Florence-2 token sequence")
        if sequence is not None:
            text = self.decode(sequence, skip_special_tokens=False)
        for token in (self.tokenizer.bos_token, self.tokenizer.eos_token, self.tokenizer.pad_token):
            if token:
                text = text.replace(token, "")
        if task in _CONDITIONAL_TASKS and task not in {"<REGION_TO_DESCRIPTION>", "<REGION_TO_CATEGORY>", "<REGION_TO_OCR>"}:
            raise ValueError(f"Decode raw output for Florence-2 task {task}")
        if task not in _BOX_TASKS | {"<OCR_WITH_REGION>"}:
            return {task: text.strip()}
        if image_size is None:
            raise ValueError("Florence-2 location output requires image_size=(width, height)")
        width, height = image_size
        coords, labels = [], []
        cursor = 0
        stride = 8 if task == "<OCR_WITH_REGION>" else 4
        for match in _LOCATION_RUN.finditer(text):
            label = _TAG.sub("", text[cursor:match.start()]).strip()
            values = [int(location.group(1)) for location in _LOCATION.finditer(match.group())]
            if label or task == "<REGION_PROPOSAL>":
                for start in range(0, len(values) - stride + 1, stride):
                    coords.append([int((v + 0.5) * ((width if i % 2 == 0 else height) / 1000))
                                   for i, v in enumerate(values[start:start + stride])])
                    labels.append(label)
            cursor = match.end()
        return {task: {"quad_boxes" if stride == 8 else "bboxes": coords, "labels": labels}}
