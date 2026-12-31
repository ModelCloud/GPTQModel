# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""UDOP page images and Tokenicer document inputs."""

from ...processing import save_tokenizer
from ..runtime import (
    IMAGENET_STANDARD_MEAN,
    IMAGENET_STANDARD_STD,
    BatchFeature,
    ImagesKwargs,
    PILImageResampling,
    ProcessorMixin,
    TorchvisionBackend,
)
from ..runtime.image_transforms import to_pil_image
from ..runtime.image_utils import ChannelDimension
from .configuration import UdopConfig


class UdopImagesKwargs(ImagesKwargs, total=False):
    apply_ocr: bool
    ocr_lang: str


def _ocr_words(image, language):
    try:
        import pytesseract
    except ImportError as exc:
        raise ImportError("UDOP OCR requires pytesseract and Tesseract, or supply word boxes with apply_ocr=False") from exc

    page = to_pil_image(image.cpu(), input_data_format=ChannelDimension.FIRST)
    data = pytesseract.image_to_data(page, lang=language, output_type=pytesseract.Output.DICT)
    words, boxes = [], []
    for index, word in enumerate(data["text"]):
        if not word.strip():
            continue
        left, top = data["left"][index], data["top"][index]
        right, bottom = left + data["width"][index], top + data["height"][index]
        words.append(word)
        boxes.append([int(left * 1000 / page.width), int(top * 1000 / page.height),
                      int(right * 1000 / page.width), int(bottom * 1000 / page.height)])
    return words, boxes


class UdopImageProcessor(TorchvisionBackend):
    valid_kwargs = UdopImagesKwargs
    resample = PILImageResampling.BILINEAR
    image_mean = IMAGENET_STANDARD_MEAN
    image_std = IMAGENET_STANDARD_STD
    size = {"height": 224, "width": 224}
    do_convert_rgb = True
    do_resize = True
    do_rescale = True
    do_normalize = True
    apply_ocr = True
    ocr_lang = None

    def _preprocess(self, images, *, apply_ocr, ocr_lang, **kwargs):
        features = super()._preprocess(images, **kwargs)
        if apply_ocr:
            documents = [_ocr_words(image, ocr_lang) for image in images]
            features["words"], features["boxes"] = map(list, zip(*documents, strict=True))
        return features


class UdopProcessor(ProcessorMixin):
    def __init__(self, image_processor, tokenizer):
        super().__init__(image_processor, tokenizer)

    @classmethod
    def load(cls, src, tokenizer=None, config=None, **kwargs):
        from ....utils.loading import load_tokenizer

        apply_ocr = kwargs.pop("apply_ocr", None)
        if config is None:
            config = UdopConfig.load(src, **kwargs)
        if tokenizer is None:
            tokenizer = load_tokenizer(src, model_config=config, **kwargs)
        image_processor = UdopImageProcessor.load(src, **kwargs)
        if apply_ocr is not None:
            image_processor.apply_ocr = apply_ocr
        return cls(image_processor, tokenizer)

    def save(self, dst, **kwargs):
        self.image_processor.save(dst, **kwargs)
        return save_tokenizer(self.tokenizer, dst, **kwargs)

    def __call__(self, images=None, text=None, *, text_pair=None, boxes=None, word_labels=None,
                 text_target=None, return_tensors="pt", apply_ocr=None, images_kwargs=None, **kwargs):
        if text_target is not None:
            return self.tokenizer(text_target=text_target, return_tensors=return_tensors, **kwargs)
        image_options = dict(images_kwargs or {})
        use_ocr = image_options.pop("apply_ocr", self.image_processor.apply_ocr if apply_ocr is None else apply_ocr)
        if use_ocr and (boxes is not None or word_labels is not None):
            raise ValueError("Pass apply_ocr=False when supplying UDOP boxes or word labels")
        if kwargs.get("return_overflowing_tokens") and not kwargs.get("return_offsets_mapping"):
            raise ValueError("UDOP overflowing tokens require offset mappings")
        image_options.pop("return_tensors", None)
        features = self.image_processor(images, apply_ocr=use_ocr, return_tensors=None, **image_options)
        if use_ocr:
            words, boxes = features.pop("words"), features.pop("boxes")
            if text is None:
                text = words
            elif text_pair is None:
                text_pair = words
                if isinstance(text, str):
                    text = [text]
        encoded = self.tokenizer(
            text=text, text_pair=text_pair, boxes=boxes, word_labels=word_labels, return_tensors=return_tensors, **kwargs,
        )
        if "overflow_to_sample_mapping" in encoded:
            pixels = features["pixel_values"]
            features["pixel_values"] = [pixels[index] for index in encoded["overflow_to_sample_mapping"]]
        return BatchFeature({**features, **encoded}, tensor_type=return_tensors)

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)
