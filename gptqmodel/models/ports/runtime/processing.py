# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Processor keyword TypedDicts and multimodal metadata shared by the processing ports."""

import copy
import inspect
from collections import UserDict
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict, Union

import numpy as np
import torch

# ``ProcessorMixin`` and ``OmniModalProcessorMixin`` stay framework-backed seams:
# framework entry points check ``isinstance(processor, ProcessorMixin)``. The
# package subclasses below adapt those bases to the package-owned
# ``BatchFeature`` and feature-extractor classes.
from transformers.processing_utils import OmniModalProcessorMixin as _FrameworkOmniModalProcessorMixin
from transformers.processing_utils import ProcessorMixin as _FrameworkProcessorMixin

from .chat_templates import _CONTROL_TOKEN_START
from .feature_extraction import BatchFeature, FeatureExtractionMixin, PushToHubMixin
from .generic import PaddingStrategy, TensorType, TruncationStrategy
from .image_utils import ChannelDimension, PILImageResampling
from .type_validators import (
    device_validator,
    image_size_validator,
    padding_validator,
    positive_any_number,
    positive_int,
    resampling_validator,
    tensor_type_validator,
    truncation_validator,
    video_metadata_validator,
)
from .video_utils import VideoMetadataType


TextInput = str
PreTokenizedInput = list[str]

_UNMARKED = f"(?<!{_CONTROL_TOKEN_START})"

_PROCESSOR_MODALITIES = (
    "image_processor",
    "video_processor",
    "feature_extractor",
    "audio_processor",
    "tokenizer",
)


def _processor_modality(attribute_name: str) -> str:
    for modality in _PROCESSOR_MODALITIES:
        if modality in attribute_name:
            return modality
    raise ValueError(
        f"Cannot determine modality for attribute '{attribute_name}'. "
        f"Attribute name must contain one of: {list(_PROCESSOR_MODALITIES)}"
    )


def _is_feature_extractor_attribute(attribute_name: str) -> bool:
    return "feature_extractor" in attribute_name or "audio_processor" in attribute_name


def _is_hub_mixin(value) -> bool:
    if isinstance(value, PushToHubMixin):
        return True
    return any(base.__name__ == "PushToHubMixin" for base in type(value).__mro__)


def _adopt_batch_feature(value):
    if isinstance(value, BatchFeature):
        return value
    if isinstance(value, dict | UserDict) and hasattr(value, "skip_tensor_conversion"):
        return BatchFeature(dict(value), skip_tensor_conversion=value.skip_tensor_conversion)
    return value


class _OwnedProcessorSupport:
    """Adapt the framework processor base to package feature-extraction objects."""

    def check_argument_for_proper_class(self, argument_name, argument):
        if isinstance(argument, FeatureExtractionMixin) and _is_feature_extractor_attribute(argument_name):
            return FeatureExtractionMixin
        if "image_processor" in argument_name:
            from .image_processing_base import ImageProcessingMixin

            if isinstance(argument, ImageProcessingMixin):
                return ImageProcessingMixin
        if "video_processor" in argument_name:
            from .video_processing_utils import VideoProcessorMixin

            if isinstance(argument, VideoProcessorMixin):
                return VideoProcessorMixin
        if _processor_modality(argument_name) == "tokenizer":
            from .tokenization_base import PreTrainedTokenizerBase

            if isinstance(argument, PreTrainedTokenizerBase):
                return PreTrainedTokenizerBase
        return super().check_argument_for_proper_class(argument_name, argument)

    def __call__(self, *args, **kwargs):
        return _adopt_batch_feature(super().__call__(*args, **kwargs))

    def to_dict(self) -> dict[str, Any]:
        tokenizer_attributes = set()
        for attribute in self.__class__.get_attributes():
            if attribute in self.__dict__:
                if _processor_modality(attribute) == "tokenizer":
                    tokenizer_attributes.add(attribute)

        dict_to_copy = {k: v for k, v in self.__dict__.items() if k not in tokenizer_attributes}
        output = copy.deepcopy(dict_to_copy)

        sig = inspect.signature(self.__init__)
        attrs_to_save = list(sig.parameters) + self.__class__.get_attributes()
        attrs_to_save += ["auto_map"]

        if "chat_template" in output:
            del output["chat_template"]

        def cast_array_to_list(dictionary):
            for key, value in dictionary.items():
                if isinstance(value, np.ndarray):
                    dictionary[key] = value.tolist()
                elif isinstance(value, dict):
                    dictionary[key] = cast_array_to_list(value)
            return dictionary

        if "audio_tokenizer" in output:
            audio_tokenizer_dict = {
                "audio_tokenizer_class": self.audio_tokenizer.__class__.__name__,
                "audio_tokenizer_name_or_path": self.audio_tokenizer.name_or_path,
            }
            output["audio_tokenizer"] = audio_tokenizer_dict

        output = {
            k: v.to_dict() if _is_hub_mixin(v) else v
            for k, v in output.items()
            if (
                k in attrs_to_save
                and v.__class__.__name__ != "BeamSearchDecoderCTC"
            )
        }
        output = cast_array_to_list(output)
        output["processor_class"] = self.__class__.__name__

        return output


class ProcessorMixin(_OwnedProcessorSupport, _FrameworkProcessorMixin):
    pass


class OmniModalProcessorMixin(_OwnedProcessorSupport, _FrameworkOmniModalProcessorMixin):
    pass


def is_processor(value) -> bool:
    """Whether ``value`` is a package or framework processor."""
    return isinstance(value, _FrameworkProcessorMixin)


class TextKwargs(TypedDict, total=False):
    text_pair: TextInput | PreTokenizedInput | list[TextInput] | list[PreTokenizedInput] | None
    text_target: TextInput | PreTokenizedInput | list[TextInput] | list[PreTokenizedInput] | None
    text_pair_target: TextInput | PreTokenizedInput | list[TextInput] | list[PreTokenizedInput] | None
    add_special_tokens: bool | None
    padding: Annotated[bool | str | PaddingStrategy | None, padding_validator()]
    truncation: Annotated[bool | str | TruncationStrategy | None, truncation_validator()]
    max_length: Annotated[int | None, positive_int()]
    stride: Annotated[int | None, positive_int()]
    is_split_into_words: bool | None
    pad_to_multiple_of: Annotated[int | None, positive_int()]
    return_token_type_ids: bool | None
    return_attention_mask: bool | None
    return_overflowing_tokens: bool | None
    return_special_tokens_mask: bool | None
    return_offsets_mapping: bool | None
    return_length: bool | None
    verbose: bool | None
    padding_side: Literal["left", "right"] | None
    return_mm_token_type_ids: bool | None
    return_text_replacement_offsets: bool | None
    sanitize_control_tokens: bool | None
    return_tensors: Annotated[str | TensorType | None, tensor_type_validator()]


class ImagesKwargs(TypedDict, total=False):
    do_convert_rgb: bool | None
    do_resize: bool | None
    size: Annotated[int | list[int] | tuple[int, ...] | dict[str, int] | None, image_size_validator()]
    default_to_square: bool | None
    crop_size: Annotated[int | list[int] | tuple[int, ...] | dict[str, int] | None, image_size_validator()]
    resample: Annotated[Union[PILImageResampling, int] | None, resampling_validator()]
    do_rescale: bool | None
    rescale_factor: float | None
    do_normalize: bool | None
    image_mean: float | list[float] | tuple[float, ...] | None
    image_std: float | list[float] | tuple[float, ...] | None
    do_pad: bool | None
    pad_size: Annotated[int | list[int] | tuple[int, ...] | dict[str, int] | None, image_size_validator()]
    do_center_crop: bool | None
    data_format: str | ChannelDimension | None
    input_data_format: str | ChannelDimension | None
    device: Annotated[Union[str, torch.device] | None, device_validator()]
    return_tensors: Annotated[str | TensorType | None, tensor_type_validator()]
    disable_grouping: bool | None
    image_seq_length: int | None


class VideosKwargs(TypedDict, total=False):
    do_convert_rgb: bool | None
    do_resize: bool | None
    size: Annotated[int | list[int] | tuple[int, ...] | dict[str, int] | None, image_size_validator()]
    default_to_square: bool | None
    resample: Annotated[Union[PILImageResampling, int] | None, resampling_validator()]
    do_rescale: bool | None
    rescale_factor: float | None
    do_normalize: bool | None
    image_mean: float | list[float] | tuple[float, ...] | None
    image_std: float | list[float] | tuple[float, ...] | None
    do_center_crop: bool | None
    do_pad: bool | None
    crop_size: Annotated[int | list[int] | tuple[int, ...] | dict[str, int] | None, image_size_validator()]
    data_format: str | ChannelDimension | None
    input_data_format: str | ChannelDimension | None
    device: Annotated[Union[str, torch.device] | None, device_validator()]
    do_sample_frames: bool | None
    video_metadata: Annotated[VideoMetadataType | None, video_metadata_validator()]
    fps: Annotated[int | float | None, positive_any_number()]
    num_frames: Annotated[int | None, positive_int()]
    return_metadata: bool | None
    return_tensors: Annotated[str | TensorType | None, tensor_type_validator()]


class AudioKwargs(TypedDict, total=False):
    sampling_rate: Annotated[int | None, positive_int()]
    raw_speech: Union[np.ndarray, list[float], list[np.ndarray], list[list[float]]] | None
    padding: Annotated[bool | str | PaddingStrategy | None, padding_validator()]
    max_length: Annotated[int | None, positive_int()]
    truncation: Annotated[bool | str | TruncationStrategy | None, truncation_validator()]
    pad_to_multiple_of: Annotated[int | None, positive_int()]
    return_attention_mask: bool | None
    device: Annotated[Union[str, torch.device] | None, device_validator()]
    return_tensors: Annotated[str | TensorType | None, tensor_type_validator()]
    load_audio_backend: str | None


class ProcessingKwargs(TypedDict, total=False):
    _defaults = {}

    text_kwargs: TextKwargs
    images_kwargs: ImagesKwargs
    videos_kwargs: VideosKwargs
    audio_kwargs: AudioKwargs

    return_mm_token_type_ids: bool
    return_text_replacement_offsets: bool


class OmniModalProcessingKwargs(ProcessingKwargs, total=False):
    load_audio_from_video: bool


@dataclass
class MultiModalData:
    num_image_tokens: list[int] | None = None
    num_video_tokens: list[int] | None = None
    num_audio_tokens: list[int] | None = None
    num_image_patches: list[int] | None = None

    def __contains__(self, key):
        return hasattr(self, key) and getattr(self, key) is not None

    def __getitem__(self, key):
        if hasattr(self, key):
            return getattr(self, key)
        raise AttributeError(f"{self.__class__.__name__} has no attribute {key}")


__all__ = [
    "AudioKwargs",
    "BatchFeature",
    "ImagesKwargs",
    "MultiModalData",
    "OmniModalProcessorMixin",
    "OmniModalProcessingKwargs",
    "PreTokenizedInput",
    "ProcessingKwargs",
    "ProcessorMixin",
    "TextInput",
    "TextKwargs",
    "VideosKwargs",
    "_UNMARKED",
    "is_processor",
]
