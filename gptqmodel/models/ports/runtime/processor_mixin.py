# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned processor mixins for the ports.

Adapted from ``transformers.processing_utils`` (Apache-2.0, Copyright 2022 The
HuggingFace Team). ``ProcessorMixin`` and ``OmniModalProcessorMixin`` own
processor save/load, kwargs merging, multimodal text replacement and
chat-template handling without importing ``transformers.processing_utils``.

The compatibility metaclass accepts framework processor instances where package
code checks ``isinstance(value, ProcessorMixin)``. Framework entry points that
check ``isinstance(processor, transformers.ProcessorMixin)`` (Trainer, pipelines
and CLI serving) are outside the package boundary.
"""

from __future__ import annotations

import bisect
import copy
import functools
import inspect
import json
import os
from collections import defaultdict
from collections.abc import Callable
from itertools import accumulate
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, is_typeddict

import numpy as np
import pcre
from huggingface_hub import is_offline_mode
from huggingface_hub.dataclasses import validate_typed_dict
from huggingface_hub.utils import EntryNotFoundError

from ....utils.hub import (
    CHAT_TEMPLATE_DIR,
    CHAT_TEMPLATE_FILE,
    cached_file,
    list_repo_templates,
    resolve_revision,
)
from ....utils.remote_code import custom_object_save
from . import logging
from .audio_utils import AudioInput, load_audio, make_list_of_audio
from .chat_template_utils import _normalize_chat_messages, render_jinja_template
from .chat_templates import _CONTROL_TOKEN_END, _CONTROL_TOKEN_START, _get_template_variables
from .constants import PROCESSOR_NAME
from .decorators import auto_docstring
from .feature_extraction import BatchFeature, FeatureExtractionMixin, PushToHubMixin
from .generic import TensorType, to_py_obj
from .hub_mixin import copy_func, hf_api
from .image_utils import ImageInput, make_flat_list_of_images
from .import_utils import is_torchcodec_greater_or_equal, is_torchcodec_usable
from .kwargs import Unpack
from .processing import (
    _PROCESSOR_MODALITIES,
    _UNMARKED,
    AudioKwargs,
    ImagesKwargs,
    OmniModalProcessingKwargs,
    PreTokenizedInput,
    ProcessingKwargs,
    TextInput,
    TextKwargs,
    VideosKwargs,
    _adopt_batch_feature,
    _is_hub_mixin,
    _processor_modality,
)
from .video_utils import VideoInput, make_batched_videos


if TYPE_CHECKING:
    import torch


logger = logging.get_logger(__name__)

_MARKED_RE = pcre.compile(f"{_CONTROL_TOKEN_START}.*?{_CONTROL_TOKEN_END}")

_FRAMEWORK_PROCESSING_MODULE = "transformers.processing_utils"
_LEGACY_PROCESSOR_CHAT_TEMPLATE_FILE = "chat_template.json"
_AUDIO_TOKENIZER_NAME = "audio_tokenizer_config.json"
_AUDIO_TOKENIZER_KWARGS = (
    "cache_dir",
    "force_download",
    "proxies",
    "token",
    "local_files_only",
    "device_map",
    "dtype",
)

SpecificProcessorType = TypeVar("SpecificProcessorType", bound="ProcessorMixin")


def _framework_processor_names(candidate) -> set[str]:
    return {
        base.__name__
        for base in getattr(candidate, "__mro__", ())
        if base.__module__ == _FRAMEWORK_PROCESSING_MODULE
    }


def _accepts_framework_processor(package_cls, candidate) -> bool:
    candidate_names = _framework_processor_names(candidate)
    if not candidate_names:
        return False
    if package_cls.__name__ == "OmniModalProcessorMixin":
        return "OmniModalProcessorMixin" in candidate_names
    return "ProcessorMixin" in candidate_names


class _ProcessorCompatMeta(type):
    """Recognize framework processors at the package mixin boundary.

    Only the package base mixins accept framework processor instances and
    subclasses; package subclasses keep exact type semantics.
    """

    def _is_processor_base(cls) -> bool:
        return cls.__module__ == __name__ and cls.__name__ in {"ProcessorMixin", "OmniModalProcessorMixin"}

    def __instancecheck__(cls, instance):
        return type.__instancecheck__(cls, instance) or (
            cls._is_processor_base() and _accepts_framework_processor(cls, type(instance))
        )

    def __subclasscheck__(cls, subclass):
        return type.__subclasscheck__(cls, subclass) or (
            cls._is_processor_base() and _accepts_framework_processor(cls, subclass)
        )


def _is_framework_class_instance(value, name: str) -> bool:
    """Recognize stock framework mixins that have no package compat metaclass.

    Tokenizers are handled by ``PreTrainedTokenizerBase``'s metaclass, but the
    audio-tokenizer, feature-extractor and image/video-processor bases are
    plain package classes, so external callers may still pass framework
    instances of them into package processors.
    """
    return any(
        base.__name__ == name and base.__module__.startswith("transformers.")
        for base in type(value).__mro__
    )


def _is_audio_tokenizer(value) -> bool:
    if _is_framework_class_instance(value, "PreTrainedAudioTokenizerBase"):
        return True
    try:
        from .base import PreTrainedAudioTokenizerBase
    except ImportError:
        return False
    return isinstance(value, PreTrainedAudioTokenizerBase)


def _is_tokenizer(value) -> bool:
    from .tokenization import PreTrainedTokenizerBase

    # ``PreTrainedTokenizerBase``'s compatibility metaclass already accepts
    # stock framework tokenizers (including ``MistralCommonBackend``, which
    # subclasses the framework base), so no separate name scan is needed.
    return isinstance(value, PreTrainedTokenizerBase)


def _is_feature_extractor(value) -> bool:
    return isinstance(value, FeatureExtractionMixin) or _is_framework_class_instance(
        value, "FeatureExtractionMixin"
    )


def _is_image_processor(value) -> bool:
    from .image_processing_base import ImageProcessingMixin

    return isinstance(value, ImageProcessingMixin) or _is_framework_class_instance(
        value, "ImageProcessingMixin"
    )


def _is_video_processor(value) -> bool:
    from .video_processing_utils import VideoProcessorMixin

    return isinstance(value, VideoProcessorMixin) or _is_framework_class_instance(
        value, "VideoProcessorMixin"
    )


@functools.lru_cache(maxsize=8)
def _merge_typed_dict(preprocessor_typed_dict: type, modality_typed_dict: type) -> type:
    from typing import TypedDict

    return TypedDict(
        "merged_typed_dict",
        {**preprocessor_typed_dict.__annotations__, **modality_typed_dict.__annotations__},
        total=False,
    )


def _tool_result_id(obj) -> str:
    """The id chat templates match tool results with: ``tool_call_id``, else ``id``, as text."""
    if not isinstance(obj, dict):
        return ""
    for key in ("tool_call_id", "id"):
        if obj.get(key):
            return str(obj[key])
    return ""


def _split_tool_results(message: dict) -> list[dict]:
    """
    Split an aggregated tool message (`content=[{"id": ..., "output": [...]}, ...]`) into one message per result,
    holding the typed content parts of its `output` for multimodal input extraction.
    """
    content = message.get("content")
    if not (isinstance(content, list) and content and isinstance(content[0], dict) and "output" in content[0]):
        return [message]
    results = []
    for entry in content:
        result = {key: entry[key] for key in ("tool_call_id", "id") if key in entry} if isinstance(entry, dict) else {}
        output = entry.get("output") if isinstance(entry, dict) else None
        has_parts = isinstance(output, (list, tuple)) and not (
            output and isinstance(output[0], dict) and output[0].get("type") == "tool_reference"
        )
        result["content"] = [part for part in output if isinstance(part, dict) and "type" in part] if has_parts else []
        results.append(result)
    return results


def _tool_results_in_template_order(conversation: list[dict]) -> list[dict]:
    """
    Lay out each block of consecutive tool messages in call order: one message per result, sorted by the
    `tool_calls` of the preceding assistant message when every result matches a unique call (all ids present
    and unique), else in message order.
    """
    laid_out, start = [], 0
    while start < len(conversation):
        if conversation[start].get("role") != "tool":
            laid_out.append(conversation[start])
            start += 1
            continue
        end = start
        while end < len(conversation) and conversation[end].get("role") == "tool":
            end += 1
        results = [result for message in conversation[start:end] for result in _split_tool_results(message)]
        previous = conversation[start - 1] if start > 0 else {}
        tool_calls = (previous.get("tool_calls") if previous.get("role") == "assistant" else None) or []
        call_ids = [_tool_result_id(call) for call in tool_calls]
        result_ids = [_tool_result_id(result) for result in results]
        if (
            call_ids
            and all(call_ids)
            and all(result_ids)
            and len(set(call_ids)) == len(call_ids)
            and len(set(result_ids)) == len(result_ids)
            and set(result_ids) <= set(call_ids)
        ):
            results.sort(key=lambda result: call_ids.index(_tool_result_id(result)))
        laid_out.extend(results)
        start = end
    return laid_out


class ProcessorMixin(PushToHubMixin, metaclass=_ProcessorCompatMeta):
    """
    This is a mixin used to provide saving/loading functionality for all processor classes.
    """

    tokenizer: Any
    feature_extractor: Any
    image_processor: Any
    video_processor: Any
    chat_template: str | dict[str, str] | None

    _auto_class = None
    valid_processor_kwargs = ProcessingKwargs
    skip_tensor_conversion = ["video_metadata", "text_replacement_offsets"]

    text_kwargs: TextKwargs
    images_kwargs: ImagesKwargs
    videos_kwargs: VideosKwargs
    audio_kwargs: AudioKwargs

    return_mm_token_type_ids = False
    return_text_replacement_offsets = False

    def __init__(self, *args, **kwargs):
        # First, extract chat template from kwargs. It can never be a positional arg
        setattr(self, "chat_template", kwargs.pop("chat_template", None))

        # Check audio tokenizer for its class but do not treat it as attr to avoid saving weights
        if (audio_tokenizer := kwargs.pop("audio_tokenizer", None)) is not None:
            proper_class = self.check_argument_for_proper_class("audio_tokenizer", audio_tokenizer)
            if not _is_audio_tokenizer(audio_tokenizer):
                raise ValueError(
                    f"Tried to use `{proper_class}` for audio tokenization. However, this class is not"
                    " registered for audio tokenization."
                )
            setattr(self, "audio_tokenizer", audio_tokenizer)

        # Sanitize args and kwargs
        for key in kwargs:
            if key not in self.get_attributes():
                raise TypeError(f"Unexpected keyword argument {key}.")
        for arg, attribute_name in zip(args, self.get_attributes()):
            if attribute_name in kwargs:
                raise TypeError(f"Got multiple values for argument {attribute_name}.")
            else:
                kwargs[attribute_name] = arg

        if len(kwargs) != len(self.get_attributes()):
            raise ValueError(
                f"This processor requires {len(self.get_attributes())} arguments: {', '.join(self.get_attributes())}. Got "
                f"{len(args)} arguments instead."
            )

        # Check each arg is of the proper class (this will also catch a user initializing in the wrong order)
        for attribute_name, arg in kwargs.items():
            self.check_argument_for_proper_class(attribute_name, arg)
            setattr(self, attribute_name, arg)

    @auto_docstring
    def __call__(
        self,
        images: ImageInput | None = None,
        text: TextInput | PreTokenizedInput | list[TextInput] | list[PreTokenizedInput] | None = None,
        videos: VideoInput | None = None,
        audio: AudioInput | None = None,
        **kwargs: Unpack[ProcessingKwargs],
    ):
        images, text, videos, audio = self.prepare_inputs_layout(
            images=images, text=text, videos=videos, audio=audio, **kwargs
        )
        # Marked control tokens are user text: they don't count as mm placeholders
        unmarked_text = text
        if kwargs.get("sanitize_control_tokens") and text is not None:
            unmarked_text = [_MARKED_RE.sub("", sample) for sample in (text if isinstance(text, list) else [text])]
        self.validate_inputs(images=images, text=unmarked_text, videos=videos, audio=audio, **kwargs)

        merged_kwargs = self._merge_kwargs(
            tokenizer_init_kwargs=self.tokenizer.init_kwargs if hasattr(self, "tokenizer") else {},
            **kwargs,
        )

        processed_images = processed_videos = processed_audio = {}
        images_replacements = videos_replacements = audio_replacements = []
        if images is not None and hasattr(self, "image_processor"):
            processed_images, images_replacements = self._process_images(images, **merged_kwargs["images_kwargs"])
        if videos is not None and hasattr(self, "video_processor"):
            processed_videos, videos_replacements = self._process_videos(videos, **merged_kwargs["videos_kwargs"])
        if audio is not None and self._audio_processor is not None:
            processed_audio, audio_replacements = self._process_audio(audio, **merged_kwargs["audio_kwargs"])

        text_inputs = {}
        return_tensors = merged_kwargs["text_kwargs"].get("return_tensors", None)
        if getattr(self, "tokenizer", None) is not None and text is not None:
            # text_kwargs has priority for backwards compatibility. Remove in v5.29.0.
            return_mm_token_type_ids = merged_kwargs["text_kwargs"].pop(
                "return_mm_token_type_ids", merged_kwargs["return_mm_token_type_ids"]
            )
            return_text_replacement_offsets = merged_kwargs["text_kwargs"].pop(
                "return_text_replacement_offsets", merged_kwargs["return_text_replacement_offsets"]
            )

            text, text_replacement_offsets = self.get_text_with_replacements(
                text,
                images_replacements,
                videos_replacements,
                audio_replacements,
            )
            text_inputs = self.tokenizer(text, **merged_kwargs["text_kwargs"])
            self._check_special_mm_tokens(text, text_inputs, modalities=["image", "video", "audio"])

            if return_text_replacement_offsets:
                text_inputs["text_replacement_offsets"] = text_replacement_offsets

            if return_mm_token_type_ids:
                text_inputs["mm_token_type_ids"] = self.create_mm_token_type_ids(text_inputs["input_ids"])

        # Pop unused keys from the inputs, e.g. inputs used only to compute number of image tokens
        data = {**text_inputs, **processed_images, **processed_videos, **processed_audio}
        data = {k: v for k, v in data.items() if k not in self.unused_input_names}

        if not kwargs.get("return_metadata"):
            data.pop("video_metadata", None)

        return _adopt_batch_feature(
            BatchFeature(data, tensor_type=return_tensors, skip_tensor_conversion=self.skip_tensor_conversion)
        )

    def prepare_inputs_layout(
        self,
        images: ImageInput | None = None,
        text: TextInput | PreTokenizedInput | list[TextInput] | list[PreTokenizedInput] | None = None,
        videos: VideoInput | None = None,
        audio: AudioInput | None = None,
        **kwargs: Unpack[ProcessingKwargs],
    ):
        """
        Normalize and prefetch inputs before processing. Wraps text in a list for multimodal
        processors, fetches remote images and audio if URLs are provided, and ensures audio
        is properly batched. Returns the normalized `(images, text, videos, audio)` tuple.
        """
        # To support BC with models in pre-MLLM era, don't wrap text in list
        if self.all_special_multimodal_tokens and text is not None:
            if isinstance(text, str):
                text = [text]
            # avoid in-place updates on text
            text = list(text).copy()

        if audio is not None and self._audio_processor is not None:
            audio = self._audio_processor.fetch_audio(audio, sampling_rate=self._audio_processor.sampling_rate)
            audio = make_list_of_audio(audio)

        if images is not None and hasattr(self, "image_processor"):
            images = self.image_processor.fetch_images(images)

        return images, text, videos, audio

    def validate_inputs(
        self,
        images: ImageInput | None = None,
        text: TextInput | PreTokenizedInput | list[TextInput] | list[PreTokenizedInput] | None = None,
        videos: VideoInput | None = None,
        audio: AudioInput | None = None,
        **kwargs: Unpack[ProcessingKwargs],
    ):
        """
        Validate that at least one input is provided and that no deprecated keyword arguments
        are used. Raises ``ValueError`` otherwise.

        Override when the processor needs additional validation on the input args.
        """
        if "audios" in kwargs and audio is None:
            raise ValueError("You passed keyword argument `audios` which is deprecated. Please use `audio` instead.")

        if images is None and text is None and videos is None and audio is None:
            raise ValueError(f"You need to provide at least one input to call {self.__class__.__name__}")

        # Check that number of placeholders in text is same as number of mm-data for models
        # that have a special multimodal placeholder token defined
        if text is not None:
            if not (
                isinstance(text, str) or (isinstance(text, list) and all(isinstance(sample, str) for sample in text))
            ):
                raise ValueError("`text` must be a string or list of strings.")

            if getattr(self, "image_token", None) is not None:
                n_images_in_text = [sample.count(self.image_token) for sample in text]
                if images is not None:
                    images = make_flat_list_of_images(images)
                    if sum(n_images_in_text) != len(images):
                        raise ValueError(
                            f"The total number of {self.image_token} tokens in the prompts should be the same as the number of images passed."
                            f" Found total {sum(n_images_in_text)} {self.image_token} tokens and {len(images)} images."
                        )
                elif any(n_images_in_text):
                    raise ValueError(
                        f"Found {sum(n_images_in_text)} {self.image_token} tokens in the text but no images were passed."
                    )

            if getattr(self, "video_token", None) is not None:
                n_videos_in_text = [sample.count(self.video_token) for sample in text]
                if videos is not None:
                    videos = make_batched_videos(videos)
                    if sum(n_videos_in_text) != len(videos):
                        raise ValueError(
                            f"The total number of {self.video_token} tokens in the prompts should be the same as the number of videos passed."
                            f" Found total {sum(n_videos_in_text)} {self.video_token} tokens and {len(videos)} videos."
                        )
                elif any(n_videos_in_text):
                    raise ValueError(
                        f"Found {sum(n_videos_in_text)} {self.video_token} tokens in the text but no videos were passed."
                    )

            if getattr(self, "audio_token", None) is not None:
                # by this point audio is a flat list because `prepare_inputs` has applied `make_list`
                n_audio_in_text = [sample.count(self.audio_token) for sample in text]
                if audio is not None:
                    n_audio_passed = len(audio) if isinstance(audio, (list, tuple)) else 1
                    if sum(n_audio_in_text) != n_audio_passed:
                        raise ValueError(
                            f"The total number of {self.audio_token} tokens in the prompts should be the same as the number of audio inputs passed."
                            f" Found total {sum(n_audio_in_text)} {self.audio_token} tokens and {n_audio_passed} audio inputs."
                        )
                elif any(n_audio_in_text):
                    raise ValueError(
                        f"Found {sum(n_audio_in_text)} {self.audio_token} tokens in the text but no audio inputs were passed."
                    )

    # Simple preprocessing includes calling the `subprocessor` and optionally
    # building placeholder strings. Each processor can override and add their
    # own special pre/post processing on top, e.g. see `audioflamingo`
    def _process_images(self, images: ImageInput, **kwargs):
        processed_images = self.image_processor(images, **kwargs)

        image_replacements = []
        if getattr(self, "image_token", None) is not None:
            # Some processors use nested struct, we need to flatten back if needed
            images = make_flat_list_of_images(images)
            for idx in range(len(images)):
                replacement_text = self.replace_image_token(processed_images, image_idx=idx, **kwargs)
                image_replacements.append(replacement_text)
        return processed_images, image_replacements

    def _process_videos(self, videos: VideoInput, **kwargs):
        processed_videos = self.video_processor(videos, **kwargs)

        video_replacements = []
        if getattr(self, "video_token", None) is not None:
            videos = make_batched_videos(videos)
            for idx in range(len(videos)):
                replacement_text = self.replace_video_token(processed_videos, video_idx=idx, **kwargs)
                video_replacements.append(replacement_text)

        return processed_videos, video_replacements

    @property
    def _audio_processor(self):
        # TODO: To be replaced with `audio_processor`
        return getattr(self, "audio_processor", getattr(self, "feature_extractor", None))

    def _process_audio(self, audio: AudioInput, **kwargs):
        processed_audio = self._audio_processor(audio, **kwargs)

        audio_replacements = []
        if getattr(self, "audio_token", None) is not None:
            for idx in range(len(audio)):
                replacement_text = self.replace_audio_token(processed_audio, audio_idx=idx, **kwargs)
                audio_replacements.append(replacement_text)

        return processed_audio, audio_replacements

    # To be overridden by each model's processor if they need to add placeholder tokens
    def replace_image_token(self, image_inputs: dict, image_idx: int, **kwargs) -> str:
        raise NotImplementedError

    def replace_video_token(self, video_inputs: dict, video_idx: int, **kwargs) -> str:
        raise NotImplementedError

    def replace_audio_token(self, audio_inputs: dict, audio_idx: int, **kwargs) -> str:
        raise NotImplementedError

    def get_text_with_replacements(
        self,
        text: list[str],
        images_replacements: list[str] = [],
        videos_replacements: list[str] = [],
        audio_replacements: list[str] = [],
    ) -> tuple[list[str], list[dict[str, Any]]]:
        """
        Replace multimodal placeholder tokens in a batch of text strings with their
        expanded representations, and return the modified texts alongside offset metadata.
        """
        # Early exit if no special tokens found, nothing to replace or if text is not a list
        if not self.all_special_multimodal_tokens:
            return text, []

        # Use named regex so we can extract groups later and replace
        token_groups = []
        if len(images_replacements) > 0 and (image_token := getattr(self, "image_token", None)) is not None:
            token_groups.append(f"(?P<image>{_UNMARKED}{pcre.escape(image_token)})")
        if len(videos_replacements) > 0 and (video_token := getattr(self, "video_token", None)) is not None:
            token_groups.append(f"(?P<video>{_UNMARKED}{pcre.escape(video_token)})")
        if len(audio_replacements) > 0 and (audio_token := getattr(self, "audio_token", None)) is not None:
            token_groups.append(f"(?P<audio>{_UNMARKED}{pcre.escape(audio_token)})")

        regex_special_mm_tokens = "|".join(token_groups) or r"(?!)"
        replacements_iters = {
            "image": iter(images_replacements),
            "video": iter(videos_replacements),
            "audio": iter(audio_replacements),
        }
        batch_replacement_offsets = []
        for batch_idx in range(len(text)):
            last = 0
            offset = 0
            replacement_offsets = []
            expanded_sample = []
            for m in pcre.finditer(regex_special_mm_tokens, text[batch_idx]):
                start, end = m.span()
                expanded_sample.append(text[batch_idx][last:start])

                # adjust spans using running offset if one sample has several MM data associated
                start_with_offset = start + offset

                mm_type = m.lastgroup
                replacement_text = next(replacements_iters[mm_type])
                replacement_offsets.append(
                    {
                        "type": mm_type,
                        "span": (start, end),
                        "new_span": (start_with_offset, start_with_offset + len(replacement_text)),
                        "text": m.group(),
                        "replacement": replacement_text,
                    }
                )
                expanded_sample.append(replacement_text)
                # update the offsets and the last position
                offset += len(replacement_text) - (end - start)
                last = end

            expanded_sample.append(text[batch_idx][last:])
            text[batch_idx] = "".join(expanded_sample)
            batch_replacement_offsets.append(replacement_offsets)
        return text, batch_replacement_offsets

    def create_mm_token_type_ids(self, input_ids: list) -> list[list[int]]:
        """
        Build per-token modality type IDs for a batch of token_id sequences.
        """
        mm_token_type_ids = []
        for tokenizer_input in input_ids:
            # Convert tensor rows to a list so `np.array` avoids NumPy 2.0's `__array__` copy-keyword deprecation.
            if not isinstance(tokenizer_input, list):
                tokenizer_input = tokenizer_input.tolist()
            tokenizer_input = np.array(tokenizer_input)
            mm_token_types = np.zeros_like(tokenizer_input)
            mm_token_types[np.isin(tokenizer_input, self.image_token_ids)] = 1
            mm_token_types[np.isin(tokenizer_input, self.video_token_ids)] = 2
            mm_token_types[np.isin(tokenizer_input, self.audio_token_ids)] = 3
            mm_token_type_ids.append(mm_token_types.tolist())
        return mm_token_type_ids

    @property
    def all_special_multimodal_tokens(self) -> list[str]:
        special_mm_tokens = [
            getattr(self, f"{modality}_token")
            for modality in ["image", "video", "audio"]
            if getattr(self, f"{modality}_token", None) is not None
        ]
        return special_mm_tokens

    @property
    def image_token_ids(self) -> list[int | None]:
        if _image_token_ids := getattr(self, "_image_token_ids", None):
            return _image_token_ids
        return [getattr(self, "image_token_id", None)]

    @image_token_ids.setter
    def image_token_ids(self, value: list[int | None]):
        setattr(self, "_image_token_ids", value)

    @property
    def video_token_ids(self) -> list[int | None]:
        if _video_token_ids := getattr(self, "_video_token_ids", None):
            return _video_token_ids
        return [getattr(self, "video_token_id", None)]

    @video_token_ids.setter
    def video_token_ids(self, value: list[int | None]):
        setattr(self, "_video_token_ids", value)

    @property
    def audio_token_ids(self) -> list[int | None]:
        if _audio_token_ids := getattr(self, "_audio_token_ids", None):
            return _audio_token_ids
        return [getattr(self, "audio_token_id", None)]

    @audio_token_ids.setter
    def audio_token_ids(self, value: list[int | None]):
        setattr(self, "_audio_token_ids", value)

    def check_argument_for_proper_class(self, argument_name, argument):
        """
        Checks the passed argument's class against the expected package class. In case of an unexpected
        mismatch between expected and actual class, an error is raise. Otherwise, the proper retrieved class
        is returned.
        """
        # If the exact attribute name is not in the mapping, use its canonical modality
        # (e.g., "encoder_tokenizer" -> "tokenizer")
        if argument_name not in (
            "audio_tokenizer",
            "audio_processor",
            "feature_extractor",
            "image_processor",
            "video_processor",
            "tokenizer",
        ):
            argument_name = _processor_modality(argument_name)

        if argument_name == "audio_tokenizer":
            proper_class = None
            class_name = ("HiggsAudioV2TokenizerModel", "DacModel", "LiquidCodecModel", "PocketTTSAudioTokenizerModel")
            valid = _is_audio_tokenizer(argument)
        elif argument_name == "tokenizer":
            from .tokenization import PreTrainedTokenizerBase

            proper_class = PreTrainedTokenizerBase
            class_name = ("PreTrainedTokenizerBase", "MistralCommonBackend")
            valid = _is_tokenizer(argument)
        elif argument_name in ("feature_extractor", "audio_processor"):
            proper_class = FeatureExtractionMixin
            class_name = "FeatureExtractionMixin"
            valid = _is_feature_extractor(argument)
        elif argument_name == "image_processor":
            from .image_processing_base import ImageProcessingMixin

            proper_class = ImageProcessingMixin
            class_name = "ImageProcessingMixin"
            valid = _is_image_processor(argument)
        elif argument_name == "video_processor":
            from .video_processing_utils import VideoProcessorMixin

            proper_class = VideoProcessorMixin
            class_name = "VideoProcessorMixin"
            valid = _is_video_processor(argument)
        else:
            raise ValueError(
                f"Cannot determine modality for attribute '{argument_name}'. "
                f"Attribute name must contain one of: {list(_PROCESSOR_MODALITIES)}"
            )

        if not valid:
            raise TypeError(
                f"Received a {type(argument).__name__} for argument {argument_name}, but a {class_name} was expected."
            )

        return proper_class

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes this instance to a Python dictionary.

        Returns:
            `dict[str, Any]`: Dictionary of all the attributes that make up this processor instance.
        """
        # Exclude tokenizer attributes before deepcopying to avoid copying large vocab/token structures.
        tokenizer_attributes = set()
        for attribute in self.__class__.get_attributes():
            if attribute in self.__dict__:
                if _processor_modality(attribute) == "tokenizer":
                    tokenizer_attributes.add(attribute)

        dict_to_copy = {k: v for k, v in self.__dict__.items() if k not in tokenizer_attributes}
        output = copy.deepcopy(dict_to_copy)

        # Get the kwargs in `__init__`.
        sig = inspect.signature(self.__init__)
        # Only save the attributes that are presented in the kwargs of `__init__`.
        # or in the attributes
        attrs_to_save = list(sig.parameters) + self.__class__.get_attributes()
        # extra attributes to be kept
        attrs_to_save += ["auto_map"]

        if "chat_template" in output:
            del output["chat_template"]

        def cast_array_to_list(dictionary):
            """
            Numpy arrays are not serialiazable but can be in pre-processing dicts.
            This function casts arrays to list, recusring through the nested configs as well.
            """
            for key, value in dictionary.items():
                if isinstance(value, np.ndarray):
                    dictionary[key] = value.tolist()
                elif isinstance(value, dict):
                    dictionary[key] = cast_array_to_list(value)
            return dictionary

        # Special case, add `audio_tokenizer` dict which points to model weights and path
        if "audio_tokenizer" in output:
            audio_tokenizer_dict = {
                "audio_tokenizer_class": self.audio_tokenizer.__class__.__name__,
                "audio_tokenizer_name_or_path": self.audio_tokenizer.name_or_path,
            }
            output["audio_tokenizer"] = audio_tokenizer_dict

        # Serialize attributes as a dict
        output = {
            k: v.to_dict() if _is_hub_mixin(v) else v
            for k, v in output.items()
            if (
                k in attrs_to_save  # keep all attributes that have to be serialized
                and v.__class__.__name__ != "BeamSearchDecoderCTC"  # remove attributes with that are objects
            )
        }
        output = cast_array_to_list(output)
        output["processor_class"] = self.__class__.__name__

        return output

    def to_json_string(self) -> str:
        """
        Serializes this instance to a JSON string.
        """
        dictionary = self.to_dict()

        return json.dumps(dictionary, indent=2, sort_keys=True) + "\n"

    def to_json_file(self, json_file_path: str | os.PathLike):
        """
        Save this instance to a JSON file.
        """
        with open(json_file_path, "w", encoding="utf-8") as writer:
            writer.write(self.to_json_string())

    def __repr__(self):
        attributes_repr = [f"- {name}: {repr(getattr(self, name))}" for name in self.get_attributes()]
        attributes_repr = "\n".join(attributes_repr)
        return f"{self.__class__.__name__}:\n{attributes_repr}\n\n{self.to_json_string()}"

    def save_pretrained(self, save_directory, push_to_hub: bool = False, **kwargs):
        """
        Saves the attributes of this processor (feature extractor, tokenizer...) in the specified directory so that it
        can be reloaded using the [`~ProcessorMixin.from_pretrained`] method.
        """
        os.makedirs(save_directory, exist_ok=True)

        if push_to_hub:
            commit_message = kwargs.pop("commit_message", None)
            repo_id = kwargs.pop("repo_id", save_directory.split(os.path.sep)[-1])
            repo_id = hf_api().create_repo(repo_id, exist_ok=True, **kwargs).repo_id
            files_timestamps = self._get_files_timestamps(save_directory)
        # If we have a custom config, we copy the file defining it in the folder and set the attributes so it can be
        # loaded from the Hub.
        if self._auto_class is not None:
            from .tokenization import PreTrainedTokenizerBase

            attrs = [getattr(self, attribute_name) for attribute_name in self.get_attributes()]
            configs = [(a.init_kwargs if isinstance(a, PreTrainedTokenizerBase) else a) for a in attrs]
            configs.append(self)
            custom_object_save(self, save_directory, config=configs)

        for attribute_name in self.get_attributes():
            attribute = getattr(self, attribute_name)

            if (modality := _processor_modality(attribute_name)) == "tokenizer":
                attribute._set_processor_class(self.__class__.__name__)
                # Save the tokenizer in its own vocab file. The other attributes are saved as part of `processor_config.json`
                if attribute_name == modality:
                    attribute.save_pretrained(save_directory)
                else:
                    # if a model has multiple tokenizers, save the additional tokenizers in their own folders.
                    attribute.save_pretrained(os.path.join(save_directory, attribute_name))
            elif attribute._auto_class is not None:
                custom_object_save(attribute, save_directory, config=attribute)

        if self._auto_class is not None:
            from .tokenization import PreTrainedTokenizerBase

            # We added an attribute to the init_kwargs of the tokenizers, which needs to be cleaned up.
            for attribute_name in self.get_attributes():
                attribute = getattr(self, attribute_name)
                if isinstance(attribute, PreTrainedTokenizerBase):
                    del attribute.init_kwargs["auto_map"]

        # If we save using the predefined names, we can load using `from_pretrained`
        # plus we save chat_template in its own file
        output_processor_file = os.path.join(save_directory, PROCESSOR_NAME)
        output_chat_template_file_jinja = os.path.join(save_directory, CHAT_TEMPLATE_FILE)
        chat_template_dir = os.path.join(save_directory, CHAT_TEMPLATE_DIR)

        # Save `chat_template` in its own file. We can't get it from `processor_dict` as we popped it in `to_dict`
        # to avoid serializing chat template in json config file. So let's get it from `self` directly
        if isinstance(self.chat_template, str):
            # New format for single templates is to save them as chat_template.jinja
            with open(output_chat_template_file_jinja, "w", encoding="utf-8") as f:
                f.write(self.chat_template)
            logger.info(f"chat template saved in {output_chat_template_file_jinja}")
        elif isinstance(self.chat_template, dict):
            # New format for multiple templates is to save the default as chat_template.jinja
            # and the other templates in the chat_templates/ directory
            for template_name, template in self.chat_template.items():
                if template_name == "default":
                    with open(output_chat_template_file_jinja, "w", encoding="utf-8") as f:
                        f.write(self.chat_template["default"])
                    logger.info(f"chat template saved in {output_chat_template_file_jinja}")
                else:
                    os.makedirs(chat_template_dir, exist_ok=True)
                    template_filepath = os.path.join(chat_template_dir, f"{template_name}.jinja")
                    # template_name is an untrusted dict key; reject path traversal (CWE-22)
                    if Path(template_filepath).resolve().parent != Path(chat_template_dir).resolve():
                        raise ValueError(f"Invalid chat template name: {template_name!r}")
                    with open(template_filepath, "w", encoding="utf-8") as f:
                        f.write(template)
                    logger.info(f"chat template saved in {template_filepath}")

        # Create a unified `preprocessor_config.json` and save all attributes as a composite config, except for tokenizers
        self.to_json_file(output_processor_file)
        logger.info(f"processor saved in {output_processor_file}")
        return_files = [output_processor_file]

        if push_to_hub:
            self._upload_modified_files(
                save_directory,
                repo_id,
                files_timestamps,
                commit_message=commit_message,
                token=kwargs.get("token"),
            )

        return return_files

    @classmethod
    def get_processor_dict(
        cls, pretrained_model_name_or_path: str | os.PathLike, **kwargs
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """
        From a `pretrained_model_name_or_path`, resolve to a dictionary of parameters, to be used for instantiating
        a processor of type [`~processing_utils.ProcessingMixin`] using `from_dict`.
        """
        # The audio tokenizer (if any) lives in another repository: it gets the Hub access and placement kwargs only, not
        # the ones that locate files in this repository (`revision`, `subfolder`) or override sub-processors.
        audio_tokenizer_kwargs = {key: kwargs[key] for key in _AUDIO_TOKENIZER_KWARGS if key in kwargs}

        cache_dir = kwargs.pop("cache_dir", None)
        force_download = kwargs.pop("force_download", False)
        proxies = kwargs.pop("proxies", None)
        token = kwargs.pop("token", None)
        local_files_only = kwargs.pop("local_files_only", False)
        revision = kwargs.pop("revision", None)
        subfolder = kwargs.pop("subfolder", "")

        # Resolve the revision once, so that the template listing and all the files below come from the same repo state
        revision = resolve_revision(
            pretrained_model_name_or_path,
            revision,
            token=token,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )

        from_pipeline = kwargs.pop("_from_pipeline", None)
        from_auto_class = kwargs.pop("_from_auto", False)

        user_agent = {"file_type": "processor", "from_auto_class": from_auto_class}
        if from_pipeline is not None:
            user_agent["using_pipeline"] = from_pipeline

        if is_offline_mode() and not local_files_only:
            logger.info("Offline mode: forcing local_files_only=True")
            local_files_only = True

        pretrained_model_name_or_path = str(pretrained_model_name_or_path)
        is_local = os.path.isdir(pretrained_model_name_or_path)
        if os.path.isdir(pretrained_model_name_or_path):
            processor_file = os.path.join(pretrained_model_name_or_path, PROCESSOR_NAME)

        additional_chat_template_files = {}
        resolved_additional_chat_template_files = {}
        if os.path.isfile(pretrained_model_name_or_path):
            resolved_processor_file = pretrained_model_name_or_path
            # can't load chat-template and audio tokenizer when given a file as pretrained_model_name_or_path
            resolved_chat_template_file = None
            resolved_raw_chat_template_file = None
            resolved_audio_tokenizer_file = None
            is_local = True
        else:
            if is_local:
                template_dir = Path(pretrained_model_name_or_path, CHAT_TEMPLATE_DIR)
                if template_dir.is_dir():
                    for template_file in template_dir.glob("*.jinja"):
                        template_name = template_file.stem
                        additional_chat_template_files[template_name] = f"{CHAT_TEMPLATE_DIR}/{template_file.name}"
            else:
                try:
                    for template in list_repo_templates(
                        pretrained_model_name_or_path,
                        local_files_only=local_files_only,
                        revision=revision,
                        cache_dir=cache_dir,
                        token=token,
                    ):
                        template = template.removesuffix(".jinja")
                        additional_chat_template_files[template] = f"{CHAT_TEMPLATE_DIR}/{template}.jinja"
                except EntryNotFoundError:
                    pass  # No template dir means no template files
            processor_file = PROCESSOR_NAME

            try:
                # Load from local folder or from cache or download from model Hub and cache
                resolved_processor_file = cached_file(
                    pretrained_model_name_or_path,
                    processor_file,
                    cache_dir=cache_dir,
                    force_download=force_download,
                    proxies=proxies,
                    local_files_only=local_files_only,
                    token=token,
                    user_agent=user_agent,
                    revision=revision,
                    subfolder=subfolder,
                    _raise_exceptions_for_missing_entries=False,
                )

                # chat_template.json is a legacy file used by the processor class
                # a raw chat_template.jinja is preferred in future
                resolved_chat_template_file = cached_file(
                    pretrained_model_name_or_path,
                    _LEGACY_PROCESSOR_CHAT_TEMPLATE_FILE,
                    cache_dir=cache_dir,
                    force_download=force_download,
                    proxies=proxies,
                    local_files_only=local_files_only,
                    token=token,
                    user_agent=user_agent,
                    revision=revision,
                    subfolder=subfolder,
                    _raise_exceptions_for_missing_entries=False,
                )

                resolved_raw_chat_template_file = cached_file(
                    pretrained_model_name_or_path,
                    CHAT_TEMPLATE_FILE,
                    cache_dir=cache_dir,
                    force_download=force_download,
                    proxies=proxies,
                    local_files_only=local_files_only,
                    token=token,
                    user_agent=user_agent,
                    revision=revision,
                    subfolder=subfolder,
                    _raise_exceptions_for_missing_entries=False,
                )

                resolved_additional_chat_template_files = {
                    template_name: cached_file(
                        pretrained_model_name_or_path,
                        template_file,
                        cache_dir=cache_dir,
                        force_download=force_download,
                        proxies=proxies,
                        local_files_only=local_files_only,
                        token=token,
                        user_agent=user_agent,
                        revision=revision,
                        subfolder=subfolder,
                        _raise_exceptions_for_missing_entries=False,
                    )
                    for template_name, template_file in additional_chat_template_files.items()
                }

                resolved_audio_tokenizer_file = cached_file(
                    pretrained_model_name_or_path,
                    _AUDIO_TOKENIZER_NAME,
                    cache_dir=cache_dir,
                    force_download=force_download,
                    proxies=proxies,
                    local_files_only=local_files_only,
                    token=token,
                    user_agent=user_agent,
                    revision=revision,
                    subfolder=subfolder,
                    _raise_exceptions_for_missing_entries=False,
                )
            except OSError:
                # Raise any environment error raise by `cached_file`. It will have a helpful error message adapted to
                # the original exception.
                raise
            except Exception:
                # For any other exception, we throw a generic error.
                raise OSError(
                    f"Can't load processor for '{pretrained_model_name_or_path}'. If you were trying to load"
                    " it from 'https://huggingface.co/models', make sure you don't have a local directory with the"
                    f" same name. Otherwise, make sure '{pretrained_model_name_or_path}' is the correct path to a"
                    f" directory containing a {PROCESSOR_NAME} file"
                )

        # Add chat template as kwarg before returning because most models don't have processor config
        if resolved_chat_template_file is not None:
            # This is the legacy path
            with open(resolved_chat_template_file, encoding="utf-8") as reader:
                chat_template_json = json.loads(reader.read())
                chat_templates = {"default": chat_template_json["chat_template"]}
                if resolved_additional_chat_template_files:
                    raise ValueError(
                        "Cannot load chat template due to conflicting files - this checkpoint combines "
                        "a legacy chat_template.json file with separate template files, which is not "
                        "supported. To resolve this error, replace the legacy chat_template.json file "
                        "with a modern chat_template.jinja file."
                    )
        else:
            chat_templates = {
                template_name: open(template_file, "r", encoding="utf-8").read()
                for template_name, template_file in resolved_additional_chat_template_files.items()
            }
            if resolved_raw_chat_template_file is not None:
                with open(resolved_raw_chat_template_file, "r", encoding="utf-8") as reader:
                    chat_templates["default"] = reader.read()
        if isinstance(chat_templates, dict) and "default" in chat_templates and len(chat_templates) == 1:
            chat_templates = chat_templates["default"]  # Flatten when we just have a single template/file

        # Existing processors on the Hub created before #27761 being merged don't have `processor_config.json` (if not
        # updated afterward), and we need to keep `from_pretrained` work. So here it fallbacks to the empty dict.
        # (`cached_file` called using `_raise_exceptions_for_missing_entries=False` to avoid exception)
        # However, for models added in the future, we won't get the expected error if this file is missing.
        if resolved_processor_file is None:
            # In any case we need to pass `chat_template` if it is available
            processor_dict = {}
        else:
            try:
                # Load processor dict
                with open(resolved_processor_file, encoding="utf-8") as reader:
                    text = reader.read()
                processor_dict = json.loads(text)

            except json.JSONDecodeError:
                raise OSError(
                    f"It looks like the config file at '{resolved_processor_file}' is not a valid JSON file."
                )

        if is_local:
            logger.info(f"loading configuration file {resolved_processor_file}")
        else:
            logger.info(f"loading configuration file {processor_file} from cache at {resolved_processor_file}")

        if processor_dict.get("chat_template") is not None:
            logger.warning_once(
                "Chat templates should be in a 'chat_template.jinja' file but found key='chat_template' "
                "in the processor's config. Make sure to move your template to its own file."
            )
        elif chat_templates:
            processor_dict["chat_template"] = chat_templates

        # Audio tokenizer needs to load the model checkpoint first, because the saved
        # json file contains only references to the model path and repo id
        if resolved_audio_tokenizer_file is not None or "audio_tokenizer" in processor_dict:
            if resolved_audio_tokenizer_file is not None:
                reader = open(resolved_audio_tokenizer_file, "r", encoding="utf-8")
                audio_tokenizer_dict = reader.read()
                audio_tokenizer_dict = json.loads(audio_tokenizer_dict)
            else:
                audio_tokenizer_dict = processor_dict["audio_tokenizer"]

            audio_tokenizer_class = cls.get_possibly_dynamic_module(audio_tokenizer_dict["audio_tokenizer_class"])
            audio_tokenizer_path = audio_tokenizer_dict["audio_tokenizer_name_or_path"]
            processor_dict["audio_tokenizer"] = audio_tokenizer_class.from_pretrained(
                audio_tokenizer_path, **audio_tokenizer_kwargs
            )

        return processor_dict, kwargs

    @classmethod
    def from_args_and_dict(cls, args, processor_dict: dict[str, Any], **kwargs):
        """
        Instantiates a type of [`~processing_utils.ProcessingMixin`] from a Python dictionary of parameters.
        """
        logger.warning_once(
            "`ProcessorMixin.from_args_and_dict` is deprecated and will be removed in future versions. "
            "Call `ProcessorMixin.from_dict` instead with keyword-only arguments!"
        )

        processor_dict = processor_dict.copy()
        return_unused_kwargs = kwargs.pop("return_unused_kwargs", False)

        # We have to pop up some unused (but specific) kwargs and then validate that it doesn't contain unused kwargs
        # If we don't pop, some specific kwargs will raise a warning or error
        for unused_kwarg in cls.get_attributes() + ["auto_map", "processor_class"]:
            processor_dict.pop(unused_kwarg, None)

        # override processor_dict with given kwargs
        processor_dict.update(kwargs)

        # check if there is an overlap between args and processor_dict
        accepted_args_and_kwargs = cls.__init__.__code__.co_varnames[: cls.__init__.__code__.co_argcount][1:]

        # validate both processor_dict and given kwargs
        unused_kwargs, valid_kwargs = cls.validate_init_kwargs(
            processor_config=processor_dict, valid_kwargs=accepted_args_and_kwargs
        )

        # update args that are already in processor_dict to avoid duplicate arguments
        args_to_update = {
            i: valid_kwargs.pop(arg)
            for i, arg in enumerate(accepted_args_and_kwargs)
            if (arg in valid_kwargs and i < len(args))
        }
        args = [args_to_update.get(i, arg) for i, arg in enumerate(args)]

        # instantiate processor with used (and valid) kwargs only
        processor = cls(*args, **valid_kwargs)

        logger.info(f"Processor {processor}")
        if return_unused_kwargs:
            return processor, unused_kwargs
        else:
            return processor

    @classmethod
    def from_dict(cls, processor_dict: dict[str, Any], **kwargs):
        """
        Instantiates a type of [`~processing_utils.ProcessingMixin`] from a Python dictionary of parameters.
        """
        processor_dict = processor_dict.copy()
        return_unused_kwargs = kwargs.pop("return_unused_kwargs", False)

        # We have to pop up some unused (but specific) kwargs and then validate that it doesn't contain unused kwargs
        # If we don't pop, some specific kwargs will raise a warning or error
        for unused_kwarg in ["auto_map", "processor_class"]:
            processor_dict.pop(unused_kwarg, None)

        # override processor_dict with given kwargs
        processor_dict.update(kwargs)

        # check if there is an overlap between args and processor_dict
        accepted_args_and_kwargs = cls.__init__.__code__.co_varnames[: cls.__init__.__code__.co_argcount][1:]
        accepted_args_and_kwargs += tuple(cls.get_attributes())

        # validate both processor_dict and given kwargs
        unused_kwargs, valid_kwargs = cls.validate_init_kwargs(
            processor_config=processor_dict, valid_kwargs=accepted_args_and_kwargs
        )

        # instantiate processor with used (and valid) kwargs only
        processor = cls(**valid_kwargs)

        logger.info(f"Processor {processor}")
        if return_unused_kwargs:
            return processor, unused_kwargs
        else:
            return processor

    def _merge_kwargs(
        self,
        ModelProcessorKwargs: ProcessingKwargs | None = None,
        tokenizer_init_kwargs: dict | None = None,
        **kwargs,
    ) -> dict[str, dict]:
        """
        Method to merge dictionaries of kwargs cleanly separated by modality within a Processor instance.
        """
        if ModelProcessorKwargs is None:
            ModelProcessorKwargs = self.valid_processor_kwargs

        # holding a copy to avoid mutating user-provided arguments
        # Use deepcopy to also copy nested dicts (like videos_kwargs) that will be modified via pop()
        kwargs = copy.deepcopy(kwargs)

        # Initialize dictionaries
        output_kwargs = {
            "text_kwargs": {},
            "images_kwargs": {},
            "audio_kwargs": {},
            "videos_kwargs": {},
        }

        map_preprocessor_kwargs = {
            "text_kwargs": "tokenizer",
            "images_kwargs": "image_processor",
            "audio_kwargs": "feature_extractor",
            "videos_kwargs": "video_processor",
        }

        possible_modality_keywords = {"text", "audio", "videos", "images"}

        modality_valid_kwargs = {}
        for modality in map_preprocessor_kwargs:
            # typed dict from e.g. ModelProcessorKwargs.images_kwargs
            valid_kwargs = set(ModelProcessorKwargs.__annotations__[modality].__annotations__)
            # typed dict from modality-specific processor.valid_kwargs
            # This is necessary because processor.valid_kwargs.images_kwargs == processor.image_processor.valid_kwargs
            # is not always the case as the image processor (or any other modality) can be from a different model.
            # E.g. when loading the image processor from a config.
            preprocessor = getattr(self, map_preprocessor_kwargs[modality], None)
            preprocessor_valid_kwargs = getattr(getattr(preprocessor, "valid_kwargs", None), "__annotations__", {})
            modality_valid_kwargs[modality] = set(valid_kwargs).union(preprocessor_valid_kwargs)

        valid_kwarg_to_modalities = defaultdict(list)
        for modality, valid_kwargs in modality_valid_kwargs.items():
            for key in valid_kwargs:
                valid_kwarg_to_modalities[key].append(modality)

        # 7): flat, not modality-specific processor attributes
        for key in ModelProcessorKwargs.__annotations__:
            if key not in map_preprocessor_kwargs and hasattr(self, key):
                output_kwargs[key] = copy.copy(getattr(self, key))

        processor_kwargs_defaults = getattr(ModelProcessorKwargs, "_defaults", {})
        for modality in map_preprocessor_kwargs:
            # 7): modality-specific processor attributes
            output_kwargs[modality].update(getattr(self, modality, {}).copy())

            # 6): _defaults overrides (BC)
            output_kwargs[modality].update(processor_kwargs_defaults.get(modality, {}).copy())

        # 5): update defaults with arguments from tokenizer init
        if tokenizer_init_kwargs is not None:
            for key in valid_kwarg_to_modalities:
                if key in tokenizer_init_kwargs:
                    # Yes, we update all modalities with tokenizer defaults. This is no bug.
                    for modality in valid_kwarg_to_modalities[key]:
                        output_kwargs[modality][key] = getattr(self.tokenizer, key, tokenizer_init_kwargs[key])

        # 4): `_defaults.common_kwargs` overrides (BC)
        common_kwargs = processor_kwargs_defaults.get("common_kwargs", {}).copy()
        # 3): common_kwargs passed by user (BC)
        common_kwargs.update(kwargs.pop("common_kwargs", {}))
        for modality in map_preprocessor_kwargs:
            output_kwargs[modality].update(common_kwargs)

        # BC: processor kwargs that used to be text kwargs. Remove in v5.29.0.
        mirrored_text_kwargs = ("return_mm_token_type_ids", "return_text_replacement_offsets")

        # kwargs passed by user
        for key, value in kwargs.items():
            if key in modality_valid_kwargs:
                # 2) key is modality-specific kwarg, e.g. "text_kwargs"
                modality = key
                for subkey, subvalue in value.items():
                    # BC: Remove in v5.29.0
                    if subkey in mirrored_text_kwargs and kwargs.get(subkey) == subvalue:
                        continue
                    if subkey in kwargs and subkey in modality_valid_kwargs[modality]:
                        raise ValueError(
                            f"Keyword argument {subkey} was passed two times:\n"
                            f"in a dictionary for {modality} and as a **kwarg."
                        )
                    output_kwargs[modality][subkey] = subvalue
            elif key in ModelProcessorKwargs.__annotations__:
                # 1) key is a processor kwarg, don't propagate to modality-specific kwargs
                output_kwargs[key] = value
            elif key in valid_kwarg_to_modalities:
                # 1) key is a valid kwarg for one or more modality-specific kwargs (BC)
                for modality in valid_kwarg_to_modalities[key]:
                    output_kwargs[modality][key] = value
            elif key not in possible_modality_keywords:
                logger.warning_once(
                    f"Keyword argument `{key}` is not a valid argument for this processor and will be ignored."
                )

        # BC: Copy legacy kwargs into text_kwargs. Remove in v5.29.0.
        for key in mirrored_text_kwargs:
            if key in kwargs.get("text_kwargs", {}) and key not in kwargs:
                logger.warning_once(
                    f"Passing `{key}` in `text_kwargs` is deprecated and will be removed in v5.29.0. "
                    "Pass it directly to the processor instead."
                )
            if key in kwargs:
                output_kwargs["text_kwargs"][key] = output_kwargs[key]
            elif key in output_kwargs["text_kwargs"]:
                output_kwargs[key] = output_kwargs["text_kwargs"][key]

        # Validate flat processor kwargs
        flat_kwargs = {
            key: value
            for key, value in output_kwargs.items()
            if not is_typeddict(ModelProcessorKwargs.__annotations__.get(key)) and key != "common_kwargs"
        }
        validate_typed_dict(ModelProcessorKwargs, flat_kwargs)

        # Validate modality-specific kwargs
        for modality, typed_dict_obj in ModelProcessorKwargs.__annotations__.items():
            if not is_typeddict(typed_dict_obj):
                continue
            elif modality in map_preprocessor_kwargs:
                # Same trick as for modality_valid_kwargs. Processor and preprocessor kwargs
                # are not necessarily the same.
                preprocessor = getattr(self, map_preprocessor_kwargs[modality], None)
                if preprocessor is None or getattr(preprocessor, "valid_kwargs", None) is None:
                    continue
                preprocessor_typed_dict_obj = getattr(preprocessor, "valid_kwargs")
                typed_dict_obj = _merge_typed_dict(preprocessor_typed_dict_obj, typed_dict_obj)

            validate_typed_dict(typed_dict_obj, output_kwargs[modality])

        return output_kwargs

    @classmethod
    def from_pretrained(
        cls: type[SpecificProcessorType],
        pretrained_model_name_or_path: str | os.PathLike,
        cache_dir: str | os.PathLike | None = None,
        force_download: bool = False,
        local_files_only: bool = False,
        token: str | bool | None = None,
        revision: str = "main",
        **kwargs,
    ) -> SpecificProcessorType:
        """
        Instantiate a processor associated with a pretrained model.
        """
        kwargs["cache_dir"] = cache_dir
        kwargs["force_download"] = force_download
        kwargs["local_files_only"] = local_files_only
        # Resolve the revision once, so that the processor config and all its sub-processors come from the same repo state.
        kwargs["revision"] = resolve_revision(
            pretrained_model_name_or_path,
            revision,
            token=token,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )

        if token is not None:
            kwargs["token"] = token

        original_kwargs = kwargs.copy()

        # Get processor_dict first so we can use it to instantiate non-tokenizer sub-processors
        processor_dict, kwargs = cls.get_processor_dict(pretrained_model_name_or_path, **kwargs)
        processor_dict, kwargs = cls._resolve_subprocessors(
            pretrained_model_name_or_path, processor_dict, **original_kwargs
        )
        return cls.from_dict(processor_dict, **kwargs)

    @classmethod
    def get_attributes(cls):
        args_in_init = inspect.signature(cls.__init__).parameters.keys()
        attributes = []
        for sub_processor_type in args_in_init:
            # don't treat audio_tokenizer as an attribute
            if sub_processor_type == "audio_tokenizer":
                continue
            if any(modality in sub_processor_type for modality in _PROCESSOR_MODALITIES):
                attributes.append(sub_processor_type)

        # Legacy processors may not override `__init__` and instead expose modality
        # attributes via `<attribute>_class`. In that case, `args_in_init` only exposes
        # `*args`/`**kwargs`, so we need to infer the attributes from those class-level
        # hints to keep backward compatibility (e.g. dynamic processors stored on the Hub).
        if not attributes:
            for attribute_name, value in cls.__dict__.items():
                if value is None or attribute_name == "audio_tokenizer_class" or not attribute_name.endswith("_class"):
                    continue
                inferred_attribute = attribute_name[: -len("_class")]
                if inferred_attribute == "audio_tokenizer":
                    continue
                if any(modality in inferred_attribute for modality in _PROCESSOR_MODALITIES):
                    attributes.append(inferred_attribute)

        return attributes

    @classmethod
    def register_for_auto_class(cls, auto_class="AutoProcessor"):
        """
        Register this class with a given auto class.
        """
        if not isinstance(auto_class, str):
            auto_class = auto_class.__name__

        from ..native import auto as auto_module

        if auto_class != "AutoProcessor" and not hasattr(auto_module, auto_class):
            raise ValueError(f"{auto_class} is not a valid auto class.")

        cls._auto_class = auto_class

    @classmethod
    def _load_tokenizer_from_pretrained(
        cls, sub_processor_type, pretrained_model_name_or_path, subfolder="", **kwargs
    ):
        """
        Load a tokenizer attribute from given `model_id`. If processor has custom tokenizer,
        try loading it from subfolder with fallback to `model_id` root.
        """
        from ..native.auto import NativeTokenizer as auto_processor_class

        if sub_processor_type == "tokenizer":
            # Primary tokenizer: load from root
            tokenizer = auto_processor_class.from_pretrained(
                pretrained_model_name_or_path, subfolder=subfolder, **kwargs
            )
        else:
            # Additional tokenizer: load from subfolder (e.g., "decoder_tokenizer")
            tokenizer_subfolder = os.path.join(subfolder, sub_processor_type) if subfolder else sub_processor_type
            try:
                tokenizer = auto_processor_class.from_pretrained(
                    pretrained_model_name_or_path, subfolder=tokenizer_subfolder, **kwargs
                )
            except (OSError, ValueError):
                fallback_folder = "the root directory" if not subfolder else f"subfolder `{subfolder}`"
                logger.warning(
                    f"Could not load tokenizer from subfolder `{tokenizer_subfolder}`. "
                    f"Falling back to loading from {fallback_folder}. "
                    f"This behavior is deprecated and will be removed in a future version."
                )
                tokenizer = auto_processor_class.from_pretrained(
                    pretrained_model_name_or_path, subfolder=subfolder, **kwargs
                )
        return tokenizer

    @classmethod
    def _resolve_subprocessors(cls, pretrained_model_name_or_path, processor_dict, **kwargs):
        """
        Identify and instantiate the subcomponents of Processor classes, such as image processors, tokenizers,
        and feature extractors.
        """
        keys_to_remove = set({"return_unused_kwargs"})
        processor_sig = list(inspect.signature(cls.__init__).parameters)

        sub_processors = cls.get_attributes()
        for sub_processor_type in sub_processors:
            # user-provided and already loaded sub-processor, skip loading it again!
            if (attribute := kwargs.pop(sub_processor_type, None)) is not None:
                processor_dict[sub_processor_type] = attribute
                continue

            if "tokenizer" in sub_processor_type:
                tokenizer = cls._load_tokenizer_from_pretrained(
                    sub_processor_type, pretrained_model_name_or_path, **kwargs
                )
                processor_dict[sub_processor_type] = tokenizer
            elif (
                isinstance(processor_dict.get(sub_processor_type), dict)
                or processor_dict.get(sub_processor_type) is None
            ):
                from ..native.auto import NativeProcessor

                config = kwargs.get("config")
                backend = kwargs.get("backend")
                model_type = kwargs.get("model_type") or getattr(config, "model_type", None)
                sub_processor_kwargs = {
                    key: value for key, value in kwargs.items() if key not in {"config", "backend", "model_type"}
                }
                sub_processor_class = NativeProcessor.sub_processor_class(
                    cls,
                    sub_processor_type,
                    pretrained_model_name_or_path,
                    model_type=model_type,
                    config=config,
                    backend=backend,
                    **sub_processor_kwargs,
                )
                if hasattr(cls, sub_processor_type + "_class"):
                    declared = getattr(cls, sub_processor_type + "_class")
                    if isinstance(declared, str):
                        logger.warning_once(
                            f"`{cls.__name__}` defines `{sub_processor_type}_class = '{declared}'`, "
                            "which is deprecated. Register the correct mapping in the package auto registry instead.",
                        )
                        sub_processor_class = cls.get_possibly_dynamic_module(declared)

                sub_processor = sub_processor_class.from_pretrained(
                    pretrained_model_name_or_path,
                    **{**kwargs, "return_unused_kwargs": True},
                )
                # Sub-processors may not support `return_unused_kwargs` and return the bare object:
                # then none of the kwargs counts as used.
                sub_processor, unused_kwargs = (
                    sub_processor if isinstance(sub_processor, tuple) else (sub_processor, kwargs)
                )
                keys_to_remove.update({k for k in kwargs if k not in unused_kwargs and k not in processor_sig})
                processor_dict[sub_processor_type] = sub_processor

        for k in keys_to_remove:
            kwargs.pop(k, None)
        return processor_dict, kwargs

    @staticmethod
    def get_possibly_dynamic_module(module_name):
        from ..native.auto import _by_name

        resolved = _by_name(module_name)
        if resolved is not None:
            return resolved
        raise ValueError(
            f"Could not find module {module_name} in the package auto registry. If this is a custom class, "
            f"it should be registered in the package auto registry so that other functions can find it!"
        )

    def batch_decode(self, *args, **kwargs):
        """
        This method forwards all its arguments to PreTrainedTokenizer's [`~PreTrainedTokenizer.batch_decode`].
        """
        if not hasattr(self, "tokenizer"):
            raise ValueError(f"Cannot batch decode text: {self.__class__.__name__} has no tokenizer.")
        return self.tokenizer.batch_decode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        """
        This method forwards all its arguments to PreTrainedTokenizer's [`~PreTrainedTokenizer.decode`].
        """
        if not hasattr(self, "tokenizer"):
            raise ValueError(f"Cannot decode text: {self.__class__.__name__} has no tokenizer.")
        return self.tokenizer.decode(*args, **kwargs)

    @property
    def unused_input_names(self) -> list[str]:
        "Input names returned always by subprocessors but not used in model's `forward`"
        return []

    @property
    def model_input_names(self) -> list[str]:
        model_input_names = []
        for attribute_name in self.get_attributes():
            attribute = getattr(self, attribute_name, None)
            if attribute is not None:
                attr_input_names = getattr(attribute, "model_input_names")
                model_input_names.extend(attr_input_names)
        return [name for name in model_input_names if name not in self.unused_input_names]

    @staticmethod
    def validate_init_kwargs(processor_config, valid_kwargs):
        kwargs_from_config = set(processor_config.keys())
        valid_kwargs_set = set(valid_kwargs)

        unused_keys = kwargs_from_config - valid_kwargs_set
        valid_keys = kwargs_from_config & valid_kwargs_set

        unused_kwargs = {k: processor_config[k] for k in unused_keys} if unused_keys else {}
        valid_kwargs = {k: processor_config[k] for k in valid_keys} if valid_keys else {}

        return unused_kwargs, valid_kwargs

    def _multimodal_inputs_from_conversations(
        self,
        conversations: list[list[dict[str, str]]],
        audio_loading_params: dict,
        load_audio_from_video: bool = False,
    ):
        """
        Traverse through conversation and extract all provided multimodal data,
        including URL/path or already decoded inputs. Images and video are returned
        in nested format while audio is flattened into a single list for all batches.
        """
        if getattr(self, "reorder_tool_results_in_template_order", False):
            conversations = [_tool_results_in_template_order(conversation) for conversation in conversations]

        batch_images, batch_videos, batch_audios = [], [], []
        for conversation in conversations:
            images, videos = [], []
            for message in conversation:
                content = message.get("content") or []
                if isinstance(content, str):
                    continue

                new_content = []  # don't modify user's dict in-place!

                # Single pass so that audio keeps the exact order of the conversation.
                # Audio models do not accept nested list of audios (yet!) so we construct a flat input audio list
                for block, next_block in zip(content, [*content[1:], None]):
                    new_content.append(block)
                    block_type = block["type"]
                    if block_type == "image":
                        images.extend(block[key] for key in ["image", "url", "path", "base64"] if key in block)
                    elif block_type == "video":
                        video_fnames = [block[key] for key in ["video", "url", "path"] if key in block]
                        videos.extend(video_fnames)
                        if load_audio_from_video:
                            batch_audios.extend(load_audio(fname, **audio_loading_params) for fname in video_fnames)
                            # One audio entry per video, right after it, so the template emits the `audio` token in the same spot.
                            # Deprecated since we dont want to dummy-insert, let users choose where to put audio!
                            if next_block != {"type": "audio"}:
                                new_content.append({"type": "audio"})
                                logger.warning_once(
                                    "When setting `load_audio_from_video=True` you must add an empty `audio` entry after each video in the conversation. "
                                    "From v5.25 the entry will NOT be added automatically when calling `processor.apply_chat_template()`"
                                )
                    elif block_type == "audio":
                        audio_fnames = [block[key] for key in ["audio", "url", "path"] if key in block]
                        batch_audios.extend(load_audio(fname, **audio_loading_params) for fname in audio_fnames)

                message["content"] = new_content

            # Currently all processors can accept nested list of batches, but not flat list of visuals
            # So we'll make a batched list of images and let the processor handle it
            batch_images.append(images)
            batch_videos.append(videos)
        return batch_images, batch_videos, batch_audios, {}

    def _resolve_chat_template(self, chat_template: str | None) -> str:
        """Return the template string to render, resolving defaults and template names."""
        if chat_template is None:
            if isinstance(self.chat_template, dict) and "default" in self.chat_template:
                return self.chat_template["default"]
            if isinstance(self.chat_template, dict):
                raise ValueError(
                    'The processor has multiple chat templates but none of them are named "default". You need to specify'
                    " which one to use by passing the `chat_template` argument. Available templates are: "
                    f"{', '.join(self.chat_template.keys())}"
                )
            if self.chat_template is not None:
                return self.chat_template
            raise ValueError("Cannot use apply_chat_template because this processor does not have a chat template.")

        if isinstance(self.chat_template, dict) and chat_template in self.chat_template:
            # It's the name of a template, not a full template string
            return self.chat_template[chat_template]
        # It's a template string, render it directly
        return chat_template

    def _prepare_processor_kwargs(
        self,
        chat_template: str,
        processor_kwargs: dict,
        kwargs: dict,
        add_generation_prompt: bool,
        continue_final_message: bool,
        return_assistant_tokens_mask: bool,
    ) -> dict:
        """Handle legacy **kwargs, validate flag combinations, and set offset-mapping options."""
        # Users might still be passing processing kwargs in `**kwargs` so we need to filter
        # out additional kwargs that the template expects via Jinja2 template introspection
        template_kwargs = _get_template_variables(chat_template)
        processor_kwargs_from_kwargs = {k: v for k, v in kwargs.items() if k not in template_kwargs}
        if processor_kwargs_from_kwargs:
            processor_kwargs = processor_kwargs.copy()
            logger.warning(
                "Kwargs passed to `processor.__call__` have to be in `processor_kwargs` dict, not in `**kwargs`"
            )
            processor_kwargs.update(processor_kwargs_from_kwargs)

        # Check if tokenizer is fast - use backend attribute if available, otherwise fall back to class name
        is_tokenizers_fast = False
        if hasattr(self, "tokenizer"):
            if hasattr(self.tokenizer, "backend"):
                is_tokenizers_fast = self.tokenizer.backend == "tokenizers"
            else:
                # Fallback to class name check
                is_tokenizers_fast = self.tokenizer.__class__.__name__.endswith("Fast")

        if continue_final_message:
            if add_generation_prompt:
                raise ValueError(
                    "continue_final_message and add_generation_prompt are not compatible. Use continue_final_message when you want the model to continue the final message, and add_generation_prompt when you want to add a header that will prompt it to start a new assistant message instead."
                )
            if return_assistant_tokens_mask:
                raise ValueError("continue_final_message is not compatible with return_assistant_tokens_mask.")

        if return_assistant_tokens_mask:
            if not is_tokenizers_fast:
                raise ValueError(
                    "`return_assistant_tokens_mask` is not possible with slow tokenizers. Make sure you have `tokenizers` installed. "
                    "If the error persists, open an issue to support a Fast tokenizer for your model."
                )
            # force offset mapping so we can infer token boundaries
            processor_kwargs["return_offsets_mapping"] = True
            processor_kwargs["return_text_replacement_offsets"] = True

        return processor_kwargs

    def _resolve_audio_loading_params(self, processor_kwargs: dict) -> dict:
        """Pick the sampling rate and backend used to load audio files."""
        audio_kwargs_from_user = processor_kwargs.get("audio_kwargs", {})

        sampling_rate = processor_kwargs.get("sampling_rate", audio_kwargs_from_user.get("sampling_rate"))
        if sampling_rate is None:
            if hasattr(self._audio_processor, "sampling_rate"):
                sampling_rate = self._audio_processor.sampling_rate
            else:
                sampling_rate = 16_000

        backend = processor_kwargs.get("load_audio_backend", audio_kwargs_from_user.get("load_audio_backend"))
        if backend is None:
            default_audio_kwargs = {
                **getattr(self, "audio_kwargs", {}),
                **getattr(self.valid_processor_kwargs, "_defaults", {}).get("audio_kwargs", {}),
            }
            backend = default_audio_kwargs.get("load_audio_backend", "auto")

        return {"sampling_rate": sampling_rate, "backend": backend}

    def _normalize_conversations(self, conversation) -> tuple[list, bool]:
        """Batch a single conversation if needed, drop the keys whose value is None, and convert OpenAI image_url
        blocks to HF image blocks."""
        if isinstance(conversation, (list, tuple)) and (
            isinstance(conversation[0], (list, tuple)) or hasattr(conversation[0], "messages")
        ):
            is_batched = True
            conversations = conversation
        else:
            is_batched = False
            conversations = [conversation]

        # Normalize: convert message objects to dicts and drop the keys whose value is None
        conversations = [_normalize_chat_messages(conversation) for conversation in conversations]

        # Normalize OpenAI-style "image_url" content blocks to HuggingFace-style "image" blocks
        # OpenAI format: {"type": "image_url", "image_url": {"url": "..."}}
        # HuggingFace format: {"type": "image", "url": "..."}
        for conversation in conversations:
            for message in conversation:
                if not isinstance(message.get("content"), list):
                    continue
                new_content = []
                for content in message["content"]:
                    if isinstance(content, dict) and content.get("type") == "image_url" and "image_url" in content:
                        image_url_info = content["image_url"]
                        url = image_url_info.get("url", "") if isinstance(image_url_info, dict) else image_url_info
                        new_content.append({"type": "image", "url": url})
                    else:
                        new_content.append(content)
                message["content"] = new_content

        return conversations, is_batched

    def _adjust_assistant_masks_indices(self, processed_dict: dict[str, Any], generation_indices: list[list[int]]):
        assistant_masks = []
        offset_mapping = processed_dict.pop("offset_mapping")
        input_ids = processed_dict["input_ids"]
        # We do some corrections here to ensure the assistant masks aren't
        # misaligned when we expand up image tokens
        replacement_offsets = processed_dict.pop("text_replacement_offsets", None)
        if replacement_offsets is None or len(replacement_offsets) == 0:
            replacement_offsets = [[]] * len(input_ids)
        for i in range(len(input_ids)):
            current_mask = [0] * len(input_ids[i])
            placeholder_ends = [r["span"][1] for r in replacement_offsets[i]]
            chars_gained = [0] + [r["new_span"][1] - r["span"][1] for r in replacement_offsets[i]]
            # Shift both ends of each span past any placeholders expanded before them.
            spans = sorted(
                tuple(char + chars_gained[bisect.bisect_right(placeholder_ends, char)] for char in span)
                for span in generation_indices[i]
            )
            if spans:
                starts, ends = zip(*spans)
                # Among spans starting before a token's end, only the latest end matters for overlap.
                latest_ends = list(accumulate(ends, max))
                offsets = offset_mapping[i]
                if not isinstance(offsets, (list, tuple)):
                    offsets = to_py_obj(offsets)
                for pos, (token_start, token_end) in enumerate(offsets):
                    span_index = bisect.bisect_left(starts, token_end) - 1
                    if span_index >= 0 and token_start < latest_ends[span_index]:
                        current_mask[pos] = 1
            assistant_masks.append(current_mask)
        processed_dict["assistant_masks"] = assistant_masks
        return processed_dict

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]] | list[list[dict[str, str]]],
        chat_template: str | None = None,
        tools: list[dict] | None = None,
        documents: list[dict[str, str]] | None = None,
        add_generation_prompt: bool = False,
        continue_final_message: bool | str = False,
        return_assistant_tokens_mask: bool = False,
        tokenize: bool = False,
        return_tensors: str | TensorType | None = "auto",
        return_dict: bool = False,
        load_audio_from_video: bool = False,
        processor_kwargs: dict | None = None,
        sanitize_control_tokens: bool | None = None,
        **kwargs,
    ) -> str:
        """
        Similar to the `apply_chat_template` method on tokenizers, this method applies a Jinja template to input
        conversations to turn them into a single tokenizable string.
        """
        processor_kwargs = processor_kwargs or {}

        chat_template = self._resolve_chat_template(chat_template)
        processor_kwargs = self._prepare_processor_kwargs(
            chat_template,
            processor_kwargs,
            kwargs,
            add_generation_prompt=add_generation_prompt,
            continue_final_message=continue_final_message,
            return_assistant_tokens_mask=return_assistant_tokens_mask,
        )
        audio_loading_params = self._resolve_audio_loading_params(processor_kwargs)
        conversations, is_batched = self._normalize_conversations(conversation)

        if tokenize:
            batch_images, batch_videos, batch_audios, additional_inputs = self._multimodal_inputs_from_conversations(
                conversations, audio_loading_params, load_audio_from_video
            )

        if sanitize_control_tokens is None:
            # Text and assistant masks can't be sanitized, so the tokenizer's default doesn't apply to them
            default = getattr(self.tokenizer, "sanitize_control_tokens", False)
            sanitize_control_tokens = default and tokenize and not return_assistant_tokens_mask
        # `kwargs` overwrite special tokens if both are present
        if sanitize_control_tokens:
            conversations, tools, documents, kwargs = self.tokenizer._mark_chat_inputs(
                chat_template, conversations, tools, documents, kwargs, tokenize, return_assistant_tokens_mask
            )
            processor_kwargs["sanitize_control_tokens"] = True

        template_kwargs = {**self.tokenizer.special_tokens_map, **kwargs}
        prompt, generation_indices = render_jinja_template(
            conversations=conversations,
            tools=tools,
            documents=documents,
            chat_template=chat_template,
            return_assistant_tokens_mask=return_assistant_tokens_mask,
            continue_final_message=continue_final_message,
            add_generation_prompt=add_generation_prompt,
            **template_kwargs,
        )

        if not is_batched:
            prompt = prompt[0]

        if tokenize:
            # Tokenizer's `apply_chat_template` never adds special tokens. Processor's `apply_chat_template`
            # originally had no tokenize option, so users formatted the prompt themselves and passed it to the
            # processor, relying on it to handle everything internally (never worrying about special tokens).
            # This keeps BC for that flow and supports templates containing special tokens (consistent with
            # tokenizers). No warning is raised: it would flood the command line with nothing actionable for users.
            single_prompt = prompt[0] if is_batched else prompt
            if self.tokenizer.bos_token is not None and single_prompt.startswith(self.tokenizer.bos_token):
                processor_kwargs["add_special_tokens"] = False

            # Always sample frames by default unless explicitly set to `False` by users. If users do not pass
            # `num_frames`/`fps` sampling should not done for BC.
            if "do_sample_frames" not in processor_kwargs and (
                processor_kwargs.get("fps") is not None or processor_kwargs.get("num_frames") is not None
            ):
                processor_kwargs["do_sample_frames"] = True

            # We want to use each processor's own defaults by default when users don't pass anything
            # NOTE: in `elif` branch we need to use processor default for `assistant_masks` to be
            # same type as other keys but fine for now as it has been broken for a while
            if return_tensors != "auto":
                processor_kwargs["return_tensors"] = return_tensors
            else:
                return_tensors = None

            # Audio was loaded/resampled by us above, so let the audio processor know at which rate.
            # (we additionally preserve the location of the kwarg in the nested structure kwargs -> processor -> audio)
            if batch_audios:
                audio_kwargs_from_user = processor_kwargs.get("audio_kwargs", {})
                if "sampling_rate" in audio_kwargs_from_user:
                    processor_kwargs["audio_kwargs"] = {
                        **audio_kwargs_from_user,
                        "sampling_rate": audio_loading_params["sampling_rate"],
                    }
                else:
                    processor_kwargs["sampling_rate"] = audio_loading_params["sampling_rate"]

            # Images can also come in `processor_kwargs`, for templates that place them from other variables
            if images := processor_kwargs.pop("images", None):
                batch_images = [images] if not is_batched else images
            images_exist = any((im is not None) for im_list in batch_images for im in im_list)
            videos_exist = any((vid is not None) for vid_list in batch_videos for vid in vid_list)
            out = self(
                text=prompt,
                images=batch_images if images_exist else None,
                videos=batch_videos if videos_exist else None,
                audio=batch_audios or None,
                **additional_inputs,
                **processor_kwargs,
            )

            if return_dict:
                if return_assistant_tokens_mask:
                    out = self._adjust_assistant_masks_indices(out, generation_indices)
                    out.convert_to_tensors(tensor_type=return_tensors)
                return out
            else:
                return out["input_ids"]
        return prompt

    def parse_response(
        self,
        response: "str | list[int] | list[str] | list[list[int]] | np.ndarray | torch.Tensor",
        schema: dict | None = None,
        *,
        prefix: "str | list[int] | list[str] | list[list[int]] | np.ndarray | torch.Tensor | None" = None,
        tools: list[dict | Callable] | None = None,
    ):
        """
        Converts an output string created by generating text from a model into a parsed message dictionary.
        """
        if not hasattr(self, "tokenizer"):
            raise ValueError("Can't use parse_response on a processor class without a tokenizer!")
        return self.tokenizer.parse_response(response, schema, prefix=prefix, tools=tools)

    def post_process_multimodal_output(
        self, generated_outputs, skip_special_tokens=True, generation_mode=None, **kwargs
    ):
        """
        Post-process the output of a multimodal model to return the requested modality output.
        """
        if generation_mode is not None and generation_mode != "text":
            raise ValueError(
                f"{self.__class__.__name__} got an unexpected generation_mode={generation_mode}. Supported options are only [`text`]"
            )
        return self.post_process_image_text_to_text(
            generated_outputs, skip_special_tokens=skip_special_tokens, **kwargs
        )

    def post_process_image_text_to_text(self, generated_outputs, skip_special_tokens=True, **kwargs):
        """
        Post-process the output of a vlm to decode the text.
        """
        return self.tokenizer.decode(generated_outputs, skip_special_tokens=skip_special_tokens, **kwargs)

    def _check_special_mm_tokens(self, text: list[str], text_inputs: "BatchFeature", modalities: list[str]):
        """
        Checks that number of special tokens in text and processed text is same. The count can be different
        if tokenized text was truncated, leading to issues in model code.
        """
        input_ids = text_inputs["input_ids"]
        if hasattr(input_ids, "tolist"):
            input_ids = input_ids.tolist()
        for modality in modalities:
            token_str = getattr(self, f"{modality}_token", None)
            token_id = getattr(self, f"{modality}_token_id", None)
            if token_str is not None and token_id is not None:
                ids_count = [list(ids).count(token_id) for ids in input_ids]
                text_count = [len(pcre.findall(_UNMARKED + pcre.escape(token_str), sample)) for sample in text]

                if ids_count != text_count:
                    raise ValueError(
                        f"Mismatch in `{modality}` token count between text and `input_ids`. Got ids={ids_count} and text={text_count}. "
                        "Likely due to `truncation='max_length'`. Please disable truncation or increase `max_length`."
                    )

class OmniModalProcessorMixin(ProcessorMixin):
    """
    This is a mixin used to provide additional functionality for omni-modal processor classes,
    including an API to load video and the corresponding audio track.
    """

    valid_processor_kwargs = OmniModalProcessingKwargs

    load_audio_from_video = False

    @auto_docstring
    def __call__(
        self,
        images: ImageInput | None = None,
        text: TextInput | PreTokenizedInput | list[TextInput] | list[PreTokenizedInput] | None = None,
        videos: VideoInput | None = None,
        audio: AudioInput | None = None,
        audio_from_video_indices: list[int] | None = None,
        **kwargs: Unpack[OmniModalProcessingKwargs],
    ):
        r"""
        audio_from_video_indices (`list[int]`, *optional*):
            A list that describes the source of each audio slot where
                - `None` -> standalone audio associated with no video track
                - `i`    -> audio extracted from videos[i]
            If `audio` has one entry per slot, the audio of `videos[i]` is taken from it instead of decoded.
        """
        images, text, videos, audio = self.prepare_inputs_layout(
            images=images, text=text, videos=videos, audio=audio, **kwargs
        )
        merged_kwargs = self._merge_kwargs(
            tokenizer_init_kwargs=self.tokenizer.init_kwargs if hasattr(self, "tokenizer") else {},
            **kwargs,
        )

        if "load_audio_from_video" in merged_kwargs["videos_kwargs"]:
            logger.warning_once(
                "Passing `load_audio_from_video` in `videos_kwargs` is deprecated "
                "and will be removed in v5.29.0. "
                "Pass it directly to the processor instead."
            )
        # "videos_kwargs" has priority for backwards compatibility
        # Without videos there is no audio track to load, so `audio` is processed as usual
        load_audio_from_video = (
            merged_kwargs["videos_kwargs"].pop("load_audio_from_video", merged_kwargs["load_audio_from_video"])
            and videos is not None
        )
        merged_kwargs["load_audio_from_video"] = load_audio_from_video

        # Audio of a video has no placeholder in text, so only standalone slots are counted against it
        standalone_audio = audio
        if load_audio_from_video and audio and len(audio) == len(audio_from_video_indices or []):
            standalone_audio = [sample for sample, idx in zip(audio, audio_from_video_indices) if idx is None]
        self.validate_inputs(images=images, text=text, videos=videos, audio=standalone_audio, **kwargs)

        if load_audio_from_video:
            audio, video_to_audio_indices = self._resolve_audio_from_video(
                videos,
                audio=audio,
                audio_from_video_indices=audio_from_video_indices,
            )

        processed_images = processed_videos = processed_audio = {}
        images_replacements = videos_replacements = audio_replacements = []
        if images is not None and hasattr(self, "image_processor"):
            processed_images, images_replacements = self._process_images(images, **merged_kwargs["images_kwargs"])
        if audio is not None and self._audio_processor is not None:
            processed_audio, audio_replacements = self._process_audio(audio, **merged_kwargs["audio_kwargs"])
            if load_audio_from_video:
                audio_replacements = [
                    sample for idx, sample in enumerate(audio_replacements) if idx not in video_to_audio_indices
                ]
        if videos is not None and hasattr(self, "video_processor"):
            if load_audio_from_video:
                additional_kwargs = {
                    "audio": audio,
                    "processed_audio": processed_audio,
                    "video_to_audio_indices": video_to_audio_indices,
                }
                processed_videos, videos_replacements = self._process_videos(
                    videos, **additional_kwargs, **merged_kwargs
                )
            else:
                processed_videos, videos_replacements = self._process_videos(videos, **merged_kwargs)

        text_inputs = {}
        return_tensors = merged_kwargs["text_kwargs"].get("return_tensors", None)
        if getattr(self, "tokenizer", None) is not None and text is not None:
            # text_kwargs has priority for backwards compatibility. Remove in v5.29.0.
            return_mm_token_type_ids = merged_kwargs["text_kwargs"].pop(
                "return_mm_token_type_ids", merged_kwargs["return_mm_token_type_ids"]
            )
            return_text_replacement_offsets = merged_kwargs["text_kwargs"].pop(
                "return_text_replacement_offsets", merged_kwargs["return_text_replacement_offsets"]
            )

            text, text_replacement_offsets = self.get_text_with_replacements(
                text,
                images_replacements,
                videos_replacements,
                audio_replacements,
            )
            text_inputs = self.tokenizer(text, **merged_kwargs["text_kwargs"])
            self._check_special_mm_tokens(text, text_inputs, modalities=["image", "video", "audio"])

            if return_text_replacement_offsets:
                text_inputs["text_replacement_offsets"] = text_replacement_offsets

            if return_mm_token_type_ids:
                text_inputs["mm_token_type_ids"] = self.create_mm_token_type_ids(text_inputs["input_ids"])

        # Pop unused keys from the inputs, e.g. inputs used only to compute number of image tokens
        data = {**text_inputs, **processed_images, **processed_videos, **processed_audio}
        data = {k: v for k, v in data.items() if k not in self.unused_input_names}

        if not kwargs.get("return_metadata"):
            data.pop("video_metadata", None)

        return _adopt_batch_feature(
            BatchFeature(data, tensor_type=return_tensors, skip_tensor_conversion=self.skip_tensor_conversion)
        )

    def _resolve_audio_from_video(
        self,
        videos: list,
        audio: list | None = None,
        audio_from_video_indices: list[int | None] | None = None,
    ) -> tuple[list, list[int | None]]:
        """
        Resolve audio inputs and their relationship to input videos
        when `load_audio_from_video=True` and model requires native interleaving.

        `audio_from_video_indices` describes the source of each audio slot:
            - `None` -> standalone audio associated with no video track
            - `i`    -> audio extracted from videos[i]
        If `audio` has one entry per slot, the audio of `videos[i]` is taken from it instead of decoded.

        Returns:
            `audio (list[str | np.ndarray | torch.Tensor])`:
                Resolved audio inputs, with audio-from-video appended where needed.
                The order of audio will be aligned correctly with the input text, as
                long as users pass valid `audio_from_video_indices` in ambiguous situations
            `video_to_audio_indices (list[int, int])`:
                video_to_audio_indices[i] gives the audio index associated with
                videos[i], or None if the video has no associated audio.
        """
        audio = list(audio or [])
        videos = make_batched_videos(videos)

        if audio_from_video_indices is None:
            if audio:
                raise ValueError(
                    "Mixing `audio` with `load_audio_from_video=True` requires `audio_from_video_indices`."
                )
            audio_from_video_indices = list(range(len(videos)))  # videos only: one audio per video

        # Callers that already decoded the audio track of each video (e.g. vLLM) pass one audio per slot
        if len(audio) == len(audio_from_video_indices):
            video_to_audio = [None] * len(videos)
            for audio_idx, video_idx in enumerate(audio_from_video_indices):
                if video_idx is not None:
                    video_to_audio[video_idx] = audio_idx
            return audio if audio else None, video_to_audio

        if audio_from_video_indices.count(None) != len(audio):
            raise ValueError(
                f"`audio_from_video_indices` has {audio_from_video_indices.count(None)} standalone slots but {len(audio)} audio inputs."
            )

        if not (is_torchcodec_greater_or_equal("0.17") and is_torchcodec_usable(decode="audio")):
            raise ImportError(
                "`load_audio_from_video=True` requires torchcodec>=0.17 with FFmpeg. See "
                "https://github.com/meta-pytorch/torchcodec#installing-torchcodec."
            )
        from torchcodec.decoders import get_container_metadata

        standalone_audio = iter(audio)
        audio_resolved = []
        video_to_audio = [None] * len(videos)  # reverse mapping, `None` means no audio

        for video_idx in audio_from_video_indices:
            if video_idx is None:
                audio_resolved.append(next(standalone_audio))
                continue

            # Only `torchcodec` can decode audio track from all types of video file formats
            # Don't raise a load-error if video is silent and instead skip it
            cont_metadata = get_container_metadata(videos[video_idx])
            if not any(stream.media_type == "audio" for stream in cont_metadata.streams):
                continue

            loaded_audio = load_audio(
                videos[video_idx],
                backend="torchcodec",
                sampling_rate=self._audio_processor.sampling_rate,
            )
            video_to_audio[video_idx] = len(audio_resolved)
            audio_resolved.append(loaded_audio)

        # Empty list resolves to `None` since processors cannot handle empty inputs
        audio_resolved = audio_resolved if audio_resolved else None
        return audio_resolved, video_to_audio

    def _process_videos(
        self,
        videos: VideoInput,
        audio: AudioInput | None = None,
        processed_audio: dict | None = None,
        video_to_audio_indices: list | None = None,
        **kwargs: Unpack[OmniModalProcessingKwargs],
    ):
        processed_videos = self.video_processor(videos, **kwargs["videos_kwargs"])

        video_replacements = []
        videos = make_batched_videos(videos)
        for idx in range(len(videos)):
            replacement_text = self.replace_video_token(
                processed_videos,
                video_idx=idx,
                processed_audio=processed_audio,
                video_to_audio_indices=video_to_audio_indices,
                **kwargs,
            )
            video_replacements.append(replacement_text)
        return processed_videos, video_replacements

    def replace_video_token(
        self,
        video_inputs: dict,
        video_idx: int,
        audio: AudioInput | None = None,
        processed_audio: dict | None = None,
        video_to_audio_indices: list | None = None,
        **kwargs: Unpack[OmniModalProcessingKwargs],
    ) -> str:
        raise NotImplementedError()

    # Opt-in method, only models that support interleaving video-audio can override it
    # Not used by default and should be called explicitly by overriding `_process_video`
    # since models might have diff conditions to apply video+audio interleaved tokens
    def replace_video_with_audio_token(
        self,
        video_inputs: dict,
        video_idx: int,
        audio_inputs: dict,
        audio_idx: int,
        **kwargs: Unpack[OmniModalProcessingKwargs],
    ) -> str:
        raise NotImplementedError()

    def _multimodal_inputs_from_conversations(
        self,
        conversations: list[list[dict[str, str]]],
        audio_loading_params: dict,
        load_audio_from_video: bool = False,
    ):
        """
        Traverse through conversation and extract all provided multimodal data,
        including URL/path or already decoded inputs. Images and video are returned
        in nested format while audio is flattened into a single list for all batches.
        If `load_audio_from_video=True`, then each video is linked to audio within
        a batch via `audio_from_video_indices`
        """
        if getattr(self, "reorder_tool_results_in_template_order", False):
            conversations = [_tool_results_in_template_order(conversation) for conversation in conversations]

        batch_images, batch_videos = [], []
        batch_audios, batch_audio_from_video_indices = [], []
        video_idx = 0
        for conversation in conversations:
            images, videos = [], []
            for message in conversation:
                content = message.get("content") or []
                if isinstance(content, str):
                    continue

                image_fnames = [
                    content_block[key]
                    for content_block in content
                    for key in ["image", "url", "path", "base64"]
                    if key in content_block and content_block["type"] == "image"
                ]
                images.extend(image_fnames)

                # Keep track of audio inputs and whether they comes from video or not
                for content_block in content:
                    if content_block["type"] == "video":
                        video = next(v for k in ("video", "url", "path") if (v := content_block.get(k)) is not None)
                        videos.append(video)
                        if load_audio_from_video:
                            batch_audio_from_video_indices.append(video_idx)

                        video_idx += 1
                    elif content_block["type"] == "audio":
                        audio = next(v for k in ("audio", "url", "path") if (v := content_block.get(k)) is not None)
                        batch_audios.append(load_audio(audio, **audio_loading_params))
                        batch_audio_from_video_indices.append(None)

            # Currently all processors can accept nested list of batches, but not flat list of visuals
            # So we'll make a batched list of images and let the processor handle it
            batch_images.append(images)
            batch_videos.append(videos)
        additional_inputs = {
            "audio_from_video_indices": batch_audio_from_video_indices,
            "load_audio_from_video": load_audio_from_video,
        }
        return batch_images, batch_videos, batch_audios, additional_inputs


ProcessorMixin.push_to_hub = copy_func(ProcessorMixin.push_to_hub)
if ProcessorMixin.push_to_hub.__doc__ is not None:
    ProcessorMixin.push_to_hub.__doc__ = ProcessorMixin.push_to_hub.__doc__.format(
        object="processor", object_class="AutoProcessor", object_files="processor files"
    )


def is_processor(value) -> bool:
    """Whether ``value`` is a package or framework processor."""
    return isinstance(value, ProcessorMixin)


__all__ = ["OmniModalProcessorMixin", "ProcessorMixin", "is_processor"]
