# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import itertools
from collections.abc import Mapping, Sized
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from PIL import Image
from transformers import ProcessorMixin

from ...utils.calibration import _frame_columns, batched_conversations
from ...utils.image import extract_vision_info, fetch_image
from ...utils.model import MODALITY, get_module, move_to, nested_move_to
from ...utils.offload import offload_to_disk
from .._const import CPU
from ..base import BaseQModel
from ..local import LocalModelLoader
from ._vlm_calibration import (
    finalize_conversation_batches,
    pop_conversation_calibration_options,
)


QWEN_VL_UTILS_INSTALL_HINT = (
    "qwen_vl_utils is required for Qwen3-VL video inputs. "
    "Install it with `pip install 'gptqmodel[video]'`."
)


_DEEPSTACK_VISUAL_MASK = "__gptqmodel_deepstack_visual_pos_masks"
_DEEPSTACK_VISUAL_EMBEDS = "__gptqmodel_deepstack_visual_embeds"


class DeepStackReplayMixin:
    """Replay the DeepStack residual that the outer text loop adds after early layers.

    ``Qwen3VLTextModel`` (and the Qwen3-Omni thinker text model) add
    ``deepstack_visual_embeds[i]`` to the output of decoder layer ``i`` for the
    first ``len(deepstack_visual_embeds)`` layers. That happens in the model
    loop, not inside a decoder layer, so isolated layer replay never applies it
    and every later layer is calibrated on activations the real model never
    produces. Capture the outer-loop tensors at the layer-0 hook and apply the
    residual to the replayed output in place.
    """

    def _deepstack_language_model(self):
        raise NotImplementedError

    def _start_deepstack_input_capture(self) -> None:
        self._stop_deepstack_input_capture()
        language_model = self._deepstack_language_model()

        def capture_outer_inputs(module, args, kwargs):
            del args
            setattr(module, _DEEPSTACK_VISUAL_MASK, kwargs.get("visual_pos_masks"))
            setattr(module, _DEEPSTACK_VISUAL_EMBEDS, kwargs.get("deepstack_visual_embeds"))

        self._deepstack_input_capture_handle = language_model.register_forward_pre_hook(
            capture_outer_inputs,
            with_kwargs=True,
        )

    def _stop_deepstack_input_capture(self) -> None:
        handle = getattr(self, "_deepstack_input_capture_handle", None)
        if handle is not None:
            handle.remove()
            delattr(self, "_deepstack_input_capture_handle")

        language_model = self._deepstack_language_model()
        for name in (_DEEPSTACK_VISUAL_MASK, _DEEPSTACK_VISUAL_EMBEDS):
            if hasattr(language_model, name):
                delattr(language_model, name)

    def capture_first_layer_input_kwargs(
        self,
        args,
        kwargs,
        batch_device,
        layer_input_kwargs,
    ):
        layer_input_kwargs = super().capture_first_layer_input_kwargs(
            args,
            kwargs,
            batch_device,
            layer_input_kwargs,
        )
        language_model = self._deepstack_language_model()
        visual_pos_masks = getattr(language_model, _DEEPSTACK_VISUAL_MASK, None)
        deepstack_visual_embeds = getattr(language_model, _DEEPSTACK_VISUAL_EMBEDS, None)
        if visual_pos_masks is not None and deepstack_visual_embeds is not None:
            layer_input_kwargs[_DEEPSTACK_VISUAL_MASK] = nested_move_to(
                visual_pos_masks,
                device=batch_device,
            )
            layer_input_kwargs[_DEEPSTACK_VISUAL_EMBEDS] = nested_move_to(
                deepstack_visual_embeds,
                device=batch_device,
            )
        return layer_input_kwargs

    def prepare_layer_replay_kwargs(self, layer, layer_input, additional_inputs, target_device):
        additional_inputs = super().prepare_layer_replay_kwargs(
            layer,
            layer_input,
            additional_inputs,
            target_device,
        )
        # The outer-loop tensors are replay bookkeeping, not decoder-layer kwargs.
        additional_inputs.pop(_DEEPSTACK_VISUAL_MASK, None)
        additional_inputs.pop(_DEEPSTACK_VISUAL_EMBEDS, None)
        return additional_inputs

    def update_layer_replay_kwargs_from_output(
        self,
        layer,
        layer_output,
        layer_input_kwargs,
        target_device,
    ):
        del target_device
        visual_pos_masks = layer_input_kwargs.get(_DEEPSTACK_VISUAL_MASK)
        deepstack_visual_embeds = layer_input_kwargs.get(_DEEPSTACK_VISUAL_EMBEDS)
        layer_index = getattr(getattr(layer, "self_attn", None), "layer_idx", None)
        if (
            visual_pos_masks is None
            or deepstack_visual_embeds is None
            or layer_index is None
            or not 0 <= layer_index < len(deepstack_visual_embeds)
        ):
            return layer_input_kwargs

        primary_output = layer_output[0] if isinstance(layer_output, tuple) else layer_output
        if not torch.is_tensor(primary_output):
            return layer_input_kwargs

        language_model = self._deepstack_language_model()
        deepstack_process = getattr(language_model, "_deepstack_process", None)
        if not callable(deepstack_process):
            return layer_input_kwargs

        updated_output = deepstack_process(
            primary_output,
            visual_pos_masks,
            deepstack_visual_embeds[layer_index],
        )
        primary_output.copy_(updated_output)
        return layer_input_kwargs


def _load_fetch_video():
    try:
        from qwen_vl_utils.vision_process import fetch_video
    except ImportError as exc:
        raise ImportError(QWEN_VL_UTILS_INSTALL_HINT) from exc

    return fetch_video


class BaseQwen3VLGPTQ(DeepStackReplayMixin, BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForImageTextToText",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )

    # Wrapped Qwen3-VL layouts keep the text decoder under ``language_model``;
    # direct layouts expose the same norm without the outer prefix.
    pre_lm_head_norm_module = [
        "model.language_model.norm",
        "language_model.norm",
        "model.norm",
        "norm",
    ]

    module_tree = [
        "model",
        "language_model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": (
                "q_proj:0",
                "k_proj:0",
                "v_proj:0",
                "o_proj:1",
                "q_norm:!",
                "k_norm:!",
            ),
            "post_attention_layernorm": ("post_attention_layernorm:!",),
            "mlp": ("gate_proj:0", "up_proj:0", "down_proj:1"),
        },
    ]

    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]

    require_load_processor = True

    # Qwen3.5 requires this field to compute multimodal RoPE, while older
    # Qwen3-VL-compatible processors (notably Mage-VL) do not provide it.
    require_mm_token_type_ids = False

    @classmethod
    def extract_layers_node(cls):
        return ["model.language_model.layers", "language_model.layers"]

    @classmethod
    def get_base_modules(cls, model):
        prefix, core_model = cls._resolve_multimodal_layout(model)
        base_modules = []
        for name, _ in core_model.named_children():
            if name != "language_model":
                base_modules.append(f"{prefix}.{name}" if prefix else name)
        return base_modules

    @classmethod
    def _resolve_multimodal_layout(cls, model):
        for prefix in ("model", ""):
            core_model = get_module(model, prefix) if prefix else model
            if core_model is None:
                continue
            if hasattr(core_model, "language_model") and hasattr(core_model, "visual"):
                return prefix, core_model

        raise AttributeError(
            "Unable to resolve a Qwen VL core model with `language_model` and `visual` modules."
        )

    def _core_multimodal_model(self):
        _, core_model = self._resolve_multimodal_layout(self.model)
        return core_model

    def _deepstack_language_model(self):
        return self._core_multimodal_model().language_model

    def _materialize_core_module(self, parent, attr_name: str):
        module = getattr(parent, attr_name)
        if (
            "_turtle_lock" not in self.__dict__
            and "shell_module_materialize" not in self.__dict__
        ):
            setattr(
                parent, attr_name, move_to(module, device=self.quantize_config.device)
            )
            return
        setattr(
            parent,
            attr_name,
            self.shell_module_materialize(module, self.quantize_config.device),
        )

    def pre_quantize_generate_hook_start(self):
        core_model = self._core_multimodal_model()
        self._materialize_core_module(core_model.language_model, "embed_tokens")
        self._materialize_core_module(core_model.language_model, "rotary_emb")
        self._materialize_core_module(core_model, "visual")
        self._start_deepstack_input_capture()

    def pre_quantize_generate_hook_end(self):
        self._stop_deepstack_input_capture()
        core_model = self._core_multimodal_model()
        if self.quantize_config.offload_to_disk:
            offload_to_disk(
                model=core_model.language_model,
                module=core_model.language_model.embed_tokens,
                disk_path=self.quantize_config.offload_to_disk_path,
            )
            offload_to_disk(
                model=core_model.language_model,
                module=core_model.language_model.rotary_emb,
                disk_path=self.quantize_config.offload_to_disk_path,
            )
            offload_to_disk(
                model=core_model,
                module=core_model.visual,
                disk_path=self.quantize_config.offload_to_disk_path,
            )
            return

        core_model.language_model.embed_tokens = move_to(
            core_model.language_model.embed_tokens, device=CPU
        )
        core_model.language_model.rotary_emb = move_to(
            core_model.language_model.rotary_emb, device=CPU
        )
        core_model.visual = move_to(core_model.visual, device=CPU)

    @staticmethod
    def process_vision_info(
        conversations: Union[List[Dict[str, Any]], List[List[Dict[str, Any]]]],
        return_video_kwargs: bool = False,
        return_video_metadata: bool = False,
        image_patch_size: int = 14,
    ) -> Tuple[
        Optional[List[Image.Image]],
        Optional[List[Union[torch.Tensor, List[Image.Image]]]],
        Optional[Dict[str, Any]],
    ]:
        conversations, vision_context = BaseQwen3VLGPTQ._validate_conversations(
            conversations
        )
        vision_infos = extract_vision_info(conversations)
        ## Read images or videos
        image_inputs = []
        video_inputs = []
        video_sample_fps_list = []
        fetch_video = None
        for vision_info in vision_infos:
            if "image" in vision_info or "image_url" in vision_info:
                sample_index, message_index, content_index = vision_context.get(
                    id(vision_info), ("?", "?", "?")
                )
                try:
                    image_inputs.append(
                        fetch_image(vision_info, image_patch_size=image_patch_size)
                    )
                except Exception as exc:
                    raise ValueError(
                        "Unable to load image for Qwen3-VL calibration "
                        f"sample {sample_index}, message {message_index}, "
                        f"content item {content_index}: {exc}"
                    ) from exc
            elif "video" in vision_info:
                if fetch_video is None:
                    fetch_video = _load_fetch_video()
                sample_index, message_index, content_index = vision_context.get(
                    id(vision_info), ("?", "?", "?")
                )
                try:
                    video_input, video_sample_fps = fetch_video(
                        vision_info,
                        return_video_sample_fps=True,
                        image_patch_size=image_patch_size,
                        return_video_metadata=return_video_metadata,
                    )
                except Exception as exc:
                    raise ValueError(
                        "Unable to load video for Qwen3-VL calibration "
                        f"sample {sample_index}, message {message_index}, "
                        f"content item {content_index}: {exc}"
                    ) from exc
                video_sample_fps_list.append(video_sample_fps)
                video_inputs.append(video_input)
            else:
                sample_index, message_index, content_index = vision_context.get(
                    id(vision_info), ("?", "?", "?")
                )
                raise ValueError(
                    "Qwen3-VL calibration vision item at "
                    f"sample {sample_index}, message {message_index}, "
                    f"content item {content_index} must contain image, image_url, or video."
                )
        if len(image_inputs) == 0:
            image_inputs = None
        if len(video_inputs) == 0:
            video_inputs = None

        video_kwargs = {"do_sample_frames": False}
        if not return_video_metadata:  # BC for qwen2.5vl
            video_kwargs.update({"fps": video_sample_fps_list})

        if return_video_kwargs:
            return image_inputs, video_inputs, video_kwargs
        if video_inputs is None and not return_video_metadata:
            # Keep the image-only call contract aligned with the earlier VL
            # adapters so processor(images=...) can use the return value directly.
            return image_inputs
        return image_inputs, video_inputs

    def preprocess_dataset(self, sample: Dict) -> Dict:
        return sample

    @staticmethod
    def _processor_image_patch_size(processor: ProcessorMixin) -> Optional[int]:
        """Return the patch size qwen-vl-utils must use for this processor.

        qwen-vl-utils resizes images and videos to multiples of
        ``image_patch_size * merge_size`` before the processor sees them. Its
        default is Qwen2.5-VL's 14, while Qwen3-VL uses 16; a mismatch resizes
        every frame twice to different grids.
        """
        for attribute in ("image_processor", "video_processor"):
            patch_size = getattr(getattr(processor, attribute, None), "patch_size", None)
            if isinstance(patch_size, int) and patch_size > 0:
                return patch_size
        return None

    @staticmethod
    def _processor_wants_video_metadata(processor: ProcessorMixin) -> bool:
        """Whether the processor builds video tokens from frame metadata.

        Qwen3-VL's processor declares ``videos_kwargs = {"return_metadata": True}``
        and raises without it. Other processors sharing this base (notably
        Mage-VL) consume raw frame tensors and keep the legacy call contract.
        """
        videos_kwargs = getattr(processor, "videos_kwargs", None) or {}
        return bool(videos_kwargs.get("return_metadata", False))

    def load_processor(self) -> ProcessorMixin:
        processor = self.__dict__.get("processor")
        if processor is not None:
            return processor
        try:
            return self.loader.load_processor(
                self.model_local_path,
                config=self.model.config,
                tokenizer=getattr(self.tokenizer, "tokenizer", self.tokenizer),
            )
        except Exception as exc:
            raise RuntimeError(
                "Unable to load the Qwen3-VL processor for model "
                f"{self.model_local_path!r}. Check the processor files and model path."
            ) from exc

    @staticmethod
    def _validate_conversations(conversations):
        """Validate chat structure before a processor can hide its context."""
        if not isinstance(conversations, (list, tuple)) or not conversations:
            raise ValueError(
                "Qwen3-VL calibration conversations must be a non-empty list."
            )

        if isinstance(conversations[0], dict):
            conversations = [conversations]
        elif not all(isinstance(sample, (list, tuple)) for sample in conversations):
            raise ValueError(
                "Invalid Qwen3-VL calibration conversation structure: expected "
                "a list of messages or a batch of message lists."
            )

        normalized = [list(sample) for sample in conversations]
        vision_context = {}
        for sample_index, conversation in enumerate(normalized):
            if not conversation:
                raise ValueError(
                    "Invalid Qwen3-VL calibration conversation at "
                    f"sample {sample_index}: expected at least one message."
                )
            for message_index, message in enumerate(conversation):
                if not isinstance(message, dict):
                    raise ValueError(
                        "Invalid Qwen3-VL calibration conversation at "
                        f"sample {sample_index}, message {message_index}: "
                        "expected a mapping."
                    )
                if not isinstance(message.get("role"), str) or not message["role"]:
                    raise ValueError(
                        "Invalid Qwen3-VL calibration conversation at "
                        f"sample {sample_index}, message {message_index}: "
                        "missing a non-empty string role."
                    )
                if "content" not in message:
                    raise ValueError(
                        "Invalid Qwen3-VL calibration conversation at "
                        f"sample {sample_index}, message {message_index}: missing content."
                    )

                content = message["content"]
                if isinstance(content, str):
                    continue
                if not isinstance(content, (list, tuple)):
                    raise ValueError(
                        "Invalid Qwen3-VL calibration conversation at "
                        f"sample {sample_index}, message {message_index}: content "
                        "must be text or a list of content items."
                    )

                for content_index, item in enumerate(content):
                    if not isinstance(item, dict):
                        raise ValueError(
                            "Invalid Qwen3-VL calibration content at "
                            f"sample {sample_index}, message {message_index}, "
                            f"content item {content_index}: expected a mapping."
                        )

                    item_type = item.get("type")
                    has_image = "image" in item or "image_url" in item
                    has_video = "video" in item
                    if has_image or item_type in ("image", "image_url"):
                        image_key = "image" if "image" in item else "image_url"
                        if image_key not in item or item[image_key] in (None, ""):
                            raise ValueError(
                                "Invalid Qwen3-VL image content at "
                                f"sample {sample_index}, message {message_index}, "
                                f"content item {content_index}: declared image "
                                "must include a non-empty image or image_url value."
                            )
                        vision_context[id(item)] = (
                            sample_index,
                            message_index,
                            content_index,
                        )
                    elif has_video or item_type == "video":
                        if "video" not in item or item["video"] in (None, ""):
                            raise ValueError(
                                "Invalid Qwen3-VL video content at "
                                f"sample {sample_index}, message {message_index}, "
                                f"content item {content_index}: declared video "
                                "must include a non-empty video value."
                            )
                        vision_context[id(item)] = (
                            sample_index,
                            message_index,
                            content_index,
                        )
                    elif item_type == "text":
                        if not isinstance(item.get("text"), str):
                            raise ValueError(
                                "Invalid Qwen3-VL text content at "
                                f"sample {sample_index}, message {message_index}, "
                                f"content item {content_index}: missing text."
                            )
                    else:
                        raise ValueError(
                            "Invalid Qwen3-VL content item at "
                            f"sample {sample_index}, message {message_index}, "
                            f"content item {content_index}: expected text, image, "
                            "image_url, or video content."
                        )

        return normalized, vision_context

    @staticmethod
    def _contains_content_type(conversations, content_type: str) -> bool:
        for conversation in conversations:
            for message in conversation:
                content = message.get("content", [])
                if not isinstance(content, (list, tuple)):
                    continue
                for item in content:
                    if content_type == "image" and (
                        "image" in item
                        or "image_url" in item
                        or item.get("type") in ("image", "image_url")
                    ):
                        return True
                    if content_type == "video" and (
                        "video" in item or item.get("type") == "video"
                    ):
                        return True
        return False

    def _validate_processor_output(
        self, inputs, conversations, batch_index: int
    ) -> None:
        def get_field(name):
            try:
                return inputs[name]
            except (KeyError, IndexError, TypeError, AttributeError):
                return None

        if inputs is None or not hasattr(inputs, "__getitem__"):
            raise ValueError(
                f"Qwen3-VL processor returned an invalid output for batch {batch_index}; "
                "expected a mapping containing input_ids."
            )
        if get_field("input_ids") is None:
            raise ValueError(
                f"Qwen3-VL processor output for batch {batch_index} is missing input_ids."
            )

        required = []
        if self._contains_content_type(conversations, "image"):
            required.extend(("pixel_values", "image_grid_thw"))
        if self._contains_content_type(conversations, "video"):
            required.extend(("pixel_values_videos", "video_grid_thw"))
        if required and getattr(self, "require_mm_token_type_ids", False):
            required.append("mm_token_type_ids")
        missing = [name for name in required if get_field(name) is None]
        if missing:
            raise ValueError(
                f"Qwen3-VL processor output for multimodal batch {batch_index} "
                f"is missing required field(s): {', '.join(missing)}."
            )

    @staticmethod
    def _is_pretokenized_sample(sample) -> bool:
        # Only fields BaseQModel's tokenized path keeps, so nothing is dropped.
        if isinstance(sample, dict):
            keys = sample.keys()
            return "input_ids" in keys and keys <= {"input_ids", "attention_mask"}
        if isinstance(sample, (list, tuple)):
            return all(isinstance(token, int) for token in sample)
        return torch.is_tensor(sample)

    def _buffer_pretokenized_prefix(self, calibration_dataset):
        # Buffer only the leading pre-tokenized rows: the rest of the dataset must
        # stay lazy so image iterators keep their files open until the processor
        # reads each batch.
        iterator = iter(calibration_dataset)
        prefix = []
        for sample in iterator:
            if not self._is_pretokenized_sample(sample):
                return prefix, itertools.chain([sample], iterator), False
            prefix.append(sample)
        return prefix, iter(()), True

    def prepare_dataset(self, calibration_dataset, batch_size: int = 1, **kwargs):
        # A DataFrame is not a ``Mapping``: iterating it yields its column
        # labels, which would be calibrated as text. This definition does not
        # use the shared columnar splitter, so reject the table explicitly.
        if isinstance(calibration_dataset, (str, bytes, bytearray, Mapping)) or (
            _frame_columns(calibration_dataset) is not None
        ):
            raise ValueError(
                "Qwen3-VL calibration dataset must be an iterable of samples, "
                "not a single string, mapping, or DataFrame."
            )
        if isinstance(calibration_dataset, Sized) and len(calibration_dataset) == 0:
            raise ValueError("Qwen3-VL calibration dataset is empty.")

        # Pre-tokenized text rows keep BaseQModel's tokenized path; anything else,
        # including processor output with vision fields, uses the processor path.
        prefix, remainder, all_pretokenized = self._buffer_pretokenized_prefix(
            calibration_dataset
        )
        if all_pretokenized:
            return super().prepare_dataset(prefix, batch_size=batch_size, **kwargs)
        calibration_dataset = itertools.chain(prefix, remainder)
        sort, min_length = pop_conversation_calibration_options(kwargs, label="Qwen3-VL")

        try:
            # Some adapter contract tests construct an uninitialized wrapper
            # with object.__new__. Reading through BaseQModel.__getattr__ in
            # that state recurses because nn.Module internals do not exist yet.
            processor = self.__dict__.get("processor") or self.load_processor()
        except Exception as exc:
            if isinstance(exc, RuntimeError) and "Qwen3-VL processor" in str(exc):
                raise
            raise RuntimeError(
                "Unable to load the Qwen3-VL processor while preparing calibration data."
            ) from exc
        calib_data = []
        try:
            batches = batched_conversations(
                calibration_dataset,
                batch_size,
                process_func=self.preprocess_dataset,
            )
            for batch_index, batch in enumerate(batches):
                try:
                    batch, _vision_context = self._validate_conversations(batch)
                    text = processor.apply_chat_template(
                        batch, tokenize=False, add_generation_prompt=True
                    )
                    vision_kwargs = {}
                    image_patch_size = self._processor_image_patch_size(processor)
                    if image_patch_size is not None:
                        vision_kwargs["image_patch_size"] = image_patch_size
                    processor_kwargs = {}
                    if self._processor_wants_video_metadata(processor):
                        # qwen-vl-utils already sampled the clip and built the
                        # processor kwargs for it. Ask for both so the
                        # processor does not sample the frames a second time
                        # without metadata.
                        (
                            image_inputs,
                            video_inputs,
                            video_kwargs,
                        ) = self.process_vision_info(
                            batch,
                            return_video_kwargs=True,
                            return_video_metadata=True,
                            **vision_kwargs,
                        )
                        if video_inputs is not None:
                            # With return_video_metadata=True each entry is a
                            # (video, metadata) pair, as in the Qwen3-VL
                            # reference pipeline. Keep the metadata so
                            # timestamps are real.
                            video_inputs, video_metadata = zip(*video_inputs)
                            video_inputs = list(video_inputs)
                            processor_kwargs["video_metadata"] = list(video_metadata)
                            processor_kwargs.update(video_kwargs)
                    else:
                        vision_inputs = self.process_vision_info(
                            batch, **vision_kwargs
                        )
                        if isinstance(vision_inputs, tuple):
                            image_inputs, video_inputs = vision_inputs
                        else:
                            image_inputs, video_inputs = vision_inputs, None
                    inputs = processor(
                        text=text,
                        images=image_inputs,
                        videos=video_inputs,
                        padding=True,
                        return_tensors="pt",
                        **processor_kwargs,
                    )
                    self._validate_processor_output(inputs, batch, batch_index)
                    calib_data.append(inputs)
                except Exception as exc:
                    if isinstance(exc, ValueError) and f"batch {batch_index}" in str(
                        exc
                    ):
                        raise
                    raise ValueError(
                        "Qwen3-VL calibration preparation failed for "
                        f"batch {batch_index}: {exc}"
                    ) from exc
        finally:
            del processor
        return finalize_conversation_batches(
            calib_data, sort=sort, min_length=min_length, label="Qwen3-VL"
        )
