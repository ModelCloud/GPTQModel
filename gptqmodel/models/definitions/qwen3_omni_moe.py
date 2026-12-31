# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from gptqmodel import capabilities as caps
from gptqmodel.models.ports.runtime import ProcessorMixin

from ...utils.calibration import batched_conversations
from ...utils.image import extract_vision_info, fetch_image
from ...utils.model import (
    MODALITY,
    thinker_multimodal_model,
    thinker_text_model,
    thinker_text_prefix,
)
from ...utils.offload import offload_to_disk
from .._const import CPU
from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks
from ._omni_thinker_layout import OmniThinkerCheckpointLayoutMixin
from ._vlm_calibration import prepare_vlm_calibration_dataset
from .base_qwen3_vl import DeepStackReplayMixin


if TYPE_CHECKING:
    from PIL import Image


_THINKER_LAYER_MODULES = {
    "input_layernorm": ("input_layernorm:!",),
    "self_attn": ("q_norm:!", "k_norm:!", "q:0", "k:0", "v:0", "out:1"),
    "post_attn_layernorm": ("post_attn_layernorm:!",),
    "mlp:moe": {
        "router": ("router:!",),  # router gate is tiny and accuracy-sensitive
        "experts": {
            "#": ("gate:0", "up:0", "down:1"),
        },
    },
}


class Qwen3OmniMoeGPTQ(DeepStackReplayMixin, OmniThinkerCheckpointLayoutMixin, BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    fusable = FusableConfig("qwen3_omni_moe").merge(LlamaFusableConfig(), profiles=("qkv",))

    ATTN_MASKS_REQUIRED_FOR_INPUT = True
    ATTN_MASKS_DTYPE = torch.long

    lm_head = "thinker.lm_head"

    # The thinker decoder is calibrated on activations that include the vision
    # tower's embeddings, so text-only calibration is not representative.
    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]

    require_load_processor = True

    INPUT_EMBEDDING_EXTRA_ARGS = {
        "return_audio": False,
    }

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForTextToWaveform",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )

    dynamic_expert_index = "num_experts"

    pre_lm_head_norm_module = "thinker.model.language_model.norm"

    # MoE lifecycle hooks for gate/up/down pattern
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    # transformers >= 5.22 nests the thinker decoder under `language_model`.
    module_tree = [
        ["thinker", "model", "layers", "#", _THINKER_LAYER_MODULES],
        ["thinker", "model", "language_model", "layers", "#", _THINKER_LAYER_MODULES],
    ]

    @staticmethod
    def process_vision_info(conversations) -> Optional[list[Image.Image]]:
        image_inputs = []
        for vision_info in extract_vision_info(conversations):
            if "image" in vision_info or "image_url" in vision_info:
                image_inputs.append(fetch_image(vision_info))
            else:
                raise ValueError(
                    "Qwen3-Omni calibration supports image content only."
                )
        return image_inputs or None

    def load_processor(self) -> ProcessorMixin:
        return self.__dict__.get("processor") or type(self).loader.load_processor(
            self.model_local_path,
            config=self.model.config,
            tokenizer=getattr(self.tokenizer, "tokenizer", self.tokenizer),
        )

    def _prepare_calibration_batches(self, conversations, batch_size):
        processor = self.__dict__.get("processor") or self.load_processor()
        calib_data = []
        for batch_index, batch in enumerate(
            batched_conversations(
                conversations,
                batch_size,
                process_func=self.preprocess_dataset,
            )
        ):
            try:
                text = processor.apply_chat_template(
                    batch, tokenize=False, add_generation_prompt=True
                )
                image_inputs = self.process_vision_info(batch)
                inputs = processor(
                    text=text,
                    images=image_inputs,
                    videos=None,
                    padding=True,
                    return_tensors="pt",
                )
            except Exception as exc:
                raise ValueError(
                    f"Qwen3-Omni calibration preparation failed for batch {batch_index}: {exc}"
                ) from exc

            if "input_ids" not in inputs:
                raise ValueError(
                    f"Qwen3-Omni processor output for batch {batch_index} is missing input_ids."
                )
            if image_inputs is not None:
                missing = [
                    name
                    for name in ("pixel_values", "image_grid_thw")
                    if inputs.get(name) is None
                ]
                if missing:
                    raise ValueError(
                        f"Qwen3-Omni processor output for batch {batch_index} "
                        f"is missing required field(s): {', '.join(missing)}."
                    )
            calib_data.append(inputs)

        return calib_data

    def prepare_dataset(self, calibration_dataset, batch_size: int = 1, **kwargs):
        return prepare_vlm_calibration_dataset(
            self,
            calibration_dataset,
            batch_size=batch_size,
            options=kwargs,
            prepare_conversations=lambda rows: self._prepare_calibration_batches(rows, batch_size),
        )

    def pre_quantize_generate_hook_start(self):
        # Qwen3-Omni has no speaker table; ``load_speakers`` only exists on the
        # Qwen2.5-Omni shell, so a checkpoint-local ``spk_dict.pt`` is ignored.
        text_model = thinker_text_model(self.model)
        mm_model = thinker_multimodal_model(self.model)
        self.shell_module_materialize(text_model.token_embedding, self.quantize_config.placement.device)
        self.shell_module_materialize(mm_model.visual, self.quantize_config.placement.device)
        self.shell_module_materialize(mm_model.audio_tower, self.quantize_config.placement.device)
        self.shell_module_materialize(mm_model.visual.rotary_pos_emb, self.quantize_config.placement.device)
        self.shell_module_materialize(text_model.rotary_emb, self.quantize_config.placement.device)
        if hasattr(self.model, "talker"):
            self.shell_module_materialize(self.model.talker, self.quantize_config.placement.device)
        if hasattr(self.model, "code2wav"):
            self.shell_module_materialize(self.model.code2wav, self.quantize_config.placement.device)
        self._start_outer_replay_capture()

    def pre_quantize_generate_hook_end(self):
        self._stop_outer_replay_capture()
        text_model = thinker_text_model(self.model)
        mm_model = thinker_multimodal_model(self.model)
        if self.quantize_config.offload_to_disk:
            offload_to_disk(model=text_model,
                            module=text_model.token_embedding,
                            disk_path=self.quantize_config.offload_to_disk_path,
                            )

            offload_to_disk(model=mm_model,
                            module=mm_model.visual,
                            disk_path=self.quantize_config.offload_to_disk_path,
                            )

            offload_to_disk(model=mm_model,
                            module=mm_model.audio_tower,
                            disk_path=self.quantize_config.offload_to_disk_path,
                            )

            offload_to_disk(model=mm_model,
                            module=mm_model.visual.rotary_pos_emb,
                            disk_path=self.quantize_config.offload_to_disk_path,
                            )

            offload_to_disk(model=text_model,
                            module=text_model.rotary_emb,
                            disk_path=self.quantize_config.offload_to_disk_path,
                            )

            if hasattr(self.model, "talker"):
                offload_to_disk(model=self.model,
                                module=self.model.talker,
                                disk_path=self.quantize_config.offload_to_disk_path,
                                )
            if hasattr(self.model, "code2wav"):
                offload_to_disk(model=self.model,
                                module=self.model.code2wav,
                                disk_path=self.quantize_config.offload_to_disk_path,
                                )
            return

        text_model.token_embedding = text_model.token_embedding.to(CPU)
        mm_model.visual = mm_model.visual.to(CPU)
        mm_model.audio_tower = mm_model.audio_tower.to(CPU)
        if hasattr(self.model, "talker"):
            self.model.talker = self.model.talker.to(CPU)
        if hasattr(self.model, "code2wav"):
            self.model.code2wav = self.model.code2wav.to(CPU)

        mm_model.visual.rotary_pos_emb = mm_model.visual.rotary_pos_emb.to(CPU)
        text_model.rotary_emb = text_model.rotary_emb.to(CPU)

    def after_model_load(self, model, load_quantized_model=False):
        # The thinker decoder lives under `thinker.model` before transformers
        # 5.22 and under `thinker.model.language_model` after it.
        text_prefix = thinker_text_prefix(model)
        if text_prefix:
            self.pre_lm_head_norm_module = f"{text_prefix}.norm"
        # need to load processor for save processor_config and chat_template
        if not load_quantized_model and self.require_load_processor:
            self.processor = type(self).loader.load_processor(
                self.model_local_path,
                config=model.config,
                tokenizer=getattr(self.tokenizer, "tokenizer", self.tokenizer),
            )

        return model
