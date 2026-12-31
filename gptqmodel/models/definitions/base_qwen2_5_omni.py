# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Optional

import torch

from gptqmodel import capabilities as caps

from ...utils.audio import process_audio_info
from ...utils.image import extract_vision_info, fetch_image
from ...utils.model import MODALITY, thinker_multimodal_model, thinker_text_model, thinker_text_prefix
from ...utils.offload import offload_to_disk
from .._const import CPU
from ..base import BaseQModel
from ..local import LocalModelLoader
from ._omni_thinker_layout import OmniThinkerCheckpointLayoutMixin
from ._vlm_calibration import prepare_text_template_batch


if TYPE_CHECKING:
    from PIL import Image


_THINKER_LAYER_MODULES = {
    "input_layernorm": ("input_layernorm:!",),
    "self_attn": ("q:0", "k:0", "v:0", "out:1"),
    "post_attn_layernorm": ("post_attn_layernorm:!",),
    "mlp": ("gate:0", "up:0", "down:1"),
}


class BaseQwen2_5_OmniGPTQ(OmniThinkerCheckpointLayoutMixin, BaseQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = frozenset()

    ATTN_MASKS_REQUIRED_FOR_INPUT = True
    ATTN_MASKS_DTYPE = torch.long
    lazy_checkpoint_aliases = (
        (r"\.visual\.blocks\.(\d+)\.self_attn\.", r".visual.blocks.\1.attn."),
        (r"\.transformer_blocks\.(\d+)\.self_attn\.", r".transformer_blocks.\1.attn."),
    )

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForTextToWaveform",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )

    lm_head = "thinker.lm_head"
    # transformers 5.22 nests the thinker decoder under `language_model`.
    pre_lm_head_norm_module = [
        "thinker.model.language_model.norm",
        "thinker.model.norm",
    ]

    require_pkgs = ["audioread>=3.1.0", "librosa>=0.11.0", "av>=16.0.1"]

    # `Qwen2_5OmniForConditionalGeneration.generate()` reads the speaker map
    # before it looks at `generation_mode`, so a checkpoint without the
    # dictionary fails every generate() call, including text-only generation.
    # The writer copies it from the source checkpoint (#6173).
    checkpoint_auxiliary_files = ("spk_dict.pt",)

    # transformers >= 5.22 nests the thinker decoder under `language_model`.
    module_tree = [
        ["thinker", "model", "layers", "#", _THINKER_LAYER_MODULES],
        ["thinker", "model", "language_model", "layers", "#", _THINKER_LAYER_MODULES],
    ]

    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]

    require_load_processor = True
    conversation_calibration = True

    @classmethod
    def checkpoint_key_for_save(cls, name: str) -> str:
        if "token2wav." in name:
            name = name.replace(".self_attn.q.", ".attn.to_q.")
            name = name.replace(".self_attn.k.", ".attn.to_k.")
            name = name.replace(".self_attn.v.", ".attn.to_v.")
            name = name.replace(".self_attn.out.", ".attn.to_out.")
            return name.replace(".mlp.", ".ff.")

        from gptqmodel_torch.attention_keys import default_checkpoint_attn_key
        from gptqmodel_torch.checkpoint_keys import default_checkpoint_leaf

        name = super().checkpoint_key_for_save(name)
        if name.startswith("thinker.audio_tower."):
            for canonical, released in (
                (".self_attn.q.", ".self_attn.q_proj."),
                (".self_attn.k.", ".self_attn.k_proj."),
                (".self_attn.v.", ".self_attn.v_proj."),
                (".self_attn.out.", ".self_attn.out_proj."),
                (".final_layernorm.", ".final_layer_norm."),
                (".up.", ".fc1."),
                (".down.", ".fc2."),
            ):
                name = name.replace(canonical, released)
            return name
        if name.startswith("thinker.visual."):
            name = name.replace(".self_attn.", ".attn.")
            name = name.replace(".input_layernorm.", ".norm1.").replace(
                ".post_attn_layernorm.", ".norm2."
            )
            return default_checkpoint_leaf(name)
        return default_checkpoint_leaf(default_checkpoint_attn_key(name))

    def after_model_load(self, model, load_quantized_model=False):
        # The thinker decoder lives under `thinker.model` before transformers
        # 5.22 and under `thinker.model.language_model` after it.
        text_prefix = thinker_text_prefix(model)
        if text_prefix:
            self.pre_lm_head_norm_module = f"{text_prefix}.norm"
        # Quantized loads build the model with `from_config`, which bypasses the
        # port's `from_pretrained` speaker hook. Restore the speaker map from
        # the checkpoint the writer now keeps beside the weights (#6173).
        model_local_path = getattr(self, "model_local_path", None)
        if load_quantized_model and model_local_path:
            spk_path = os.path.join(model_local_path, "spk_dict.pt")
            if os.path.isfile(spk_path):
                model.load_speakers(src=spk_path)
        return model

    def run_input_capture(self, example, use_cache, data_device):
        # Calibration only needs the thinker's forward pass. The speech
        # generation wrapper requires a talker even for text-only checkpoints.
        return self.model.thinker(**example, use_cache=use_cache)

    def pre_quantize_generate_hook_start(self):
        # load speaker
        spk_path = os.path.join(self.model_local_path, "spk_dict.pt")
        self.model.load_speakers(src=spk_path)

        text_model = thinker_text_model(self.model)
        mm_model = thinker_multimodal_model(self.model)
        self.shell_module_materialize(text_model.token_embedding, self.quantize_config.placement.device)
        self.shell_module_materialize(mm_model.visual, self.quantize_config.placement.device)
        self.shell_module_materialize(mm_model.audio_tower, self.quantize_config.placement.device)
        self.shell_module_materialize(mm_model.visual.rotary_pos_emb, self.quantize_config.placement.device)
        self.shell_module_materialize(text_model.rotary_emb, self.quantize_config.placement.device)
        if hasattr(self.model, "talker"):
            self.shell_module_materialize(self.model.talker, self.quantize_config.placement.device)
        if hasattr(self.model, "token2wav"):
            self.shell_module_materialize(self.model.token2wav, self.quantize_config.placement.device)
        for layer in text_model.layers:
            if hasattr(layer.self_attn, "rotary_emb"):
                self.shell_module_materialize(layer.self_attn.rotary_emb, self.quantize_config.placement.device)

    def pre_quantize_generate_hook_end(self):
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
            if hasattr(self.model, "token2wav"):
                offload_to_disk(model=self.model,
                                module=self.model.token2wav,
                                disk_path=self.quantize_config.offload_to_disk_path,
                                )

            for layer in text_model.layers:
                if hasattr(layer.self_attn, "rotary_emb"):
                    offload_to_disk(model=text_model,
                                    module=layer.self_attn.rotary_emb,
                                    disk_path=self.quantize_config.offload_to_disk_path,
                                    )

            return

        text_model.token_embedding = text_model.token_embedding.to(CPU)
        mm_model.visual = mm_model.visual.to(CPU)
        mm_model.audio_tower = mm_model.audio_tower.to(CPU)
        if hasattr(self.model, "talker"):
            self.model.talker = self.model.talker.to(CPU)
        if hasattr(self.model, "token2wav"):
            self.model.token2wav = self.model.token2wav.to(CPU)

        mm_model.visual.rotary_pos_emb = mm_model.visual.rotary_pos_emb.to(CPU)
        text_model.rotary_emb = text_model.rotary_emb.to(CPU)

        for layer in text_model.layers:
            if hasattr(layer.self_attn, "rotary_emb"):
                layer.self_attn.rotary_emb = layer.self_attn.rotary_emb.to(CPU)

    @staticmethod
    def process_vision_info(
            conversations: list[dict] | list[list[dict]],
    ) -> Optional[list[Image.Image]]:
        vision_infos = extract_vision_info(conversations)
        # Read images
        image_inputs = []
        for vision_info in vision_infos:
            if "image" in vision_info or "image_url" in vision_info:
                image_inputs.append(fetch_image(vision_info))
            else:
                raise ValueError("image, image_url should in content.")
        if len(image_inputs) == 0:
            image_inputs = None
        return image_inputs

    @classmethod
    def prepare_inputs_for_conversations(cls, processor, conversations):
        return prepare_text_template_batch(
            processor,
            conversations,
            images=cls.process_vision_info(conversations),
            audio=process_audio_info(conversations, use_audio_in_video=False),
        )

    def forward(self, *args, **kwargs):
        """Delegate textual forward passes to the thinker submodule.

        The top-level Hugging Face wrapper leaves ``forward`` unimplemented when
        ``trust_remote_code`` is disabled, so we expose the thinker equivalent to
        keep tooling such as lm-eval operational in quantized environments.
        """

        return self.model.thinker(*args, **kwargs)
