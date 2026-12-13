# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from transformers import ProcessorMixin

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from .lfm3 import LFM3QModel


class LFM3OmniQModel(LFM3QModel):
    """LiquidAI LFM3-Omni: LFM3 text decoder + audio encoder + vision tower.

    Quantization targets the text decoder only.  The audio encoder (which nests
    its own LFM2 stack, depth decoder, codebook embedding, and projectors),
    vision tower, and multimodal projector remain in their checkpoint dtype.

    Checkpoint layout matches the runtime shell exactly
    (`model.language_model.*`, `model.audio_encoder.*`, `model.vision_tower.*`,
    `model.depth_decoder.*`, ...), so no HF conversion map is needed.
    """

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.lfm3_omni.configuration_lfm3_omni.Lfm3OmniConfig",
        model_class="gptqmodel.models.ports.lfm3_omni.modeling_lfm3_omni.Lfm3OmniForConditionalGeneration",
        processor_class="gptqmodel.models.ports.lfm3_omni.processing_lfm3_omni.Lfm3OmniProcessor",
    )

    pre_lm_head_norm_module = "model.language_model.embedding_norm"
    rotary_embedding = "model.language_model.rotary_emb"

    module_tree = [
        "model",
        "language_model",
        "layers",
        "#",
        {
            "operator_norm": ("operator_norm:!",),
            "post_operator_norm": ("post_operator_norm:!:postnorm",),
            "conv": {
                "in_proj": ("in_proj:0:nosrc",),
                "conv": ("conv:!:nosrc",),
                "out_proj": ("out_proj:1",),
            },
            "self_attn": (
                "q:0",
                "q_norm:0:!",
                "k:0",
                "k_norm:0:!",
                # The package-owned Omni decoder names this consumer gate.
                "gate:!:nosrc",
                "v:0:nosrc",
                "out:1:nosrc",
            ),
            "ffn_norm": ("ffn_norm:!",),
            "post_ffn_norm": ("post_ffn_norm:!:postnorm",),
            "mlp": ("gate:0", "up:0", "down:1"),
        },
    ]

    @classmethod
    def checkpoint_key_for_load(cls, name: str) -> str:
        return (
            name.replace(".mlp.w1.", ".mlp.gate.")
            .replace(".mlp.w3.", ".mlp.up.")
            .replace(".mlp.w2.", ".mlp.down.")
        )

    @classmethod
    def checkpoint_key_for_save(cls, name: str) -> str:
        return (
            name.replace(".mlp.gate.", ".mlp.w1.")
            .replace(".mlp.up.", ".mlp.w3.")
            .replace(".mlp.down.", ".mlp.w2.")
        )

    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]
    require_load_processor = True
    conversation_calibration = True
    chat_template_kwargs = {"padding": True}
    require_trust_remote_code = False
    layer_modules_strict = False

    _NON_TEXT_MODULES = (
        "audio_encoder",
        "audio_projector",
        "codebook_embedding",
        "depth_decoder",
        "vision_tower",
        "multi_modal_projector",
    )

    def _language_model(self):
        return self.model.model.language_model

    def _text_config(self):
        return self.model.model.language_model.config

    def calibration_device_module_paths(self):
        core_model = self.model.model
        return (
            "model.language_model.token_embedding",
            "model.language_model.rotary_emb",
            "model.language_model.embedding_norm",
            *(f"model.{name}" for name in self._NON_TEXT_MODULES if getattr(core_model, name, None) is not None),
        )

    # The declared side modules replace the text definition's own staging.
    pre_quantize_generate_hook_start = BaseQModel.pre_quantize_generate_hook_start

    def load_processor(self) -> ProcessorMixin:
        return self.loader.load_processor(
            self.model_local_path,
            config=self.model.config,
            tokenizer=getattr(self.tokenizer, "tokenizer", self.tokenizer),
        )


__all__ = ["LFM3OmniQModel"]
