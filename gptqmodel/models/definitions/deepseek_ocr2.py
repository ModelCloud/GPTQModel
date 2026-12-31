# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ...utils.calibration import batched
from ...utils.model import MODALITY, get_module
from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks
from ._vlm_calibration import prepare_vlm_calibration_dataset


class DeepSeekOCR2QModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    fusable = FusableConfig("deepseek_ocr2").merge(LlamaFusableConfig(), profiles=("qkv",))

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForImageTextToText",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )
    modules_with_direct_meta_tensors = ["model"]

    require_load_processor = True
    support_batch_quantize = False

    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]
    calibration_vision_module = "model.vision_tower"

    layer_modules_strict = False
    dynamic_expert_index = "n_routed_experts"
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    pre_lm_head_norm_module = "model.language_model.norm"
    rotary_embedding = "model.language_model.rotary_emb"

    module_tree = [
        "model",
        "language_model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0", "k:0", "v:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe": {
                "": ("gate:0", "up:0", "down:1"),
                "router": ("router:!",),
                "shared_experts": ("gate:0", "up:0", "down:1"),
                "experts": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
            },
        },
    ]

    calibration_device_modules = (
        "model.language_model.token_embedding",
        "model.language_model.norm",
        "model.language_model.rotary_emb",
        "model.vision_tower",
        "model.multi_modal_projector",
    )

    @classmethod
    def get_base_modules(cls, model):
        base_modules = []
        for module_name in (
            "model.vision_tower",
            "model.multi_modal_projector",
            "model.language_model.token_embedding",
            "model.language_model.norm",
            "model.language_model.rotary_emb",
        ):
            if get_module(model, module_name) is not None:
                base_modules.append(module_name)
        return base_modules

    def _prepare_calibration_batches(self, conversations, batch_size):
        processor = self.load_processor()
        calib_data = []
        for batch in batched(conversations, batch_size, process_func=self.preprocess_dataset):
            inputs = processor(
                images=[sample["image"] for sample in batch],
                text=[sample["text"] for sample in batch],
                padding=True,
                return_tensors="pt",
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


__all__ = ["DeepSeekOCR2QModel"]
