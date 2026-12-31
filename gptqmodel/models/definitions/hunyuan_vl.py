# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ...utils.looper_helpers import normalize_device_like
from ...utils.model import MODALITY, move_to
from ...utils.offload import offload_to_disk
from .._const import CPU
from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader


class HunYuanVLPilProcessor:
    """Vendored Hunyuan-VL processor with the PIL image backend.

    The definition has always calibrated with ``backend="pil"`` image
    preprocessing; keep that while resolving every component to vendored code.
    """

    @classmethod
    def load(cls, src, **kwargs):
        from ..ports.native.auto import NativeProcessor
        from ..ports.native.hunyuan_vl.image_processing_pil_hunyuan_vl import HunYuanVLImageProcessorPil

        processor = NativeProcessor.load(src, **kwargs)
        kwargs.pop("config", None)
        kwargs.pop("tokenizer", None)
        processor.image_processor = HunYuanVLImageProcessorPil.load(src, **kwargs)
        return processor


class HunYuanVLQModel(BaseQModel):
    """Quantization definition for native Transformers Hunyuan-VL checkpoints."""
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    fusable = FusableConfig("hunyuan_vl").merge(LlamaFusableConfig())


    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForImageTextToText",
        processor_class="gptqmodel.models.definitions.hunyuan_vl.HunYuanVLPilProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )

    require_load_processor = True
    conversation_calibration = True
    chat_template_kwargs = {"processor_kwargs": {"padding": True}}

    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]

    pre_lm_head_norm_module = "model.language_model.norm"
    rotary_embedding = "model.language_model.rotary_emb"

    module_tree = [
        "model",
        "language_model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": (
                "query_layernorm:!",
                "q:0",
                "key_layernorm:!",
                "k:0",
                "v:0",
                "out:1",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": ("gate:0", "up:0", "down:1"),
        },
    ]

    def _materialize_module(self, parent, name: str, module_path: str):
        module = getattr(parent, name)
        target_device = normalize_device_like(self.quantize_config.placement.device) or CPU
        setattr(
            parent,
            name,
            self.shell_module_materialize(
                module,
                target_device,
                module_path=module_path,
            ),
        )

    def pre_quantize_generate_hook_start(self):
        core_model = self.model.model
        language_model = core_model.language_model
        self._materialize_module(
            language_model, "token_embedding", "model.language_model.token_embedding"
        )
        self._materialize_module(language_model, "norm", "model.language_model.norm")
        self._materialize_module(
            language_model, "rotary_emb", "model.language_model.rotary_emb"
        )
        self._materialize_module(core_model, "vision_tower", "model.vision_tower")

    def pre_quantize_generate_hook_end(self):
        core_model = self.model.model
        language_model = core_model.language_model
        modules = (
            (language_model, "token_embedding"),
            (language_model, "norm"),
            (language_model, "rotary_emb"),
            (core_model, "vision_tower"),
        )

        if self.quantize_config.offload_to_disk:
            for parent, name in modules:
                offload_to_disk(
                    model=parent,
                    module=getattr(parent, name),
                    disk_path=self.quantize_config.offload_to_disk_path,
                )
            return

        for parent, name in modules:
            setattr(parent, name, move_to(getattr(parent, name), device=CPU))


__all__ = ["HunYuanVLPilProcessor", "HunYuanVLQModel"]
