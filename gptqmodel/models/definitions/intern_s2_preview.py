# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ...utils.model import MODALITY
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class InternS2PreviewQModel(BaseQModel):

    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.intern_s2_preview.configuration_interns2_preview.InternS2PreviewConfig",
        model_class="gptqmodel.models.ports.intern_s2_preview.modeling_interns2_preview.InternS2PreviewForConditionalGeneration",
        processor_class="gptqmodel.models.ports.intern_s2_preview.processing_interns2_preview.InternS2PreviewProcessor",
        tokenizer_class="gptqmodel.models.ports.intern_s2_preview.tokenization_interns1.InternS1Tokenizer",
    )

    require_load_processor = True
    conversation_calibration = True
    chat_template_kwargs = {"processor_kwargs": {"padding": True}}
    layer_modules_strict = False

    modality = [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]

    dynamic_expert_index = "num_experts"
    defuser_module_paths = ("model.language_model",)
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    pre_lm_head_norm_module = "model.language_model.norm"
    rotary_embedding = "model.language_model.rotary_emb"
    out_of_model_tensors = {"prefixes": ["mtp"]}

    awq_scale_optimize_shape_dependent_modules = ["self_attn.out"]

    module_tree = [
        "model",
        "language_model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            # The DeltaNet tree is Qwen3.5's: Q/K/V and the linear-attention
            # input projections all read the same `input_layernorm` output.
            # Missing `:in=x` tags made the second branch fold into
            # `in_proj_qkv` while the norm scale was never compensated.
            "self_attn": (
                "q_norm:!",
                "q:0:in=x",
                "k_norm:!",
                "k:0:in=x",
                "v:0:in=x",
                "out:1",
            ),
            "linear_attn:!": (
                "norm:!",
                "conv1d:!",
                "in_proj_qkv:0:in=x",
                "in_proj_z:1:in=x",
                "in_proj_b:!:1",
                "in_proj_a:!:1",
                "out_proj:2",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe:?": {
                "router": ("router:!",),
                "shared_expert_gate": ("shared_expert_gate:!",),
                "shared_expert:0": (
                    "gate:0:in=x",
                    "up:0:in=x",
                    "down:1",
                ),
                "experts:0": {
                    "#": ("gate:0:in=x", "up:0:in=x", "down:1"),
                },
            },
        },
    ]

    calibration_device_modules = (
        "model.language_model.token_embedding",
        "model.language_model.rotary_emb",
        "model.visual",
    )

    def awq_get_modules_for_scaling(self, module, input_feat, module_kwargs):
        # The `:in=x` tags fold input_layernorm into in_proj_qkv and in_proj_z
        # with in_proj_b/a compensated. That group searches on in_proj_qkv's
        # capture: without one (a `dynamic` exclusion) it is not planned, and
        # in_proj_z quantizes plainly instead of joining a starved group.
        nodes = super().awq_get_modules_for_scaling(module, input_feat, module_kwargs)
        return [node for node in nodes if node["_input_feature_name"] != "linear_attn.in_proj_z"]

    def awq_module_replay_inputs(self, module, x, module_kwargs):
        x, kwargs = super().awq_module_replay_inputs(module, x, module_kwargs)
        # Calibration is an uncached prefill; a mutable recurrent/KV cache would
        # advance on the reference and again on each candidate replay.
        if kwargs.get("cache") is not None:
            raise NotImplementedError("Intern-S2 AWQ requires uncached calibration context")
        return x, kwargs


__all__ = ["InternS2PreviewQModel"]
